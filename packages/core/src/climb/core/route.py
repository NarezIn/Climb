"""
Holds and routes: what the climber has to grab, and where.

A Route is one photo plus the holds a human (today) or a detector (later)
placed on it, in the image's own pixel coordinates. The pixel-to-centimetre
scale is carried on the Route because the planner reasons about a body in
centimetres but every hold it is handed is in pixels.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from climb.core.geometry import Point

# The Stage 1 vocabulary, minus "unknown" (by the time a hold reaches the
# planner a human has said what it is), plus "foothold".
#
# "foothold" is the odd one out: the others describe a hold's SHAPE, this one
# describes its ROLE. It exists because most holds can be used either way —
# you can stand on a jug — but a chip too small to grab can only be stood on,
# and without a way to say so the planner will happily have the climber hang
# off a foot chip. Mark those "foothold" and only feet will go there.
HoldType = Literal["jug", "crimp", "sloper", "pinch", "pocket", "edge", "foothold"]

HOLD_TYPES: tuple[HoldType, ...] = (
    "jug",
    "crimp",
    "sloper",
    "pinch",
    "pocket",
    "edge",
    "foothold",
)

# Types a hand may not use. Everything else is fair game for any limb.
FOOT_ONLY_TYPES: tuple[HoldType, ...] = ("foothold",)

HAND_TYPES: tuple[HoldType, ...] = tuple(
    hold_type for hold_type in HOLD_TYPES if hold_type not in FOOT_ONLY_TYPES
)


class Hold(BaseModel):
    """
    One hold on the wall, as a single point in image pixel space.

    The planner treats a hold as a point rather than a box: for reach
    geometry, where you can put your hand is what matters, and a box's
    centre is the honest summary of that.

    Attributes:
        hold_id (str): Stable ID, unique within a route.
        x (float): Horizontal pixel position.
        y (float): Vertical pixel position (increasing downward).
        hold_type (HoldType): What kind of hold it is.
        on_route (bool): True if the hold belongs to the problem being
            climbed; off-route holds are visible but unusable.
    """

    hold_id: str
    x: float
    y: float
    hold_type: HoldType = "jug"
    on_route: bool = True

    @property
    def point(self) -> Point:
        """
        The hold's position as a geometry Point.

        Returns:
            Point: (x, y) in image pixels.
        """
        return Point(self.x, self.y)

    @property
    def usable_by_hands(self) -> bool:
        """
        Whether a hand may be placed on this hold.

        Feet may use every hold; hands may not use foot-only ones.

        Returns:
            bool: False for foot-only hold types, True otherwise.
        """
        return self.hold_type not in FOOT_ONLY_TYPES


class Route(BaseModel):
    """
    A boulder problem: one photo, its holds, and how to interpret them.

    Attributes:
        route_id (str): Stable ID of the route (the uploaded image's ID).
        image_ref (str): Reference to the photo (an image ID or path).
        image_width (int): Photo width in pixels.
        image_height (int): Photo height in pixels.
        holds (list[Hold]): Every placed hold, on-route or not.
        wall_angle_deg (float): Wall overhang. 0 = vertical, positive =
            overhanging, negative = slab.
        scale_px_per_cm (float): How many image pixels one centimetre of real
            wall spans, from the calibration line the user drags.
        start_hold_ids (list[str]): One or two holds the hands start on.
        finish_hold_id (str): The hold a hand has to reach to top out.
    """

    route_id: str
    image_ref: str
    image_width: int
    image_height: int
    holds: list[Hold] = Field(default_factory=list)
    wall_angle_deg: float = 0.0
    scale_px_per_cm: float
    start_hold_ids: list[str]
    finish_hold_id: str

    @model_validator(mode="after")
    def _check_references(self) -> "Route":
        """
        Check the scale, the wall angle and that start/finish holds exist.

        Returns:
            Route: The validated route.

        Raises:
            ValueError: If the scale is not positive, the wall angle is
                outside [-45, 80] degrees, hold IDs are duplicated, there is
                not exactly one or two start holds, or a start/finish ID does
                not name a hold on this route.
        """
        if self.scale_px_per_cm <= 0:
            raise ValueError(f"scale_px_per_cm must be positive, got {self.scale_px_per_cm}")
        if not -45.0 <= self.wall_angle_deg <= 80.0:
            raise ValueError(
                f"wall_angle_deg must be within [-45, 80], got {self.wall_angle_deg}"
            )

        ids = [hold.hold_id for hold in self.holds]
        duplicates = {i for i in ids if ids.count(i) > 1}
        if duplicates:
            raise ValueError(f"duplicate hold_id(s): {sorted(duplicates)}")

        known = set(ids)
        if not 1 <= len(self.start_hold_ids) <= 2:
            raise ValueError(
                f"a route needs one or two start holds, got {len(self.start_hold_ids)}"
            )
        for hold_id in self.start_hold_ids:
            if hold_id not in known:
                raise ValueError(f"start hold {hold_id!r} is not one of this route's holds")
        if self.finish_hold_id not in known:
            raise ValueError(
                f"finish hold {self.finish_hold_id!r} is not one of this route's holds"
            )

        # The hands start on the start holds and finish matched on the finish
        # hold, so neither can be a hold the hands are not allowed to use.
        for role, hold_id in [
            *(("start", hold_id) for hold_id in self.start_hold_ids),
            ("finish", self.finish_hold_id),
        ]:
            if not self.hold(hold_id).usable_by_hands:
                raise ValueError(
                    f"{role} hold {hold_id!r} is marked foot-only — the hands have to use "
                    "it, so give it a hand hold type"
                )
        return self

    def hold(self, hold_id: str) -> Hold:
        """
        Look up a hold by ID.

        Args:
            hold_id (str): The hold's ID.

        Returns:
            Hold: The matching hold.

        Raises:
            KeyError: If no hold on this route has that ID.
        """
        for hold in self.holds:
            if hold.hold_id == hold_id:
                return hold
        raise KeyError(f"unknown hold_id {hold_id!r}")

    @property
    def usable_holds(self) -> list[Hold]:
        """
        The holds the climber is allowed to use (on-route only).

        Start and finish holds are always included even if they were left
        unflagged, since the problem is defined by them.

        Returns:
            list[Hold]: The usable holds, in placement order.
        """
        required = set(self.start_hold_ids) | {self.finish_hold_id}
        return [h for h in self.holds if h.on_route or h.hold_id in required]

    @property
    def hand_holds(self) -> list[Hold]:
        """
        The usable holds a hand is allowed to go on.

        Returns:
            list[Hold]: Usable holds minus the foot-only ones.
        """
        return [hold for hold in self.usable_holds if hold.usable_by_hands]

    @property
    def finish_hold(self) -> Hold:
        """
        The finish hold.

        Returns:
            Hold: The hold a hand must reach to complete the route.
        """
        return self.hold(self.finish_hold_id)
