"""
Poses and betas: the planner's output, and what the web app draws.

A Pose is one complete body position — the four limb endpoints, the torso
centre, and the intermediate joints needed to draw a stick figure. A Beta is
an ordered list of poses with a labelled Move between each consecutive pair,
so ``len(poses) == len(moves) + 1`` always holds.

All positions are in image pixel space (x right, y down).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from climb.core.geometry import Point

Limb = Literal["left_hand", "right_hand", "left_foot", "right_foot"]

LIMBS: tuple[Limb, ...] = ("left_hand", "right_hand", "left_foot", "right_foot")
HANDS: tuple[Limb, ...] = ("left_hand", "right_hand")
FEET: tuple[Limb, ...] = ("left_foot", "right_foot")

# The technique vocabulary the labeller can emit. "straightforward" is the
# honest default when no heuristic fires — see climb.planner.technique.
Technique = Literal[
    "gaston",
    "flag",
    "drop_knee",
    "high_step",
    "match",
    "cross_through",
    "dyno",
    "straightforward",
]


def is_hand(limb: Limb) -> bool:
    """
    Whether a limb is a hand.

    Args:
        limb (Limb): The limb to test.

    Returns:
        bool: True for hands, False for feet.
    """
    return limb in HANDS


def is_left(limb: Limb) -> bool:
    """
    Whether a limb is on the climber's left side.

    Note this is the left side *of the image*: the climber is seen from
    behind, facing the wall, so image-left is the climber's left.

    Args:
        limb (Limb): The limb to test.

    Returns:
        bool: True for left hand/foot.
    """
    return limb.startswith("left")


class Joints(BaseModel):
    """
    The intermediate joints of a pose, for drawing and for technique rules.

    Attributes:
        left_shoulder (Point): Left shoulder joint centre.
        right_shoulder (Point): Right shoulder joint centre.
        left_hip (Point): Left hip joint centre.
        right_hip (Point): Right hip joint centre.
        left_elbow (Point): Left elbow.
        right_elbow (Point): Right elbow.
        left_knee (Point): Left knee.
        right_knee (Point): Right knee.
        head (Point): Centre of the head.
    """

    left_shoulder: Point
    right_shoulder: Point
    left_hip: Point
    right_hip: Point
    left_elbow: Point
    right_elbow: Point
    left_knee: Point
    right_knee: Point
    head: Point


class Pose(BaseModel):
    """
    One body position: where all four limbs are, and how the body folds.

    Attributes:
        left_hand (Point): Left hand position.
        right_hand (Point): Right hand position.
        left_foot (Point): Left foot position.
        right_foot (Point): Right foot position.
        torso_center (Point): Midpoint of the torso, between the shoulder
            line and the hip line.
        joints (Joints): Shoulders, hips, elbows, knees and head.
        hold_ids (dict[Limb, str]): Which hold each limb is on.
        torso_lean_deg (float): Torso tilt from vertical; positive leans the
            shoulders to the climber's right (image right).
    """

    left_hand: Point
    right_hand: Point
    left_foot: Point
    right_foot: Point
    torso_center: Point
    joints: Joints
    hold_ids: dict[Limb, str] = Field(default_factory=dict)
    torso_lean_deg: float = 0.0

    def limb(self, limb: Limb) -> Point:
        """
        Position of one limb endpoint.

        Args:
            limb (Limb): Which limb to read.

        Returns:
            Point: That limb's position in image pixels.
        """
        return getattr(self, limb)

    @property
    def shoulder_center(self) -> Point:
        """
        Midpoint of the shoulder line.

        Returns:
            Point: Centre of the shoulders.
        """
        left, right = self.joints.left_shoulder, self.joints.right_shoulder
        return Point((left.x + right.x) / 2.0, (left.y + right.y) / 2.0)

    @property
    def hip_center(self) -> Point:
        """
        Midpoint of the hip line.

        Returns:
            Point: Centre of the hips.
        """
        left, right = self.joints.left_hip, self.joints.right_hip
        return Point((left.x + right.x) / 2.0, (left.y + right.y) / 2.0)


class Move(BaseModel):
    """
    One limb moving from one hold to another, with its technique label.

    Attributes:
        limb (Limb): Which limb moved.
        from_hold_id (str): The hold it left.
        to_hold_id (str): The hold it landed on.
        technique (Technique): The heuristic label for the move.
        note (str): Plain-language reason the label was chosen, shown in the
            UI so a rough label is never mistaken for a confident one.
    """

    limb: Limb
    from_hold_id: str
    to_hold_id: str
    technique: Technique = "straightforward"
    note: str = ""


class Beta(BaseModel):
    """
    A full sequence: the poses to hit and the labelled moves between them.

    Attributes:
        route_id (str): The route this beta was planned for.
        poses (list[Pose]): Poses from the start position to the finish,
            one more than there are moves.
        moves (list[Move]): The move taken between each consecutive pair
            of poses.
    """

    route_id: str
    poses: list[Pose]
    moves: list[Move] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_lengths(self) -> "Beta":
        """
        Check that poses and moves interleave properly.

        Returns:
            Beta: The validated beta.

        Raises:
            ValueError: If there is no starting pose, or the counts do not
                satisfy len(poses) == len(moves) + 1.
        """
        if not self.poses:
            raise ValueError("a beta needs at least a starting pose")
        if len(self.poses) != len(self.moves) + 1:
            raise ValueError(
                "a beta needs one more pose than moves, got "
                f"{len(self.poses)} poses and {len(self.moves)} moves"
            )
        return self
