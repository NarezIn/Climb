"""
Placing the body: where the torso has to be for four limbs to reach four holds.

The IK solver answers "can this limb reach that hold from this shoulder?".
This module answers the question above it: given which hold each limb is on,
is there anywhere the torso can sit so that ALL of them reach at once, and
where is the most plausible such place?

There is no closed form for that, so it is a small deterministic search: work
out the box the torso centre must lie in (each anchor has to be within its
limb's reach of its hold), sample a coarse grid of positions crossed with a
few torso lean angles, keep the cheapest feasible candidate, then refine
around it a few times. Everything in the hot loop is distance arithmetic —
full IK solutions are built once, for the winning placement only.

Cost prefers positions a climber would actually adopt: arms near-straight,
legs bent, weight over the feet, torso not leaning more than the climber's
flexibility allows.

All lengths here are in PIXELS (see PixelBody); the centimetre-to-pixel
conversion happens once, at the top, from Route.scale_px_per_cm.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

from climb.core.beta import FEET, HANDS, Joints, Limb, Pose, is_left
from climb.core.body import BodyModel
from climb.core.geometry import Point
from climb.planner.ik import IKSolution, reach_limits, solve_limb

# How extended a climber likes each limb: arms fairly straight (hanging off
# the skeleton beats pulling), legs bent enough to push from.
ARM_TARGET_EXTENSION = 0.85
LEG_TARGET_EXTENSION = 0.80

# Past this fraction of maximum reach a limb is running out of room, and the
# cost climbs steeply. Without it the planner is happy to leave its feet at
# the bottom of the wall and hang at near-maximum span all the way up: every
# such position is *reachable*, and reachability is all the geometry checks.
# The strain term is what makes moving a foot up worth the extra move.
STRAIN_THRESHOLD = 0.90
STRAIN_WEIGHT = 6.0

# Placement cost weights.
EXTENSION_WEIGHT = 1.0
BALANCE_WEIGHT = 2.0
LEAN_WEIGHT = 0.3

# Search resolution: a COARSE_GRID x COARSE_GRID sweep of the feasible box
# crossed with LEAN_FRACTIONS, then REFINEMENTS halvings around the winner.
# The coarse pass is deliberately cheap — it only has to land in the right
# basin, since each refinement halves the step around the best candidate so
# far. This is the planner's main speed/quality dial.
COARSE_GRID = 5
REFINEMENTS = 3
LEAN_FRACTIONS = (-1.0, 0.0, 1.0)

# The head sits this many head-radii above the shoulder line.
HEAD_OFFSET_RADII = 1.6


@dataclass(frozen=True, slots=True)
class PixelBody:
    """
    A BodyModel's derived lengths converted into image pixels.

    Attributes:
        upper_arm (float): Shoulder to elbow.
        forearm (float): Elbow to fingertips.
        thigh (float): Hip to knee.
        shank (float): Knee to sole.
        shoulder_separation (float): Between shoulder joints.
        hip_separation (float): Between hip joints.
        torso_length (float): Shoulder line to hip line.
        head_radius (float): Radius of the drawn head.
        arm_reach (float): Maximum hand distance from its shoulder.
        leg_reach (float): Maximum foot distance from its hip.
        max_foot_rise (float): How far above the hip line a foot may go.
        max_lean_deg (float): Maximum torso tilt from vertical.
    """

    upper_arm: float
    forearm: float
    thigh: float
    shank: float
    shoulder_separation: float
    hip_separation: float
    torso_length: float
    head_radius: float
    arm_reach: float
    leg_reach: float
    max_foot_rise: float
    max_lean_deg: float

    def segment_lengths(self, limb: Limb) -> tuple[float, float]:
        """
        The two segment lengths of one limb.

        Args:
            limb (Limb): Which limb.

        Returns:
            tuple[float, float]: (root-to-joint, joint-to-end) in pixels.
        """
        if limb in HANDS:
            return self.upper_arm, self.forearm
        return self.thigh, self.shank

    def reach(self, limb: Limb) -> float:
        """
        Maximum distance from a limb's anchor to its endpoint.

        Args:
            limb (Limb): Which limb.

        Returns:
            float: The reach radius in pixels.
        """
        return self.arm_reach if limb in HANDS else self.leg_reach


def to_pixels(body: BodyModel, scale_px_per_cm: float) -> PixelBody:
    """
    Convert a body model's centimetre geometry into pixels for one route.

    Args:
        body (BodyModel): The climber's measurements.
        scale_px_per_cm (float): The route's calibrated scale.

    Returns:
        PixelBody: The same geometry in image pixels.

    Raises:
        ValueError: If the scale is not positive.
    """
    if scale_px_per_cm <= 0.0:
        raise ValueError(f"scale_px_per_cm must be positive, got {scale_px_per_cm}")

    seg = body.segments
    s = scale_px_per_cm
    return PixelBody(
        upper_arm=seg.upper_arm * s,
        forearm=seg.forearm * s,
        thigh=seg.thigh * s,
        shank=seg.shank * s,
        shoulder_separation=seg.shoulder_separation * s,
        hip_separation=seg.hip_separation * s,
        torso_length=seg.torso_length * s,
        head_radius=seg.head_radius * s,
        arm_reach=seg.arm_reach * s,
        leg_reach=seg.leg_reach * s,
        max_foot_rise=seg.max_foot_rise * s,
        max_lean_deg=body.max_torso_lean_deg,
    )


@dataclass(frozen=True, slots=True)
class TorsoFrame:
    """
    A concrete torso position: where the shoulders, hips and head are.

    Attributes:
        center (Point): Midpoint between the shoulder line and the hip line.
        lean_deg (float): Tilt from vertical; positive tips the shoulders
            toward image right.
        left_shoulder (Point): Left shoulder joint.
        right_shoulder (Point): Right shoulder joint.
        left_hip (Point): Left hip joint.
        right_hip (Point): Right hip joint.
        head (Point): Centre of the head.
    """

    center: Point
    lean_deg: float
    left_shoulder: Point
    right_shoulder: Point
    left_hip: Point
    right_hip: Point
    head: Point

    def anchor(self, limb: Limb) -> Point:
        """
        The joint a limb hangs from: a shoulder for hands, a hip for feet.

        Args:
            limb (Limb): Which limb.

        Returns:
            Point: That limb's anchor position.
        """
        if limb == "left_hand":
            return self.left_shoulder
        if limb == "right_hand":
            return self.right_shoulder
        if limb == "left_foot":
            return self.left_hip
        return self.right_hip

    @property
    def shoulder_center(self) -> Point:
        """
        Midpoint of the shoulder line.

        Returns:
            Point: Centre of the shoulders.
        """
        return Point(
            (self.left_shoulder.x + self.right_shoulder.x) / 2.0,
            (self.left_shoulder.y + self.right_shoulder.y) / 2.0,
        )

    @property
    def hip_center(self) -> Point:
        """
        Midpoint of the hip line.

        Returns:
            Point: Centre of the hips.
        """
        return Point(
            (self.left_hip.x + self.right_hip.x) / 2.0,
            (self.left_hip.y + self.right_hip.y) / 2.0,
        )


# A veto applied to each candidate torso position during the placement
# search. climb.planner.constraints supplies the real one; keeping it as a
# plain callback here means the geometry does not depend on the rule set.
PlausibilityCheck = Callable[[TorsoFrame, dict[Limb, Point], Point, PixelBody], bool]


@dataclass(frozen=True, slots=True)
class LeanOffsets:
    """
    Where each anchor sits relative to the torso centre, for one lean angle.

    The torso is rigid, so tilting it fixes these offsets and moving it only
    translates them. Computing them once per lean angle instead of once per
    candidate position is what makes the placement sweep affordable — it is
    the difference between a few hundred thousand trig calls and a handful.

    Attributes:
        left_shoulder (tuple[float, float]): (dx, dy) of the left shoulder.
        right_shoulder (tuple[float, float]): (dx, dy) of the right shoulder.
        left_hip (tuple[float, float]): (dx, dy) of the left hip.
        right_hip (tuple[float, float]): (dx, dy) of the right hip.
        head (tuple[float, float]): (dx, dy) of the head centre.
    """

    left_shoulder: tuple[float, float]
    right_shoulder: tuple[float, float]
    left_hip: tuple[float, float]
    right_hip: tuple[float, float]
    head: tuple[float, float]

    def anchor(self, limb: Limb) -> tuple[float, float]:
        """
        The offset of the joint a limb hangs from.

        Args:
            limb (Limb): Which limb.

        Returns:
            tuple[float, float]: (dx, dy) from the torso centre.
        """
        if limb == "left_hand":
            return self.left_shoulder
        if limb == "right_hand":
            return self.right_shoulder
        if limb == "left_foot":
            return self.left_hip
        return self.right_hip


@lru_cache(maxsize=512)
def lean_offsets(lean_deg: float, pb: PixelBody) -> LeanOffsets:
    """
    Anchor offsets from the torso centre at one lean angle.

    The torso is treated as one rigid piece: a shoulder line and a hip line a
    fixed distance apart, both perpendicular to the torso axis. It can
    translate and tilt but not bend — a simplification that costs some
    realism on twisty moves and buys a search space small enough to sweep.

    Args:
        lean_deg (float): Tilt from vertical, positive toward image right.
        pb (PixelBody): The climber's pixel geometry.

    Returns:
        LeanOffsets: The offsets at this lean angle.
    """
    radians = math.radians(lean_deg)
    sin_a, cos_a = math.sin(radians), math.cos(radians)
    # "up" is (0, -1) rotated by lean; "right" is (1, 0) rotated by lean.
    up_x, up_y = sin_a, -cos_a
    right_x, right_y = cos_a, sin_a

    half_torso = pb.torso_length / 2.0
    shoulder_x, shoulder_y = up_x * half_torso, up_y * half_torso
    hip_x, hip_y = -shoulder_x, -shoulder_y
    shoulder_half = pb.shoulder_separation / 2.0
    hip_half = pb.hip_separation / 2.0
    head_offset = pb.head_radius * HEAD_OFFSET_RADII

    return LeanOffsets(
        left_shoulder=(shoulder_x - right_x * shoulder_half, shoulder_y - right_y * shoulder_half),
        right_shoulder=(shoulder_x + right_x * shoulder_half, shoulder_y + right_y * shoulder_half),
        left_hip=(hip_x - right_x * hip_half, hip_y - right_y * hip_half),
        right_hip=(hip_x + right_x * hip_half, hip_y + right_y * hip_half),
        head=(shoulder_x + up_x * head_offset, shoulder_y + up_y * head_offset),
    )


def build_frame(center: Point, lean_deg: float, pb: PixelBody) -> TorsoFrame:
    """
    Build the torso frame for a centre position and lean angle.

    Args:
        center (Point): The torso centre, in pixels.
        lean_deg (float): Tilt from vertical, positive toward image right.
        pb (PixelBody): The climber's pixel geometry.

    Returns:
        TorsoFrame: The positioned torso.
    """
    offsets = lean_offsets(lean_deg, pb)
    return TorsoFrame(
        center=center,
        lean_deg=lean_deg,
        left_shoulder=Point(center.x + offsets.left_shoulder[0], center.y + offsets.left_shoulder[1]),
        right_shoulder=Point(
            center.x + offsets.right_shoulder[0], center.y + offsets.right_shoulder[1]
        ),
        left_hip=Point(center.x + offsets.left_hip[0], center.y + offsets.left_hip[1]),
        right_hip=Point(center.x + offsets.right_hip[0], center.y + offsets.right_hip[1]),
        head=Point(center.x + offsets.head[0], center.y + offsets.head[1]),
    )


@dataclass(frozen=True, slots=True)
class Placement:
    """
    A feasible body position for one set of limb-to-hold assignments.

    Attributes:
        frame (TorsoFrame): Where the torso ended up.
        contacts (dict[Limb, Point]): The contact point of each limb in play.
        extensions (dict[Limb, float]): How extended each limb is, 0-1.
        center_of_mass (Point): Approximate whole-body centre of mass.
        cost (float): Placement cost — lower is a more plausible position.
    """

    frame: TorsoFrame
    contacts: dict[Limb, Point]
    extensions: dict[Limb, float]
    center_of_mass: Point
    cost: float


# Segment mass fractions, used for the centre-of-mass estimate. Trunk and head
# together dominate; each arm is light, each leg is not.
TRUNK_MASS_FRACTION = 0.65
ARM_MASS_FRACTION = 0.05
LEG_MASS_FRACTION = 0.125


def center_of_mass(frame: TorsoFrame, contacts: dict[Limb, Point]) -> Point:
    """
    Approximate the body's centre of mass.

    Each limb is lumped at the midpoint between its anchor and its endpoint,
    and the trunk plus head at the torso centre. A limb that is off the wall
    (not in ``contacts``) is assumed to hang at its anchor.

    Args:
        frame (TorsoFrame): The positioned torso.
        contacts (dict[Limb, Point]): Contact points for the limbs on holds.

    Returns:
        Point: The estimated centre of mass, in pixels.
    """
    x = frame.center.x * TRUNK_MASS_FRACTION
    y = frame.center.y * TRUNK_MASS_FRACTION
    for limb in (*HANDS, *FEET):
        anchor = frame.anchor(limb)
        end = contacts.get(limb, anchor)
        weight = ARM_MASS_FRACTION if limb in HANDS else LEG_MASS_FRACTION
        x += weight * (anchor.x + end.x) / 2.0
        y += weight * (anchor.y + end.y) / 2.0
    return Point(x, y)


def limb_extensions(
    frame: TorsoFrame, contacts: dict[Limb, Point], pb: PixelBody
) -> dict[Limb, float] | None:
    """
    How extended each limb is, or None if any limb cannot reach its hold.

    This is the hot path of the placement search, so it only measures
    distances — the full IK solution is built later for the winner.

    Args:
        frame (TorsoFrame): The positioned torso.
        contacts (dict[Limb, Point]): Contact point per limb on a hold.
        pb (PixelBody): The climber's pixel geometry.

    Returns:
        dict[Limb, float] | None: Extension 0-1 per limb, or None if any
        limb is out of reach for this torso position.
    """
    extensions: dict[Limb, float] = {}
    for limb, target in contacts.items():
        l1, l2 = pb.segment_lengths(limb)
        min_reach, max_reach = reach_limits(l1, l2)
        distance = frame.anchor(limb).distance_to(target)
        if distance > max_reach or distance < min_reach:
            return None
        extensions[limb] = distance / max_reach
    return extensions


def placement_cost(
    frame: TorsoFrame,
    contacts: dict[Limb, Point],
    extensions: dict[Limb, float],
    com: Point,
    pb: PixelBody,
) -> float:
    """
    Score a candidate body position — lower is more plausible.

    Four terms: how far each limb is from its comfortable extension, how much
    any limb is stretched past STRAIN_THRESHOLD toward its limit, how far the
    centre of mass sits from the middle of the contacts, and how hard the
    torso is leaning.

    Args:
        frame (TorsoFrame): The positioned torso.
        contacts (dict[Limb, Point]): Contact point per limb.
        extensions (dict[Limb, float]): Extension per limb.
        com (Point): The body's centre of mass.
        pb (PixelBody): The climber's pixel geometry.

    Returns:
        float: The cost of this placement.
    """
    cost = 0.0
    for limb, extension in extensions.items():
        target = ARM_TARGET_EXTENSION if limb in HANDS else LEG_TARGET_EXTENSION
        cost += EXTENSION_WEIGHT * (extension - target) ** 2
        if extension > STRAIN_THRESHOLD:
            strain = (extension - STRAIN_THRESHOLD) / (1.0 - STRAIN_THRESHOLD)
            cost += STRAIN_WEIGHT * strain * strain

    xs = [p.x for p in contacts.values()]
    support_center = (min(xs) + max(xs)) / 2.0
    # Normalised by leg reach so the term is scale-free.
    offset = (com.x - support_center) / pb.leg_reach
    cost += BALANCE_WEIGHT * offset * offset

    lean_fraction = frame.lean_deg / pb.max_lean_deg if pb.max_lean_deg else 0.0
    cost += LEAN_WEIGHT * lean_fraction * lean_fraction
    return cost


def feasible_box(
    contacts: dict[Limb, Point], pb: PixelBody
) -> tuple[float, float, float, float] | None:
    """
    The box the torso centre must lie in for every limb to have a chance.

    Each anchor sits within ``max_anchor_offset`` of the torso centre
    whatever the lean, so the centre has to be within (reach + offset) of
    every contact. Intersecting those squares is a cheap way to throw out
    hopeless assignments before any searching happens.

    Args:
        contacts (dict[Limb, Point]): Contact point per limb.
        pb (PixelBody): The climber's pixel geometry.

    Returns:
        tuple[float, float, float, float] | None: (min_x, min_y, max_x,
        max_y), or None if the squares do not overlap — meaning no torso
        position could ever reach all these holds at once.
    """
    if not contacts:
        return None

    max_anchor_offset = math.hypot(
        pb.torso_length / 2.0,
        max(pb.shoulder_separation, pb.hip_separation) / 2.0,
    )

    min_x = min_y = -math.inf
    max_x = max_y = math.inf
    for limb, point in contacts.items():
        radius = pb.reach(limb) + max_anchor_offset
        min_x = max(min_x, point.x - radius)
        max_x = min(max_x, point.x + radius)
        min_y = max(min_y, point.y - radius)
        max_y = min(max_y, point.y + radius)

    if min_x > max_x or min_y > max_y:
        return None
    return min_x, min_y, max_x, max_y


def place_body(
    contacts: dict[Limb, Point],
    pb: PixelBody,
    is_plausible: PlausibilityCheck | None = None,
) -> Placement | None:
    """
    Find the most plausible torso position for a set of limb contacts.

    Coarse grid over the feasible box crossed with a few lean angles, then
    REFINEMENTS rounds of halving the step around the best candidate so far.
    Deterministic: the same contacts always give the same placement.

    Args:
        contacts (dict[Limb, Point]): Contact point per limb (three of them
            during a move, four otherwise).
        pb (PixelBody): The climber's pixel geometry.
        is_plausible (PlausibilityCheck | None): Optional extra veto applied
            to each candidate — the constraints module passes the balance and
            body-position rules in here so implausible positions are rejected
            during the search rather than after it.

    Returns:
        Placement | None: The best placement found, or None if no torso
        position lets every limb reach (or every reachable one is vetoed).
    """
    box = feasible_box(contacts, pb)
    if box is None:
        return None
    min_x, min_y, max_x, max_y = box

    leans = [fraction * pb.max_lean_deg for fraction in LEAN_FRACTIONS]
    step_x = max((max_x - min_x) / (COARSE_GRID - 1), 1.0)
    step_y = max((max_y - min_y) / (COARSE_GRID - 1), 1.0)
    center_x = (min_x + max_x) / 2.0
    center_y = (min_y + max_y) / 2.0

    best = _sweep(contacts, pb, center_x, center_y, step_x, step_y, leans, is_plausible)

    # Refine: halve the step and re-sweep a small neighbourhood of the winner.
    for _ in range(REFINEMENTS):
        if best is None:
            break
        step_x /= 2.0
        step_y /= 2.0
        lean_step = (leans[1] - leans[0]) / 2.0 if len(leans) > 1 else 0.0
        leans = [best.frame.lean_deg + offset * lean_step for offset in (-1.0, 0.0, 1.0)]
        leans = [max(-pb.max_lean_deg, min(pb.max_lean_deg, lean)) for lean in leans]
        refined = _sweep(
            contacts,
            pb,
            best.frame.center.x,
            best.frame.center.y,
            step_x,
            step_y,
            leans,
            is_plausible,
            grid=3,
        )
        if refined is not None and refined.cost <= best.cost:
            best = refined

    return best


def _sweep(
    contacts: dict[Limb, Point],
    pb: PixelBody,
    center_x: float,
    center_y: float,
    step_x: float,
    step_y: float,
    leans: list[float],
    is_plausible: PlausibilityCheck | None,
    grid: int = COARSE_GRID,
) -> Placement | None:
    """
    Evaluate one grid of torso positions and return the cheapest feasible one.

    Args:
        contacts (dict[Limb, Point]): Contact point per limb.
        pb (PixelBody): The climber's pixel geometry.
        center_x (float): Grid centre x.
        center_y (float): Grid centre y.
        step_x (float): Horizontal spacing between samples.
        step_y (float): Vertical spacing between samples.
        leans (list[float]): Lean angles to try at each position.
        is_plausible (PlausibilityCheck | None): Optional veto per candidate.
        grid (int): Number of samples per axis (odd, centred on the centre).

    Returns:
        Placement | None: The cheapest feasible placement in this grid, or
        None if nothing in it worked.
    """
    half = (grid - 1) // 2
    best: Placement | None = None

    # The reach test runs on plain floats: most candidates fail it, and
    # building objects for them is the single most expensive thing the
    # planner used to do. Points and frames are only created once a
    # candidate is known to be reachable.
    targets = [
        (limb, point.x, point.y, *reach_limits(*pb.segment_lengths(limb)))
        for limb, point in contacts.items()
    ]

    for lean in leans:
        offsets = lean_offsets(lean, pb)
        anchors = [(limb, *offsets.anchor(limb)) for limb, *_ in targets]
        for row in range(-half, half + 1):
            y = center_y + row * step_y
            for column in range(-half, half + 1):
                x = center_x + column * step_x

                extensions: dict[Limb, float] = {}
                for (limb, target_x, target_y, min_reach, max_reach), (_, dx, dy) in zip(
                    targets, anchors, strict=True
                ):
                    distance = math.hypot(target_x - (x + dx), target_y - (y + dy))
                    if distance > max_reach or distance < min_reach:
                        break
                    extensions[limb] = distance / max_reach
                else:
                    frame = build_frame(Point(x, y), lean, pb)
                    com = center_of_mass(frame, contacts)
                    if is_plausible is not None and not is_plausible(frame, contacts, com, pb):
                        continue
                    cost = placement_cost(frame, contacts, extensions, com, pb)
                    if best is None or cost < best.cost:
                        best = Placement(
                            frame=frame,
                            contacts=dict(contacts),
                            extensions=extensions,
                            center_of_mass=com,
                            cost=cost,
                        )
    return best


def solve_all_limbs(
    frame: TorsoFrame, contacts: dict[Limb, Point], pb: PixelBody
) -> dict[Limb, IKSolution] | None:
    """
    Build full IK solutions (with joint positions) for every limb on a hold.

    Args:
        frame (TorsoFrame): The positioned torso.
        contacts (dict[Limb, Point]): Contact point per limb.
        pb (PixelBody): The climber's pixel geometry.

    Returns:
        dict[Limb, IKSolution] | None: A solution per limb, or None if any
        limb turns out to be unreachable.
    """
    solutions: dict[Limb, IKSolution] = {}
    for limb, target in contacts.items():
        l1, l2 = pb.segment_lengths(limb)
        solution = solve_limb(frame.anchor(limb), target, l1, l2, is_left(limb))
        if solution is None:
            return None
        solutions[limb] = solution
    return solutions


def build_pose(
    placement: Placement, hold_ids: dict[Limb, str], pb: PixelBody
) -> Pose | None:
    """
    Turn a placement into a drawable Pose, with elbows and knees resolved.

    Args:
        placement (Placement): A feasible placement with all four limbs on
            holds.
        hold_ids (dict[Limb, str]): Which hold each limb is on.
        pb (PixelBody): The climber's pixel geometry.

    Returns:
        Pose | None: The full pose, or None if the IK solutions could not be
        built (which should not happen for a placement that was accepted).
    """
    solutions = solve_all_limbs(placement.frame, placement.contacts, pb)
    if solutions is None or len(solutions) < 4:
        return None

    frame = placement.frame
    joints = Joints(
        left_shoulder=frame.left_shoulder,
        right_shoulder=frame.right_shoulder,
        left_hip=frame.left_hip,
        right_hip=frame.right_hip,
        left_elbow=solutions["left_hand"].joint,
        right_elbow=solutions["right_hand"].joint,
        left_knee=solutions["left_foot"].joint,
        right_knee=solutions["right_foot"].joint,
        head=frame.head,
    )
    return Pose(
        left_hand=placement.contacts["left_hand"],
        right_hand=placement.contacts["right_hand"],
        left_foot=placement.contacts["left_foot"],
        right_foot=placement.contacts["right_foot"],
        torso_center=frame.center,
        joints=joints,
        hold_ids=dict(hold_ids),
        torso_lean_deg=frame.lean_deg,
    )
