"""
Closed-form inverse kinematics for a two-segment limb.

Each limb is two rigid segments: shoulder-elbow-hand, or hip-knee-foot. Given
the root (shoulder or hip) and a target (a hold), the law of cosines gives the
joint position directly — no iteration, no optimisation.

    d  = |target - root|
    cos(alpha) = (d^2 + l1^2 - l2^2) / (2 * d * l1)      # angle at the root
    cos(interior) = (l1^2 + l2^2 - d^2) / (2 * l1 * l2)  # angle at the joint

The limb is unreachable when d > l1 + l2 (too far) or d < |l1 - l2| (folded
past itself, which only happens for very unequal segments).

THE ELBOW-UP / ELBOW-DOWN AMBIGUITY
-----------------------------------
Two joint positions satisfy those equations — one either side of the
root-to-target line. This module picks between them with a single rule:

    The elbow or knee bends AWAY from the body's midline.

So on the climber's left side the joint sits to the image-left of the
root-to-target line, and on the right side it sits to the image-right. That
is what climbers actually do, for both limbs and for the same reason: it
keeps the limb's mass close to the wall and out of the body's way.

  * Arms — pulling with the elbows flared outward is the natural position
    hanging off a hold, and when the hand is high the elbow drops out and
    down rather than sticking forward into the wall.
  * Legs — knees turn out ("frog"), which is how you get your hips close to
    the wall and how a high step or a drop-knee is set up in the first place.

The rule is crude in exactly one known case: a hand reaching low and across
the body (an undercling or a low cross) is sometimes climbed with the elbow
tucked IN. The planner accepts the flared solution there, which changes how
the figure is drawn but not whether the hold is reachable — reachability
depends only on d, which is the same for both branches.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from climb.core.geometry import Point, cross_z

# Slack (in pixels) allowed on the reach limits, so a hold exactly at full
# extension counts as reachable instead of failing on floating-point noise.
REACH_EPSILON_PX = 1e-6

# Which side of the root-to-target line the joint bends toward. With y down,
# "clockwise" and "counter_clockwise" are as they appear on screen.
BendSide = Literal["clockwise", "counter_clockwise"]


@dataclass(frozen=True, slots=True)
class IKSolution:
    """
    A solved two-segment limb.

    Attributes:
        root (Point): The shoulder or hip the limb hangs from.
        joint (Point): The elbow or knee.
        end (Point): The hand or foot — equal to the requested target.
        root_angle_deg (float): Direction of the first segment (root to
            joint), in degrees clockwise from the +x axis (y is down).
        interior_angle_deg (float): Angle at the elbow/knee. 180 is a fully
            straight limb, smaller is more folded.
        extension (float): How extended the limb is, 0 (fully folded) to 1
            (straight). Used to prefer plausible body positions.
    """

    root: Point
    joint: Point
    end: Point
    root_angle_deg: float
    interior_angle_deg: float
    extension: float


def reach_limits(l1: float, l2: float) -> tuple[float, float]:
    """
    The distances a two-segment limb can span.

    Args:
        l1 (float): Length of the first segment (root to joint).
        l2 (float): Length of the second segment (joint to end).

    Returns:
        tuple[float, float]: (minimum, maximum) reachable distance from the
        root, in the same units as the segments.
    """
    return abs(l1 - l2), l1 + l2


def solve_two_link(
    root: Point,
    target: Point,
    l1: float,
    l2: float,
    bend: BendSide,
) -> IKSolution | None:
    """
    Solve a two-segment limb for a target, by the law of cosines.

    Args:
        root (Point): Shoulder or hip position, in pixels.
        target (Point): Where the hand or foot must land, in pixels.
        l1 (float): First segment length (root to joint), in pixels.
        l2 (float): Second segment length (joint to end), in pixels.
        bend (BendSide): Which side of the root-to-target line the joint
            bends toward, as seen on screen.

    Returns:
        IKSolution | None: The solved limb, or None if the target is out of
        reach (too far away, or too close for these segment lengths).

    Raises:
        ValueError: If either segment length is not positive.
    """
    if l1 <= 0.0 or l2 <= 0.0:
        raise ValueError(f"segment lengths must be positive, got l1={l1}, l2={l2}")

    to_target = target - root
    distance = to_target.length()
    min_reach, max_reach = reach_limits(l1, l2)
    if distance > max_reach + REACH_EPSILON_PX or distance < min_reach - REACH_EPSILON_PX:
        return None

    # Degenerate case: the target sits exactly on the root. Any direction is
    # a valid solution, so pick one instead of dividing by zero.
    if distance <= REACH_EPSILON_PX:
        direction = Point(1.0, 0.0)
        distance = REACH_EPSILON_PX
    else:
        direction = to_target.scaled(1.0 / distance)

    # Angle at the root between the root-to-target line and the first segment.
    cos_root = (distance * distance + l1 * l1 - l2 * l2) / (2.0 * distance * l1)
    root_offset_deg = math.degrees(math.acos(_clamp_cosine(cos_root)))

    # Interior angle at the elbow/knee: 180 degrees means fully straight.
    cos_interior = (l1 * l1 + l2 * l2 - distance * distance) / (2.0 * l1 * l2)
    interior_deg = math.degrees(math.acos(_clamp_cosine(cos_interior)))

    # Rotating the root-to-target direction by +offset turns it clockwise on
    # screen (y is down), so a clockwise bend takes the positive rotation.
    signed_offset = root_offset_deg if bend == "clockwise" else -root_offset_deg
    base_deg = math.degrees(math.atan2(direction.y, direction.x))
    root_angle_deg = base_deg + signed_offset

    joint = Point(
        root.x + l1 * math.cos(math.radians(root_angle_deg)),
        root.y + l1 * math.sin(math.radians(root_angle_deg)),
    )
    return IKSolution(
        root=root,
        joint=joint,
        end=target,
        root_angle_deg=root_angle_deg,
        interior_angle_deg=interior_deg,
        extension=min(distance / max_reach, 1.0),
    )


def outward_bend(root: Point, target: Point, limb_is_left: bool) -> BendSide:
    """
    Pick the bend side that puts the elbow/knee away from the body midline.

    This is the climber-plausibility rule from the module docstring, reduced
    to a side choice. "Away from the midline" collapses to "on the limb's own
    side": a shoulder or hip joint sits at a fixed offset from the torso
    centre and the torso only leans a few tens of degrees, so a left root is
    always left of the midline and a right root always right of it.

    Args:
        root (Point): Shoulder or hip position.
        target (Point): The hold the limb is reaching for.
        limb_is_left (bool): True for the left arm/leg, False for the right.

    Returns:
        BendSide: The side to bend toward.
    """
    # "Outward" points away from the midline, on the limb's own side.
    outward = Point(-1.0, 0.0) if limb_is_left else Point(1.0, 0.0)

    along = target - root
    if along.length() <= REACH_EPSILON_PX:
        # Target sits on the root: fall back on the limb's side directly.
        return "counter_clockwise" if limb_is_left else "clockwise"

    # A positive cross product means "outward" is clockwise from the limb
    # axis on screen, so bending clockwise moves the joint outward.
    side = cross_z(along, outward)
    if abs(side) <= REACH_EPSILON_PX:
        # The limb axis is horizontal and parallel to "outward": both bends
        # are equally outward, so break the tie downward — elbows and knees
        # hang below a horizontal limb rather than poking up. Rotating
        # clockwise bends downward when the limb points along +x.
        return "clockwise" if along.x >= 0.0 else "counter_clockwise"
    return "clockwise" if side > 0.0 else "counter_clockwise"


def solve_limb(
    root: Point,
    target: Point,
    l1: float,
    l2: float,
    limb_is_left: bool,
) -> IKSolution | None:
    """
    Solve one limb, applying the outward elbow/knee rule.

    This is the entry point the planner uses; solve_two_link is the pure
    trigonometry underneath it.

    Args:
        root (Point): Shoulder or hip position, in pixels.
        target (Point): The hold position, in pixels.
        l1 (float): First segment length, in pixels.
        l2 (float): Second segment length, in pixels.
        limb_is_left (bool): True for a left-side limb.

    Returns:
        IKSolution | None: The solved limb, or None if it cannot reach.
    """
    return solve_two_link(root, target, l1, l2, outward_bend(root, target, limb_is_left))


def _clamp_cosine(value: float) -> float:
    """
    Clamp a cosine into [-1, 1] so acos never trips on rounding error.

    Args:
        value (float): A cosine that should already be in range.

    Returns:
        float: The value clamped to [-1, 1].
    """
    return max(-1.0, min(1.0, value))
