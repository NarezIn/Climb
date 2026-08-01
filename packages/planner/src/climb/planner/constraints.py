"""
The rules that throw out body positions a climber would not adopt.

Reachability is IK's job. This module covers the rest of "is this pose
plausible": limbs that cross each other implausibly, feet placed higher than
the climber can lift them, and weight hanging too far outside the contacts
supporting it.

WHAT THIS IS NOT: physics. Nothing here computes forces, friction or torque,
so it cannot tell you whether a position can actually be held — only that it
is not obviously absurd. The balance rule in particular is a crude proxy: a
horizontal centre-of-mass test against the spread of the contact points,
loosened on slab and tightened on steep ground. Real climbers hold positions
this rejects, and fall off positions it accepts.

Every threshold below is expressed as a fraction of the climber's own
geometry, so the rules scale with the body rather than with the photo.
"""

from __future__ import annotations

from climb.core.beta import FEET, HANDS, Limb
from climb.core.geometry import Point
from climb.planner.kinematics import PixelBody, PlausibilityCheck, TorsoFrame

# How far one hand may cross past the other, as a fraction of arm reach.
# Cross-throughs are real technique, so crossing is allowed — but a hand
# level with the far shoulder is the limit of what stays plausible.
HAND_CROSS_LIMIT = 0.6

# Feet cross far less than hands do (a back-step, not a full swap).
FOOT_CROSS_LIMIT = 0.35

# How far outside the contact spread the centre of mass may sit on vertical
# ground, as a fraction of leg reach.
BALANCE_TOLERANCE = 0.45

# Wall angle scales that tolerance: steep ground gives less margin, slab more.
# The factor is clamped so the rule never disappears or becomes absurd.
MIN_ANGLE_FACTOR = 0.35
MAX_ANGLE_FACTOR = 1.4


def limbs_crossed(contacts: dict[Limb, Point], pb: PixelBody) -> str | None:
    """
    Check whether the hands or the feet cross each other implausibly.

    Crossing is allowed up to a limit because cross-throughs and back-steps
    are real moves; what is rejected is a body wound past the point where the
    2D model means anything.

    Args:
        contacts (dict[Limb, Point]): Contact point per limb. Limbs that are
            off the wall may be absent.
        pb (PixelBody): The climber's pixel geometry.

    Returns:
        str | None: A human-readable reason if the limbs are implausibly
        crossed, otherwise None.
    """
    left_hand, right_hand = contacts.get("left_hand"), contacts.get("right_hand")
    if left_hand is not None and right_hand is not None:
        overlap = left_hand.x - right_hand.x
        if overlap > HAND_CROSS_LIMIT * pb.arm_reach:
            return "hands crossed too far to be plausible"

    left_foot, right_foot = contacts.get("left_foot"), contacts.get("right_foot")
    if left_foot is not None and right_foot is not None:
        overlap = left_foot.x - right_foot.x
        if overlap > FOOT_CROSS_LIMIT * pb.leg_reach:
            return "feet crossed too far to be plausible"

    return None


def support_interval(contacts: dict[Limb, Point]) -> tuple[float, float]:
    """
    The horizontal span of the contacts holding the climber on.

    Args:
        contacts (dict[Limb, Point]): Contact point per limb.

    Returns:
        tuple[float, float]: (leftmost x, rightmost x) over all contacts.

    Raises:
        ValueError: If there are no contacts at all.
    """
    if not contacts:
        raise ValueError("support_interval() needs at least one contact")
    xs = [point.x for point in contacts.values()]
    return min(xs), max(xs)


def angle_factor(wall_angle_deg: float) -> float:
    """
    How much the wall angle tightens or loosens the balance tolerance.

    Args:
        wall_angle_deg (float): 0 vertical, positive overhanging, negative slab.

    Returns:
        float: A multiplier for the balance tolerance, clamped to a sane range.
    """
    return max(MIN_ANGLE_FACTOR, min(MAX_ANGLE_FACTOR, 1.0 - wall_angle_deg / 90.0))


def balance_ok(
    com: Point,
    contacts: dict[Limb, Point],
    pb: PixelBody,
    wall_angle_deg: float,
) -> bool:
    """
    Check that the centre of mass is not hanging absurdly far outside the
    contacts supporting it.

    Args:
        com (Point): The estimated centre of mass.
        contacts (dict[Limb, Point]): Contact point per limb.
        pb (PixelBody): The climber's pixel geometry.
        wall_angle_deg (float): Wall overhang in degrees.

    Returns:
        bool: True if the position passes the (crude) balance proxy.
    """
    if not contacts:
        return False
    left, right = support_interval(contacts)
    tolerance = BALANCE_TOLERANCE * pb.leg_reach * angle_factor(wall_angle_deg)
    return left - tolerance <= com.x <= right + tolerance


def feet_placed_ok(frame: TorsoFrame, contacts: dict[Limb, Point], pb: PixelBody) -> bool:
    """
    Check that the feet are somewhere a body can actually put them.

    Two rules, both in image coordinates where y grows DOWNWARD:
      * a foot may not be higher above the hip line than the climber's
        flexibility allows (``max_foot_rise``), and
      * a foot may never be above the shoulders — at that point it is not a
        high step, it is a different sport.

    Args:
        frame (TorsoFrame): The positioned torso.
        contacts (dict[Limb, Point]): Contact point per limb.
        pb (PixelBody): The climber's pixel geometry.

    Returns:
        bool: True if every foot on a hold is plausibly placed.
    """
    hip_y = frame.hip_center.y
    shoulder_y = frame.shoulder_center.y
    for foot in FEET:
        point = contacts.get(foot)
        if point is None:
            continue
        # Smaller y is higher, so a foot above the hips has y < hip_y.
        if point.y < hip_y - pb.max_foot_rise:
            return False
        if point.y < shoulder_y:
            return False
    return True


def hands_above_feet(contacts: dict[Limb, Point]) -> bool:
    """
    Check that at least one hand is above at least one foot.

    A position with both hands below both feet is either a sit-start
    contortion or, far more likely, a nonsense state the search wandered
    into. Rejecting it keeps the search pointed up the wall.

    Args:
        contacts (dict[Limb, Point]): Contact point per limb.

    Returns:
        bool: True if the body is broadly the right way up.
    """
    hands = [contacts[h] for h in HANDS if h in contacts]
    feet = [contacts[f] for f in FEET if f in contacts]
    if not hands or not feet:
        return True
    # y grows downward: "above" means a smaller y.
    return min(hand.y for hand in hands) < max(foot.y for foot in feet)


def make_plausibility_check(wall_angle_deg: float) -> PlausibilityCheck:
    """
    Build the per-candidate veto the placement search applies.

    The returned callback bundles the rules that depend on where the torso
    ended up (foot height relative to the hips, balance). Rules that depend
    only on the contacts — limb crossing — are cheaper to apply once, before
    any placement search runs; see ``contacts_plausible``.

    Args:
        wall_angle_deg (float): Wall overhang in degrees.

    Returns:
        PlausibilityCheck: A callback for climb.planner.kinematics.place_body.
    """

    def check(
        frame: TorsoFrame,
        contacts: dict[Limb, Point],
        com: Point,
        pb: PixelBody,
    ) -> bool:
        """
        Veto a candidate torso position.

        Args:
            frame (TorsoFrame): The candidate torso position.
            contacts (dict[Limb, Point]): Contact point per limb.
            com (Point): The candidate's centre of mass.
            pb (PixelBody): The climber's pixel geometry.

        Returns:
            bool: True to keep the candidate.
        """
        if not feet_placed_ok(frame, contacts, pb):
            return False
        return balance_ok(com, contacts, pb, wall_angle_deg)

    return check


def contacts_plausible(contacts: dict[Limb, Point], pb: PixelBody) -> str | None:
    """
    Apply the rules that need only the contact points, not the torso.

    Cheap enough to run on every candidate state before the placement search,
    which is where most of the pruning payoff is.

    Args:
        contacts (dict[Limb, Point]): Contact point per limb.
        pb (PixelBody): The climber's pixel geometry.

    Returns:
        str | None: A reason the contacts are implausible, or None if they
        are fine.
    """
    crossed = limbs_crossed(contacts, pb)
    if crossed is not None:
        return crossed
    if not hands_above_feet(contacts):
        return "both hands below both feet"
    return None
