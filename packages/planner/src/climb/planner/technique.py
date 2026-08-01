"""
Naming the move: gaston, flag, drop-knee, high step, and friends.

Given the pose before a move and the pose after it, these rules guess what
the move is called. They are geometric heuristics, nothing more — a real
coach reads body tension, foot pressure and where the climber is looking,
none of which exist in a 2D kinematic model. Every rule below is written to
be readable and adjustable rather than clever, and every label carries a
note explaining why it fired so the UI never presents a guess as a fact.

RULE ORDER MATTERS. The first rule that fires wins, and they are ordered
most-specific first:

    1. match          — two limbs sharing one hold is unambiguous
    2. dyno           — the search already proved this one had to be jumped
    3. cross_through  — the arms are crossed, which is visible and specific
    4. gaston         — a specific hand position: high, inboard, elbow flared
    5. drop_knee      — a specific leg position: high outside foot, knee turned in
    6. high_step      — a foot above the hips that is not a drop-knee
    7. flag           — a foot counterbalancing off to one side
    8. straightforward — the honest default

Everything is measured in image pixels with y growing DOWNWARD, so "above"
means a smaller y. Thresholds are fractions of the climber's own geometry so
they scale with the body rather than with the photo.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from climb.core.beta import FEET, Limb, Pose, Technique, is_hand, is_left
from climb.planner.kinematics import PixelBody

# A hand counts as "high" for a gaston once it is at or above shoulder level.
GASTON_MIN_HEIGHT = 0.0

# ...and the hand must be INBOARD of its own shoulder by this fraction of the
# shoulder separation. That is the geometric signature of a gaston: the hold
# is in front of your chest, so the forearm angles inward while the elbow
# stays out. Measuring against the body's midline instead is far too loose —
# an ordinary reach straight up off the shoulder passes that test.
GASTON_INBOARD_SHARE = 0.25

# A foot is "high" once it is above the hip line by this fraction of leg
# reach — the threshold between a normal foot placement and a high step.
HIGH_STEP_RISE_SHARE = 0.05

# For a drop-knee the foot must be out to the side by at least this fraction
# of leg reach, measured from the hip on that side.
DROP_KNEE_OUTSIDE_SHARE = 0.25

# A flag is a foot with no weight on it, pushed out for counterbalance. In a
# model where every limb is on a hold, the geometric signature is one foot
# past the OTHER foot (a back-flag or inside flag), or one stretched far out
# to its own side while the other carries the weight. Measuring against the
# other foot rather than the body's midline matters: hips shift around under
# lean, so a midline test fires on almost every ordinary stance.
FLAG_CROSS_SHARE = 0.12
FLAG_OUTSIDE_SHARE = 0.7


@dataclass(frozen=True, slots=True)
class MoveContext:
    """
    Everything the rules look at, worked out once.

    Attributes:
        before (Pose): The pose the move starts from.
        after (Pose): The pose the move ends in.
        limb (Limb): The limb that moved.
        pb (PixelBody): The climber's pixel geometry.
        was_dynamic (bool): True if the search could not find a feasible
            three-contact intermediate — the move had to be jumped.
        travel (float): How far the limb moved, in pixels.
    """

    before: Pose
    after: Pose
    limb: Limb
    pb: PixelBody
    was_dynamic: bool
    travel: float


# A rule looks at the context and either claims the move (returning the note
# explaining why) or passes.
Rule = Callable[[MoveContext], str | None]


def rule_match(ctx: MoveContext) -> str | None:
    """
    Two limbs on one hold.

    Matching is the least ambiguous thing a move can be: if the limb landed
    on a hold another limb is already using, that is a match, whatever else
    the body is doing.

    Args:
        ctx (MoveContext): The move being labelled.

    Returns:
        str | None: The note if this is a match, else None.
    """
    landed_on = ctx.after.hold_ids.get(ctx.limb)
    if landed_on is None:
        return None
    sharing = [
        limb
        for limb, hold in ctx.after.hold_ids.items()
        if hold == landed_on and limb != ctx.limb
    ]
    if not sharing:
        return None
    other = sharing[0].replace("_", " ")
    return f"landed on the hold the {other} is already using"


def rule_dyno(ctx: MoveContext) -> str | None:
    """
    A move that cannot be done statically.

    This one is not really a heuristic: the search tried to hold the wall on
    the other three limbs while this one moved and could not, so the move has
    to be jumped.

    Args:
        ctx (MoveContext): The move being labelled.

    Returns:
        str | None: The note if this is a dyno, else None.
    """
    if not ctx.was_dynamic:
        return None
    share = ctx.travel / ctx.pb.reach(ctx.limb)
    return (
        "the other three limbs cannot hold the wall through this move, so it has to be "
        f"jumped ({share:.0%} of the limb's reach)"
    )


def rule_cross_through(ctx: MoveContext) -> str | None:
    """
    A hand reaching past its partner to the far side of the body.

    Signature: after the move the left hand is to the right of the right
    hand, or vice versa. Feet can cross too (a back-step), but that reads as
    a flag or a drop-knee far more often, so this rule only covers hands.

    Args:
        ctx (MoveContext): The move being labelled.

    Returns:
        str | None: The note if the hands are crossed, else None.
    """
    if not is_hand(ctx.limb):
        return None
    left, right = ctx.after.left_hand, ctx.after.right_hand
    if left.x <= right.x:
        return None
    side = "left" if is_left(ctx.limb) else "right"
    return f"the {side} hand crossed over past the other hand"


def rule_gaston(ctx: MoveContext) -> str | None:
    """
    A hand pulling outward on a hold in front of the chest.

    Signature: the hand lands at or above shoulder height, inboard of its own
    shoulder, with the elbow flared outside it — the shoulder geometry that
    forces the thumb-down, pushing-apart grip.

    Limitation: which way the hold FACES decides whether a real climber
    gastons it, and a 2D point has no facing. This fires on position alone,
    so it will over-report on holds that are actually jugs.

    Args:
        ctx (MoveContext): The move being labelled.

    Returns:
        str | None: The note if this looks like a gaston, else None.
    """
    if not is_hand(ctx.limb):
        return None

    hand = ctx.after.limb(ctx.limb)
    shoulder = (
        ctx.after.joints.left_shoulder if is_left(ctx.limb) else ctx.after.joints.right_shoulder
    )
    elbow = ctx.after.joints.left_elbow if is_left(ctx.limb) else ctx.after.joints.right_elbow

    # y grows downward, so "at or above the shoulder" is hand.y <= shoulder.y.
    if hand.y > shoulder.y - GASTON_MIN_HEIGHT:
        return None

    # The hand must be pulled in toward the chest, past its own shoulder.
    inboard_by = (hand.x - shoulder.x) if is_left(ctx.limb) else (shoulder.x - hand.x)
    if inboard_by < GASTON_INBOARD_SHARE * ctx.pb.shoulder_separation:
        return None

    # The elbow has to sit outside the hand for the arm to be pulling outward.
    elbow_is_outside = (
        elbow.x < hand.x if is_left(ctx.limb) else elbow.x > hand.x
    )
    if not elbow_is_outside:
        return None
    return "hand high and pulled inside its own shoulder with the elbow flared out"


def rule_drop_knee(ctx: MoveContext) -> str | None:
    """
    A high outside foot with the knee rotated down and inward.

    Signature: the foot lands at or above its own hip, out to the side of
    that hip, and the knee ends up turned back toward the body's midline.
    That twist is what pulls the hip into the wall and turns a long reach
    into a short one.

    Limitation: the real thing depends on hip rotation out of the image
    plane, which this model does not have. What is detected here is the
    2D shadow of it.

    Args:
        ctx (MoveContext): The move being labelled.

    Returns:
        str | None: The note if this looks like a drop-knee, else None.
    """
    if is_hand(ctx.limb):
        return None

    foot = ctx.after.limb(ctx.limb)
    hip = ctx.after.joints.left_hip if is_left(ctx.limb) else ctx.after.joints.right_hip
    knee = ctx.after.joints.left_knee if is_left(ctx.limb) else ctx.after.joints.right_knee

    # Foot at or above the hip (smaller y is higher).
    if foot.y > hip.y:
        return None
    # ...and outside it, on the foot's own side.
    outside_by = (hip.x - foot.x) if is_left(ctx.limb) else (foot.x - hip.x)
    if outside_by < DROP_KNEE_OUTSIDE_SHARE * ctx.pb.leg_reach:
        return None
    # The knee turns back toward the midline rather than staying out wide.
    knee_turned_in = (
        knee.x > foot.x if is_left(ctx.limb) else knee.x < foot.x
    )
    if not knee_turned_in:
        return None
    return "foot high and outside the hip with the knee dropped inward"


def rule_high_step(ctx: MoveContext) -> str | None:
    """
    A foot placed above the hips.

    Signature: exactly what it says — the foot ends up higher than the hip
    line by a noticeable margin. Reached only after the drop-knee rule has
    passed, so what lands here is the straight-on version: foot up high,
    stand up on it.

    Args:
        ctx (MoveContext): The move being labelled.

    Returns:
        str | None: The note if this is a high step, else None.
    """
    if is_hand(ctx.limb):
        return None

    foot = ctx.after.limb(ctx.limb)
    hip_y = ctx.after.hip_center.y
    # y grows downward: the foot is above the hips when foot.y < hip_y.
    rise = hip_y - foot.y
    if rise < HIGH_STEP_RISE_SHARE * ctx.pb.leg_reach:
        return None
    return "foot placed above the hips — stand up on it rather than pulling"


def rule_flag(ctx: MoveContext) -> str | None:
    """
    A foot held out for counterbalance rather than for weight.

    Signature: after the move one foot is either past the other foot (a
    back-flag or inside flag) or stretched far out to its own side, while
    the other foot is the one under the hips taking the weight.

    Limitation: a flag proper is a foot pressed against blank wall, and this
    planner only ever puts feet on holds. What is labelled here is the
    counterbalancing SHAPE, which is the part a beginner needs to see.

    Args:
        ctx (MoveContext): The move being labelled.

    Returns:
        str | None: The note if the body is in a flagged shape, else None.
    """
    left_foot, right_foot = ctx.after.left_foot, ctx.after.right_foot
    hip_center = ctx.after.hip_center

    for foot_limb in FEET:
        foot = left_foot if foot_limb == "left_foot" else right_foot
        other = right_foot if foot_limb == "left_foot" else left_foot

        # Crossed past the other foot onto the wrong side of the body?
        crossed = (
            foot.x - other.x if foot_limb == "left_foot" else other.x - foot.x
        )
        if crossed > FLAG_CROSS_SHARE * ctx.pb.leg_reach:
            side = foot_limb.replace("_", " ")
            return f"the {side} is crossed behind the other foot to counterbalance"

        # Or stretched far out to its own side while the other foot is under
        # the hips carrying the weight?
        reach_out = abs(foot.x - hip_center.x)
        other_reach_out = abs(other.x - hip_center.x)
        if (
            reach_out > FLAG_OUTSIDE_SHARE * ctx.pb.leg_reach
            and other_reach_out < reach_out / 2.0
        ):
            side = foot_limb.replace("_", " ")
            return f"the {side} is pushed out wide to counterbalance the other side"

    return None


# The ordered rule set. First match wins; see the module docstring for why
# they are in this order.
RULES: tuple[tuple[Technique, Rule], ...] = (
    ("match", rule_match),
    ("dyno", rule_dyno),
    ("cross_through", rule_cross_through),
    ("gaston", rule_gaston),
    ("drop_knee", rule_drop_knee),
    ("high_step", rule_high_step),
    ("flag", rule_flag),
)


def label_move(
    before: Pose,
    after: Pose,
    limb: Limb,
    pb: PixelBody,
    was_dynamic: bool,
) -> tuple[Technique, str]:
    """
    Label one move by running the rule set in order.

    Args:
        before (Pose): The pose the move starts from.
        after (Pose): The pose the move ends in.
        limb (Limb): The limb that moved.
        pb (PixelBody): The climber's pixel geometry.
        was_dynamic (bool): True if the search found no feasible
            three-contact intermediate for this move.

    Returns:
        tuple[Technique, str]: The label and a note explaining why it was
        chosen. Falls back to ("straightforward", ...) when no rule fires —
        which is a real answer, not a failure.
    """
    ctx = MoveContext(
        before=before,
        after=after,
        limb=limb,
        pb=pb,
        was_dynamic=was_dynamic,
        travel=before.limb(limb).distance_to(after.limb(limb)),
    )

    for technique, rule in RULES:
        note = rule(ctx)
        if note is not None:
            return technique, note

    return "straightforward", "no particular technique — reach and move"


def describe(technique: Technique) -> str:
    """
    A one-line explanation of a technique, for the UI.

    Args:
        technique (Technique): The label to describe.

    Returns:
        str: A short plain-language description.
    """
    return _DESCRIPTIONS.get(technique, "")


_DESCRIPTIONS: dict[Technique, str] = {
    "gaston": (
        "Thumb down, elbow out, pushing the hold away from your centre — "
        "like opening a lift door."
    ),
    "flag": (
        "A foot held out with no weight on it, purely to stop you barn-dooring "
        "off the wall."
    ),
    "drop_knee": (
        "Turn the knee down and in over a high outside foot; it pulls your hip "
        "to the wall and shortens the reach."
    ),
    "high_step": "Foot up high, then stand on it — legs push far better than arms pull.",
    "match": "Both limbs share one hold; swap or bump across.",
    "cross_through": "Reach one hand past the other instead of shuffling.",
    "dyno": "A jump: no way to stay in contact through this move.",
    "straightforward": "Nothing special — move the limb and keep your weight over your feet.",
}


def techniques_in_order() -> tuple[Technique, ...]:
    """
    The technique labels in the order the rules are tried.

    Returns:
        tuple[Technique, ...]: Labels, most specific first, ending with the
        "straightforward" default.
    """
    return tuple(technique for technique, _ in RULES) + ("straightforward",)


__all__ = [
    "RULES",
    "MoveContext",
    "Rule",
    "describe",
    "label_move",
    "techniques_in_order",
]
