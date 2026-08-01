"""
Tests for the technique heuristics.

Each test builds the body position the rule is meant to recognise and checks
the label. These are rough rules by design — what is pinned down here is that
each one fires on its own signature and that the ordering holds, not that the
labels are coaching-accurate.
"""

from __future__ import annotations

import pytest

from climb.core import BodyModel, Joints, Point, Pose
from climb.planner.kinematics import build_frame, to_pixels
from climb.planner.technique import describe, label_move, techniques_in_order

SCALE = 4.0


@pytest.fixture
def pb():
    """
    Pixel geometry for a 175 cm climber at 4 px/cm.

    Returns:
        PixelBody: The climber's geometry in pixels.
    """
    return to_pixels(BodyModel(height_cm=175.0, flexibility=0.6), SCALE)


def make_pose(pb, **overrides) -> Pose:
    """
    Build a neutral pose, with any limb or joint overridable.

    The default is a symmetric stance: hands up and out from the shoulders,
    feet down and out from the hips, elbows and knees flared outward.

    Args:
        pb (PixelBody): The climber's pixel geometry.
        **overrides: Points to replace, by field name (e.g. left_hand=...),
            plus joint names (e.g. left_elbow=...).

    Returns:
        Pose: The constructed pose.
    """
    frame = build_frame(Point(500.0, 1000.0), 0.0, pb)
    hand_rise = 0.7 * pb.arm_reach
    foot_drop = 0.7 * pb.leg_reach

    limbs = {
        "left_hand": Point(frame.left_shoulder.x - 30.0, frame.left_shoulder.y - hand_rise),
        "right_hand": Point(frame.right_shoulder.x + 30.0, frame.right_shoulder.y - hand_rise),
        "left_foot": Point(frame.left_hip.x - 30.0, frame.left_hip.y + foot_drop),
        "right_foot": Point(frame.right_hip.x + 30.0, frame.right_hip.y + foot_drop),
    }
    limbs.update({k: v for k, v in overrides.items() if k in limbs})

    joint_defaults = {
        "left_shoulder": frame.left_shoulder,
        "right_shoulder": frame.right_shoulder,
        "left_hip": frame.left_hip,
        "right_hip": frame.right_hip,
        # Elbows and knees flared outward, as the IK rule puts them.
        "left_elbow": Point(frame.left_shoulder.x - 60.0, frame.left_shoulder.y - hand_rise / 2),
        "right_elbow": Point(frame.right_shoulder.x + 60.0, frame.right_shoulder.y - hand_rise / 2),
        "left_knee": Point(frame.left_hip.x - 60.0, frame.left_hip.y + foot_drop / 2),
        "right_knee": Point(frame.right_hip.x + 60.0, frame.right_hip.y + foot_drop / 2),
        "head": frame.head,
    }
    joint_defaults.update({k: v for k, v in overrides.items() if k in joint_defaults})

    hold_ids = overrides.get(
        "hold_ids",
        {"left_hand": "lh", "right_hand": "rh", "left_foot": "lf", "right_foot": "rf"},
    )
    return Pose(
        **limbs,
        torso_center=frame.center,
        joints=Joints(**joint_defaults),
        hold_ids=hold_ids,
    )


def test_a_plain_move_is_labelled_straightforward(pb) -> None:
    """The neutral stance triggers no rule, and says so honestly."""
    before = make_pose(pb)
    after = make_pose(pb)

    technique, note = label_move(before, after, "right_hand", pb, was_dynamic=False)

    assert technique == "straightforward"
    assert note


def test_two_limbs_on_one_hold_is_a_match(pb) -> None:
    """Landing on an occupied hold is a match, whatever else is going on."""
    before = make_pose(pb)
    after = make_pose(
        pb,
        hold_ids={"left_hand": "shared", "right_hand": "shared", "left_foot": "lf",
                  "right_foot": "rf"},
    )

    technique, note = label_move(before, after, "left_hand", pb, was_dynamic=False)

    assert technique == "match"
    assert "right hand" in note


def test_a_jumped_move_is_a_dyno(pb) -> None:
    """When the search could not keep three points on, the move is a dyno."""
    before = make_pose(pb)
    after = make_pose(pb)

    technique, note = label_move(before, after, "right_hand", pb, was_dynamic=True)

    assert technique == "dyno"
    assert "jumped" in note


def test_match_outranks_dyno(pb) -> None:
    """Rule order: a jumped move onto an occupied hold still reads as a match."""
    after = make_pose(
        pb,
        hold_ids={"left_hand": "shared", "right_hand": "shared", "left_foot": "lf",
                  "right_foot": "rf"},
    )

    technique, _ = label_move(make_pose(pb), after, "left_hand", pb, was_dynamic=True)

    assert technique == "match"


def test_hands_swapping_sides_is_a_cross_through(pb) -> None:
    """The left hand ending up right of the right hand is a cross-through."""
    before = make_pose(pb)
    right_hand = before.right_hand
    after = make_pose(pb, left_hand=Point(right_hand.x + 80.0, right_hand.y - 40.0))

    technique, note = label_move(before, after, "left_hand", pb, was_dynamic=False)

    assert technique == "cross_through"
    assert "crossed over" in note


def test_a_high_hand_near_the_midline_with_the_elbow_out_is_a_gaston(pb) -> None:
    """Hand above the shoulder, close to the centre line, elbow flared out."""
    before = make_pose(pb)
    frame_x = before.torso_center.x
    hand = Point(frame_x + 20.0, before.joints.right_shoulder.y - 0.5 * pb.arm_reach)
    after = make_pose(
        pb,
        right_hand=hand,
        right_elbow=Point(hand.x + 90.0, hand.y + 60.0),
    )

    technique, note = label_move(before, after, "right_hand", pb, was_dynamic=False)

    assert technique == "gaston"
    assert "elbow" in note


def test_a_high_outside_foot_with_the_knee_in_is_a_drop_knee(pb) -> None:
    """Foot above and outside the hip, knee turned back toward the midline."""
    before = make_pose(pb)
    hip = before.joints.right_hip
    foot = Point(hip.x + 0.45 * pb.leg_reach, hip.y - 20.0)
    after = make_pose(
        pb,
        right_foot=foot,
        right_knee=Point(foot.x - 70.0, foot.y + 50.0),
    )

    technique, note = label_move(before, after, "right_foot", pb, was_dynamic=False)

    assert technique == "drop_knee"
    assert "knee dropped inward" in note


def test_a_foot_above_the_hips_without_the_twist_is_a_high_step(pb) -> None:
    """Same height, but the knee stays flared: a high step, not a drop-knee."""
    before = make_pose(pb)
    hip = before.joints.right_hip
    foot = Point(hip.x + 20.0, hip.y - 0.2 * pb.leg_reach)
    after = make_pose(
        pb,
        right_foot=foot,
        right_knee=Point(foot.x + 80.0, foot.y + 40.0),
    )

    technique, note = label_move(before, after, "right_foot", pb, was_dynamic=False)

    assert technique == "high_step"
    assert "above the hips" in note


def test_a_foot_crossed_behind_the_other_is_a_flag(pb) -> None:
    """One foot past the other reads as a counterbalancing flag."""
    before = make_pose(pb)
    other = before.right_foot
    after = make_pose(pb, left_foot=Point(other.x + 0.3 * pb.leg_reach, other.y))

    technique, note = label_move(before, after, "left_hand", pb, was_dynamic=False)

    assert technique == "flag"
    assert "counterbalance" in note


def test_an_ordinary_stance_does_not_read_as_a_flag(pb) -> None:
    """The neutral stance must not trip the flag rule — it fires far too easily
    if it is measured against the body's midline rather than the other foot."""
    before = make_pose(pb)
    after = make_pose(pb)

    technique, _ = label_move(before, after, "right_hand", pb, was_dynamic=False)

    assert technique != "flag"


def test_every_technique_has_a_description() -> None:
    """The UI can explain any label the planner emits."""
    for technique in techniques_in_order():
        assert describe(technique)
