"""
Tests for body placement and the plausibility constraints.

These cover the pruning the search depends on: limbs that cannot reach, feet
placed higher than the climber bends, and weight hanging outside the contacts.
"""

from __future__ import annotations

import pytest

from climb.core import BodyModel, Point
from climb.planner.constraints import (
    balance_ok,
    contacts_plausible,
    feet_placed_ok,
    limbs_crossed,
    make_plausibility_check,
)
from climb.planner.kinematics import (
    build_frame,
    center_of_mass,
    feasible_box,
    lean_offsets,
    limb_extensions,
    place_body,
    to_pixels,
)

SCALE = 4.0


@pytest.fixture
def pb():
    """
    Pixel geometry for a 175 cm climber at 4 px/cm.

    Returns:
        PixelBody: The climber's geometry in pixels.
    """
    return to_pixels(BodyModel(height_cm=175.0, flexibility=0.5), SCALE)


def stance(pb, center_x: float = 500.0, center_y: float = 1000.0) -> dict:
    """
    A comfortable four-point stance around a torso centre.

    Hands go up and out from the shoulders, feet down and out from the hips,
    each at about 70% of the limb's reach.

    Args:
        pb (PixelBody): The climber's pixel geometry.
        center_x (float): Torso centre x.
        center_y (float): Torso centre y.

    Returns:
        dict: Contact point per limb.
    """
    frame = build_frame(Point(center_x, center_y), 0.0, pb)
    hand_reach = 0.7 * pb.arm_reach
    foot_reach = 0.7 * pb.leg_reach
    return {
        "left_hand": Point(frame.left_shoulder.x - 20.0, frame.left_shoulder.y - hand_reach),
        "right_hand": Point(frame.right_shoulder.x + 20.0, frame.right_shoulder.y - hand_reach),
        "left_foot": Point(frame.left_hip.x - 20.0, frame.left_hip.y + foot_reach),
        "right_foot": Point(frame.right_hip.x + 20.0, frame.right_hip.y + foot_reach),
    }


def test_lean_offsets_place_shoulders_above_hips(pb) -> None:
    """With no lean the shoulder line sits directly above the hip line."""
    offsets = lean_offsets(0.0, pb)

    # y grows downward, so "above" is the more negative offset.
    assert offsets.left_shoulder[1] < offsets.left_hip[1]
    assert offsets.left_shoulder[0] < offsets.right_shoulder[0]
    assert offsets.head[1] < offsets.left_shoulder[1]


def test_leaning_tips_the_shoulders_sideways(pb) -> None:
    """A positive lean moves the shoulders toward image right."""
    upright = lean_offsets(0.0, pb)
    leaning = lean_offsets(25.0, pb)

    assert leaning.left_shoulder[0] > upright.left_shoulder[0]
    assert leaning.left_hip[0] < upright.left_hip[0]


def test_a_comfortable_stance_places_and_reaches(pb) -> None:
    """The obvious four-point stance is feasible and all limbs reach."""
    contacts = stance(pb)

    placement = place_body(contacts, pb)

    assert placement is not None
    assert set(placement.extensions) == set(contacts)
    assert all(0.0 < e <= 1.0 for e in placement.extensions.values())


def test_holds_beyond_reach_have_no_placement(pb) -> None:
    """Spread the holds far enough apart and no torso position works."""
    contacts = stance(pb)
    # Push the left hand three arm-reaches out to the side.
    contacts["left_hand"] = Point(contacts["left_hand"].x - 3.0 * pb.arm_reach,
                                  contacts["left_hand"].y)

    assert feasible_box(contacts, pb) is None
    assert place_body(contacts, pb) is None


def test_limb_extensions_reject_an_unreachable_limb(pb) -> None:
    """A limb further than its two segments can span returns no extensions."""
    frame = build_frame(Point(500.0, 1000.0), 0.0, pb)
    contacts = {"left_hand": Point(500.0, 1000.0 - 5.0 * pb.arm_reach)}

    assert limb_extensions(frame, contacts, pb) is None


def test_feasible_box_shrinks_as_holds_spread(pb) -> None:
    """More constraining contacts leave the torso less room."""
    contacts = stance(pb)
    tight = feasible_box(contacts, pb)
    loose = feasible_box({"left_hand": contacts["left_hand"]}, pb)

    assert tight is not None and loose is not None
    assert (tight[2] - tight[0]) < (loose[2] - loose[0])


def test_hands_crossed_past_the_limit_is_rejected(pb) -> None:
    """A little crossing is fine (cross-throughs are real); a lot is not."""
    contacts = stance(pb)
    left, right = contacts["left_hand"], contacts["right_hand"]

    contacts["left_hand"] = Point(right.x + 0.2 * pb.arm_reach, left.y)
    assert limbs_crossed(contacts, pb) is None

    contacts["left_hand"] = Point(right.x + 0.9 * pb.arm_reach, left.y)
    assert limbs_crossed(contacts, pb) == "hands crossed too far to be plausible"


def test_upside_down_positions_are_rejected(pb) -> None:
    """Both hands below both feet is not a position, it is a bug."""
    contacts = stance(pb)
    hands_y = max(contacts["left_foot"].y, contacts["right_foot"].y) + 50.0
    contacts["left_hand"] = Point(contacts["left_hand"].x, hands_y)
    contacts["right_hand"] = Point(contacts["right_hand"].x, hands_y)

    assert contacts_plausible(contacts, pb) == "both hands below both feet"


def test_flexibility_governs_how_high_a_foot_can_go() -> None:
    """A rigid climber cannot place a foot above the hips; a bendy one can."""
    rigid = to_pixels(BodyModel(height_cm=175.0, flexibility=0.0), SCALE)
    bendy = to_pixels(BodyModel(height_cm=175.0, flexibility=1.0), SCALE)

    frame = build_frame(Point(500.0, 1000.0), 0.0, rigid)
    # A foot one third of a leg above the hip line (smaller y is higher).
    high_foot = Point(frame.left_hip.x, frame.left_hip.y - 0.3 * rigid.leg_reach)
    contacts = {"left_foot": high_foot}

    assert not feet_placed_ok(frame, contacts, rigid)
    assert feet_placed_ok(build_frame(Point(500.0, 1000.0), 0.0, bendy), contacts, bendy)


def test_feet_above_the_shoulders_are_always_rejected(pb) -> None:
    """However flexible the climber, a foot does not go above the shoulders."""
    bendy = to_pixels(BodyModel(height_cm=175.0, flexibility=1.0), SCALE)
    frame = build_frame(Point(500.0, 1000.0), 0.0, bendy)
    contacts = {"left_foot": Point(frame.left_hip.x, frame.shoulder_center.y - 10.0)}

    assert not feet_placed_ok(frame, contacts, bendy)


def test_balance_rejects_weight_hung_far_outside_the_contacts(pb) -> None:
    """The centre of mass may drift a little past the contacts, not a lot."""
    contacts = stance(pb)
    frame = build_frame(Point(500.0, 1000.0), 0.0, pb)
    com = center_of_mass(frame, contacts)

    assert balance_ok(com, contacts, pb, wall_angle_deg=0.0)

    far_out = Point(com.x + 2.0 * pb.leg_reach, com.y)
    assert not balance_ok(far_out, contacts, pb, wall_angle_deg=0.0)


def test_overhangs_tighten_the_balance_rule_and_slabs_loosen_it(pb) -> None:
    """The same drifted centre of mass passes on slab and fails on steep ground."""
    contacts = stance(pb)
    leftmost = min(point.x for point in contacts.values())
    drifted = Point(leftmost - 0.5 * pb.leg_reach, 1000.0)

    assert balance_ok(drifted, contacts, pb, wall_angle_deg=-30.0)
    assert not balance_ok(drifted, contacts, pb, wall_angle_deg=40.0)


def test_the_plausibility_check_vetoes_during_placement(pb) -> None:
    """place_body honours the veto: an impossible foot kills the placement."""
    contacts = stance(pb)
    # Put a foot up level with the hands — far above what the hips allow.
    contacts["left_foot"] = Point(contacts["left_hand"].x, contacts["left_hand"].y)

    assert place_body(contacts, pb) is not None  # geometrically reachable
    assert place_body(contacts, pb, make_plausibility_check(0.0)) is None
