"""
Tests for the domain types: route validation and derived body geometry.
"""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from climb.core import Beta, BodyModel, Hold, Joints, Point, Pose, Route


def make_route(**overrides: object) -> Route:
    """
    Build a minimal valid route, with fields overridable per test.

    Args:
        **overrides (object): Route fields to replace.

    Returns:
        Route: The constructed route.
    """
    fields: dict = {
        "route_id": "r1",
        "image_ref": "r1.jpg",
        "image_width": 800,
        "image_height": 1200,
        "holds": [
            Hold(hold_id="h1", x=400.0, y=1000.0),
            Hold(hold_id="h2", x=420.0, y=600.0),
        ],
        "scale_px_per_cm": 4.0,
        "start_hold_ids": ["h1"],
        "finish_hold_id": "h2",
    }
    fields.update(overrides)
    return Route(**fields)


def test_route_accepts_a_minimal_valid_problem() -> None:
    """A one-start, one-finish route validates and resolves its holds."""
    route = make_route()
    assert route.hold("h1").point == Point(400.0, 1000.0)
    assert route.finish_hold.hold_id == "h2"


def test_route_rejects_unknown_start_and_finish_ids() -> None:
    """Start/finish IDs must name holds that exist on the route."""
    with pytest.raises(ValidationError, match="start hold 'nope'"):
        make_route(start_hold_ids=["nope"])
    with pytest.raises(ValidationError, match="finish hold 'nope'"):
        make_route(finish_hold_id="nope")


def test_route_rejects_bad_scale_and_duplicate_holds() -> None:
    """A non-positive scale or a repeated hold ID is a hard error."""
    with pytest.raises(ValidationError, match="scale_px_per_cm must be positive"):
        make_route(scale_px_per_cm=0.0)
    with pytest.raises(ValidationError, match="duplicate hold_id"):
        make_route(
            holds=[
                Hold(hold_id="h1", x=1.0, y=2.0),
                Hold(hold_id="h1", x=3.0, y=4.0),
                Hold(hold_id="h2", x=5.0, y=6.0),
            ]
        )


def test_usable_holds_keeps_start_and_finish_even_if_off_route() -> None:
    """Off-route holds are excluded, but never the start or the finish."""
    route = make_route(
        holds=[
            Hold(hold_id="h1", x=400.0, y=1000.0, on_route=False),
            Hold(hold_id="h2", x=420.0, y=600.0, on_route=False),
            Hold(hold_id="h3", x=500.0, y=800.0, on_route=True),
            Hold(hold_id="h4", x=100.0, y=800.0, on_route=False),
        ]
    )
    assert [h.hold_id for h in route.usable_holds] == ["h1", "h2", "h3"]


def test_ape_index_changes_arm_reach_but_not_legs() -> None:
    """A positive ape index lengthens the arms only."""
    neutral = BodyModel(height_cm=175.0).segments
    long_arms = BodyModel(height_cm=175.0, ape_index_cm=10.0).segments

    # +10 cm of span is split between two arms.
    assert long_arms.arm_reach == pytest.approx(neutral.arm_reach + 5.0)
    assert long_arms.leg_reach == pytest.approx(neutral.leg_reach)


def test_segments_are_self_consistent() -> None:
    """Segment pairs sum to their limb's reach, and the span is recoverable."""
    body = BodyModel(height_cm=180.0, ape_index_cm=5.0, flexibility=0.5)
    seg = body.segments

    assert seg.upper_arm + seg.forearm == pytest.approx(seg.arm_reach)
    assert seg.thigh + seg.shank == pytest.approx(seg.leg_reach)
    assert 2 * seg.arm_reach + seg.shoulder_separation == pytest.approx(body.arm_span_cm)
    assert body.arm_span_cm == pytest.approx(185.0)


def test_flexibility_controls_foot_rise_and_lean() -> None:
    """A rigid climber cannot lift a foot above the hip; a bendy one can."""
    rigid = BodyModel(height_cm=170.0, flexibility=0.0)
    bendy = BodyModel(height_cm=170.0, flexibility=1.0)

    assert rigid.segments.max_foot_rise == pytest.approx(0.0)
    assert bendy.segments.max_foot_rise > 0.4 * bendy.segments.leg_reach
    assert bendy.max_torso_lean_deg > rigid.max_torso_lean_deg


def test_body_rejects_impossible_measurements() -> None:
    """Out-of-range heights and flexibility scores are refused."""
    with pytest.raises(ValidationError):
        BodyModel(height_cm=10.0)
    with pytest.raises(ValidationError):
        BodyModel(height_cm=175.0, flexibility=1.5)


def make_pose(x: float = 100.0, y: float = 100.0) -> Pose:
    """
    Build a throwaway pose with every joint at a known offset.

    Args:
        x (float): Torso centre x.
        y (float): Torso centre y.

    Returns:
        Pose: A structurally valid pose (not a kinematically sensible one).
    """
    point = Point(x, y)
    joints = Joints(
        left_shoulder=Point(x - 10.0, y - 20.0),
        right_shoulder=Point(x + 10.0, y - 20.0),
        left_hip=Point(x - 8.0, y + 20.0),
        right_hip=Point(x + 8.0, y + 20.0),
        left_elbow=point,
        right_elbow=point,
        left_knee=point,
        right_knee=point,
        head=Point(x, y - 40.0),
    )
    return Pose(
        left_hand=point,
        right_hand=point,
        left_foot=point,
        right_foot=point,
        torso_center=point,
        joints=joints,
    )


def test_pose_centers_average_the_joint_pairs() -> None:
    """Shoulder and hip centres are the midpoints of their joint pairs."""
    pose = make_pose(100.0, 100.0)
    assert pose.shoulder_center == Point(100.0, 80.0)
    assert pose.hip_center == Point(100.0, 120.0)
    assert math.isclose(pose.limb("left_hand").x, 100.0)


def test_beta_requires_one_more_pose_than_moves() -> None:
    """A beta with mismatched pose/move counts is rejected."""
    with pytest.raises(ValidationError, match="one more pose than moves"):
        Beta(route_id="r1", poses=[make_pose(), make_pose()], moves=[])
    with pytest.raises(ValidationError, match="at least a starting pose"):
        Beta(route_id="r1", poses=[], moves=[])


def test_beta_with_matching_counts_validates() -> None:
    """The happy path: n moves and n+1 poses."""
    beta = Beta(
        route_id="r1",
        poses=[make_pose(), make_pose(120.0)],
        moves=[
            {
                "limb": "left_hand",
                "from_hold_id": "h1",
                "to_hold_id": "h2",
                "technique": "straightforward",
                "note": "",
            }
        ],
    )
    assert len(beta.poses) == len(beta.moves) + 1
