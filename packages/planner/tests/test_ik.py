"""
Known-answer tests for the two-segment IK solver.

The cases are chosen so the right answer can be worked out by hand: a 3-4-5
right triangle, an exactly straight limb, a right-angled fold, and the two
unreachable regimes.
"""

from __future__ import annotations

import math

import pytest

from climb.core.geometry import Point
from climb.planner.ik import (
    outward_bend,
    reach_limits,
    solve_limb,
    solve_two_link,
)


def test_straight_limb_at_full_extension() -> None:
    """A target at exactly l1 + l2 gives a straight limb with the joint on the line."""
    root, target = Point(0.0, 0.0), Point(30.0, 0.0)

    solution = solve_two_link(root, target, l1=10.0, l2=20.0, bend="clockwise")

    assert solution is not None
    assert solution.interior_angle_deg == pytest.approx(180.0)
    assert solution.extension == pytest.approx(1.0)
    assert solution.joint.x == pytest.approx(10.0)
    assert solution.joint.y == pytest.approx(0.0, abs=1e-9)


def test_right_angle_fold_at_the_joint() -> None:
    """Segments 3 and 4 with the target at distance 5 fold to exactly 90 degrees."""
    root, target = Point(0.0, 0.0), Point(5.0, 0.0)

    solution = solve_two_link(root, target, l1=3.0, l2=4.0, bend="clockwise")

    assert solution is not None
    assert solution.interior_angle_deg == pytest.approx(90.0)
    # Angle at the root of a 3-4-5 triangle, opposite the side of length 4.
    assert solution.root_angle_deg == pytest.approx(math.degrees(math.asin(4.0 / 5.0)))
    # Clockwise on screen means the joint drops below the axis (y grows down).
    assert solution.joint.y > 0.0
    # The joint really is l1 from the root and l2 from the target.
    assert solution.joint.distance_to(root) == pytest.approx(3.0)
    assert solution.joint.distance_to(target) == pytest.approx(4.0)


def test_the_two_bends_mirror_each_other() -> None:
    """Both branches solve the same triangle, on opposite sides of the axis."""
    root, target = Point(0.0, 0.0), Point(5.0, 0.0)

    clockwise = solve_two_link(root, target, l1=3.0, l2=4.0, bend="clockwise")
    counter = solve_two_link(root, target, l1=3.0, l2=4.0, bend="counter_clockwise")

    assert clockwise is not None and counter is not None
    assert clockwise.joint.x == pytest.approx(counter.joint.x)
    assert clockwise.joint.y == pytest.approx(-counter.joint.y)
    assert clockwise.interior_angle_deg == pytest.approx(counter.interior_angle_deg)


def test_out_of_reach_targets_return_none() -> None:
    """Beyond l1 + l2 there is no solution, and the solver says so."""
    root = Point(0.0, 0.0)

    assert solve_two_link(root, Point(30.1, 0.0), 10.0, 20.0, "clockwise") is None
    assert solve_two_link(root, Point(0.0, -31.0), 10.0, 20.0, "clockwise") is None


def test_too_close_targets_return_none() -> None:
    """Inside |l1 - l2| the limb cannot fold tightly enough."""
    root = Point(0.0, 0.0)
    assert reach_limits(5.0, 20.0) == (15.0, 25.0)

    assert solve_two_link(root, Point(14.0, 0.0), 5.0, 20.0, "clockwise") is None
    assert solve_two_link(root, Point(15.5, 0.0), 5.0, 20.0, "clockwise") is not None


def test_equal_segments_can_fold_onto_the_root() -> None:
    """With equal segments the minimum reach is zero, so a target on the root solves."""
    solution = solve_two_link(Point(4.0, 4.0), Point(4.0, 4.0), 10.0, 10.0, "clockwise")

    assert solution is not None
    assert solution.interior_angle_deg == pytest.approx(0.0, abs=1e-3)
    assert solution.extension == pytest.approx(0.0, abs=1e-6)


def test_segment_lengths_must_be_positive() -> None:
    """A zero-length segment is a programming error, not an unreachable hold."""
    with pytest.raises(ValueError, match="segment lengths must be positive"):
        solve_two_link(Point(0.0, 0.0), Point(1.0, 0.0), 0.0, 5.0, "clockwise")


def test_elbows_bend_away_from_the_midline_reaching_up() -> None:
    """Reaching straight up, each elbow flares to its own side of the body."""
    # y decreases upward, so the target above the shoulder has the smaller y.
    left_shoulder, right_shoulder = Point(-10.0, 0.0), Point(10.0, 0.0)
    target_left, target_right = Point(-10.0, -30.0), Point(10.0, -30.0)

    left = solve_limb(left_shoulder, target_left, 20.0, 20.0, limb_is_left=True)
    right = solve_limb(right_shoulder, target_right, 20.0, 20.0, limb_is_left=False)

    assert left is not None and right is not None
    assert left.joint.x < left_shoulder.x  # left elbow out to the image left
    assert right.joint.x > right_shoulder.x  # right elbow out to the image right


def test_knees_turn_out_reaching_down() -> None:
    """Standing on a foothold below the hip, the knee turns outward, not inward."""
    left_hip, right_hip = Point(-8.0, 0.0), Point(8.0, 0.0)
    left_foot, right_foot = Point(-8.0, 40.0), Point(8.0, 40.0)

    left = solve_limb(left_hip, left_foot, 25.0, 25.0, limb_is_left=True)
    right = solve_limb(right_hip, right_foot, 25.0, 25.0, limb_is_left=False)

    assert left is not None and right is not None
    assert left.joint.x < left_hip.x
    assert right.joint.x > right_hip.x


def test_horizontal_reach_hangs_the_joint_below() -> None:
    """When both bends are equally outward, the tie breaks downward."""
    root = Point(0.0, 0.0)

    right_arm = solve_limb(root, Point(30.0, 0.0), 20.0, 20.0, limb_is_left=False)
    left_arm = solve_limb(root, Point(-30.0, 0.0), 20.0, 20.0, limb_is_left=True)

    assert right_arm is not None and left_arm is not None
    assert right_arm.joint.y > 0.0  # y grows downward
    assert left_arm.joint.y > 0.0


def test_bend_side_choice_is_reported_consistently() -> None:
    """outward_bend and solve_limb agree on the branch taken."""
    root, target = Point(0.0, 0.0), Point(0.0, -30.0)

    bend = outward_bend(root, target, limb_is_left=True)
    direct = solve_two_link(root, target, 20.0, 20.0, bend)
    via_rule = solve_limb(root, target, 20.0, 20.0, limb_is_left=True)

    assert bend == "counter_clockwise"
    assert direct is not None and via_rule is not None
    assert direct.joint == via_rule.joint


def test_extension_grows_with_distance() -> None:
    """Extension is the fraction of maximum reach the target sits at."""
    root = Point(0.0, 0.0)

    half = solve_two_link(root, Point(20.0, 0.0), 20.0, 20.0, "clockwise")
    most = solve_two_link(root, Point(36.0, 0.0), 20.0, 20.0, "clockwise")

    assert half is not None and most is not None
    assert half.extension == pytest.approx(0.5)
    assert most.extension == pytest.approx(0.9)
    assert most.interior_angle_deg > half.interior_angle_deg
