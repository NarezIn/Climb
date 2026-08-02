"""
Tests for the beta search.

The happy path is a synthetic ladder route (see conftest). The rest of these
check that the planner refuses to invent a beta: when the holds are out of
reach, when there is no way to start, and when the search limit is hit, it
returns no beta and says why.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from climb.core import LIMBS, BodyModel, Hold, Route
from climb.planner import plan_beta
from climb.planner.search import SearchOptions


def test_ladder_route_yields_a_valid_beta(ladder_route: Route, climber: BodyModel) -> None:
    """The planner tops out the ladder and the beta is internally consistent."""
    result = plan_beta(ladder_route, climber)

    assert result.found, result.reason
    assert result.reason == ""
    beta = result.beta
    assert beta is not None
    assert beta.route_id == ladder_route.route_id
    assert len(beta.poses) == len(beta.moves) + 1
    assert len(beta.moves) >= 1


def test_the_beta_starts_on_the_start_holds_and_ends_on_the_finish(
    ladder_route: Route, climber: BodyModel
) -> None:
    """First pose has the hands on the start holds; a hand ends on the finish."""
    beta = plan_beta(ladder_route, climber).beta
    assert beta is not None

    first, last = beta.poses[0], beta.poses[-1]
    assert set(ladder_route.start_hold_ids) == {
        first.hold_ids["left_hand"],
        first.hold_ids["right_hand"],
    }
    assert ladder_route.finish_hold_id in (
        last.hold_ids["left_hand"],
        last.hold_ids["right_hand"],
    )


def test_the_beta_finishes_with_both_hands_matched(
    ladder_route: Route, climber: BodyModel
) -> None:
    """A boulder is topped out by controlling the finish hold with both hands."""
    beta = plan_beta(ladder_route, climber).beta
    assert beta is not None

    last = beta.poses[-1]
    assert last.hold_ids["left_hand"] == ladder_route.finish_hold_id
    assert last.hold_ids["right_hand"] == ladder_route.finish_hold_id
    # ...and no earlier pose already satisfied that, or the search overran.
    for pose in beta.poses[:-1]:
        assert not (
            pose.hold_ids["left_hand"] == pose.hold_ids["right_hand"] == ladder_route.finish_hold_id
        )


def test_one_handed_finish_can_be_opted_into(
    ladder_route: Route, climber: BodyModel
) -> None:
    """The looser goal stops as soon as either hand touches the finish."""
    result = plan_beta(ladder_route, climber, SearchOptions(match_finish=False))
    assert result.found, result.reason

    last = result.beta.poses[-1]
    assert ladder_route.finish_hold_id in (
        last.hold_ids["left_hand"],
        last.hold_ids["right_hand"],
    )
    # Reaching with one hand is strictly less work than matching.
    matched = plan_beta(ladder_route, climber).beta
    assert matched is not None
    assert len(result.beta.moves) < len(matched.moves)


def test_hands_never_use_foot_only_holds(make_ladder, scale) -> None:
    """
    Holds marked "foothold" are for feet only.

    A chip too small to grab is still somewhere to stand, and without this
    the planner will happily hang the climber off one.
    """
    holds = make_ladder(rungs=6, spacing_cm=45.0)
    # Mark the whole left column foot-only; the right column stays grabbable.
    for hold in holds:
        if hold.hold_id.startswith("l"):
            hold.hold_type = "foothold"
    route = Route(
        route_id="feet",
        image_ref="feet.jpg",
        image_width=1200,
        image_height=1800,
        holds=holds,
        scale_px_per_cm=scale,
        start_hold_ids=["r2"],
        finish_hold_id="r5",
    )

    beta = plan_beta(route, BodyModel(height_cm=175.0)).beta
    assert beta is not None, "the right column alone should still be climbable"

    foot_only = {hold.hold_id for hold in holds if hold.hold_type == "foothold"}
    for index, pose in enumerate(beta.poses):
        for hand in ("left_hand", "right_hand"):
            assert pose.hold_ids[hand] not in foot_only, f"pose {index}: {hand} on a foothold"
    # The feet, on the other hand, are free to use them.
    assert any(
        pose.hold_ids[foot] in foot_only
        for pose in beta.poses
        for foot in ("left_foot", "right_foot")
    )


def test_foot_only_start_or_finish_is_rejected(make_ladder, scale) -> None:
    """The hands have to use the start and finish, so those cannot be foot-only."""
    holds = make_ladder(rungs=4)
    for hold in holds:
        if hold.hold_id == "r3":
            hold.hold_type = "foothold"

    with pytest.raises(ValidationError, match="finish hold 'r3' is marked foot-only"):
        Route(
            route_id="bad",
            image_ref="bad.jpg",
            image_width=1200,
            image_height=1800,
            holds=holds,
            scale_px_per_cm=scale,
            start_hold_ids=["l1", "r1"],
            finish_hold_id="r3",
        )


def test_a_route_whose_hand_holds_are_all_foot_only_says_so(make_ladder, scale) -> None:
    """Marking the chain foot-only breaks it, and the message explains that."""
    holds = make_ladder(rungs=5, spacing_cm=45.0)
    # Everything between the start and the finish becomes foot-only.
    for hold in holds:
        if hold.hold_id[1:] in {"2", "3"}:
            hold.hold_type = "foothold"
    route = Route(
        route_id="blocked",
        image_ref="blocked.jpg",
        image_width=1200,
        image_height=1800,
        holds=holds,
        scale_px_per_cm=scale,
        start_hold_ids=["l1", "r1"],
        finish_hold_id="r4",
    )

    result = plan_beta(route, BodyModel(height_cm=150.0, ape_index_cm=-10.0))

    assert not result.found
    assert "marked foot-only" in result.reason


def test_every_move_shifts_exactly_one_limb(
    ladder_route: Route, climber: BodyModel
) -> None:
    """The search's core rule: one limb moves at a time, and it is the one recorded."""
    beta = plan_beta(ladder_route, climber).beta
    assert beta is not None

    for index, move in enumerate(beta.moves):
        before, after = beta.poses[index], beta.poses[index + 1]
        changed = [limb for limb in LIMBS if before.hold_ids[limb] != after.hold_ids[limb]]
        assert changed == [move.limb]
        assert before.hold_ids[move.limb] == move.from_hold_id
        assert after.hold_ids[move.limb] == move.to_hold_id


def test_every_pose_keeps_limbs_on_the_holds_they_claim(
    ladder_route: Route, climber: BodyModel
) -> None:
    """A pose's limb positions match the holds its hold_ids name."""
    beta = plan_beta(ladder_route, climber).beta
    assert beta is not None

    for pose in beta.poses:
        for limb in LIMBS:
            hold = ladder_route.hold(pose.hold_ids[limb])
            assert pose.limb(limb).distance_to(hold.point) < 1e-6


def test_poses_are_kinematically_consistent(
    ladder_route: Route, climber: BodyModel
) -> None:
    """Elbows and knees really do connect the anchors to the endpoints."""
    from climb.planner import to_pixels

    pb = to_pixels(climber, ladder_route.scale_px_per_cm)
    beta = plan_beta(ladder_route, climber).beta
    assert beta is not None

    for pose in beta.poses:
        joints = pose.joints
        for shoulder, elbow, hand in (
            (joints.left_shoulder, joints.left_elbow, pose.left_hand),
            (joints.right_shoulder, joints.right_elbow, pose.right_hand),
        ):
            assert shoulder.distance_to(elbow) == pytest.approx(pb.upper_arm, abs=1e-6)
            assert elbow.distance_to(hand) == pytest.approx(pb.forearm, abs=1e-6)
        for hip, knee, foot in (
            (joints.left_hip, joints.left_knee, pose.left_foot),
            (joints.right_hip, joints.right_knee, pose.right_foot),
        ):
            assert hip.distance_to(knee) == pytest.approx(pb.thigh, abs=1e-6)
            assert knee.distance_to(foot) == pytest.approx(pb.shank, abs=1e-6)


def test_the_beta_never_hangs_at_full_stretch(
    ladder_route: Route, climber: BodyModel
) -> None:
    """
    No pose leaves a limb at its limit.

    Without the strain term in the placement cost the planner is happy to
    leave its feet at the bottom of the wall and hang at near-maximum span
    the whole way up — every such position is reachable, and reachability is
    all the geometry checks. This pins that behaviour down.
    """
    from climb.planner import to_pixels

    pb = to_pixels(climber, ladder_route.scale_px_per_cm)
    beta = plan_beta(ladder_route, climber).beta
    assert beta is not None

    for index, pose in enumerate(beta.poses):
        anchors = {
            "left_hand": (pose.joints.left_shoulder, pb.arm_reach),
            "right_hand": (pose.joints.right_shoulder, pb.arm_reach),
            "left_foot": (pose.joints.left_hip, pb.leg_reach),
            "right_foot": (pose.joints.right_hip, pb.leg_reach),
        }
        for limb, (anchor, reach) in anchors.items():
            extension = anchor.distance_to(pose.limb(limb)) / reach
            assert extension <= 0.95, f"pose {index}: {limb} at {extension:.2f} of its reach"


def test_the_search_is_deterministic(ladder_route: Route, climber: BodyModel) -> None:
    """The same inputs give the same beta, every time."""
    first = plan_beta(ladder_route, climber).beta
    second = plan_beta(ladder_route, climber).beta

    assert first is not None and second is not None
    assert first.model_dump() == second.model_dump()


def test_a_short_climber_may_fail_where_a_tall_one_succeeds(make_ladder, scale) -> None:
    """Reach pruning is real: at 90 cm rung spacing only the tall climber tops out."""
    # Rung 0 is left free for the feet — the hands start on rung 1.
    holds = make_ladder(rungs=5, spacing_cm=90.0, width_cm=55.0, base_y_cm=450.0)
    route = Route(
        route_id="stretched",
        image_ref="stretched.jpg",
        image_width=1200,
        image_height=2200,
        holds=holds,
        scale_px_per_cm=scale,
        start_hold_ids=["l1", "r1"],
        finish_hold_id="r4",
    )

    tall = plan_beta(route, BodyModel(height_cm=195.0, ape_index_cm=10.0))
    short = plan_beta(route, BodyModel(height_cm=140.0, ape_index_cm=-10.0))

    assert tall.found, tall.reason
    assert not short.found
    assert "cannot be chained to" in short.reason


def test_an_unreachable_finish_reports_no_beta_rather_than_inventing_one(make_ladder, scale) -> None:
    """A finish hold marooned far above everything else yields an honest failure."""
    holds = make_ladder(rungs=3)
    holds.append(Hold(hold_id="moon", x=600.0, y=-4000.0, hold_type="jug"))
    route = Route(
        route_id="moon",
        image_ref="moon.jpg",
        image_width=1200,
        image_height=1800,
        holds=holds,
        scale_px_per_cm=scale,
        start_hold_ids=["l1", "r1"],
        finish_hold_id="moon",
    )

    result = plan_beta(route, BodyModel(height_cm=175.0))

    assert not result.found
    assert result.beta is None
    assert "finish hold cannot be chained to" in result.reason


def test_the_chain_failure_names_both_of_its_causes(make_ladder, scale) -> None:
    """
    The "cannot be chained to" message has to be actionable.

    Two very different mistakes produce it — holds genuinely too far apart,
    and a mis-measured calibration line — so it quotes the gap it could not
    bridge, the limit it was measured against, and both remedies. It also
    has to say that any hold helps, since there is no such thing as a
    foothold as far as the planner is concerned.
    """
    holds = make_ladder(rungs=4, spacing_cm=130.0, width_cm=50.0, base_y_cm=475.0)
    route = Route(
        route_id="sparse",
        image_ref="sparse.jpg",
        image_width=1200,
        image_height=2200,
        holds=holds,
        scale_px_per_cm=scale,
        start_hold_ids=["l1", "r1"],
        finish_hold_id="r3",
    )

    reason = plan_beta(route, BodyModel(height_cm=175.0)).reason

    assert "cannot be chained to" in reason
    assert "cm and one hand-move covers at most" in reason
    assert "calibration line" in reason


def test_a_route_with_no_footholds_reports_no_start_position(scale) -> None:
    """Hands on the start hold but nothing for the feet is a specific failure."""
    holds = [
        Hold(hold_id="start", x=600.0, y=400.0, hold_type="jug"),
        Hold(hold_id="finish", x=600.0, y=200.0, hold_type="jug"),
    ]
    route = Route(
        route_id="airborne",
        image_ref="airborne.jpg",
        image_width=1200,
        image_height=1800,
        holds=holds,
        scale_px_per_cm=scale,
        start_hold_ids=["start"],
        finish_hold_id="finish",
    )

    result = plan_beta(route, BodyModel(height_cm=175.0))

    assert not result.found
    assert "no starting position works" in result.reason


def test_hitting_the_search_limit_is_reported_as_such(
    ladder_route: Route, climber: BodyModel
) -> None:
    """A tiny budget produces a limit message, not a fabricated beta."""
    result = plan_beta(ladder_route, climber, SearchOptions(max_states=3))

    assert not result.found
    assert result.beta is None
    assert "search limit" in result.reason
    assert result.states_explored <= 3


def test_a_two_hold_route_is_refused_politely(scale) -> None:
    """Fewer holds than limbs is not plannable, and says so."""
    route = Route(
        route_id="tiny",
        image_ref="tiny.jpg",
        image_width=800,
        image_height=800,
        holds=[Hold(hold_id="only", x=400.0, y=400.0)],
        scale_px_per_cm=scale,
        start_hold_ids=["only"],
        finish_hold_id="only",
    )

    result = plan_beta(route, BodyModel(height_cm=175.0))

    assert not result.found
    assert "at least two holds" in result.reason
