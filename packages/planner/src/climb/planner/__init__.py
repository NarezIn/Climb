"""
Deterministic 2D beta planner.

Given a route and a body model, searches for a sequence of limb placements
that reaches the finish hold: closed-form two-link IK per limb, A* over which
hold each limb is on, and a heuristic technique label per move. No machine
learning anywhere.

KINEMATIC ONLY. The planner checks whether a body of these proportions can
REACH a set of holds, and applies crude plausibility rules on top (limbs not
implausibly crossed, weight not absurdly outside the contacts). It does not
model forces, friction or grip, so it cannot tell you whether a position can
actually be held. Treat every beta as a suggestion to try, not a verdict.
"""

from climb.planner.ik import IKSolution, solve_limb, solve_two_link
from climb.planner.kinematics import (
    PixelBody,
    Placement,
    TorsoFrame,
    build_pose,
    place_body,
    to_pixels,
)
from climb.planner.search import PlanResult, SearchOptions, State, plan_beta
from climb.planner.technique import describe, label_move

__all__ = [
    "IKSolution",
    "PixelBody",
    "PlanResult",
    "Placement",
    "SearchOptions",
    "State",
    "TorsoFrame",
    "build_pose",
    "describe",
    "label_move",
    "place_body",
    "plan_beta",
    "solve_limb",
    "solve_two_link",
    "to_pixels",
]
