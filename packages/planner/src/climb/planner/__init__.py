"""
Deterministic 2D beta planner.

Given a route and a body model, searches for a sequence of limb placements
that reaches the finish hold: closed-form two-link IK per limb, A* over
which hold each limb is on, and a heuristic technique label per move. No
machine learning, and kinematic only — see climb.planner.search for what
that does and does not check.
"""
