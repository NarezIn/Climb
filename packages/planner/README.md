# climb-planner

Deterministic 2D beta planner: closed-form two-link IK per limb, A* over which
hold each limb is on, and a heuristic technique label per move. No machine
learning, no physics simulation.

**Kinematic only.** The planner checks whether a body of the given proportions
can *reach* a set of holds, not whether it can stay on the wall. Betas are
plausible suggestions, not validated sequences.
