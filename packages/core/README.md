# climb-core

Shared domain types for the Climb project — `Hold`, `Route`, `BodyModel`,
`Pose`, `Move`, `Beta` — plus the `HoldSource` seam that decouples where holds
come from (a human clicking today, a trained detector later) from everything
that consumes them.

Depends on nothing but pydantic, and imports no other Climb package. Both
`climb-planner` and `climb-web` depend on it.
