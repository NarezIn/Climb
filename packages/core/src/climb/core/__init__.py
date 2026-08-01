"""
Shared domain types for the Climb project.

Everything the planner and the web app agree on lives here: holds, routes,
body models, poses and betas, plus the HoldSource seam that decouples "where
holds come from" (a human clicking, later a trained detector) from the rest
of the system. This package deliberately has no dependency on the Stage 1
dataset pipeline.
"""
