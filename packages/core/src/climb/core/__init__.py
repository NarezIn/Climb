"""
Shared domain types for the Climb project.

Everything the planner and the web app agree on lives here: holds, routes,
body models, poses and betas, plus the HoldSource seam that decouples "where
holds come from" (a human clicking, later a trained detector) from the rest
of the system. This package deliberately has no dependency on the Stage 1
dataset pipeline.

All positions are in image pixel space: x right, y DOWN — see
climb.core.geometry.
"""

from climb.core.beta import (
    FEET,
    HANDS,
    LIMBS,
    Beta,
    Joints,
    Limb,
    Move,
    Pose,
    Technique,
    is_hand,
    is_left,
)
from climb.core.body import BodyModel, BodySegments
from climb.core.geometry import Point, centroid, cross_z, midpoint, rotate
from climb.core.hold_source import HoldSource, ManualHoldSource
from climb.core.route import HOLD_TYPES, Hold, HoldType, Route

__all__ = [
    "FEET",
    "HANDS",
    "HOLD_TYPES",
    "LIMBS",
    "Beta",
    "BodyModel",
    "BodySegments",
    "Hold",
    "HoldSource",
    "HoldType",
    "Joints",
    "Limb",
    "ManualHoldSource",
    "Move",
    "Point",
    "Pose",
    "Route",
    "Technique",
    "centroid",
    "cross_z",
    "is_hand",
    "is_left",
    "midpoint",
    "rotate",
]
