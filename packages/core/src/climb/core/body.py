"""
The climber: a few numbers you can measure, expanded into limb geometry.

The user supplies height, ape index, optional leg length and a flexibility
score. Everything the planner needs — segment lengths, shoulder and hip
separation, per-limb reach radii — is derived from those with standard
anthropometric fractions of standing height (Drillis & Contini, 1966).

Two deliberate choices, because the textbook fractions do not agree with each
other on arms:

  * Arm length is derived from the user's ACTUAL span, not from a fraction of
    height: ``arm = (span - shoulder_separation) / 2``. Textbook
    shoulder-to-fingertip fractions imply a span of ~1.14x height, which is
    wrong for real people (span is roughly equal to height). Deriving from
    span is what makes ape index actually change the reach, which is the
    whole point of asking for it.
  * ``shoulder_separation`` is the distance between shoulder JOINT centres
    (~0.20H), not biacromial breadth (~0.26H), because that is what the IK
    root positions represent.

Everything here is in centimetres. Conversion to pixels happens at the
planner boundary via Route.scale_px_per_cm.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, Field, computed_field

# Fractions of standing height (Drillis & Contini), used where they are not
# contradicted by the span-derived arm geometry above.
SHOULDER_SEPARATION_FRACTION = 0.200  # between shoulder joint centres
HIP_SEPARATION_FRACTION = 0.160  # between hip joint centres
TORSO_LENGTH_FRACTION = 0.288  # shoulder line to hip line (0.818H - 0.530H)
LEG_LENGTH_FRACTION = 0.530  # hip joint to sole
HEAD_RADIUS_FRACTION = 0.065

# Within a limb, how the total length splits across its two segments.
UPPER_ARM_SHARE = 0.42  # upper arm vs (forearm + hand)
THIGH_SHARE = 0.46  # thigh vs (shank + foot)

# A perfectly flexible climber can place a foot this far above their own hip
# (as a fraction of leg length); flexibility 0 means "no higher than the hip".
MAX_FOOT_RISE_SHARE = 0.55


@dataclass(frozen=True, slots=True)
class BodySegments:
    """
    Every derived length the planner needs, in centimetres.

    Attributes:
        upper_arm (float): Shoulder joint to elbow.
        forearm (float): Elbow to fingertips (forearm plus hand).
        thigh (float): Hip joint to knee.
        shank (float): Knee to sole (shank plus foot).
        shoulder_separation (float): Distance between the two shoulder joints.
        hip_separation (float): Distance between the two hip joints.
        torso_length (float): Shoulder line to hip line.
        head_radius (float): Radius of the drawn head.
        arm_reach (float): upper_arm + forearm — a hand's maximum reach from
            its shoulder.
        leg_reach (float): thigh + shank — a foot's maximum reach from its hip.
        max_foot_rise (float): How far above the hip line a foot may be
            placed, from the flexibility score.
    """

    upper_arm: float
    forearm: float
    thigh: float
    shank: float
    shoulder_separation: float
    hip_separation: float
    torso_length: float
    head_radius: float
    arm_reach: float
    leg_reach: float
    max_foot_rise: float


class BodyModel(BaseModel):
    """
    The climber's measurements, as entered in the web form.

    Attributes:
        height_cm (float): Standing height.
        ape_index_cm (float): Arm span minus height. Positive for long arms;
            0 means span equals height.
        leg_length_cm (float | None): Hip joint to sole. None derives it from
            height.
        flexibility (float): 0-1. Governs how high a foot may be placed
            relative to the hip and how far the torso may lean.
    """

    height_cm: float = Field(gt=50.0, lt=260.0)
    ape_index_cm: float = Field(default=0.0, ge=-30.0, le=30.0)
    leg_length_cm: float | None = Field(default=None, gt=20.0, lt=160.0)
    flexibility: float = Field(default=0.5, ge=0.0, le=1.0)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def arm_span_cm(self) -> float:
        """
        Fingertip-to-fingertip span.

        Returns:
            float: height + ape index, in centimetres.
        """
        return self.height_cm + self.ape_index_cm

    @property
    def segments(self) -> BodySegments:
        """
        Expand the measurements into every length the planner needs.

        Returns:
            BodySegments: All derived lengths, in centimetres.
        """
        height = self.height_cm
        shoulder_separation = SHOULDER_SEPARATION_FRACTION * height
        # Half of what is left of the span once the shoulders are accounted for.
        arm_reach = max((self.arm_span_cm - shoulder_separation) / 2.0, 1.0)
        leg_reach = self.leg_length_cm or LEG_LENGTH_FRACTION * height

        return BodySegments(
            upper_arm=arm_reach * UPPER_ARM_SHARE,
            forearm=arm_reach * (1.0 - UPPER_ARM_SHARE),
            thigh=leg_reach * THIGH_SHARE,
            shank=leg_reach * (1.0 - THIGH_SHARE),
            shoulder_separation=shoulder_separation,
            hip_separation=HIP_SEPARATION_FRACTION * height,
            torso_length=TORSO_LENGTH_FRACTION * height,
            head_radius=HEAD_RADIUS_FRACTION * height,
            arm_reach=arm_reach,
            leg_reach=leg_reach,
            max_foot_rise=self.flexibility * MAX_FOOT_RISE_SHARE * leg_reach,
        )

    @property
    def max_torso_lean_deg(self) -> float:
        """
        How far the torso may tilt from vertical, from the flexibility score.

        Leaning is how climbers get their hips over a foot; a stiffer climber
        gets less of it.

        Returns:
            float: Maximum lean in degrees, 10 (rigid) to 30 (very flexible).
        """
        return 10.0 + 20.0 * self.flexibility
