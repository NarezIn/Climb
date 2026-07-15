"""
Pydantic models for the Stage 1 dataset schema.

This module mirrors docs/data_schema.md — that document is the schema of
record; keep the two in sync. It defines image metadata (with required
provenance), hold annotations, and the proposed/verified annotation sets.
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import date, datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

# The six hold types from the project spec, plus "unknown" for boxes whose
# type hasn't been determined yet (proposers may guess wrong; the reviewer
# fixes types in the review UI).
HOLD_TYPES = ("jug", "crimp", "sloper", "pinch", "pocket", "edge", "unknown")

CaptureType = Literal["own_capture", "scraped", "public_dataset"]
HoldType = Literal["jug", "crimp", "sloper", "pinch", "pocket", "edge", "unknown"]
BoxSource = Literal["vlm", "detector", "human"]
AnnotationStatus = Literal["proposed", "verified"]
ProposalSource = Literal["vlm", "detector"]


def compute_image_id(file_bytes: bytes) -> str:
    """
    Compute the stable image ID for an original image file.

    Args:
        file_bytes (bytes): The raw bytes of the original (pre-normalization) file.

    Returns:
        str: The first 12 hex characters of the SHA-256 digest.
    """
    return hashlib.sha256(file_bytes).hexdigest()[:12]


def new_hold_id() -> str:
    """
    Generate a new stable hold ID.

    Returns:
        str: An ID of the form ``h_<8 random hex chars>``.
    """
    return f"h_{uuid.uuid4().hex[:8]}"


class Provenance(BaseModel):
    """
    Where an image came from. Required on every image.

    ``capture_type`` is always required. ``source_url`` and ``retrieved_date``
    are required for scraped/public_dataset images so the dataset can always
    be audited and filtered (e.g. rebuilt from own_capture only).
    """

    capture_type: CaptureType
    source_url: str | None = None
    retrieved_date: date | None = None
    license: str | None = None

    @model_validator(mode="after")
    def _require_source_for_external(self) -> "Provenance":
        """
        Enforce that non-own captures record their origin.

        Returns:
            Provenance: The validated model.

        Raises:
            ValueError: If a scraped/public_dataset image lacks source_url or
                retrieved_date.
        """
        if self.capture_type in ("scraped", "public_dataset"):
            if not self.source_url:
                raise ValueError(
                    f"provenance: source_url is required for capture_type={self.capture_type!r}"
                )
            if self.retrieved_date is None:
                raise ValueError(
                    f"provenance: retrieved_date is required for capture_type={self.capture_type!r}"
                )
        return self


class RouteImageMeta(BaseModel):
    """
    Metadata for one ingested route image (data/metadata/<image_id>.json).

    Missing gym / wall angle / route color / grade are allowed; provenance
    is not.
    """

    image_id: str
    original_filename: str
    sha256: str
    width: int
    height: int
    gym: str = "unknown"
    wall_angle_deg: float | None = None
    route_color: str = "unknown"
    grade: str | None = None
    provenance: Provenance
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("gym", "route_color", mode="before")
    @classmethod
    def _none_to_unknown(cls, value: str | None) -> str:
        """
        Coerce missing gym / route_color values to the literal "unknown".

        Args:
            value (str | None): The raw value from input metadata.

        Returns:
            str: The value, or "unknown" if it was None/empty.
        """
        return value if value else "unknown"


class HoldBox(BaseModel):
    """
    One hold bounding box within an image.

    ``bbox`` is [x, y, w, h] in pixels of the normalized image, with (x, y)
    the top-left corner. ``source`` records who produced the box; anything a
    human creates or edits in the review UI is saved as "human".
    """

    hold_id: str = Field(default_factory=new_hold_id)
    bbox: tuple[float, float, float, float]
    hold_type: HoldType = "unknown"
    color_group: str = "unknown"
    on_route: bool = False
    source: BoxSource
    confidence: float | None = None

    @field_validator("bbox")
    @classmethod
    def _positive_size(
        cls, value: tuple[float, float, float, float]
    ) -> tuple[float, float, float, float]:
        """
        Reject degenerate boxes.

        Args:
            value (tuple[float, float, float, float]): The [x, y, w, h] box.

        Returns:
            tuple[float, float, float, float]: The validated box.

        Raises:
            ValueError: If width or height is not positive.
        """
        _, _, w, h = value
        if w <= 0 or h <= 0:
            raise ValueError(f"bbox width/height must be positive, got w={w}, h={h}")
        return value


class AnnotationSet(BaseModel):
    """
    All hold annotations for one image
    (data/annotations/{proposed,verified}/<image_id>.json).

    status="proposed" sets are ROUGH machine output (VLM boxes especially).
    Only status="verified" sets — saved by a human via the review UI — are
    the clean dataset and get exported for training.
    """

    image_id: str
    image_width: int
    image_height: int
    status: AnnotationStatus
    proposal_source: ProposalSource | None = None
    holds: list[HoldBox] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
