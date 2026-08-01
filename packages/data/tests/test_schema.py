"""Tests for the dataset schema models (provenance rules, box validation)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from climb.data.schema import AnnotationSet, HoldBox, Provenance, RouteImageMeta, compute_image_id


def test_own_capture_needs_only_capture_type() -> None:
    """own_capture provenance is valid with every other field null."""
    p = Provenance(capture_type="own_capture")
    assert p.source_url is None and p.license is None


@pytest.mark.parametrize("capture_type", ["scraped", "public_dataset"])
def test_external_capture_requires_source(capture_type: str) -> None:
    """scraped/public_dataset provenance must carry source_url + retrieved_date."""
    with pytest.raises(ValidationError):
        Provenance(capture_type=capture_type)
    ok = Provenance(
        capture_type=capture_type, source_url="https://example.com/img.jpg",
        retrieved_date="2026-07-01",
    )
    assert ok.source_url


def test_capture_type_is_required() -> None:
    """Provenance without capture_type is rejected."""
    with pytest.raises(ValidationError):
        Provenance.model_validate({"source_url": "https://example.com"})


def test_meta_tolerates_missing_optionals() -> None:
    """Missing gym/color coerce to 'unknown'; angle and grade stay None."""
    meta = RouteImageMeta(
        image_id="abc123", original_filename="a.jpg", sha256="0" * 64,
        width=100, height=100, gym=None, route_color=None,
        provenance={"capture_type": "own_capture"},
    )
    assert meta.gym == "unknown" and meta.route_color == "unknown"
    assert meta.wall_angle_deg is None and meta.grade is None


def test_holdbox_rejects_degenerate() -> None:
    """Zero-size boxes are invalid."""
    with pytest.raises(ValidationError):
        HoldBox(bbox=(10, 10, 0, 5), source="human")


def test_annotation_roundtrip() -> None:
    """AnnotationSet survives a JSON round trip with hold IDs intact."""
    ann = AnnotationSet(
        image_id="abc123", image_width=640, image_height=480, status="proposed",
        proposal_source="vlm",
        holds=[HoldBox(bbox=(1, 2, 3, 4), hold_type="jug", source="vlm")],
    )
    restored = AnnotationSet.model_validate_json(ann.model_dump_json())
    assert restored.holds[0].hold_id == ann.holds[0].hold_id
    assert restored.holds[0].bbox == (1, 2, 3, 4)


def test_image_id_is_stable() -> None:
    """The same bytes always hash to the same 12-char ID."""
    assert compute_image_id(b"hello") == compute_image_id(b"hello")
    assert len(compute_image_id(b"hello")) == 12
    assert compute_image_id(b"hello") != compute_image_id(b"other")
