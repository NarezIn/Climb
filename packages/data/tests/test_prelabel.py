"""Tests for proposal parsing/mapping — no API calls, no model downloads."""

from __future__ import annotations

from pathlib import Path

import pytest

from climb.data.prelabel import propose_with_sam
from climb.data.prelabel.detector import map_class_name
from climb.data.prelabel.vlm import parse_vlm_payload


def test_parse_vlm_payload_scales_and_clamps() -> None:
    """Fractional corners map to pixels; out-of-range values are clamped."""
    payload = {
        "holds": [
            {"x0": 0.25, "y0": 0.5, "x1": 0.5, "y1": 0.75, "hold_type": "crimp", "color": "Blue"},
            {"x0": -0.2, "y0": 0.0, "x1": 0.1, "y1": 1.4, "hold_type": "jug", "color": "red"},
        ],
        "route_colors": ["blue", "red"],
    }
    ann = parse_vlm_payload(payload, image_width=200, image_height=100, image_id="img1")
    assert ann.status == "proposed" and ann.proposal_source == "vlm"
    assert ann.holds[0].bbox == (50.0, 50.0, 50.0, 25.0)
    assert ann.holds[0].hold_type == "crimp" and ann.holds[0].color_group == "blue"
    x, y, w, h = ann.holds[1].bbox
    assert x == 0.0 and y == 0.0 and x + w <= 200 and y + h <= 100  # clamped
    assert all(hold.source == "vlm" and not hold.on_route for hold in ann.holds)


def test_parse_vlm_payload_drops_degenerate_and_bad_types() -> None:
    """Inverted boxes are dropped; unknown type strings become 'unknown'."""
    payload = {
        "holds": [
            {"x0": 0.5, "y0": 0.5, "x1": 0.4, "y1": 0.6, "hold_type": "jug", "color": "blue"},
            {"x0": 0.1, "y0": 0.1, "x1": 0.3, "y1": 0.3, "hold_type": "volume", "color": ""},
        ],
        "route_colors": [],
    }
    ann = parse_vlm_payload(payload, 100, 100, "img1")
    assert len(ann.holds) == 1
    assert ann.holds[0].hold_type == "unknown" and ann.holds[0].color_group == "unknown"


def test_map_class_name() -> None:
    """Known hold types pass through; anything else becomes 'unknown'."""
    assert map_class_name("Crimp") == "crimp"
    assert map_class_name("hold") == "unknown"
    assert map_class_name("volume") == "unknown"


def test_sam_stub_not_implemented() -> None:
    """The SAM upgrade is a stub by design."""
    with pytest.raises(NotImplementedError):
        propose_with_sam(Path("whatever.jpg"))
