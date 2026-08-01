"""Tests for the ingest pipeline (normalization, dedup, provenance refusal)."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from climb.data.ingest import ingest_folder
from climb.data.paths import DataPaths
from climb.data.schema import RouteImageMeta

OWN = {"provenance": {"capture_type": "own_capture"}}


def test_ingest_happy_path(raw_folder: Path, data_paths: DataPaths) -> None:
    """Images with provenance are normalized, ID'd, and get metadata files."""
    result = ingest_folder(raw_folder, data_paths, cli_defaults=OWN)
    assert len(result.ingested) == 2 and not result.refused
    for image_id in result.ingested:
        assert data_paths.image_file(image_id).exists()
        meta = RouteImageMeta.model_validate_json(
            data_paths.metadata_file(image_id).read_text(encoding="utf-8")
        )
        assert meta.gym == "unknown"  # missing metadata tolerated
        assert meta.provenance.capture_type == "own_capture"
        with Image.open(data_paths.image_file(image_id)) as img:
            assert img.format == "JPEG" and max(img.size) <= 2048


def test_ingest_refuses_without_provenance(raw_folder: Path, data_paths: DataPaths) -> None:
    """No capture_type anywhere -> every image is refused, nothing written."""
    result = ingest_folder(raw_folder, data_paths, cli_defaults={})
    assert len(result.refused) == 2 and not result.ingested
    assert not list(data_paths.metadata.glob("*.json"))


def test_ingest_refuses_scraped_without_source(raw_folder: Path, data_paths: DataPaths) -> None:
    """capture_type=scraped without source_url is invalid provenance."""
    result = ingest_folder(
        raw_folder, data_paths, cli_defaults={"provenance": {"capture_type": "scraped"}}
    )
    assert len(result.refused) == 2 and not result.ingested


def test_ingest_dedup(raw_folder: Path, data_paths: DataPaths) -> None:
    """Re-ingesting the same folder skips everything as duplicates."""
    first = ingest_folder(raw_folder, data_paths, cli_defaults=OWN)
    second = ingest_folder(raw_folder, data_paths, cli_defaults=OWN)
    assert len(first.ingested) == 2
    assert not second.ingested and len(second.skipped_duplicates) == 2


def test_folder_metadata_overrides(raw_folder: Path, data_paths: DataPaths) -> None:
    """metadata.json defaults and per-image entries override CLI defaults."""
    (raw_folder / "metadata.json").write_text(
        json.dumps(
            {
                "defaults": {"gym": "Test Gym", "provenance": {"capture_type": "own_capture"}},
                "images": {"wall_a.jpg": {"route_color": "blue", "grade": "V4"}},
            }
        ),
        encoding="utf-8",
    )
    result = ingest_folder(raw_folder, data_paths, cli_defaults={"gym": "CLI Gym"})
    assert len(result.ingested) == 2
    metas = {
        m.original_filename: m
        for m in (
            RouteImageMeta.model_validate_json(f.read_text(encoding="utf-8"))
            for f in data_paths.metadata.glob("*.json")
        )
    }
    assert metas["wall_a.jpg"].route_color == "blue" and metas["wall_a.jpg"].grade == "V4"
    assert metas["wall_b.jpg"].route_color == "unknown"
    assert all(m.gym == "Test Gym" for m in metas.values())  # file defaults beat CLI
