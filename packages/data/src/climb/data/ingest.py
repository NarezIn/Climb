"""
Ingest raw route photos into the normalized dataset layout.

For each image in an input folder this module:
  1. computes a stable content-hash image ID (dedup: re-ingests are skipped),
  2. normalizes the image (EXIF orientation, RGB, capped size, JPEG),
  3. records metadata — tolerating missing gym/wall-angle/color/grade but
     REFUSING any image whose provenance is missing or invalid.

Per-folder metadata can be supplied in an optional ``metadata.json`` next to
the images:

    {
      "defaults": {"gym": "...", "provenance": {"capture_type": "own_capture"}},
      "images": {"IMG_0001.jpg": {"route_color": "blue", "grade": "V4"}}
    }

CLI defaults (packages/data/scripts/ingest.py flags) < file "defaults" < per-image entries.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps
from pydantic import ValidationError

from climb.data.paths import DataPaths
from climb.data.schema import RouteImageMeta, compute_image_id

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
MAX_LONG_EDGE = 2048  # normalized images are capped at this many pixels
JPEG_QUALITY = 90


@dataclass
class IngestResult:
    """
    Summary of one ingest run.

    Attributes:
        ingested (list[str]): image_ids newly added.
        skipped_duplicates (list[str]): filenames already present (same hash).
        refused (dict[str, str]): filename -> reason, for images refused
            (missing/invalid provenance or unreadable files).
    """

    ingested: list[str] = field(default_factory=list)
    skipped_duplicates: list[str] = field(default_factory=list)
    refused: dict[str, str] = field(default_factory=dict)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """
    Merge two metadata dicts, with ``override`` winning; nested dicts
    (e.g. provenance) merge key-by-key.

    Args:
        base (dict[str, Any]): Lower-priority values.
        override (dict[str, Any]): Higher-priority values.

    Returns:
        dict[str, Any]: The merged dict (new object; inputs unmodified).
    """
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_folder_metadata(input_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Load the optional metadata.json from an input folder.

    Args:
        input_dir (Path): The folder containing raw images.

    Returns:
        tuple[dict[str, Any], dict[str, Any]]: (defaults, per-image overrides
        keyed by filename). Both empty if the file doesn't exist.
    """
    meta_file = input_dir / "metadata.json"
    if not meta_file.exists():
        return {}, {}
    data = json.loads(meta_file.read_text(encoding="utf-8"))
    return data.get("defaults", {}), data.get("images", {})


def normalize_image(source: Path, destination: Path) -> tuple[int, int]:
    """
    Normalize one image: apply EXIF orientation, convert to RGB, cap the long
    edge at MAX_LONG_EDGE, and save as JPEG.

    Args:
        source (Path): The original image file.
        destination (Path): Where to write the normalized JPEG.

    Returns:
        tuple[int, int]: (width, height) of the normalized image.
    """
    with Image.open(source) as img:
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")
        img.thumbnail((MAX_LONG_EDGE, MAX_LONG_EDGE))  # no-op if already smaller
        destination.parent.mkdir(parents=True, exist_ok=True)
        img.save(destination, format="JPEG", quality=JPEG_QUALITY)
        return img.size


def ingest_folder(
    input_dir: Path,
    paths: DataPaths,
    cli_defaults: dict[str, Any] | None = None,
) -> IngestResult:
    """
    Ingest every image in ``input_dir`` into the dataset layout.

    Args:
        input_dir (Path): Folder of raw images (optionally with metadata.json).
        paths (DataPaths): The dataset layout to write into.
        cli_defaults (dict[str, Any] | None): Lowest-priority metadata defaults
            (typically from CLI flags), e.g. {"gym": ..., "provenance": {...}}.

    Returns:
        IngestResult: What was ingested, skipped, or refused (and why).

    Raises:
        FileNotFoundError: If ``input_dir`` does not exist.
    """
    if not input_dir.is_dir():
        raise FileNotFoundError(f"input folder not found: {input_dir}")

    paths.ensure_dirs()
    file_defaults, per_image = load_folder_metadata(input_dir)
    defaults = _deep_merge(cli_defaults or {}, file_defaults)
    result = IngestResult()

    for source in sorted(input_dir.iterdir()):
        if source.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        meta_in = _deep_merge(defaults, per_image.get(source.name, {}))

        # Provenance is mandatory: refuse before doing any work on the image.
        if "provenance" not in meta_in or not meta_in["provenance"].get("capture_type"):
            result.refused[source.name] = (
                "no provenance: set capture_type via --capture-type or metadata.json"
            )
            continue

        try:
            file_bytes = source.read_bytes()
            image_id = compute_image_id(file_bytes)

            if paths.metadata_file(image_id).exists():
                result.skipped_duplicates.append(source.name)
                continue

            width, height = normalize_image(source, paths.image_file(image_id))
            meta = RouteImageMeta(
                image_id=image_id,
                original_filename=source.name,
                sha256=hashlib.sha256(file_bytes).hexdigest(),
                width=width,
                height=height,
                gym=meta_in.get("gym"),
                wall_angle_deg=meta_in.get("wall_angle_deg"),
                route_color=meta_in.get("route_color"),
                grade=meta_in.get("grade"),
                provenance=meta_in["provenance"],
            )
        except ValidationError as exc:
            # Invalid provenance (e.g. scraped without source_url) or bad values.
            paths.image_file(image_id).unlink(missing_ok=True)
            result.refused[source.name] = f"invalid metadata: {exc}"
            continue
        except OSError as exc:
            result.refused[source.name] = f"unreadable image: {exc}"
            continue

        paths.metadata_file(image_id).write_text(
            meta.model_dump_json(indent=2), encoding="utf-8"
        )
        result.ingested.append(image_id)

    return result
