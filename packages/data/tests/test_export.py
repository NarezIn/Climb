"""Tests for the YOLO/COCO export of verified annotations."""

from __future__ import annotations

import json

import pytest
import yaml

from climb.data.export import assign_split, export_dataset, yolo_label_lines
from climb.data.ingest import ingest_folder
from climb.data.paths import DataPaths
from climb.data.schema import AnnotationSet, HoldBox

OWN = {"provenance": {"capture_type": "own_capture"}}


def _verify_all(paths: DataPaths) -> list[str]:
    """
    Write a verified annotation set (2 holds, 1 on-route) for every ingested
    image.

    Args:
        paths (DataPaths): The dataset layout.

    Returns:
        list[str]: The image IDs that were verified.
    """
    image_ids = []
    for meta_file in sorted(paths.metadata.glob("*.json")):
        image_id = meta_file.stem
        ann = AnnotationSet(
            image_id=image_id, image_width=640, image_height=480, status="verified",
            holds=[
                HoldBox(bbox=(10, 20, 30, 40), hold_type="jug", on_route=True, source="human"),
                HoldBox(bbox=(100, 120, 50, 60), hold_type="crimp", on_route=False, source="human"),
            ],
        )
        paths.verified_file(image_id).write_text(ann.model_dump_json(), encoding="utf-8")
        image_ids.append(image_id)
    return image_ids


def test_yolo_label_lines_normalized() -> None:
    """YOLO lines are 'class cx cy w h' normalized to [0,1]."""
    holds = [HoldBox(bbox=(10, 20, 30, 40), hold_type="crimp", source="human")]
    (line,) = yolo_label_lines(holds, 100, 200, ["jug", "crimp"])
    class_id, cx, cy, w, h = line.split()
    assert class_id == "1"
    assert (float(cx), float(cy), float(w), float(h)) == (0.25, 0.2, 0.3, 0.2)


def test_assign_split_deterministic() -> None:
    """The same image always lands in the same split."""
    assert assign_split("abc", 0.2) == assign_split("abc", 0.2)


def test_export_yolo_and_coco(raw_folder, data_paths: DataPaths) -> None:
    """Verified annotations export to a valid YOLO layout + COCO json."""
    ingest_folder(raw_folder, data_paths, cli_defaults=OWN)
    _verify_all(data_paths)

    summary = export_dataset(data_paths, coco=True, val_fraction=0.5)
    assert summary.images_exported == 2 and summary.holds_exported == 4

    data_yaml = yaml.safe_load((summary.yolo_dir / "data.yaml").read_text(encoding="utf-8"))
    assert data_yaml["names"][0] == "jug" and len(data_yaml["names"]) == 7
    labels = list(summary.yolo_dir.glob("labels/*/*.txt"))
    images = list(summary.yolo_dir.glob("images/*/*.jpg"))
    assert len(labels) == 2 and len(images) == 2

    coco = json.loads(summary.coco_file.read_text(encoding="utf-8"))
    assert len(coco["images"]) == 2 and len(coco["annotations"]) == 4
    assert {c["name"] for c in coco["categories"]} >= {"jug", "crimp"}
    assert all("hold_id" in a and "on_route" in a for a in coco["annotations"])


def test_export_on_route_only_and_single_class(raw_folder, data_paths: DataPaths) -> None:
    """--on-route-only halves the holds; --single-class uses class 0 for all."""
    ingest_folder(raw_folder, data_paths, cli_defaults=OWN)
    _verify_all(data_paths)
    summary = export_dataset(data_paths, on_route_only=True, single_class=True)
    assert summary.holds_exported == 2  # one on-route hold per image
    for label_file in summary.yolo_dir.glob("labels/*/*.txt"):
        for line in label_file.read_text(encoding="utf-8").splitlines():
            assert line.startswith("0 ")


def test_export_capture_type_filter(raw_folder, data_paths: DataPaths) -> None:
    """Filtering by a capture_type that doesn't exist exports nothing."""
    ingest_folder(raw_folder, data_paths, cli_defaults=OWN)
    _verify_all(data_paths)
    with pytest.raises(RuntimeError):
        export_dataset(data_paths, capture_types=["scraped"])
    summary = export_dataset(data_paths, capture_types=["own_capture"])
    assert summary.images_exported == 2


def test_export_ignores_proposed(raw_folder, data_paths: DataPaths) -> None:
    """Machine proposals are never exported — only verified sets are."""
    ingest_folder(raw_folder, data_paths, cli_defaults=OWN)
    for meta_file in data_paths.metadata.glob("*.json"):
        image_id = meta_file.stem
        ann = AnnotationSet(
            image_id=image_id, image_width=640, image_height=480, status="proposed",
            proposal_source="vlm",
            holds=[HoldBox(bbox=(1, 1, 10, 10), source="vlm")],
        )
        data_paths.proposed_file(image_id).write_text(ann.model_dump_json(), encoding="utf-8")
    with pytest.raises(RuntimeError):
        export_dataset(data_paths)
