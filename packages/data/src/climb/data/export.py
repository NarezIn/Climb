"""
Export VERIFIED annotations to a YOLO training dataset (with optional COCO).

Only status="verified" annotation sets are exported — machine proposals are
never trained on. Supports filtering by provenance capture_type (so the
dataset can be rebuilt from own_capture images only) and by on_route.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import yaml

from climb.data.paths import DataPaths
from climb.data.schema import HOLD_TYPES, AnnotationSet, HoldBox, RouteImageMeta

TYPED_CLASSES = list(HOLD_TYPES)  # 6 hold types + "unknown"
SINGLE_CLASS = ["hold"]


@dataclass
class ExportSummary:
    """
    Summary of one export run.

    Attributes:
        images_exported (int): Number of images written to the dataset.
        holds_exported (int): Number of hold boxes written.
        train_images (int): Images in the train split.
        val_images (int): Images in the val split.
        yolo_dir (Path): The YOLO dataset directory.
        coco_file (Path | None): The COCO annotations file, if requested.
    """

    images_exported: int
    holds_exported: int
    train_images: int
    val_images: int
    yolo_dir: Path
    coco_file: Path | None


def assign_split(image_id: str, val_fraction: float) -> str:
    """
    Deterministically assign an image to train or val.

    Uses a hash of the image_id so the split never changes across re-exports
    (no leakage of val images into train between runs).

    Args:
        image_id (str): The stable image ID.
        val_fraction (float): Fraction of images to put in val (0-1).

    Returns:
        str: "train" or "val".
    """
    bucket = int(hashlib.sha256(image_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if bucket < val_fraction else "train"


def yolo_label_lines(
    holds: list[HoldBox], width: int, height: int, classes: list[str]
) -> list[str]:
    """
    Convert hold boxes to YOLO label lines ("class cx cy w h", normalized).

    Args:
        holds (list[HoldBox]): The boxes to convert.
        width (int): Image width in pixels.
        height (int): Image height in pixels.
        classes (list[str]): The class list (typed or single-class).

    Returns:
        list[str]: One YOLO line per hold.
    """
    lines: list[str] = []
    single = classes == SINGLE_CLASS
    for hold in holds:
        x, y, w, h = hold.bbox
        class_id = 0 if single else classes.index(hold.hold_type)
        cx, cy = (x + w / 2) / width, (y + h / 2) / height
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w / width:.6f} {h / height:.6f}")
    return lines


def _load_verified(paths: DataPaths) -> list[tuple[AnnotationSet, RouteImageMeta]]:
    """
    Load every verified annotation set together with its image metadata.

    Args:
        paths (DataPaths): The dataset layout.

    Returns:
        list[tuple[AnnotationSet, RouteImageMeta]]: Verified sets that have
        both metadata and a normalized image on disk.
    """
    pairs: list[tuple[AnnotationSet, RouteImageMeta]] = []
    if not paths.verified.exists():
        return pairs
    for ann_file in sorted(paths.verified.glob("*.json")):
        annotations = AnnotationSet.model_validate_json(ann_file.read_text(encoding="utf-8"))
        meta_file = paths.metadata_file(annotations.image_id)
        if not meta_file.exists() or not paths.image_file(annotations.image_id).exists():
            continue
        meta = RouteImageMeta.model_validate_json(meta_file.read_text(encoding="utf-8"))
        pairs.append((annotations, meta))
    return pairs


def export_dataset(
    paths: DataPaths,
    capture_types: list[str] | None = None,
    on_route_only: bool = False,
    single_class: bool = False,
    val_fraction: float = 0.2,
    coco: bool = False,
) -> ExportSummary:
    """
    Export verified annotations to data/dataset/yolo (and optionally COCO).

    Args:
        paths (DataPaths): The dataset layout.
        capture_types (list[str] | None): Keep only images whose provenance
            capture_type is in this list (None = all).
        on_route_only (bool): Keep only holds marked as on the target route.
        single_class (bool): Collapse all hold types into one "hold" class.
        val_fraction (float): Fraction of images assigned to the val split.
        coco (bool): Also write a COCO annotations.json.

    Returns:
        ExportSummary: Counts and output locations.

    Raises:
        RuntimeError: If no verified annotations match the filters.
    """
    classes = SINGLE_CLASS if single_class else TYPED_CLASSES
    yolo_dir = paths.dataset / "yolo"
    if yolo_dir.exists():
        shutil.rmtree(yolo_dir)  # exports are regenerable; always rebuild clean

    pairs = _load_verified(paths)
    if capture_types:
        pairs = [(a, m) for a, m in pairs if m.provenance.capture_type in capture_types]

    exported = 0
    holds_total = 0
    split_counts = {"train": 0, "val": 0}
    coco_images: list[dict] = []
    coco_annotations: list[dict] = []

    for annotations, meta in pairs:
        holds = [h for h in annotations.holds if h.on_route] if on_route_only else annotations.holds
        if not holds:
            continue
        split = assign_split(annotations.image_id, val_fraction)
        image_out = yolo_dir / "images" / split / f"{annotations.image_id}.jpg"
        label_out = yolo_dir / "labels" / split / f"{annotations.image_id}.txt"
        image_out.parent.mkdir(parents=True, exist_ok=True)
        label_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(paths.image_file(annotations.image_id), image_out)
        lines = yolo_label_lines(holds, annotations.image_width, annotations.image_height, classes)
        label_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

        if coco:
            coco_images.append(
                {
                    "id": exported,
                    "file_name": f"images/{split}/{annotations.image_id}.jpg",
                    "width": annotations.image_width,
                    "height": annotations.image_height,
                }
            )
            for hold in holds:
                class_name = "hold" if single_class else hold.hold_type
                coco_annotations.append(
                    {
                        "id": len(coco_annotations),
                        "image_id": exported,
                        "category_id": classes.index(class_name),
                        "bbox": list(hold.bbox),
                        "area": hold.bbox[2] * hold.bbox[3],
                        "iscrowd": 0,
                        # extra fields a later 3D-lift stage can consume:
                        "hold_id": hold.hold_id,
                        "color_group": hold.color_group,
                        "on_route": hold.on_route,
                    }
                )

        exported += 1
        holds_total += len(holds)
        split_counts[split] += 1

    if exported == 0:
        raise RuntimeError(
            "no verified annotations to export — review proposals first "
            "(packages/data/scripts/review_ui.py), or loosen the filters"
        )

    data_yaml = {
        "path": str(yolo_dir.resolve()),
        "train": "images/train",
        "val": "images/val" if split_counts["val"] else "images/train",
        "names": dict(enumerate(classes)),
    }
    (yolo_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    coco_file = None
    if coco:
        coco_dir = paths.dataset / "coco"
        coco_dir.mkdir(parents=True, exist_ok=True)
        coco_file = coco_dir / "annotations.json"
        coco_file.write_text(
            json.dumps(
                {
                    "images": coco_images,
                    "annotations": coco_annotations,
                    "categories": [{"id": i, "name": n} for i, n in enumerate(classes)],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return ExportSummary(
        images_exported=exported,
        holds_exported=holds_total,
        train_images=split_counts["train"],
        val_images=split_counts["val"],
        yolo_dir=yolo_dir,
        coco_file=coco_file,
    )
