"""
CLI: export VERIFIED annotations to a YOLO dataset (optionally COCO too).

Examples (Git Bash):
    uv run python packages/data/scripts/export_dataset.py
    uv run python packages/data/scripts/export_dataset.py --capture-type own_capture --coco
    uv run python packages/data/scripts/export_dataset.py --single-class --on-route-only
"""

from __future__ import annotations

import argparse
from pathlib import Path

from climb.data.export import export_dataset
from climb.data.paths import DataPaths


def main() -> int:
    """
    Run the export CLI.

    Returns:
        int: 0 on success, 1 if there was nothing to export.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--capture-type", action="append", dest="capture_types",
                        choices=["own_capture", "scraped", "public_dataset"],
                        help="keep only this provenance (repeatable)")
    parser.add_argument("--on-route-only", action="store_true",
                        help="export only holds marked as on the target route")
    parser.add_argument("--single-class", action="store_true",
                        help="collapse hold types into one 'hold' class")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--coco", action="store_true", help="also write a COCO export")
    args = parser.parse_args()

    try:
        summary = export_dataset(
            DataPaths(args.data_root),
            capture_types=args.capture_types,
            on_route_only=args.on_route_only,
            single_class=args.single_class,
            val_fraction=args.val_fraction,
            coco=args.coco,
        )
    except RuntimeError as exc:
        print(f"error: {exc}")
        return 1

    print(f"exported {summary.images_exported} images / {summary.holds_exported} holds")
    print(f"  train: {summary.train_images}  val: {summary.val_images}")
    print(f"  YOLO dataset: {summary.yolo_dir}")
    if summary.coco_file:
        print(f"  COCO annotations: {summary.coco_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
