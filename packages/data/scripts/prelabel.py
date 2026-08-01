"""
CLI: propose ROUGH hold boxes for ingested images.

Sources:
    --source vlm       Claude vision via the Anthropic API (needs
                       ANTHROPIC_API_KEY in .env). Default.
    --source detector  A pretrained Ultralytics hold detector
                       (--weights path/to/model.pt, e.g. from Roboflow Universe).

Either way the output is a status="proposed" annotation set that MUST be
reviewed in the review UI — proposals are never used for training directly.

Example (Git Bash):
    uv run python packages/data/scripts/prelabel.py                      # VLM, all unproposed images
    uv run python packages/data/scripts/prelabel.py --source detector --weights weights/holds.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from climb.data.paths import DataPaths


def main() -> int:
    """
    Run the pre-labeling CLI.

    Returns:
        int: 0 on success, 1 if any image failed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--source", choices=["vlm", "detector"], default="vlm")
    parser.add_argument("--weights", type=Path,
                        help="pretrained detector weights (.pt) — required with --source detector")
    parser.add_argument("--conf", type=float, default=0.25, help="detector confidence threshold")
    parser.add_argument("--overwrite", action="store_true",
                        help="re-propose images that already have proposals")
    parser.add_argument("--limit", type=int, help="max number of images to process")
    args = parser.parse_args()

    load_dotenv()  # ANTHROPIC_API_KEY / CLIMB_VLM_MODEL from .env
    paths = DataPaths(args.data_root)
    paths.ensure_dirs()

    if args.source == "detector" and not args.weights:
        parser.error("--source detector requires --weights")

    pending = []
    for meta_file in sorted(paths.metadata.glob("*.json")):
        image_id = meta_file.stem
        if paths.verified_file(image_id).exists():
            continue  # already human-verified; never overwrite the source of truth
        if paths.proposed_file(image_id).exists() and not args.overwrite:
            continue
        pending.append(image_id)
    if args.limit:
        pending = pending[: args.limit]

    if not pending:
        print("nothing to do — all images already have proposals (use --overwrite to redo)")
        return 0

    failures = 0
    for i, image_id in enumerate(pending, 1):
        print(f"[{i}/{len(pending)}] {image_id} ...", end=" ", flush=True)
        try:
            if args.source == "vlm":
                from climb.data.prelabel.vlm import propose_with_vlm

                annotations = propose_with_vlm(paths.image_file(image_id), image_id)
            else:
                from climb.data.prelabel.detector import propose_with_detector

                annotations = propose_with_detector(
                    paths.image_file(image_id), image_id, args.weights, args.conf
                )
        except Exception as exc:  # keep going: one bad image shouldn't kill the batch
            print(f"FAILED: {exc}", file=sys.stderr)
            failures += 1
            continue
        paths.proposed_file(image_id).write_text(
            annotations.model_dump_json(indent=2), encoding="utf-8"
        )
        print(f"{len(annotations.holds)} rough boxes proposed")

    print("\nReminder: proposals are ROUGH — review them in the UI before export:")
    print("  uv run python packages/data/scripts/review_ui.py")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
