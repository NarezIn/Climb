"""
CLI: ingest raw route photos into the dataset layout.

Example (Git Bash):
    uv run python packages/data/scripts/ingest.py data/raw/my-gym --capture-type own_capture --gym "My Gym"

Images with missing gym/wall-angle/color/grade are accepted; images with no
provenance are refused (exit code 1 lists them).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from climb.data.ingest import ingest_folder
from climb.data.paths import DataPaths


def build_cli_defaults(args: argparse.Namespace) -> dict[str, Any]:
    """
    Turn CLI flags into the lowest-priority metadata defaults for the folder.

    Args:
        args (argparse.Namespace): Parsed CLI arguments.

    Returns:
        dict[str, Any]: Metadata defaults (only the flags that were provided).
    """
    defaults: dict[str, Any] = {}
    for key in ("gym", "wall_angle_deg", "route_color", "grade"):
        value = getattr(args, key)
        if value is not None:
            defaults[key] = value
    provenance = {
        key: value
        for key, value in {
            "capture_type": args.capture_type,
            "source_url": args.source_url,
            "retrieved_date": args.retrieved_date,
            "license": args.license,
        }.items()
        if value is not None
    }
    if provenance:
        defaults["provenance"] = provenance
    return defaults


def main() -> int:
    """
    Run the ingest CLI.

    Returns:
        int: 0 on success, 1 if any image was refused.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="folder of raw images")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--capture-type", choices=["own_capture", "scraped", "public_dataset"],
                        help="provenance capture_type applied as a default for the folder")
    parser.add_argument("--source-url", help="provenance source URL (scraped/public_dataset)")
    parser.add_argument("--retrieved-date", help="provenance retrieval date, YYYY-MM-DD")
    parser.add_argument("--license", help="content license, e.g. CC-BY-4.0")
    parser.add_argument("--gym", help="gym name (default: unknown)")
    parser.add_argument("--wall-angle-deg", type=float, dest="wall_angle_deg",
                        help="wall angle in degrees (0 = vertical)")
    parser.add_argument("--route-color", dest="route_color", help="target route color")
    parser.add_argument("--grade", help="route grade, e.g. V4")
    args = parser.parse_args()

    result = ingest_folder(args.input, DataPaths(args.data_root), build_cli_defaults(args))

    print(f"ingested: {len(result.ingested)}")
    for image_id in result.ingested:
        print(f"  + {image_id}")
    if result.skipped_duplicates:
        print(f"skipped duplicates: {len(result.skipped_duplicates)}")
    if result.refused:
        print(f"REFUSED: {len(result.refused)}", file=sys.stderr)
        for name, reason in result.refused.items():
            print(f"  ! {name}: {reason}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
