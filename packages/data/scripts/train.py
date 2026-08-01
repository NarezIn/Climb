"""
CLI: train the hold detector (Ultralytics YOLO) on the exported dataset.

Examples (Git Bash):
    uv run python packages/data/scripts/train.py --smoke     # 1-epoch sanity check (synthetic data if needed)
    uv run python packages/data/scripts/train.py             # real run (packages/data/configs/train.yaml)

Needs the optional detector extra: uv sync --extra detect.
This is a scaffold — real results need a reviewed dataset first.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from climb.data.paths import DataPaths
from climb.data.train import train

# configs/ ships next to the scripts inside packages/data, so the default
# works no matter which directory the CLI is invoked from.
DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "train.yaml"


def main() -> None:
    """
    Run the training CLI.

    Returns:
        None
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--smoke", action="store_true",
                        help="1-epoch tiny run; generates synthetic data if no export exists")
    args = parser.parse_args()

    save_dir = train(args.config, DataPaths(args.data_root), smoke=args.smoke)
    print(f"run saved to: {save_dir}")


if __name__ == "__main__":
    main()
