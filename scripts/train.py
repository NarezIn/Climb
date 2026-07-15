"""
CLI: train the hold detector (Ultralytics YOLO) on the exported dataset.

Examples (Git Bash):
    uv run python scripts/train.py --smoke     # 1-epoch sanity check (synthetic data if needed)
    uv run python scripts/train.py             # real training run (configs/train.yaml)

This is a scaffold — real results need a reviewed dataset first.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from climb.paths import DataPaths
from climb.train import train


def main() -> None:
    """
    Run the training CLI.

    Returns:
        None
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--smoke", action="store_true",
                        help="1-epoch tiny run; generates synthetic data if no export exists")
    args = parser.parse_args()

    save_dir = train(args.config, DataPaths(args.data_root), smoke=args.smoke)
    print(f"run saved to: {save_dir}")


if __name__ == "__main__":
    main()
