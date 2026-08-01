"""
CLI: launch the local review/correction UI.

Example (Git Bash):
    uv run python packages/data/scripts/review_ui.py            # http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from climb.data.paths import DataPaths
from climb.data.review.app import create_app


def main() -> None:
    """
    Start the FastAPI review server (local only).

    Returns:
        None
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    app = create_app(DataPaths(args.data_root))
    print(f"Review UI: http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
