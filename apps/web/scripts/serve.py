"""
CLI: launch the beta planner web app (local only).

Example (Git Bash):
    uv run python apps/web/scripts/serve.py        # http://127.0.0.1:8100

Port 8100 by default so it does not collide with the Stage 1 review UI on
8000 — you can have both open at once.

RESTART THIS AFTER CHANGING ANY PYTHON. index.html is read from disk on every
request, so page edits appear on a browser refresh, but the Python is only
loaded when the process starts. A server left running across a code change
therefore serves the NEW page from OLD code, which shows up as the API
rejecting something the page just offered you.

There is deliberately no --reload flag: uvicorn's StatReload was tried here
and, on Windows, logs "Reloading..." without ever respawning the worker, so
the stale process keeps serving. A reload switch that silently lies is worse
than restarting by hand.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from climb.web.app import create_app
from climb.web.paths import WebPaths


def main() -> None:
    """
    Start the FastAPI server.

    Returns:
        None
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data") / "web",
        help="where uploaded route photos are stored",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    args = parser.parse_args()

    paths = WebPaths(args.data_root)
    paths.ensure_dirs()
    print(f"Beta planner: http://{args.host}:{args.port}")
    print("Python is loaded now — restart this server after changing any .py file.")
    uvicorn.run(create_app(paths), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
