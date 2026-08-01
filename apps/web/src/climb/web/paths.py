"""
Where the web app keeps uploaded route photos.

Uploads live under the same gitignored ``data/`` tree the Stage 1 pipeline
uses, in their own subdirectory, so nothing the app writes ever lands in the
repository and the two stages cannot tread on each other's files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class WebPaths:
    """
    Resolved locations for the web app's own files.

    Attributes:
        root (Path): Base directory (default ``data/web``).
    """

    root: Path = Path("data") / "web"

    @property
    def uploads(self) -> Path:
        """
        Directory of uploaded route photos.

        Returns:
            Path: ``<root>/uploads``.
        """
        return self.root / "uploads"

    def image_file(self, route_id: str) -> Path:
        """
        Path of the normalized photo for a route.

        Args:
            route_id (str): The route's content-hash ID.

        Returns:
            Path: ``<root>/uploads/<route_id>.jpg``.
        """
        return self.uploads / f"{route_id}.jpg"

    def meta_file(self, route_id: str) -> Path:
        """
        Path of the sidecar JSON holding a photo's dimensions.

        Args:
            route_id (str): The route's content-hash ID.

        Returns:
            Path: ``<root>/uploads/<route_id>.json``.
        """
        return self.uploads / f"{route_id}.json"

    def ensure_dirs(self) -> None:
        """
        Create every directory the app writes into.

        Returns:
            None
        """
        self.uploads.mkdir(parents=True, exist_ok=True)
