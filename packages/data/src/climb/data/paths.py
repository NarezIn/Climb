"""
Canonical data-directory layout for the Stage 1 pipeline.

All scripts resolve their input/output locations through DataPaths so the
layout documented in docs/data_schema.md lives in exactly one place.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataPaths:
    """
    Resolved locations of every data directory, rooted at ``root``.

    Attributes:
        root (Path): The base data directory (default: ./data).
    """

    root: Path = Path("data")

    @property
    def raw(self) -> Path:
        """
        Directory where the user drops original captures.

        Returns:
            Path: ``<root>/raw``.
        """
        return self.root / "raw"

    @property
    def images(self) -> Path:
        """
        Directory of normalized images, one per route capture.

        Returns:
            Path: ``<root>/images``.
        """
        return self.root / "images"

    @property
    def metadata(self) -> Path:
        """
        Directory of per-image metadata JSON files.

        Returns:
            Path: ``<root>/metadata``.
        """
        return self.root / "metadata"

    @property
    def proposed(self) -> Path:
        """
        Directory of machine-proposed (rough) annotation JSON files.

        Returns:
            Path: ``<root>/annotations/proposed``.
        """
        return self.root / "annotations" / "proposed"

    @property
    def verified(self) -> Path:
        """
        Directory of human-verified annotation JSON files (source of truth).

        Returns:
            Path: ``<root>/annotations/verified``.
        """
        return self.root / "annotations" / "verified"

    @property
    def dataset(self) -> Path:
        """
        Directory of exported training datasets.

        Returns:
            Path: ``<root>/dataset``.
        """
        return self.root / "dataset"

    def image_file(self, image_id: str) -> Path:
        """
        Path of the normalized image for an image ID.

        Args:
            image_id (str): The stable image ID.

        Returns:
            Path: ``<root>/images/<image_id>.jpg``.
        """
        return self.images / f"{image_id}.jpg"

    def metadata_file(self, image_id: str) -> Path:
        """
        Path of the metadata JSON for an image ID.

        Args:
            image_id (str): The stable image ID.

        Returns:
            Path: ``<root>/metadata/<image_id>.json``.
        """
        return self.metadata / f"{image_id}.json"

    def proposed_file(self, image_id: str) -> Path:
        """
        Path of the proposed-annotation JSON for an image ID.

        Args:
            image_id (str): The stable image ID.

        Returns:
            Path: ``<root>/annotations/proposed/<image_id>.json``.
        """
        return self.proposed / f"{image_id}.json"

    def verified_file(self, image_id: str) -> Path:
        """
        Path of the verified-annotation JSON for an image ID.

        Args:
            image_id (str): The stable image ID.

        Returns:
            Path: ``<root>/annotations/verified/<image_id>.json``.
        """
        return self.verified / f"{image_id}.json"

    def ensure_dirs(self) -> None:
        """
        Create every data directory that scripts write into.

        Returns:
            None
        """
        for directory in (
            self.raw,
            self.images,
            self.metadata,
            self.proposed,
            self.verified,
            self.dataset,
        ):
            directory.mkdir(parents=True, exist_ok=True)
