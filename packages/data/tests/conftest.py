"""
Shared pytest fixtures: placeholder route images and a temp dataset layout.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from climb.data.paths import DataPaths


def make_placeholder_image(path: Path, seed: int = 0, size: tuple[int, int] = (640, 480)) -> None:
    """
    Write a placeholder "climbing wall" image: grey wall with colored ellipses
    standing in for holds.

    Args:
        path (Path): Where to save the JPEG/PNG (by extension).
        seed (int): RNG seed, so distinct seeds give distinct file bytes
            (and therefore distinct image IDs).
        size (tuple[int, int]): (width, height) in pixels.

    Returns:
        None
    """
    rng = random.Random(seed)
    img = Image.new("RGB", size, (180, 180, 185))
    draw = ImageDraw.Draw(img)
    for _ in range(8):
        x = rng.uniform(0.1, 0.85) * size[0]
        y = rng.uniform(0.1, 0.85) * size[1]
        w = rng.uniform(0.04, 0.1) * size[0]
        h = rng.uniform(0.04, 0.1) * size[1]
        color = rng.choice([(40, 90, 220), (220, 60, 60), (240, 200, 40)])
        draw.ellipse([x, y, x + w, y + h], fill=color)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


@pytest.fixture
def data_paths(tmp_path: Path) -> DataPaths:
    """
    A fresh dataset layout under a pytest temp directory.

    Args:
        tmp_path (Path): pytest's per-test temp directory.

    Returns:
        DataPaths: Layout rooted at <tmp>/data, with all dirs created.
    """
    paths = DataPaths(tmp_path / "data")
    paths.ensure_dirs()
    return paths


@pytest.fixture
def raw_folder(tmp_path: Path) -> Path:
    """
    A folder with two placeholder raw images (no metadata.json).

    Args:
        tmp_path (Path): pytest's per-test temp directory.

    Returns:
        Path: The folder containing wall_a.jpg and wall_b.jpg.
    """
    folder = tmp_path / "raw_batch"
    make_placeholder_image(folder / "wall_a.jpg", seed=1)
    make_placeholder_image(folder / "wall_b.jpg", seed=2)
    return folder
