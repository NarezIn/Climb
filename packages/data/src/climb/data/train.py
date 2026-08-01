"""
Training scaffold for the hold detector (Ultralytics YOLO).

Reads packages/data/configs/train.yaml and fine-tunes a YOLO model on the exported verified
dataset. Runnable today, but don't expect meaningful results until enough
images have been reviewed — this is a scaffold.

--smoke runs a 1-epoch, tiny-image sanity check; if no exported dataset
exists yet it generates a 2-image synthetic one so the whole loop can be
verified before any labeling has happened.
"""

from __future__ import annotations

import random
from pathlib import Path

import yaml

from climb.data.paths import DataPaths

SMOKE_OVERRIDES = {"epochs": 1, "imgsz": 160, "batch": 2, "device": "cpu"}


def load_config(config_path: Path) -> dict:
    """
    Load the training config YAML.

    Args:
        config_path (Path): Path to packages/data/configs/train.yaml (or a variant).

    Returns:
        dict: The parsed config.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    if not config_path.exists():
        raise FileNotFoundError(f"training config not found: {config_path}")
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def generate_synthetic_dataset(out_dir: Path, num_images: int = 2) -> Path:
    """
    Generate a tiny synthetic YOLO dataset (colored ellipses as "holds") so
    the training loop can be smoke-tested with zero labeled data.

    Args:
        out_dir (Path): Directory to create the dataset in.
        num_images (int): Number of images per split.

    Returns:
        Path: The data.yaml of the generated dataset.
    """
    from PIL import Image, ImageDraw

    rng = random.Random(0)
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in range(num_images):
            img = Image.new("RGB", (320, 320), (200, 200, 200))
            draw = ImageDraw.Draw(img)
            lines = []
            for _ in range(4):
                cx, cy = rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8)
                w, h = rng.uniform(0.08, 0.15), rng.uniform(0.08, 0.15)
                draw.ellipse(
                    [
                        (cx - w / 2) * 320,
                        (cy - h / 2) * 320,
                        (cx + w / 2) * 320,
                        (cy + h / 2) * 320,
                    ],
                    fill=(rng.randrange(256), rng.randrange(256), rng.randrange(256)),
                )
                lines.append(f"0 {cx:.4f} {cy:.4f} {w:.4f} {h:.4f}")
            img.save(out_dir / "images" / split / f"{split}_{i}.jpg")
            (out_dir / "labels" / split / f"{split}_{i}.txt").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )

    data_yaml = out_dir / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(out_dir.resolve()),
                "train": "images/train",
                "val": "images/val",
                "names": {0: "hold"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return data_yaml


def train(config_path: Path, paths: DataPaths, smoke: bool = False) -> Path:
    """
    Train (or smoke-test) the hold detector.

    Args:
        config_path (Path): Path to the training config YAML.
        paths (DataPaths): The dataset layout (used to locate data.yaml and
            to place the synthetic smoke dataset).
        smoke (bool): If True, apply SMOKE_OVERRIDES and fall back to a
            synthetic dataset when no export exists yet.

    Returns:
        Path: The directory Ultralytics saved the run into.

    Raises:
        FileNotFoundError: If the exported dataset is missing (non-smoke runs).
    """
    config = load_config(config_path)
    data_yaml = Path(config.get("data", paths.dataset / "yolo" / "data.yaml"))

    if not data_yaml.exists():
        if smoke:
            print("no exported dataset found — generating a synthetic smoke dataset")
            data_yaml = generate_synthetic_dataset(paths.dataset / "smoke")
        else:
            raise FileNotFoundError(
                f"dataset not found at {data_yaml} — run packages/data/scripts/export_dataset.py first"
            )

    train_args = dict(config.get("train_args", {}))
    if smoke:
        train_args.update(SMOKE_OVERRIDES)

    # Deferred and optional: ultralytics pulls in torch (~2 GB), so it lives
    # behind the "detect" extra rather than in the default sync.
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - depends on the env, not the code
        raise ImportError(
            "training needs the optional detector extra — run: uv sync --extra detect"
        ) from exc

    model = YOLO(config.get("model", "yolo11n.pt"))
    results = model.train(data=str(data_yaml), **train_args)
    return Path(results.save_dir)
