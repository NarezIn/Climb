"""
Box proposals from a pretrained Ultralytics hold detector.

Alternative to the VLM proposer: point --weights at an existing hold-detection
model (e.g. one exported from Roboflow Universe in Ultralytics format). Output
is the same "proposed" AnnotationSet — still rough, still subject to human
review; only verified annotations are exported for training.
"""

from __future__ import annotations

from pathlib import Path

from climb.data.schema import HOLD_TYPES, AnnotationSet, HoldBox


def map_class_name(name: str) -> str:
    """
    Map a detector class name onto our hold-type vocabulary.

    Generic hold detectors usually have a single class like "hold"; some have
    type-specific classes. Anything we don't recognize becomes "unknown" and
    gets typed by the reviewer.

    Args:
        name (str): The detector's class name.

    Returns:
        str: One of HOLD_TYPES.
    """
    lowered = name.strip().lower()
    return lowered if lowered in HOLD_TYPES else "unknown"


def propose_with_detector(
    image_path: Path,
    image_id: str,
    weights: Path,
    conf_threshold: float = 0.25,
) -> AnnotationSet:
    """
    Run a pretrained Ultralytics detector on one image and convert its
    detections to a proposed AnnotationSet.

    Args:
        image_path (Path): The normalized image file.
        image_id (str): The stable image ID.
        weights (Path): Path to the .pt weights of a pretrained hold detector.
        conf_threshold (float): Minimum detection confidence to keep.

    Returns:
        AnnotationSet: A status="proposed" set of rough boxes for human review.

    Raises:
        FileNotFoundError: If the weights file does not exist.
    """
    if not weights.exists():
        raise FileNotFoundError(f"detector weights not found: {weights}")

    from PIL import Image

    # Deferred and optional: ultralytics pulls in torch (~2 GB), so it lives
    # behind the "detect" extra rather than in the default sync.
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - depends on the env, not the code
        raise ImportError(
            "detector pre-labeling needs the optional detector extra — "
            "run: uv sync --extra detect"
        ) from exc

    model = YOLO(str(weights))
    (result,) = model.predict(str(image_path), conf=conf_threshold, verbose=False)

    with Image.open(image_path) as img:
        width, height = img.size

    holds: list[HoldBox] = []
    names = result.names  # class-index -> class-name mapping
    for box in result.boxes:
        x0, y0, x1, y1 = (float(v) for v in box.xyxy[0].tolist())
        if x1 - x0 <= 1 or y1 - y0 <= 1:
            continue
        holds.append(
            HoldBox(
                bbox=(x0, y0, x1 - x0, y1 - y0),
                hold_type=map_class_name(names[int(box.cls[0])]),
                color_group="unknown",  # detectors don't know route colors
                on_route=False,
                source="detector",
                confidence=float(box.conf[0]),
            )
        )
    return AnnotationSet(
        image_id=image_id,
        image_width=width,
        image_height=height,
        status="proposed",
        proposal_source="detector",
        holds=holds,
    )
