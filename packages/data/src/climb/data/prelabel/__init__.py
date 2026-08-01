"""
Box-proposal sources for pre-labeling.

Every proposer produces the same output: a "proposed" AnnotationSet with ROUGH
boxes. Proposals are never the dataset — a human must correct them in the
review UI, and only "verified" annotations are exported for training.

Available sources:
  - vlm       — Claude vision (climb.data.prelabel.vlm). Boxes are approximate.
  - detector  — a pretrained Ultralytics hold detector, e.g. weights from
                Roboflow Universe (climb.data.prelabel.detector). Also rough.
  - sam       — NOT IMPLEMENTED. Stub for a future Segment Anything
                region-proposal upgrade (see propose_with_sam below).
"""

from __future__ import annotations

from pathlib import Path

from climb.data.schema import AnnotationSet


def propose_with_sam(image_path: Path) -> AnnotationSet:
    """
    Stub for a future Segment Anything (SAM) region-proposal source.

    Planned shape: run SAM automatic mask generation, convert masks to
    bounding boxes, and classify each crop (hold type + color) with a light
    classifier or the VLM. Deliberately NOT implemented in Stage 1.

    Args:
        image_path (Path): The normalized image to propose boxes for.

    Returns:
        AnnotationSet: Never returns.

    Raises:
        NotImplementedError: Always.
    """
    raise NotImplementedError(
        "SAM region proposals are a planned upgrade; use --source vlm or --source detector."
    )
