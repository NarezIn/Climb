"""
VLM box proposals via the Anthropic API (Claude vision).

IMPORTANT: VLM bounding boxes are ROUGH. Vision-language models localize
objects only approximately; these proposals exist to save the reviewer time
placing boxes from scratch. The human review step is the source of truth —
proposals are written with status="proposed" and never exported directly.

The request uses structured outputs (output_config.format with a JSON schema),
so the response is guaranteed-valid JSON matching VLM_RESPONSE_SCHEMA.
"""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Any

from PIL import Image

from climb.data.schema import HOLD_TYPES, AnnotationSet, HoldBox

# claude-opus-4-8 is the default; override with CLIMB_VLM_MODEL in .env (e.g.
# claude-sonnet-5 to cut cost on large batches — boxes are rough either way).
DEFAULT_MODEL = "claude-opus-4-8"

# The API downsamples very large images anyway; sending more pixels than this
# only costs tokens without improving the (already rough) boxes.
API_LONG_EDGE = 1568

# Structured-output schema: box corners as fractions of image width/height so
# coordinates survive any server-side resizing.
VLM_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "holds": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "x0": {"type": "number", "description": "left edge, fraction 0-1"},
                    "y0": {"type": "number", "description": "top edge, fraction 0-1"},
                    "x1": {"type": "number", "description": "right edge, fraction 0-1"},
                    "y1": {"type": "number", "description": "bottom edge, fraction 0-1"},
                    "hold_type": {"type": "string", "enum": list(HOLD_TYPES)},
                    "color": {
                        "type": "string",
                        "description": "coarse color group, e.g. blue/red/yellow/black/white/unknown",
                    },
                },
                "required": ["x0", "y0", "x1", "y1", "hold_type", "color"],
                "additionalProperties": False,
            },
        },
        "route_colors": {
            "type": "array",
            "items": {"type": "string"},
            "description": "distinct route color groups visible on the wall",
        },
    },
    "required": ["holds", "route_colors"],
    "additionalProperties": False,
}

PROMPT = (
    "This is a photo of an indoor climbing wall. Find every climbing hold and "
    "return a bounding box for each, with corners as fractions of the image "
    "width/height (x0<x1, y0<y1, all in [0,1]). For each hold guess its type "
    "(jug/crimp/sloper/pinch/pocket/edge, or unknown) and its coarse color "
    "group (the color of the hold itself, e.g. blue, red, yellow, green, "
    "purple, black, white, wood). Also list the distinct route color groups "
    "you can see. Boxes should be tight around each hold. Do not include "
    "wall texture, bolts, or chalk marks."
)


def parse_vlm_payload(
    payload: dict[str, Any], image_width: int, image_height: int, image_id: str
) -> AnnotationSet:
    """
    Convert a structured VLM response payload into a proposed AnnotationSet.

    Kept separate from the API call so it can be unit-tested without network
    access.

    Args:
        payload (dict[str, Any]): JSON matching VLM_RESPONSE_SCHEMA.
        image_width (int): Width of the normalized image in pixels.
        image_height (int): Height of the normalized image in pixels.
        image_id (str): The stable image ID.

    Returns:
        AnnotationSet: A status="proposed" annotation set (boxes clamped to
        the image; degenerate boxes dropped).
    """
    holds: list[HoldBox] = []
    for item in payload.get("holds", []):
        x0 = min(max(float(item["x0"]), 0.0), 1.0) * image_width
        y0 = min(max(float(item["y0"]), 0.0), 1.0) * image_height
        x1 = min(max(float(item["x1"]), 0.0), 1.0) * image_width
        y1 = min(max(float(item["y1"]), 0.0), 1.0) * image_height
        w, h = x1 - x0, y1 - y0
        if w <= 1 or h <= 1:
            continue  # degenerate / inverted box — drop it
        hold_type = item.get("hold_type", "unknown")
        holds.append(
            HoldBox(
                bbox=(x0, y0, w, h),
                hold_type=hold_type if hold_type in HOLD_TYPES else "unknown",
                color_group=(item.get("color") or "unknown").lower(),
                on_route=False,  # the reviewer decides route membership
                source="vlm",
            )
        )
    return AnnotationSet(
        image_id=image_id,
        image_width=image_width,
        image_height=image_height,
        status="proposed",
        proposal_source="vlm",
        holds=holds,
    )


def _encode_for_api(image_path: Path) -> tuple[str, int, int]:
    """
    Load an image, downscale it for the API call, and base64-encode it.

    Args:
        image_path (Path): The normalized image file.

    Returns:
        tuple[str, int, int]: (base64 JPEG data, original width, original
        height). Coordinates come back as fractions, so the original size is
        what proposals are mapped onto.
    """
    with Image.open(image_path) as img:
        width, height = img.size
        img = img.convert("RGB")
        img.thumbnail((API_LONG_EDGE, API_LONG_EDGE))
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=85)
    return base64.standard_b64encode(buffer.getvalue()).decode("utf-8"), width, height


def propose_with_vlm(image_path: Path, image_id: str) -> AnnotationSet:
    """
    Ask Claude vision for rough hold boxes on one image.

    Requires ANTHROPIC_API_KEY (loaded from .env by the CLI script). The model
    defaults to claude-opus-4-8 and can be overridden with CLIMB_VLM_MODEL.

    Args:
        image_path (Path): The normalized image file.
        image_id (str): The stable image ID.

    Returns:
        AnnotationSet: A status="proposed" set of ROUGH boxes for human review.

    Raises:
        anthropic.APIError: On API failures (auth, rate limit, server error).
    """
    import anthropic  # deferred: keeps import cheap for non-VLM code paths
    import json

    client = anthropic.Anthropic()
    model = os.environ.get("CLIMB_VLM_MODEL", DEFAULT_MODEL)
    image_b64, width, height = _encode_for_api(image_path)

    response = client.messages.create(
        model=model,
        max_tokens=16000,
        output_config={"format": {"type": "json_schema", "schema": VLM_RESPONSE_SCHEMA}},
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": image_b64,
                        },
                    },
                    {"type": "text", "text": PROMPT},
                ],
            }
        ],
    )
    text = next(block.text for block in response.content if block.type == "text")
    return parse_vlm_payload(json.loads(text), width, height, image_id)
