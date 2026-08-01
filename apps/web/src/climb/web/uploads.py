"""
Taking a route photo in and putting it somewhere the planner can point at.

Photos are normalized the same way Stage 1 normalizes its captures — EXIF
orientation applied, converted to RGB JPEG, capped at a sane size — and
named by a hash of their contents, so uploading the same photo twice is a
no-op rather than a duplicate.

This duplicates a little of climb.data.ingest on purpose: the web app must
not depend on the dataset pipeline (it would drag anthropic and the whole
Stage 1 dependency set into a deployment that has no use for them). The two
stages meet at HoldSource, not here.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass

from PIL import Image, ImageOps

from climb.web.paths import WebPaths

# Photos larger than this on their long edge are downscaled. Hold positions
# are stored in the pixel space of the STORED image, so this also bounds the
# coordinates the planner works in.
MAX_EDGE_PX = 2048


@dataclass(frozen=True, slots=True)
class StoredImage:
    """
    A photo that has been normalized and saved.

    Attributes:
        route_id (str): Content-hash ID of the original upload.
        width (int): Width of the stored image in pixels.
        height (int): Height of the stored image in pixels.
    """

    route_id: str
    width: int
    height: int


def compute_route_id(file_bytes: bytes) -> str:
    """
    Content-hash ID for an uploaded photo.

    Args:
        file_bytes (bytes): The raw bytes as uploaded.

    Returns:
        str: The first 12 hex characters of the SHA-256 digest.
    """
    return hashlib.sha256(file_bytes).hexdigest()[:12]


def store_upload(file_bytes: bytes, paths: WebPaths) -> StoredImage:
    """
    Normalize an uploaded photo and save it under its content hash.

    Args:
        file_bytes (bytes): The raw uploaded bytes.
        paths (WebPaths): Where to store it.

    Returns:
        StoredImage: The route ID and the stored image's dimensions.

    Raises:
        ValueError: If the bytes are not a readable image.
    """
    route_id = compute_route_id(file_bytes)
    paths.ensure_dirs()

    existing = load_stored(route_id, paths)
    if existing is not None:
        return existing

    try:
        with Image.open(io.BytesIO(file_bytes)) as image:
            # Cameras record orientation in EXIF rather than rotating pixels;
            # apply it now so clicked hold positions mean what they look like.
            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")
            image.thumbnail((MAX_EDGE_PX, MAX_EDGE_PX))
            image.save(paths.image_file(route_id), format="JPEG", quality=90)
            width, height = image.size
    except OSError as exc:
        raise ValueError(f"could not read the uploaded file as an image: {exc}") from exc

    stored = StoredImage(route_id=route_id, width=width, height=height)
    paths.meta_file(route_id).write_text(
        json.dumps({"route_id": route_id, "width": width, "height": height}),
        encoding="utf-8",
    )
    return stored


def load_stored(route_id: str, paths: WebPaths) -> StoredImage | None:
    """
    Look up a previously stored photo.

    Args:
        route_id (str): The route's content-hash ID.
        paths (WebPaths): Where uploads live.

    Returns:
        StoredImage | None: The stored photo, or None if it is unknown.
    """
    meta_file = paths.meta_file(route_id)
    if not meta_file.exists() or not paths.image_file(route_id).exists():
        return None
    data = json.loads(meta_file.read_text(encoding="utf-8"))
    return StoredImage(
        route_id=data["route_id"], width=int(data["width"]), height=int(data["height"])
    )
