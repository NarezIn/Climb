"""
FastAPI backend for the local annotation review UI.

Serves the canvas page plus a small JSON API:
  GET  /api/images                     — list images with review status
  GET  /api/images/{id}/file           — the normalized image
  GET  /api/images/{id}/annotations    — verified if present, else proposed, else empty
  POST /api/images/{id}/annotations    — save the human-corrected set as VERIFIED

Whatever the reviewer saves becomes the source of truth (status="verified");
proposals are left untouched so they can be diffed later if needed.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from climb.data.paths import DataPaths
from climb.data.schema import AnnotationSet, HoldBox, RouteImageMeta

STATIC_DIR = Path(__file__).parent / "static"


class SaveRequest(BaseModel):
    """
    Body of POST /api/images/{id}/annotations.

    Attributes:
        holds (list[HoldBox]): The corrected hold boxes (the full set — the
            save replaces any previous verified annotations for the image).
    """

    holds: list[HoldBox]


def create_app(paths: DataPaths) -> FastAPI:
    """
    Build the review app bound to a dataset layout.

    Args:
        paths (DataPaths): The dataset layout to read/write.

    Returns:
        FastAPI: The configured application.
    """
    app = FastAPI(title="Climb hold review")

    def _meta(image_id: str) -> RouteImageMeta:
        """
        Load metadata for an image or raise 404.

        Args:
            image_id (str): The stable image ID.

        Returns:
            RouteImageMeta: The image's metadata.

        Raises:
            HTTPException: 404 if the image is unknown.
        """
        meta_file = paths.metadata_file(image_id)
        if not meta_file.exists():
            raise HTTPException(status_code=404, detail=f"unknown image {image_id}")
        return RouteImageMeta.model_validate_json(meta_file.read_text(encoding="utf-8"))

    @app.get("/")
    def index() -> FileResponse:
        """
        Serve the single-page canvas UI.

        Returns:
            FileResponse: static/index.html.
        """
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/images")
    def list_images() -> list[dict]:
        """
        List all ingested images with their review status.

        Returns:
            list[dict]: One entry per image: image_id, review status
            ("verified" / "proposed" / "unlabeled"), gym, route_color, grade.
        """
        entries: list[dict] = []
        if not paths.metadata.exists():
            return entries
        for meta_file in sorted(paths.metadata.glob("*.json")):
            meta = RouteImageMeta.model_validate_json(meta_file.read_text(encoding="utf-8"))
            if paths.verified_file(meta.image_id).exists():
                status = "verified"
            elif paths.proposed_file(meta.image_id).exists():
                status = "proposed"
            else:
                status = "unlabeled"
            entries.append(
                {
                    "image_id": meta.image_id,
                    "status": status,
                    "gym": meta.gym,
                    "route_color": meta.route_color,
                    "grade": meta.grade,
                }
            )
        return entries

    @app.get("/api/images/{image_id}/file")
    def image_file(image_id: str) -> FileResponse:
        """
        Serve the normalized image.

        Args:
            image_id (str): The stable image ID.

        Returns:
            FileResponse: The JPEG file.

        Raises:
            HTTPException: 404 if the image is unknown.
        """
        _meta(image_id)
        return FileResponse(paths.image_file(image_id), media_type="image/jpeg")

    @app.get("/api/images/{image_id}/annotations")
    def get_annotations(image_id: str) -> AnnotationSet:
        """
        Return the best available annotations for an image.

        Preference order: verified (already reviewed) > proposed (machine,
        rough) > an empty proposed set (label from scratch).

        Args:
            image_id (str): The stable image ID.

        Returns:
            AnnotationSet: The annotation set to load into the editor.

        Raises:
            HTTPException: 404 if the image is unknown.
        """
        meta = _meta(image_id)
        for file in (paths.verified_file(image_id), paths.proposed_file(image_id)):
            if file.exists():
                return AnnotationSet.model_validate_json(file.read_text(encoding="utf-8"))
        return AnnotationSet(
            image_id=image_id,
            image_width=meta.width,
            image_height=meta.height,
            status="proposed",
            holds=[],
        )

    @app.post("/api/images/{image_id}/annotations")
    def save_annotations(image_id: str, body: SaveRequest) -> dict:
        """
        Save the reviewer's corrected boxes as the VERIFIED annotation set.

        Args:
            image_id (str): The stable image ID.
            body (SaveRequest): The full corrected set of holds.

        Returns:
            dict: {"status": "verified", "holds": <count>}.

        Raises:
            HTTPException: 404 if the image is unknown.
        """
        meta = _meta(image_id)
        annotations = AnnotationSet(
            image_id=image_id,
            image_width=meta.width,
            image_height=meta.height,
            status="verified",
            holds=body.holds,
        )
        paths.verified.mkdir(parents=True, exist_ok=True)
        paths.verified_file(image_id).write_text(
            annotations.model_dump_json(indent=2), encoding="utf-8"
        )
        return {"status": "verified", "holds": len(body.holds)}

    return app
