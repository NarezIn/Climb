"""
FastAPI backend for the beta planner MVP.

    GET  /                       the single canvas page
    POST /api/routes             upload a route photo
    GET  /api/routes/{id}/image  the stored photo
    POST /api/plan               holds + body in, beta (or a reason) out
    GET  /api/techniques         the label vocabulary, for the UI legend

The planner is deterministic and takes a couple of seconds on a typical
route, so /api/plan is a plain synchronous request — no jobs, no polling.

Holds arrive through HoldSource (climb.core.hold_source), never straight off
the request body. Today that is ManualHoldSource wrapping what the user
clicked; when a detector is trained on the Stage 1 dataset it implements the
same protocol and this module does not change.
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from climb.core import Beta, BodyModel, Hold, HoldSource, ManualHoldSource, Route
from climb.planner import plan_beta
from climb.planner.search import SearchOptions
from climb.planner.technique import describe, techniques_in_order
from climb.web.paths import WebPaths
from climb.web.uploads import load_stored, store_upload

STATIC_DIR = Path(__file__).parent / "static"

# Uploads are capped so a stray large file cannot fill the disk.
MAX_UPLOAD_BYTES = 25 * 1024 * 1024

# Where create_default_app() looks for the upload directory.
DATA_ROOT_ENV = "CLIMB_WEB_DATA_ROOT"


class UploadResponse(BaseModel):
    """
    Result of uploading a route photo.

    Attributes:
        route_id (str): Content-hash ID to use for this route from now on.
        width (int): Stored image width in pixels.
        height (int): Stored image height in pixels.
    """

    route_id: str
    width: int
    height: int


class PlanRequest(BaseModel):
    """
    Everything needed to plan a beta: the route as clicked, and the climber.

    Attributes:
        route_id (str): The uploaded photo's ID.
        holds (list[Hold]): The holds the user placed, in image pixels.
        start_hold_ids (list[str]): One or two holds the hands start on.
        finish_hold_id (str): The hold that tops the route out.
        wall_angle_deg (float): 0 vertical, positive overhanging.
        scale_px_per_cm (float): From the calibration line the user dragged.
        body (BodyModel): The climber's measurements.
    """

    route_id: str
    holds: list[Hold] = Field(default_factory=list)
    start_hold_ids: list[str]
    finish_hold_id: str
    wall_angle_deg: float = 0.0
    scale_px_per_cm: float
    body: BodyModel


class MoveView(BaseModel):
    """
    One move, with the plain-language text the UI shows beside it.

    Attributes:
        index (int): Position in the sequence, from 1.
        limb (str): Which limb moved.
        from_hold_id (str): The hold it left.
        to_hold_id (str): The hold it landed on.
        technique (str): The heuristic label.
        note (str): Why that label was chosen for this move.
        description (str): What the technique means in general.
    """

    index: int
    limb: str
    from_hold_id: str
    to_hold_id: str
    technique: str
    note: str
    description: str


class PlanResponse(BaseModel):
    """
    The planner's answer: a beta, or an explanation and nothing else.

    Attributes:
        found (bool): Whether a beta was found.
        reason (str): Why not, when found is False. Empty otherwise.
        beta (Beta | None): The sequence, with every pose the UI animates.
        moves (list[MoveView]): The same moves, annotated for display.
        states_explored (int): How hard the search worked, for the status line.
        reach_note (str): The climber's reach in this photo's pixels, so the
            user can sanity-check their calibration line.
    """

    found: bool
    reason: str = ""
    beta: Beta | None = None
    moves: list[MoveView] = Field(default_factory=list)
    states_explored: int = 0
    reach_note: str = ""


def create_default_app() -> FastAPI:
    """
    Build the app from the environment — the ASGI deployment entry point.

    An ASGI server given an import string (``climb.web.app:create_default_app
    --factory``) constructs the app itself, so the upload directory comes
    through the CLIMB_WEB_DATA_ROOT environment variable rather than an
    argument. Local use goes through apps/web/scripts/serve.py instead.

    Returns:
        FastAPI: The configured application.
    """
    root = os.environ.get(DATA_ROOT_ENV)
    paths = WebPaths(Path(root)) if root else WebPaths()
    paths.ensure_dirs()
    return create_app(paths)


def create_app(paths: WebPaths | None = None, options: SearchOptions | None = None) -> FastAPI:
    """
    Build the web application.

    Args:
        paths (WebPaths | None): Where uploads are stored; defaults to
            ``data/web``.
        options (SearchOptions | None): Planner tunables; defaults are fine.

    Returns:
        FastAPI: The configured application.
    """
    paths = paths or WebPaths()
    options = options or SearchOptions()
    app = FastAPI(title="Climb — beta planner")

    @app.get("/")
    def index() -> FileResponse:
        """
        Serve the single-page canvas UI.

        Returns:
            FileResponse: static/index.html.
        """
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/techniques")
    def techniques() -> list[dict]:
        """
        The technique vocabulary with descriptions, for the UI legend.

        Returns:
            list[dict]: One entry per technique: name and description.
        """
        return [
            {"technique": technique, "description": describe(technique)}
            for technique in techniques_in_order()
        ]

    @app.post("/api/routes")
    async def upload_route(photo: UploadFile = File(...)) -> UploadResponse:
        """
        Upload a route photo.

        Args:
            photo (UploadFile): The image file.

        Returns:
            UploadResponse: The route ID and stored dimensions.

        Raises:
            HTTPException: 413 if the file is too large, 400 if it is not a
                readable image.
        """
        file_bytes = await photo.read()
        if len(file_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"photo is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
            )
        try:
            stored = store_upload(file_bytes, paths)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return UploadResponse(
            route_id=stored.route_id, width=stored.width, height=stored.height
        )

    @app.get("/api/routes/{route_id}/image")
    def route_image(route_id: str) -> FileResponse:
        """
        Serve a stored route photo.

        Args:
            route_id (str): The route's ID.

        Returns:
            FileResponse: The JPEG.

        Raises:
            HTTPException: 404 if the route is unknown.
        """
        if load_stored(route_id, paths) is None:
            raise HTTPException(status_code=404, detail=f"unknown route {route_id}")
        return FileResponse(paths.image_file(route_id), media_type="image/jpeg")

    @app.post("/api/plan")
    def plan(request: PlanRequest) -> PlanResponse:
        """
        Plan a beta for a set of clicked holds and a body.

        Args:
            request (PlanRequest): Route and climber.

        Returns:
            PlanResponse: The beta, or the reason there is not one. A route
            that cannot be climbed is a normal 200 response with found=False
            — it is an answer, not an error.

        Raises:
            HTTPException: 404 if the route photo is unknown, 422 if the
                holds do not describe a valid route.
        """
        stored = load_stored(request.route_id, paths)
        if stored is None:
            raise HTTPException(status_code=404, detail=f"unknown route {request.route_id}")

        # The seam: holds always come from a HoldSource. Swapping in a
        # trained detector later means constructing a different one here.
        source: HoldSource = ManualHoldSource(request.holds)
        holds = source.get_holds(paths.image_file(request.route_id))

        try:
            route = Route(
                route_id=request.route_id,
                image_ref=request.route_id,
                image_width=stored.width,
                image_height=stored.height,
                holds=holds,
                wall_angle_deg=request.wall_angle_deg,
                scale_px_per_cm=request.scale_px_per_cm,
                start_hold_ids=request.start_hold_ids,
                finish_hold_id=request.finish_hold_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        result = plan_beta(route, request.body, options)
        segments = request.body.segments
        reach_note = (
            f"arm reach {segments.arm_reach:.0f} cm "
            f"({segments.arm_reach * request.scale_px_per_cm:.0f} px in this photo), "
            f"leg reach {segments.leg_reach:.0f} cm"
        )

        moves: list[MoveView] = []
        if result.beta is not None:
            moves = [
                MoveView(
                    index=index + 1,
                    limb=move.limb,
                    from_hold_id=move.from_hold_id,
                    to_hold_id=move.to_hold_id,
                    technique=move.technique,
                    note=move.note,
                    description=describe(move.technique),
                )
                for index, move in enumerate(result.beta.moves)
            ]

        return PlanResponse(
            found=result.found,
            reason=result.reason,
            beta=result.beta,
            moves=moves,
            states_explored=result.states_explored,
            reach_note=reach_note,
        )

    return app
