"""
Fixtures for the web app tests: a temp upload directory, a test client and a
synthetic route photo with a known hold layout.
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from climb.web.app import create_app
from climb.web.paths import WebPaths

# The synthetic photo is built at a known scale so the tests can calibrate
# exactly: 4 px per cm, i.e. a 175 cm climber is 700 px tall.
SCALE_PX_PER_CM = 4.0
LADDER_SPACING_CM = 45.0
LADDER_WIDTH_CM = 50.0


@pytest.fixture
def web_paths(tmp_path: Path) -> WebPaths:
    """
    An empty upload directory under pytest's temp path.

    Args:
        tmp_path (Path): pytest's per-test temp directory.

    Returns:
        WebPaths: Layout rooted at <tmp>/web.
    """
    paths = WebPaths(tmp_path / "web")
    paths.ensure_dirs()
    return paths


@pytest.fixture
def client(web_paths: WebPaths) -> TestClient:
    """
    A test client for an app bound to the temp upload directory.

    Args:
        web_paths (WebPaths): Where uploads go.

    Returns:
        TestClient: The client.
    """
    return TestClient(create_app(web_paths))


def wall_photo(width: int = 1200, height: int = 1800) -> bytes:
    """
    Render a plain grey "wall" photo as JPEG bytes.

    Args:
        width (int): Image width in pixels.
        height (int): Image height in pixels.

    Returns:
        bytes: The encoded JPEG.
    """
    image = Image.new("RGB", (width, height), (170, 172, 178))
    draw = ImageDraw.Draw(image)
    for rung in range(7):
        y = 1700 - rung * LADDER_SPACING_CM * SCALE_PX_PER_CM
        for offset in (-LADDER_WIDTH_CM / 2, LADDER_WIDTH_CM / 2):
            x = 600 + offset * SCALE_PX_PER_CM
            draw.ellipse([x - 18, y - 18, x + 18, y + 18], fill=(210, 90, 60))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


def ladder_hold_payload(rungs: int = 7) -> list[dict]:
    """
    Hold dictionaries matching the photo's painted ladder.

    Args:
        rungs (int): How many rungs to include.

    Returns:
        list[dict]: Hold payloads as the browser would post them.
    """
    holds: list[dict] = []
    for rung in range(rungs):
        y = 1700 - rung * LADDER_SPACING_CM * SCALE_PX_PER_CM
        for side, offset in (("l", -LADDER_WIDTH_CM / 2), ("r", LADDER_WIDTH_CM / 2)):
            holds.append(
                {
                    "hold_id": f"{side}{rung}",
                    "x": 600 + offset * SCALE_PX_PER_CM,
                    "y": y,
                    "hold_type": "jug",
                    "on_route": True,
                }
            )
    return holds


@pytest.fixture
def photo_bytes() -> bytes:
    """
    The synthetic wall photo, as a fixture.

    Tests import nothing from this module directly — pytest's importlib mode
    does not put the tests directory on sys.path — so shared builders are
    handed out as fixtures.

    Returns:
        bytes: The encoded JPEG.
    """
    return wall_photo()


@pytest.fixture
def uploaded_route(client: TestClient) -> str:
    """
    Upload the synthetic wall photo and return its route ID.

    Args:
        client (TestClient): The test client.

    Returns:
        str: The route ID.
    """
    response = client.post(
        "/api/routes", files={"photo": ("wall.jpg", wall_photo(), "image/jpeg")}
    )
    assert response.status_code == 200, response.text
    return response.json()["route_id"]


@pytest.fixture
def plan_payload() -> dict:
    """
    A complete, plannable request body for the synthetic ladder.

    Returns:
        dict: The request body, missing only route_id.
    """
    return {
        "holds": ladder_hold_payload(),
        "start_hold_ids": ["l2", "r2"],
        "finish_hold_id": "r6",
        "wall_angle_deg": 0.0,
        "scale_px_per_cm": SCALE_PX_PER_CM,
        "body": {
            "height_cm": 175.0,
            "ape_index_cm": 0.0,
            "leg_length_cm": None,
            "flexibility": 0.5,
        },
    }
