"""
Tests for the web app: upload, planning, and the failure paths.

The end-to-end case is the last test in this file — a synthetic route photo
goes in and a valid, animatable Beta comes out.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from climb.core import LIMBS
from climb.web.paths import WebPaths
from climb.web.uploads import compute_route_id, load_stored, store_upload


def test_index_page_is_served(client: TestClient) -> None:
    """The single page loads and carries the approximation warning."""
    response = client.get("/")

    assert response.status_code == 200
    assert "Betas are approximate" in response.text


def test_techniques_endpoint_describes_every_label(client: TestClient) -> None:
    """The UI legend can be built from the API alone."""
    response = client.get("/api/techniques")

    assert response.status_code == 200
    entries = response.json()
    assert {"gaston", "flag", "drop_knee", "straightforward"} <= {
        entry["technique"] for entry in entries
    }
    assert all(entry["description"] for entry in entries)


def test_upload_returns_id_and_dimensions(client: TestClient, photo_bytes: bytes) -> None:
    """Uploading a photo yields its ID and the stored size."""
    response = client.post(
        "/api/routes", files={"photo": ("wall.jpg", photo_bytes, "image/jpeg")}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["width"] == 1200
    assert body["height"] == 1800
    assert len(body["route_id"]) == 12


def test_uploading_the_same_photo_twice_is_a_no_op(
    client: TestClient, web_paths: WebPaths, photo_bytes: bytes
) -> None:
    """The content hash makes re-uploads idempotent."""
    photo = photo_bytes
    first = client.post("/api/routes", files={"photo": ("a.jpg", photo, "image/jpeg")})
    second = client.post("/api/routes", files={"photo": ("b.jpg", photo, "image/jpeg")})

    assert first.json()["route_id"] == second.json()["route_id"]
    assert len(list(web_paths.uploads.glob("*.jpg"))) == 1


def test_a_non_image_upload_is_rejected(client: TestClient) -> None:
    """Garbage bytes get a 400, not a traceback."""
    response = client.post(
        "/api/routes", files={"photo": ("notes.txt", b"not an image", "text/plain")}
    )

    assert response.status_code == 400
    assert "image" in response.json()["detail"]


def test_the_stored_image_is_served_back(client: TestClient, uploaded_route: str) -> None:
    """The canvas can fetch the photo it just uploaded."""
    response = client.get(f"/api/routes/{uploaded_route}/image")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"


def test_unknown_routes_are_404(client: TestClient) -> None:
    """Both the image and the plan endpoint refuse unknown route IDs."""
    assert client.get("/api/routes/deadbeef1234/image").status_code == 404

    response = client.post("/api/plan", json={
        "route_id": "deadbeef1234", "holds": [], "start_hold_ids": ["a"],
        "finish_hold_id": "b", "scale_px_per_cm": 4.0,
        "body": {"height_cm": 175.0},
    })
    assert response.status_code == 404


def test_an_invalid_route_is_422_with_the_reason(
    client: TestClient, uploaded_route: str, plan_payload: dict
) -> None:
    """Naming a start hold that was never placed is a validation error."""
    plan_payload |= {"route_id": uploaded_route, "start_hold_ids": ["ghost"]}

    response = client.post("/api/plan", json=plan_payload)

    assert response.status_code == 422
    assert "ghost" in response.json()["detail"]


def test_an_unplannable_route_is_a_200_with_a_reason(
    client: TestClient, uploaded_route: str, plan_payload: dict
) -> None:
    """No beta is an answer, not an error — and it never ships a fake one."""
    plan_payload |= {
        "route_id": uploaded_route,
        # A body far too small for 45 cm rung spacing.
        "body": {"height_cm": 90.0, "ape_index_cm": -20.0, "flexibility": 0.0},
    }

    response = client.post("/api/plan", json=plan_payload)

    assert response.status_code == 200
    body = response.json()
    assert body["found"] is False
    assert body["beta"] is None
    assert body["moves"] == []
    assert body["reason"]


def test_end_to_end_synthetic_route_yields_an_animatable_beta(
    client: TestClient, uploaded_route: str, plan_payload: dict
) -> None:
    """
    The whole flow: photo in, holds and body posted, a valid beta back with
    everything the canvas needs to animate it.
    """
    plan_payload |= {"route_id": uploaded_route}

    response = client.post("/api/plan", json=plan_payload)

    assert response.status_code == 200
    body = response.json()
    assert body["found"] is True, body["reason"]
    assert body["reason"] == ""

    beta = body["beta"]
    assert beta["route_id"] == uploaded_route
    assert len(beta["poses"]) == len(beta["moves"]) + 1
    assert len(body["moves"]) == len(beta["moves"])

    # Every pose has the joints the renderer draws.
    for pose in beta["poses"]:
        for limb in LIMBS:
            assert limb in pose["hold_ids"]
            assert {"x", "y"} == set(pose[limb])
        assert {
            "left_shoulder", "right_shoulder", "left_hip", "right_hip",
            "left_elbow", "right_elbow", "left_knee", "right_knee", "head",
        } == set(pose["joints"])

    # Every move is labelled and explained.
    for index, move in enumerate(body["moves"], start=1):
        assert move["index"] == index
        assert move["limb"] in LIMBS
        assert move["technique"]
        assert move["note"]
        assert move["description"]

    # The start pose is on the start holds and a hand finishes on the finish.
    first, last = beta["poses"][0], beta["poses"][-1]
    assert {first["hold_ids"]["left_hand"], first["hold_ids"]["right_hand"]} == {"l2", "r2"}
    assert "r6" in (last["hold_ids"]["left_hand"], last["hold_ids"]["right_hand"])


def test_foot_only_holds_are_never_grabbed(
    client: TestClient, uploaded_route: str, plan_payload: dict
) -> None:
    """Marking the left column foot-only keeps every hand off it, end to end."""
    for hold in plan_payload["holds"]:
        if hold["hold_id"].startswith("l"):
            hold["hold_type"] = "foothold"
    plan_payload |= {
        "route_id": uploaded_route,
        "start_hold_ids": ["r2"],
        "finish_hold_id": "r6",
    }

    body = client.post("/api/plan", json=plan_payload).json()

    assert body["found"] is True, body["reason"]
    for pose in body["beta"]["poses"]:
        assert not pose["hold_ids"]["left_hand"].startswith("l")
        assert not pose["hold_ids"]["right_hand"].startswith("l")


def test_a_foot_only_finish_hold_is_refused(
    client: TestClient, uploaded_route: str, plan_payload: dict
) -> None:
    """The hands must use the finish, so marking it foot-only is a 422."""
    for hold in plan_payload["holds"]:
        if hold["hold_id"] == "r6":
            hold["hold_type"] = "foothold"
    plan_payload |= {"route_id": uploaded_route}

    response = client.post("/api/plan", json=plan_payload)

    assert response.status_code == 422
    assert "foot-only" in response.json()["detail"]


def test_the_beta_tops_out_with_both_hands_matched(
    client: TestClient, uploaded_route: str, plan_payload: dict
) -> None:
    """A send means controlling the finish hold with both hands."""
    plan_payload |= {"route_id": uploaded_route}

    body = client.post("/api/plan", json=plan_payload).json()

    assert body["found"] is True, body["reason"]
    last = body["beta"]["poses"][-1]["hold_ids"]
    assert last["left_hand"] == last["right_hand"] == "r6"


def test_store_upload_round_trips_without_the_app(
    web_paths: WebPaths, photo_bytes: bytes
) -> None:
    """The storage helper works standalone, and load_stored finds what it wrote."""
    photo = photo_bytes
    stored = store_upload(photo, web_paths)

    assert stored.route_id == compute_route_id(photo)
    assert load_stored(stored.route_id, web_paths) == stored
    assert load_stored("nope00000000", web_paths) is None
