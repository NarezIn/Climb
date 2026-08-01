"""Tests for the review UI backend (FastAPI TestClient)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from climb.data.ingest import ingest_folder
from climb.data.paths import DataPaths
from climb.data.review.app import create_app
from climb.data.schema import AnnotationSet, HoldBox

OWN = {"provenance": {"capture_type": "own_capture"}}


@pytest.fixture
def client_and_ids(raw_folder, data_paths: DataPaths) -> tuple[TestClient, list[str], DataPaths]:
    """
    A TestClient over an app with two ingested images.

    Args:
        raw_folder (Path): Folder of placeholder images (fixture).
        data_paths (DataPaths): Temp dataset layout (fixture).

    Returns:
        tuple[TestClient, list[str], DataPaths]: (client, image_ids, paths).
    """
    result = ingest_folder(raw_folder, data_paths, cli_defaults=OWN)
    return TestClient(create_app(data_paths)), result.ingested, data_paths


def test_list_images(client_and_ids) -> None:
    """All ingested images are listed as unlabeled initially."""
    client, ids, _ = client_and_ids
    entries = client.get("/api/images").json()
    assert {e["image_id"] for e in entries} == set(ids)
    assert all(e["status"] == "unlabeled" for e in entries)


def test_image_file_served(client_and_ids) -> None:
    """The normalized JPEG is served; unknown IDs 404."""
    client, ids, _ = client_and_ids
    assert client.get(f"/api/images/{ids[0]}/file").status_code == 200
    assert client.get("/api/images/nope/file").status_code == 404


def test_annotations_preference_order(client_and_ids) -> None:
    """GET returns empty -> proposed -> verified as they become available."""
    client, ids, paths = client_and_ids
    image_id = ids[0]

    empty = client.get(f"/api/images/{image_id}/annotations").json()
    assert empty["holds"] == [] and empty["status"] == "proposed"

    proposed = AnnotationSet(
        image_id=image_id, image_width=640, image_height=480, status="proposed",
        proposal_source="vlm", holds=[HoldBox(bbox=(5, 5, 20, 20), source="vlm")],
    )
    paths.proposed_file(image_id).write_text(proposed.model_dump_json(), encoding="utf-8")
    got = client.get(f"/api/images/{image_id}/annotations").json()
    assert len(got["holds"]) == 1 and got["status"] == "proposed"


def test_save_verified_roundtrip(client_and_ids) -> None:
    """POST saves a verified set; status flips and the file is on disk."""
    client, ids, paths = client_and_ids
    image_id = ids[0]
    holds = [
        {
            "hold_id": "h_test0001", "bbox": [10, 10, 40, 30], "hold_type": "sloper",
            "color_group": "blue", "on_route": True, "source": "human", "confidence": None,
        }
    ]
    res = client.post(f"/api/images/{image_id}/annotations", json={"holds": holds})
    assert res.status_code == 200 and res.json() == {"status": "verified", "holds": 1}

    saved = AnnotationSet.model_validate_json(
        paths.verified_file(image_id).read_text(encoding="utf-8")
    )
    assert saved.status == "verified"
    assert saved.holds[0].hold_id == "h_test0001" and saved.holds[0].on_route

    got = client.get(f"/api/images/{image_id}/annotations").json()
    assert got["status"] == "verified"
    listed = {e["image_id"]: e["status"] for e in client.get("/api/images").json()}
    assert listed[image_id] == "verified"


def test_save_rejects_bad_box(client_and_ids) -> None:
    """Degenerate boxes are rejected with a validation error."""
    client, ids, _ = client_and_ids
    res = client.post(
        f"/api/images/{ids[0]}/annotations",
        json={"holds": [{"bbox": [1, 1, 0, 5], "source": "human"}]},
    )
    assert res.status_code == 422
