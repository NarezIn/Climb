"""
End-to-end smoke test on placeholder images:

    ingest -> (simulated) proposal -> human correction via the review API
    -> YOLO + COCO export

The VLM call is simulated by feeding a canned payload through the real
parser (parse_vlm_payload), so no network access is needed. An optional
training smoke test runs only when CLIMB_RUN_TRAIN_SMOKE=1 (it downloads
YOLO weights and takes minutes on CPU).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from climb.data.export import export_dataset
from climb.data.ingest import ingest_folder
from climb.data.paths import DataPaths
from climb.data.prelabel.vlm import parse_vlm_payload
from climb.data.review.app import create_app
from climb.data.schema import RouteImageMeta

OWN = {"provenance": {"capture_type": "own_capture"}}


def test_full_pipeline(raw_folder: Path, data_paths: DataPaths) -> None:
    """The whole Stage 1 loop produces a valid YOLO dataset."""
    # 1. Ingest
    result = ingest_folder(raw_folder, data_paths, cli_defaults=OWN)
    assert len(result.ingested) == 2

    # 2. "VLM" proposals (canned payload through the real parser)
    canned = {
        "holds": [
            {"x0": 0.1, "y0": 0.1, "x1": 0.2, "y1": 0.2, "hold_type": "jug", "color": "blue"},
            {"x0": 0.4, "y0": 0.5, "x1": 0.55, "y1": 0.62, "hold_type": "crimp", "color": "red"},
        ],
        "route_colors": ["blue", "red"],
    }
    for image_id in result.ingested:
        meta = RouteImageMeta.model_validate_json(
            data_paths.metadata_file(image_id).read_text(encoding="utf-8")
        )
        ann = parse_vlm_payload(canned, meta.width, meta.height, image_id)
        assert len(ann.holds) == 2
        data_paths.proposed_file(image_id).write_text(ann.model_dump_json(), encoding="utf-8")

    # 3. Human review: load proposals, mark the first hold on-route, save verified
    client = TestClient(create_app(data_paths))
    for image_id in result.ingested:
        proposal = client.get(f"/api/images/{image_id}/annotations").json()
        assert proposal["status"] == "proposed"
        holds = proposal["holds"]
        holds[0]["on_route"] = True
        holds[0]["source"] = "human"
        res = client.post(f"/api/images/{image_id}/annotations", json={"holds": holds})
        assert res.status_code == 200

    # 4. Export — own_capture filter must keep everything
    summary = export_dataset(data_paths, capture_types=["own_capture"], coco=True)
    assert summary.images_exported == 2 and summary.holds_exported == 4
    assert (summary.yolo_dir / "data.yaml").exists() and summary.coco_file.exists()
    for label_file in summary.yolo_dir.glob("labels/*/*.txt"):
        lines = label_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        for line in lines:
            parts = line.split()
            assert len(parts) == 5
            assert all(0.0 <= float(v) <= 1.0 for v in parts[1:])


@pytest.mark.skipif(
    os.environ.get("CLIMB_RUN_TRAIN_SMOKE") != "1",
    reason="set CLIMB_RUN_TRAIN_SMOKE=1 to run the (slow) training smoke test",
)
def test_train_smoke(data_paths: DataPaths, tmp_path: Path) -> None:
    """1-epoch training on the synthetic dataset completes and saves a run."""
    from climb.data.train import train

    config = tmp_path / "train.yaml"
    config.write_text(
        "model: yolo11n.pt\n"
        f"data: {data_paths.dataset / 'yolo' / 'data.yaml'}\n"
        "train_args:\n"
        f"  project: {(tmp_path / 'runs').as_posix()}\n"
        "  name: smoke\n",
        encoding="utf-8",
    )
    save_dir = train(config, data_paths, smoke=True)
    assert save_dir.exists()
