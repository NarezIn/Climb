# Data schema & conventions (Stage 1)

This document defines the directory layout, metadata schema, and annotation
format for the hold-detection dataset. **Define/change things here first** —
code in `src/climb/schema.py` mirrors this document.

## Directory layout

All data lives under `data/` (gitignored):

```
data/
├── raw/                      # Where you drop original captures, organized however
│   └── <batch>/              #   you like (e.g. one folder per gym visit).
│       ├── IMG_0001.jpg      #   Optional: metadata.json (see "Ingest input" below)
│       └── metadata.json
├── images/                   # Normalized images, one per route capture
│   └── <image_id>.jpg
├── metadata/                 # One metadata JSON per image
│   └── <image_id>.json
├── annotations/
│   ├── proposed/             # Machine proposals (VLM or detector). ROUGH — never
│   │   └── <image_id>.json   #   trusted directly.
│   └── verified/             # Human-corrected labels. THE source of truth.
│       └── <image_id>.json
└── dataset/                  # Exported training datasets (regenerable)
    ├── yolo/                 # YOLO format: images/, labels/, data.yaml
    └── coco/                 # Optional COCO export: annotations.json
```

## Stable IDs

- **image_id** — first 12 hex chars of the SHA-256 of the *original* file bytes.
  Deterministic: re-ingesting the same photo yields the same ID (and is skipped
  as a duplicate).
- **hold_id** — `h_` + 8 random hex chars, assigned when a box is first created
  (by a proposer or by the human reviewer) and preserved through review. Stable
  per-hold IDs let later stages (3D lift, motion planning) reference holds.

## Image metadata (`data/metadata/<image_id>.json`)

| Field               | Type            | Notes |
|---------------------|-----------------|-------|
| `image_id`          | str             | Stable content-hash ID (above). |
| `original_filename` | str             | Filename as dropped into `data/raw/`. |
| `sha256`            | str             | Full SHA-256 of the original file. |
| `width`, `height`   | int             | Dimensions of the *normalized* image. |
| `gym`               | str             | Gym name, or `"unknown"`. |
| `wall_angle_deg`    | float \| null   | Overhang angle in degrees (0 = vertical, positive = overhanging). Nullable. |
| `route_color`       | str             | Color of the target route, or `"unknown"`. |
| `grade`             | str \| null     | e.g. `"V4"` or `"6b+"`. Optional. |
| `provenance`        | object          | **Required.** See below. |
| `ingested_at`       | ISO 8601 str    | When the image was ingested. |

### Provenance (required on every image)

| Field            | Type          | Rules |
|------------------|---------------|-------|
| `capture_type`   | str           | **Always required.** One of `"own_capture"`, `"scraped"`, `"public_dataset"`. |
| `source_url`     | str \| null   | Required when `capture_type` is `scraped` or `public_dataset`. |
| `retrieved_date` | date \| null  | Required when `capture_type` is `scraped` or `public_dataset`. |
| `license`        | str \| null   | Always nullable (e.g. `"CC-BY-4.0"`). |

Ingest **refuses** any image whose effective provenance has no `capture_type`,
or is missing `source_url`/`retrieved_date` for non-own captures. This makes it
possible to filter/export by `capture_type` later and rebuild a clean dataset
from `own_capture` images only.

## Annotations (`data/annotations/{proposed,verified}/<image_id>.json`)

```json
{
  "image_id": "a1b2c3d4e5f6",
  "image_width": 2048,
  "image_height": 1536,
  "status": "proposed",
  "proposal_source": "vlm",
  "updated_at": "2026-07-15T12:00:00+00:00",
  "holds": [
    {
      "hold_id": "h_ab12cd34",
      "bbox": [812.0, 400.5, 96.0, 80.0],
      "hold_type": "crimp",
      "color_group": "blue",
      "on_route": true,
      "source": "vlm",
      "confidence": null
    }
  ]
}
```

| Field         | Type   | Notes |
|---------------|--------|-------|
| `status`      | str    | `"proposed"` (machine output, rough) or `"verified"` (human-reviewed — the clean dataset). |
| `proposal_source` | str \| null | `"vlm"` or `"detector"` — which proposer produced the initial boxes. |
| `bbox`        | [x, y, w, h] | Pixels in the normalized image; `(x, y)` = top-left corner. |
| `hold_type`   | str    | `jug`, `crimp`, `sloper`, `pinch`, `pocket`, `edge`, or `unknown`. |
| `color_group` | str    | Hold color as a coarse group (e.g. `"blue"`), or `"unknown"`. Groups holds into routes. |
| `on_route`    | bool   | Whether the hold belongs to the *target* route of this capture. |
| `source`      | str    | `"vlm"`, `"detector"`, or `"human"`. Any box the reviewer creates or edits becomes `"human"`. |
| `confidence`  | float \| null | Proposer confidence, if available. Null for human boxes. |

**Machine proposals are rough.** VLM boxes in particular are approximate — the
human review step (`scripts/review_ui.py`) is the source of truth, and only
`verified` annotations are exported for training.

## Export formats

### YOLO (primary)

`scripts/export_dataset.py` writes `data/dataset/yolo/`:

```
yolo/
├── images/{train,val}/<image_id>.jpg
├── labels/{train,val}/<image_id>.txt    # one "class cx cy w h" line per hold (normalized 0-1)
└── data.yaml                            # ultralytics dataset config
```

- Classes default to the 7 hold types above (`unknown` included as a class);
  `--single-class` collapses everything to one `hold` class.
- Train/val split is deterministic per image (hash of `image_id`), so re-export
  never shuffles images across splits.
- `--capture-type own_capture` (repeatable) filters by provenance;
  `--on-route-only` keeps only holds on the target route.

### COCO (optional)

`--coco` additionally writes `data/dataset/coco/annotations.json` (COCO object
detection format, bbox `[x, y, w, h]` in pixels) referencing the same images.

## Forward compatibility (deliberately minimal)

Per-hold stable IDs, per-hold types, `color_group` route grouping, and
`wall_angle_deg` are stored so a later 3D-lift/motion-planner stage can consume
verified annotations directly. Nothing else from later stages is modeled here.
