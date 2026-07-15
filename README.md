# Climb — Stage 1: hold-detection dataset pipeline

Turn a folder of raw indoor climbing-route photos into a clean, human-verified
hold-detection dataset with minimal manual labeling:

```
raw photos ──ingest──▶ normalized images + metadata
                            │
                       prelabel (VLM or pretrained detector)   ← ROUGH boxes
                            │
                       review UI (human corrects)              ← source of truth
                            │
                       export ──▶ YOLO dataset (+ COCO) ──▶ train scaffold
```

Machine proposals are always rough; only annotations you save in the review UI
(`verified`) are exported and trained on. The schema is documented in
[docs/data_schema.md](docs/data_schema.md) — read that first.

## Setup (Windows / Git Bash)

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 (uv will fetch it if
missing; the version is pinned in `.python-version`).

```bash
# (a) create the venv and (b) install all dependencies from uv.lock
uv sync

# optional: activate the venv (uv run does this implicitly)
source .venv/Scripts/activate      # Windows venvs use Scripts/, not bin/

# API key for VLM pre-labeling
cp .env.example .env               # then put your ANTHROPIC_API_KEY in .env
```

`.env` is gitignored — never commit keys.

## Workflow

### 1. Ingest raw photos

Drop photos into a folder (e.g. `data/raw/my-gym/`), then:

```bash
# (c) ingest — provenance is REQUIRED; gym/angle/color/grade are optional
uv run python scripts/ingest.py data/raw/my-gym \
    --capture-type own_capture --gym "My Gym" --route-color blue
```

- Images are normalized (EXIF orientation, RGB JPEG, ≤2048px) and assigned a
  stable content-hash ID; re-ingesting the same photo is a no-op.
- Missing metadata is fine (`gym`/`route_color` default to `"unknown"`), but an
  image with **no provenance is refused**. For scraped/public images,
  `--source-url` and `--retrieved-date` are also required.
- Per-image metadata can go in a `metadata.json` next to the photos — see
  docs/data_schema.md.

### 2. Pre-label (rough proposals)

```bash
# (d) VLM proposals via the Anthropic API (default: claude-opus-4-8;
#     set CLIMB_VLM_MODEL in .env to change)
uv run python scripts/prelabel.py

# or: a pretrained hold detector (Ultralytics .pt, e.g. from Roboflow Universe)
uv run python scripts/prelabel.py --source detector --weights weights/holds.pt
```

Both write `status="proposed"` annotations. **These boxes are rough** — VLM
localization especially is approximate by nature. They exist to save you time
in the next step, nothing more. (A Segment Anything proposal source is stubbed
for later: `climb.prelabel.propose_with_sam`.)

### 3. Review & correct (the real dataset)

```bash
# (e) launch the local review UI
uv run python scripts/review_ui.py        # open http://127.0.0.1:8000
```

Per image: drag on empty space to add a box, drag boxes/corners to move/resize,
`Del` deletes, keys `1`–`6` set the hold type, `R` toggles route membership
(green = on the target route). **Save verified** writes the corrected labels —
this is the clean dataset.

### 4. Export

```bash
uv run python scripts/export_dataset.py                          # YOLO
uv run python scripts/export_dataset.py --coco                   # + COCO
uv run python scripts/export_dataset.py --capture-type own_capture   # provenance filter
```

Only verified annotations export. The train/val split is deterministic per
image, so re-exports never leak val images into train.

### 5. Train

```bash
# (f) smoke test: 1 tiny epoch; generates synthetic data if nothing is exported yet
uv run python scripts/train.py --smoke

# real run (edit configs/train.yaml — epochs, imgsz, device, model)
uv run python scripts/train.py
```

Real results need a reviewed dataset — the scaffold just has to run.

## Tests

```bash
uv run pytest                          # fast suite incl. e2e on placeholder images
CLIMB_RUN_TRAIN_SMOKE=1 uv run pytest tests/test_e2e.py   # + slow training smoke
```

## Layout

```
src/climb/          # library: schema, paths, ingest, prelabel/, review/, export, train
scripts/            # CLI entry points (ingest, prelabel, review_ui, export_dataset, train)
configs/train.yaml  # training config
docs/data_schema.md # THE schema of record
data/               # gitignored — see docs/data_schema.md for the layout
tests/              # pytest suite + e2e smoke on generated placeholder images
```

## Scope note

This repo is Stage 1 of a larger project (climbing-technique coaching app).
Later stages (pose capture, 3D hold lifting, motion planning, RL control) are
deliberately absent — the only concession is that verified annotations keep
stable per-hold IDs, hold types, and route-color groups so a later stage can
consume them.
