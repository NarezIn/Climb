# Climb

Tools for a bouldering-technique coaching app. Long-term goal: photograph a
boulder problem and see a stick figure with *your* body proportions climb it
with correct technique, so beginners can see where their limbs should go.

The repo is a [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/)
monorepo — one venv, one lockfile, four members:

```
packages/core/      climb-core     domain types: Hold, Route, BodyModel, Pose, Beta + the HoldSource seam
packages/data/      climb-data     Stage 1: photo ingest, VLM pre-labeling, review UI, dataset export
packages/planner/   climb-planner  Stage 2: deterministic 2D beta planner (IK + A* search + technique labels)
apps/web/           climb-web      web MVP: click holds, enter body stats, watch the beta animate
docs/               data_schema.md — the Stage 1 schema of record
data/               gitignored — images, annotations, exports, web uploads
```

Dependency direction is one-way: `core ← planner ← web`, `core ← data`. The
planner never imports the dataset pipeline; it receives holds through the
`HoldSource` interface in `climb.core`, so today's hand-clicked holds and a
future trained detector are interchangeable.

## Setup (Windows / Git Bash)

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 (uv will fetch it if
missing; the version is pinned in `.python-version`).

```bash
# create the venv and install every workspace member from uv.lock
uv sync

# optional: activate the venv (uv run does this implicitly)
source .venv/Scripts/activate      # Windows venvs use Scripts/, not bin/

# API key for VLM pre-labeling
cp .env.example .env               # then put your ANTHROPIC_API_KEY in .env
```

`.env` is gitignored — never commit keys.

Detector pre-labeling and detector training need ultralytics/torch (~2 GB),
which is kept out of the default sync:

```bash
uv sync --extra detect
```

## Tests

```bash
uv run pytest                                   # whole workspace
uv run pytest packages/planner                  # one member
CLIMB_RUN_TRAIN_SMOKE=1 uv run pytest packages/data/tests/test_e2e.py   # + slow training smoke (needs --extra detect)
```

---

# Stage 1 — hold-detection dataset pipeline (`packages/data`)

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

### 1. Ingest raw photos

Drop photos into a folder (e.g. `data/raw/my-gym/`), then:

```bash
# provenance is REQUIRED; gym/angle/color/grade are optional
uv run python packages/data/scripts/ingest.py data/raw/my-gym \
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
# VLM proposals via the Anthropic API (default: claude-opus-4-8;
# set CLIMB_VLM_MODEL in .env to change)
uv run python packages/data/scripts/prelabel.py

# or: a pretrained hold detector (needs uv sync --extra detect)
uv run python packages/data/scripts/prelabel.py --source detector --weights weights/holds.pt
```

Both write `status="proposed"` annotations. **These boxes are rough** — VLM
localization especially is approximate by nature. They exist to save you time
in the next step, nothing more. (A Segment Anything proposal source is stubbed
for later: `climb.data.prelabel.propose_with_sam`.)

### 3. Review & correct (the real dataset)

```bash
uv run python packages/data/scripts/review_ui.py        # open http://127.0.0.1:8000
```

Per image: drag on empty space to add a box, drag boxes/corners to move/resize,
`Del` deletes, keys `1`–`6` set the hold type, `R` toggles route membership
(green = on the target route). **Save verified** writes the corrected labels —
this is the clean dataset.

### 4. Export

```bash
uv run python packages/data/scripts/export_dataset.py                        # YOLO
uv run python packages/data/scripts/export_dataset.py --coco                 # + COCO
uv run python packages/data/scripts/export_dataset.py --capture-type own_capture   # provenance filter
```

Only verified annotations export. The train/val split is deterministic per
image, so re-exports never leak val images into train.

### 5. Train

```bash
uv sync --extra detect      # once: installs ultralytics/torch

# smoke test: 1 tiny epoch; generates synthetic data if nothing is exported yet
uv run python packages/data/scripts/train.py --smoke

# real run (edit packages/data/configs/train.yaml — epochs, imgsz, device, model)
uv run python packages/data/scripts/train.py
```

Real results need a reviewed dataset — the scaffold just has to run.

## Scope note

Stage 1 produces the dataset; Stage 2 (`packages/planner`, `apps/web`) plans
betas from hand-placed holds. The two meet at `HoldSource`: when a detector is
eventually trained on the Stage 1 dataset, it drops in behind that interface
without the planner changing. 3D lifting, pose capture, physics and RL control
remain deliberately absent.
