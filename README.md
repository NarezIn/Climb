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

## Deployable boundaries

One venv and one lockfile for development, but each deployable can be
resolved to its own dependency set, so it can be containerized and shipped
without dragging the rest of the monorepo along:

```bash
# the web app: fastapi/uvicorn/pillow/pydantic only — no anthropic, no torch
uv export --package climb-web --no-dev --no-emit-workspace > requirements-web.txt

# the training path: adds ultralytics/torch/opencv
uv export --package climb-data --extra detect --no-dev --no-emit-workspace > requirements-train.txt

# the data pipeline without training: anthropic + the review UI, no torch
uv export --package climb-data --no-dev --no-emit-workspace > requirements-data.txt
```

As of this writing that is 16 third-party packages for `climb-web`, 24 for
`climb-data`, and 5 for `climb-planner` — the planner needs nothing but
pydantic. In a container, install the exported requirements, then the
workspace members themselves from source:

```dockerfile
RUN uv pip install --no-deps -r requirements-web.txt
COPY packages/core packages/planner apps/web ./
RUN uv pip install --no-deps ./packages/core ./packages/planner ./apps/web
```

`uv sync --package climb-web --frozen` does the same job in one step when the
whole repo is present.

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

---

# Stage 2 — beta planner and web MVP (`packages/planner`, `apps/web`)

Upload a photo of a boulder problem, click the holds, enter your body stats,
and watch a stick figure with your proportions climb it.

```bash
uv run python apps/web/scripts/serve.py       # open http://127.0.0.1:8100
```

**Restart the server after changing any Python.** `index.html` is read from
disk per request, so page edits show up on a browser refresh — but the Python
is loaded once, at startup. A server left running across a code change serves
the new page from old code, which surfaces as the API rejecting something the
page just offered you. (There is no `--reload` flag on purpose: uvicorn's
StatReload logs "Reloading…" on Windows without respawning the worker, so it
keeps serving stale code while looking like it reloaded.)

For a container, the ASGI entry point is
`climb.web.app:create_default_app --factory`, with `CLIMB_WEB_DATA_ROOT`
pointing at the upload directory.

In the page, in order:

1. **Photo** — pick a route photo. It is normalized and stored under
   `data/web/uploads/` by content hash.
2. **Holds** — click the image to place each hold; click a hold to select it.
   `1`–`7` set the type, `S` marks a start hold (one or two), `F` marks the
   finish, `Del` removes one.

   Type `7` is **foothold**, and it is the one type that changes what the
   planner may do: feet can use it, hands cannot. Every other type can be
   both, because most holds can be — you can stand on a jug. Mark the chips
   too small to grab as footholds, or the planner will cheerfully hang the
   climber off one. Start and finish holds cannot be foot-only, since the
   hands have to use them.
3. **Scale** — press *Drag a line*, drag across something whose real length
   you know (a floor-to-mark distance, a standard 40 cm mat, your own height
   against the wall), and type that length in centimetres. This is what ties
   your body measurements to the photo's pixels; nothing can be planned
   without it.
4. **Body** — height, ape index (span minus height), optionally leg length,
   and a flexibility slider that governs how high a foot can go and how far
   the torso can lean. Wall angle: 0 vertical, positive overhanging.
5. **Generate** — a couple of seconds of search, then play the sequence, step
   through it a move at a time, or click any move in the list to jump to it.
   Each move carries its technique label and the reason that label was chosen.
   The beta ends the way a boulder problem actually ends: both hands matched
   on the finish hold, not one hand touching it.

## How the planner works

```
BodyModel (cm)  ─┐
                 ├─▶ two-link IK per limb (law of cosines)
Route (px) ──────┘        │
                          ▼
                   torso placement: where can the body be so all four
                   limbs reach at once? (feasible box → grid → refine)
                          │
                          ▼
                   A* over "which hold is each limb on", one limb moving
                   at a time, pruning unreachable / crossed / unbalanced
                          │
                          ▼
                   technique labels per move ──▶ Beta (poses + moves)
```

**Kinematic only, by design.** The planner checks whether a body of your
proportions can *reach* a set of holds, and applies crude plausibility rules
(limbs not implausibly crossed, feet within your flexibility, centre of mass
not far outside the contacts). It does not model forces, friction or grip, and
a 2D model cannot know which way a hold faces. Elbows and knees are drawn on
the side the [documented branch rule](packages/planner/src/climb/planner/ik.py)
picks — in a frontal 2D view a bent knee can only splay sideways, where a real
one would point out of the image plane. Betas are suggestions to try; the app
says so on every screen.

When no beta exists, the planner says why — an unreachable finish, no workable
starting stance, or the search limit — and never returns an invented sequence.

### Smearing

The planner cannot decide to smear. A foot only ever goes on a hold, and
smearing is a friction judgement, which needs the physics this model does not
have. The workaround is manual and deliberate: place a **foothold** on the
blank wall where you know you can smear. That is you telling the planner "a
foot can go here", which is exactly the information it is missing. It will
then plan through that point like any other foothold — but whether the smear
actually holds is still your call, not the model's.

## Where the detector will plug in

`climb.core.hold_source.HoldSource` is the single seam between "where holds
come from" and everything downstream. Today `ManualHoldSource` returns what you
clicked. A detector trained on the Stage 1 dataset implements the same protocol,
and `apps/web/src/climb/web/app.py` changes by one line.

## Scope note

3D lifting, depth estimation, pose capture, physics simulation, RL control and
iOS are all deliberately absent.
