<div align="center">

# ShapeForge & Photo-to-3D Studio

**Generate editable, measurement-driven 3D assets and scenes from text, code, or reference photos.**

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Blender](https://img.shields.io/badge/Blender-5.2_LTS-E87D0D?logo=blender&logoColor=white)](https://www.blender.org/)
[![CI](https://github.com/Nefelim584/3D_proj/actions/workflows/ci.yml/badge.svg)](https://github.com/Nefelim584/3D_proj/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-6E7781.svg)](LICENSE)

<a href="#overview">Overview</a> |
<a href="#quickstart">Quickstart</a> |
<a href="#documentation">Documentation</a> |
<a href="#development">Development</a>

</div>

## Overview

This repository provides two complementary tools built on a shared deterministic
Blender compilation layer:

- **ShapeForge (`shapeforge`)** — a measurement-driven parametric 3D engine and
  multi-pass Text → 3D assembly pipeline. It decomposes prompts into parts,
  generates validated geometry and procedural/baked PBR materials, solves
  collision-checked joints, and exports editable `.blend`, `.glb`, renders, and
  offline reports.
- **Photo-to-3D Studio (`photo-to-3d`)** — a multi-view photo reconstruction
  pipeline that pairs vision-language analysis with deterministic ShapeForge
  compilation and objective silhouette IoU feedback.

All geometry and scene compilation runs through deterministic local executors
and headless Blender — no LLM-generated Python is executed. Outputs remain
editable in Blender and rebuildable offline without calling a model.

> **Scope:** Designed for constructive, parametric subjects (furniture, props,
> architectural elements, and assemblies). Organic forms, faces, animals, and
> unstructured landscapes are out of scope.

## Highlights

- **Multi-pass Text → 3D assembly (`assembly-*`):** part decomposition,
  grammar-constrained geometry (meshes, procedural ops, and editable v2 recipes
  with curves, revolves, sweeps, lofts, and booleans), PBR materials, joint
  composition, optional visual review, and bounded local repair.
- **Pass control & offline edits:** stop cleanly after `blockout`, `primary`,
  `secondary`, or `micro`, preview costs with `--dry-run`, edit a single
  instance or all copies locally, and rebuild relocated scenes offline without
  an LLM.
- **Photo → 3D reconstruction:** typed parametric families, measured surface
  materials, explicit scale provenance, and per-view silhouette IoU evaluation.
- **Measurement-driven API & Blender add-on:** author scenes directly in Python
  or TOML (`examples/cabin.py`, `examples/living_room.toml`) or interactively
  inside Blender.
- **Local-first & verifiable:** runs against local `llama.cpp` or Ollama (with
  optional OpenAI/Gemini providers), enforces resource budgets and quality
  profiles (`preview`, `standard`, `high`), verifies exported GLB dimensions
  post-write, and publishes autonomous local HTML reports.
- **Optional local browser UI (`shapeforge ui`):** self-contained local web
  interface over `assembly-compose` with live SSE progress, four verification
  verdicts, an offline Three.js `.glb` 3D viewer, and on-demand local LLM
  startup/shutdown per job.

## Architecture

```mermaid
flowchart LR
    T[Text prompt] --> SF[ShapeForge planner &<br/>geometry / material passes]
    P[Reference photos] --> VLM[Vision analyzer &<br/>gatekeeper] --> SF
    C[Python / TOML scene] --> SF
    SF --> B[Headless Blender<br/>& native validators]
    B --> Q[Collision, silhouette &<br/>visual review checks]
    Q -->|Bounded repair| SF
    B --> O[Editable .blend + .glb<br/>+ renders + offline report]
```

## Quickstart

### Requirements

- **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/) (recommended)
- **Blender 5.2 LTS+** on `PATH` (CI tests 5.2.5; set `SHAPEFORGE_BLENDER` or
  `PHOTO3D_BLENDER` if installed outside `PATH`)
- For LLM/VLM workflows: a local `llama.cpp` server / Ollama, or an OpenAI /
  Gemini API key

### Install

```bash
git clone https://github.com/Nefelim584/3D_proj.git
cd 3D_proj

uv sync --locked --python 3.12
```

Or with `pip`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 1. Build a parametric scene (no LLM required)

```bash
uv run shapeforge build examples/living_room.toml -o out/living_room.blend \
  --glb out/living_room.glb --render out/living_room.png
```

Or from Python:

```python
from shapeforge import Scene
from shapeforge.structures import Table

scene = Scene(name="Example")
scene.add(Table(width="1.2m", depth="0.7m", height="0.75m"))
```

### 2. Text → 3D assembly and offline rebuild

Using the local `llama.cpp` launcher (`make a4`) or an existing OpenAI-compatible
endpoint:

```bash
uv run shapeforge assembly-compose "oak writing desk" \
  --provider llamacpp --base-url http://127.0.0.1:8080/v1 --model <model-id> \
  --quality preview -o out/desk
```

Rebuild or edit an exported scene completely offline (zero model calls):

```bash
uv run shapeforge assembly-rebuild \
  out/desk/accepted/<attempt-id>/assembly_scene.json \
  --mode snapshot --verify-round-trip -o out/desk-rebuilt
```

### 3. Optional local browser UI

Install the optional `ui` extra (`fastapi` + `uvicorn`) and start the local
loopback interface:

```bash
uv sync --locked --python 3.12 --extra ui
make ui            # serves http://127.0.0.1:7860
# or: uv run --extra ui shapeforge ui --open
```

The UI does not leave a local LLM running in the background: it starts `llm` /
`llama-server` on demand for each generation and terminates both LLM and Blender
subprocesses automatically on completion, error, or cancellation. See
[Local Browser UI](docs/USER_GUIDE.md#local-browser-ui) for CLI options,
external provider mode, and security details.

### 4. Reconstruct from photos

Check your environment first (note: `photo-to-3d build` also requires Blender's
Python site-packages configured via `PHOTO3D_BLENDER_PYTHONPATH` — see the
[Technical User Guide](docs/USER_GUIDE.md#installation-and-environment)):

```bash
uv run photo-to-3d doctor
uv run photo-to-3d build photos/front.jpg photos/side.jpg \
  --prompt "mid-century wooden coffee table" --enable-critic
```

## Documentation

All detailed user-facing technical documentation lives in
[`docs/USER_GUIDE.md`](docs/USER_GUIDE.md):

| Topic | Section |
| --- | --- |
| Installation, Blender Python deps & environment variables | [Installation & Environment](docs/USER_GUIDE.md#installation-and-environment) |
| Local `make` targets, Langfuse tracing & assembly stages A1–A4 | [Text-to-3D Assembly Pipeline](docs/USER_GUIDE.md#text-to-3d-assembly-pipeline) |
| Optional browser UI (`shapeforge ui`, `make ui`, offline 3D viewer & on-demand LLM) | [Local Browser UI](docs/USER_GUIDE.md#local-browser-ui) |
| `--stop-after`, `--dry-run`, targeted edits, rebuild modes & exit codes | [Pass Control, Edits & Rebuild](docs/USER_GUIDE.md#pass-control-targeted-edits-and-offline-rebuild) |
| Recipe v2 geometry, curves, revolves, sweeps, lofts & booleans | [Geometry Authoring & Recipe v2](docs/USER_GUIDE.md#geometry-authoring-and-recipe-v2) |
| `--brief`, `--requirements`, quality profiles & resource budgets | [Briefs, Requirements & Profiles](docs/USER_GUIDE.md#design-briefs-requirements-and-quality-profiles) |
| Parametric `generative`/`rebuild`, texture library & export limits | [Parametric Scenes & Textures](docs/USER_GUIDE.md#parametric-scenes-and-texture-library) |
| `photo-to-3d` CLI flags, pipeline stages & session layout | [Photo-to-3D Studio](docs/USER_GUIDE.md#photo-to-3d-studio) |
| Corpus benchmarks & local workstation hardware limits | [Benchmarks & Hardware](docs/USER_GUIDE.md#benchmarks-and-hardware-calibration) |
| Full CI & Blender integration test commands | [Development & Blender Tests](docs/USER_GUIDE.md#development-and-blender-tests) |

## Development

Run linting, static typing, and unit tests locally against the lockfile:

```bash
uv run --locked --python 3.12 ruff check src tests
uv run --locked --python 3.12 mypy src/photo_to_3d src/shapeforge
uv run --locked --python 3.12 pytest -q -m 'not blender'
```

See [Development & Blender Tests](docs/USER_GUIDE.md#development-and-blender-tests)
for reproducing the Blender 5.2 LTS integration job locally.

## License & Assets

Copyright (c) 2026 Nefelim584. Licensed under the [Apache License 2.0](LICENSE).

Bundled 2K wood PBR maps (`oak_veneer_01`) are
[Oak Veneer 01](https://polyhaven.com/a/oak_veneer_01) by Jenelle van Heerden /
Poly Haven ([CC0](https://polyhaven.com/license)).

Vendored offline 3D viewer modules (`src/shapeforge/ui/static/vendor/three/`)
are unmodified ESM files from [Three.js](https://threejs.org/) `0.172.0`
([MIT License](src/shapeforge/ui/static/vendor/three/LICENSE.txt)).
