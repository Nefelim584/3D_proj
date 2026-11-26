<div align="center">

# Photo-to-3D Studio

**Turn a small set of reference photos into an editable, parametric 3D asset.**

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Blender](https://img.shields.io/badge/Blender-4.0%2B-E87D0D?logo=blender&logoColor=white)](https://www.blender.org/)
[![CI](https://github.com/Nefelim584/3D_proj/actions/workflows/ci.yml/badge.svg)](https://github.com/Nefelim584/3D_proj/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-6E7781.svg)](LICENSE)

<a href="#overview">Overview</a> |
<a href="#quickstart">Quickstart</a> |
<a href="#architecture">Architecture</a> |
<a href="#cli">CLI</a> |
<a href="#development">Development</a> |
<a href="#roadmap">Roadmap</a>

</div>

## Overview

Photo-to-3D Studio reconstructs rigid, furniture-like and architectural subjects
from casual multi-view photographs. It combines vision-language analysis with a
deterministic compiler and headless Blender execution.

The result is a clean `.glb` asset, a `.blend` scene, rendered preview views,
and a session manifest containing diagnostics, scale provenance, material
validation, and objective silhouette metrics.

> **Scope:** The system is designed for constructive, parametric subjects.
> Organic forms, faces, animals, cloth, and unstructured landscapes are
> rejected or reported as unsupported.

## Highlights

- **Typed parametric families** for tables, chairs, shelves, walls, rooms,
  stairs, roofs, houses, and related subjects.
- **Deterministic compilation:** the model produces structured data; only a
  fixed application template is executed.
- **Objective image evaluation:** CPU silhouette segmentation and per-view
  silhouette IoU complement categorical visual feedback.
- **Measured materials:** dominant colors and surface statistics are sampled
  from source image regions where possible.
- **Explicit scale semantics:** outputs distinguish metric scale from
  proportion-only reconstruction.
- **Editable output:** generated components remain editable through ShapeForge
  and Blender rather than being a frozen neural mesh.

## Architecture

```mermaid
flowchart LR
    A[Reference photos] --> B[Preprocessing]
    B --> C[Gatekeeper]
    C --> D[Family analyzer]
    D --> E[Deterministic compiler]
    E --> F[Blender execution]
    F --> G[Silhouette critic]
    G -->|Objective refinement| E
    F --> H[GLB + BLEND + report]
```

### Pipeline stages

1. **Preprocessing** normalizes images, creates contact sheets, estimates
   subject bounds, and writes CPU silhouette masks.
2. **Gatekeeper** checks whether the subject is suitable for a supported
   parametric family. Missing viewpoints are reported as recommendations rather
   than treated as an automatic rejection.
3. **Analyzer** selects a family and fills its typed parameter schema. A
   constrained primitive representation remains available as an explicit,
   lower-confidence fallback.
4. **Compiler** validates and repairs structured parameters, then emits a
   fixed ShapeForge scene-building script. No LLM-generated Python is executed.
5. **Blender execution** runs the deterministic script once, writes `.glb`,
   `.blend`, renders, and structured result data.
6. **Critic** pairs source photos with matching renders, computes silhouette IoU,
   obtains categorical observations, and can apply one bounded refinement pass.

ShapeForge is the canonical scene-construction layer. The historical
`photo_to_3d.dsl` import path remains available as a compatibility wrapper.

## Quickstart

### Requirements

- Python 3.12 or newer
- Blender 4.0 or newer
- Ollama with the configured local models, or an OpenAI/Gemini API key

### Install

```bash
git clone https://github.com/Nefelim584/3D_proj.git
cd 3D_proj

python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Install development dependencies when working on the project:

```bash
pip install pytest pytest-cov
```

### Run a reconstruction

```bash
photo-to-3d build photos/front.jpg photos/side.jpg \
  --prompt "mid-century wooden coffee table" \
  --enable-critic
```

The command writes a session directory under `out/sessions/` unless
`--output-dir` is supplied.

### Check the environment

```bash
photo-to-3d doctor
```

The doctor checks the selected provider, credentials, vision-model
availability, Blender, dependencies, and storage access.

Only the vision model is ever requested. Scene scripts are produced by the
deterministic compiler, so no coder model is used; `PHOTO3D_CODER_MODEL` and
`--coder-model` remain accepted for backward compatibility but are ignored.

## Configuration

The pipeline uses the following environment variables:

| Variable | Description |
| --- | --- |
| `PHOTO3D_MODEL_PROVIDER` | `local`, `ollama`, `openai`, `gemini`, or `mock` |
| `PHOTO3D_API_KEY` | Explicit API-key override for the selected cloud provider |
| `OPENAI_API_KEY` | OpenAI credential when the provider is `openai` |
| `GEMINI_API_KEY` | Gemini credential when the provider is `gemini` |
| `PHOTO3D_BASE_URL` | Custom OpenAI-compatible or local gateway URL |
| `PHOTO3D_VISION_MODEL` | Vision model identifier; required for `openai` and `gemini` |
| `PHOTO3D_CODER_MODEL` | Deprecated and ignored; compilation is deterministic |
| `OLLAMA_HOST` | Ollama server URL used by local operation and diagnostics |
| `PHOTO3D_BLENDER` | Preferred Blender executable path |
| `SHAPEFORGE_BLENDER` | Alternate Blender executable path |
| `BLENDER_PATH` | Legacy Blender executable path |
| `PHOTO3D_STORAGE_DIR` | Default session output directory |

`PHOTO3D_API_KEY` takes precedence over provider-specific cloud keys.

The default vision model is an Ollama tag, so `openai` and `gemini` require an
explicit model identifier via `PHOTO3D_VISION_MODEL` or `--vision-model`:

```bash
PHOTO3D_MODEL_PROVIDER=openai OPENAI_API_KEY=sk-... \
  photo-to-3d build photos/front.jpg --vision-model gpt-4o
```

## CLI

### Build

```text
photo-to-3d build <images...> [options]
```

Common options:

| Option | Purpose |
| --- | --- |
| `-o, --output-dir PATH` | Session output directory |
| `-p, --prompt TEXT` | Subject or category hint |
| `--provider NAME` | Override the configured model provider |
| `--vision-model NAME` | Override the vision model |
| `--coder-model NAME` | Deprecated and ignored |
| `--engine NAME` | `WORKBENCH`, `EEVEE`, or `CYCLES` |
| `--reference-dimension METERS` | Supply one known physical dimension |
| `--reference-axis AXIS` | `width`, `depth`, or `height` |
| `--enable-critic` | Enable objective critic and refinement |
| `--no-report` | Skip HTML report generation |
| `--json` | Emit a machine-readable result |

### Inspect

```bash
photo-to-3d inspect out/sessions/<session-id>
photo-to-3d inspect out/sessions/<session-id> --open
```

### Doctor

```bash
photo-to-3d doctor
photo-to-3d doctor --json
```

## Session output

A successful session may contain:

```text
session/
├── model.glb
├── scene.blend
├── report.html
├── session_manifest.json
├── inputs/
├── renders/
├── artifacts/
│   ├── critic/
│   ├── silhouettes/
│   └── decomposition.json
└── logs/
```

The manifest records `scale_source`, `silhouette_iou`,
`silhouette_iou_by_view`, stage timings, degradations, and artifact paths.

The HTML report uses relative session assets, but its interactive
`<model-viewer>` runtime is loaded from Google's CDN. Offline or restrictive
`file://` environments may therefore display the report without an interactive
3D viewer.

## ShapeForge

ShapeForge is the measurement-driven scene layer used by the compiler and also
provides a standalone Python API:

```python
from shapeforge import Scene
from shapeforge.structures import Table

scene = Scene(name="Example")
scene.add(Table(width="1.2m", depth="0.7m", height="0.75m"))
```

Its Blender add-on remains in scope for interactive, measurement-driven scene
authoring.

## Development

Run the complete test suite:

```bash
.venv/bin/pytest -q
```

Run focused suites:

```bash
.venv/bin/pytest -q tests/test_photo_to_3d/test_silhouette.py
.venv/bin/pytest -q tests/test_photo_to_3d/test_gatekeeper.py
.venv/bin/pytest -q tests/test_photo_to_3d/test_e2e_pipeline.py
```

Additional checks:

```bash
.venv/bin/python -m compileall -q src/photo_to_3d src/shapeforge
git diff --check
```

## Roadmap

The project evolves in phases, each delivering a complete feature set with tests.

### Phase 0 — Foundation ✅
- Cycles/HDRI rendering (`--engine CYCLES`, `--hdri`, `--samples`, denoiser)
- Text-to-Scene generation via local LLM (`shapeforge generate "prompt"`)
- Few-shot prompting with built-in examples
- TOML validation and Blender integration

### Phase 1 — Procedural Generation Primitives 🔄
*Expand ShapeForge registry with cinematic primitives — no external assets needed*

**Core:** Torus, Pipe, Lathe, Loft, Boolean operations, Bezier curves  
**Nature:** TreeProcedural (multi-layer crown), FoliageCluster, GrassPatch, RockProcedural, TerrainSlab  
**Architecture:** WallSegment, WindowFrame, DoorFrame, StairProcedural, RoofTile, FenceProcedural  
**Materials:** Procedural wood grain, bark, stone, grass with per-instance variation  

### Phase 2 — Asset Import & Management
- `type = "asset"` primitive for GLB/OBJ/FBX import
- Metadata sidecar (`.meta.json`) with dimensions, anchor points, placement constraints
- Asset library management CLI (`scan`, `list`, `info`)

### Phase 3 — Asset Library & RAG
- Curated asset acquisition (Poly Haven, Kenney, AmbientCG)
- Normalization pipeline: GLB, metric scale, centered origin
- ChromaDB vector index with semantic search + MMR diversification
- `shapeforge asset search "rustic wooden table"`

### Phase 4 — Agentic Scene Composition
**Plan → Retrieve → Compose → Validate → Render**

- **Planner:** LLM → structured scene plan (roles, queries, constraints)
- **Retriever:** Semantic search + style filtering + MMR diversification
- **Composer:** Algorithmic layout (Poisson disk, navmesh, constraint solver, anchor snapping)
- **Validator:** Collision detection, bounds checking, style coherence (LLM)
- **Pipeline:** Retry loop with auto-fix, checkpointing, full CLI integration

### Phase 5 — Advanced Features
- Time-of-day HDRI, volumetric fog, god rays
- Cinematic cameras (rule of thirds, multi-angle, animation)
- Compositor pipeline (color grade, bloom, EXR multi-layer)
- USD export, glTF extensions, LOD generation
- Project scaffolding, watch mode, config file

---

## License

Copyright (c) 2026 Nefelim584.

Distributed under the [Apache License 2.0](LICENSE).