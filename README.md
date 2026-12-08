<div align="center">

# Photo-to-3D Studio

**Turn a small set of reference photos into an editable, parametric 3D asset.**

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Blender](https://img.shields.io/badge/Blender-5.2_LTS-E87D0D?logo=blender&logoColor=white)](https://www.blender.org/)
[![CI](https://github.com/Nefelim584/3D_proj/actions/workflows/ci.yml/badge.svg)](https://github.com/Nefelim584/3D_proj/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-6E7781.svg)](LICENSE)

<a href="#overview">Overview</a> |
<a href="#quickstart">Quickstart</a> |
<a href="#architecture">Architecture</a> |
<a href="#cli">CLI</a> |
<a href="#development">Development</a>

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
- Blender 5.2 LTS (CI tests 5.2.5)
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

For `photo-to-3d build`, also set up [Blender's Python dependencies](#development)
and keep `PHOTO3D_BLENDER_PYTHONPATH` set when running the command.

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
| `PHOTO3D_BLENDER_PYTHONPATH` | Site-packages built for Blender's bundled Python, used only by the photo Blender runner |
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

### Text → 3D with a local model

With Ollama running, pull the default planner model and ask for a plan:

```bash
ollama pull qwen2.5:3b
shapeforge generative "A dining table 1.2m wide, 70cm deep and 75cm tall" \
  --plan-only -o out/table-plan
```

For a local OpenAI-compatible runtime, pass its endpoint and model ID:
`--provider llamacpp --base-url http://127.0.0.1:8080/v1 --model <model-id>`.
`--provider local` also accepts `--base-url`. No cloud key is needed.

`--plan-only` validates the plan and instantiates the families without Blender.
Omit it to lay out the scene and export `.blend`, `.glb` and a preview. Use
`--area 5x4m` and a JSON `--constraints` file for requirements that must hold.
For example, `{"counts":{"table":1,"chair":4},"params":{"table":{"width":"1.2m","depth":"70cm"}}}`
requires one table and four chairs with the specified table dimensions. Describe
how to place the chairs in the prompt. `constraints.nodes` supplies a complete
explicit plan instead of using a model.

The output directory contains `generative_report.json` with the planning mode,
provider and model, input constraints, validated plan, and any repair or failure
reasons. An unavailable model does not trigger a fallback. To select the
keyword baseline explicitly, use `--deterministic --deterministic-reason "comparison"`.

## Development

CI runs Ruff, mypy, regular tests, and Blender integration in separate jobs.
Run the same checks locally with dependencies from `uv.lock`:

```bash
uv run --locked --python 3.12 ruff check src tests
uv run --locked --python 3.12 mypy src/photo_to_3d src/shapeforge
uv run --locked --python 3.12 pytest -q -m 'not blender'
```

The regular test job enforces the 70% coverage gate. The integration job uses
Blender 5.2.5 LTS; install it locally and put `blender` on `PATH` or set
`SHAPEFORGE_BLENDER` to its executable to reproduce the integration check.

Blender 5.2 uses Python 3.13. Install the same locked runtime dependencies
for that interpreter in a separate environment before running integration tests:

```bash
blender_env=$(mktemp -d)
UV_PROJECT_ENVIRONMENT="$blender_env" uv sync --locked --python 3.13 --no-dev --no-install-project
blender_site=$("$blender_env/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
PHOTO3D_BLENDER_PYTHONPATH="$blender_site" uv run --locked --python 3.12 pytest -q -m blender --no-cov -rs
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

Active work is tracked in [`TODO.md`](TODO.md); deferred items live in
[`backlog.md`](backlog.md).

---

## License

Copyright (c) 2026 Nefelim584.

Distributed under the [Apache License 2.0](LICENSE).