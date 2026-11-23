<div align="center">

# 🧊 AI Photo-to-3D Studio

**Autonomous agentic pipeline reconstructing clean, parametric 3D assets from casual photos.**

[![Python](https://img.shields.io/badge/Python-3.12%2B-blue?logo=python&logoColor=white)](https://python.org)
[![Blender](https://img.shields.io/badge/Blender-4.0%2B-orange?logo=blender&logoColor=white)](https://blender.org)
[![Tests](https://img.shields.io/badge/Tests-260%20Passed%2C%201%20Skipped-brightgreen?logo=pytest&logoColor=white)](#testing)
[![Architecture](https://img.shields.io/badge/Engine-CPU--First%20Headless-lightgrey)](#key-advantages)
[![License](https://img.shields.io/badge/License-Apache%202.0-purple.svg)](LICENSE)

<p align="center">
  <a href="#-quickstart">Quickstart</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-cli-usage">CLI Reference</a> •
  <a href="#-interactive-inspection-report">Interactive Report</a> •
  <a href="#-key-advantages">Why Procedural 3D?</a>
</p>

---

</div>

## 💡 Overview

**AI Photo-to-3D Studio** converts 2–4 casual smartphone snapshots into clean, production-ready `.glb` and `.blend` 3D assets.

Geometry from uncalibrated photos is stored as normalized proportions. Metric dimensions are emitted only when a user reference, EXIF estimate, family parameters, or labelled category prior supplies a scale; otherwise the manifest reports `proportion_only`.

Unlike 3D diffusion or NeRF models that produce heavy, uneditable, non-manifold point clouds requiring high-end GPUs, this studio operates on an **Agentic Procedural Paradigm**:
1. Multimodal AI decomposes objects into semantic components and dimensions; material colors and finish statistics are measured from the source pixels.
2. A deterministic compiler translates the structured decomposition into an internal **Geometric DSL** script.
3. A headless Blender engine executes geometry generation, automated camera auto-framing, studio lighting, and multi-view rendering with a CPU-first path.
4. An iterative **Visual Critic** evaluates rendered views against the source photos to self-correct proportions and fine-tune materials.

```mermaid
flowchart LR
    Photos["📸 Input Photos"] --> Gatekeeper["🛡️ Gatekeeper Agent"]
    Gatekeeper --> Analyzer["📐 Vision Analyzer"]
    Analyzer --> Compiler["🧩 Deterministic Compiler (DSL)"]
    Compiler --> Sandbox["⚙️ Blender Execution (CPU)"]
    Sandbox --> Critic["🔍 Visual Critic Agent"]
    Critic -- "Structured Refinement (score < 0.85)" --> Compiler
    Critic -- "Approved" --> Output["📦 GLB + BLEND + HTML Report"]
```

---

## ⚡ Key Advantages

| Metric | Traditional 3D Diffusion / NeRF | AI Photo-to-3D Studio |
| :--- | :--- | :--- |
| **Mesh Topology** | Noisy, non-manifold, dense voxel meshes | **Clean, lightweight parametric CAD primitives** |
| **File Footprint** | 50 MB – 500 MB | **50 KB – 500 KB (.glb)** |
| **Compute Profile** | 16 GB – 48 GB VRAM GPU clusters | **Standard CPU (Zero GPU required)** |
| **Editability** | Frozen, triangular soup (nearly impossible to edit) | **Parametric components editable through ShapeForge / Blender hierarchy** |
| **Geometry Safety** | Glitches, self-intersections, inverted normals | **Auto-clamped bevels, automated CSG cutter lifecycles** |
| **Metric Scale** | Often unavailable or implicit | **Explicit scale source in the manifest; proportion-only fallback when uncalibrated** |
| **Image Evaluation** | Often optimized perceptually or implicitly | **Per-view CPU silhouette IoU plus categorical visual feedback** |
| **Model Portability** | Custom neural runtimes or heavy textures | **Universal `.glb` / `.gltf` with PBR materials** |

---

## 🚀 Quickstart

### 1. Prerequisites & Installation

- **Python 3.12+**
- **Blender 4.0+** (accessible in system `PATH` or `/Applications/Blender.app`)
- Local LLM via [Ollama](https://ollama.com) (`qwen2-vl`, `qwen2.5-coder`) **or** Cloud API keys (`OPENAI_API_KEY`, `GEMINI_API_KEY`)

```bash
# Clone repository
git clone https://github.com/Nefelim584/3D_proj.git
cd 3Dmodelling

# Install dependencies in virtual environment
python -m venv .venv
source .venv/bin/activate
pip install -e .
pip install --group dev
```

### 2. Verify Your Environment

Check Blender detection, local AI gateway connectivity, and storage permissions with a single command:

```bash
photo-to-3d doctor
```

```text
============================================================
             Photo-to-3D Studio Doctor Diagnostic          
============================================================
-- Runtime --
  [✓] Python Runtime: Python 3.12 on Darwin (arm64)
-- Dependencies --
  [✓] Core Dependencies: All required packages available (pydantic, pillow, httpx)
-- Engines --
  [✓] Blender 3D Engine: Headless Blender detected (v5.2.0)
-- AI Models --
  [✓] Local Ollama Gateway: Ollama server reachable (v0.5.1)
-- Storage --
  [✓] Storage Access: Storage directory writable: /out/sessions
------------------------------------------------------------
OVERALL STATUS: READY
```

### Supported environment variables

| Variable | Purpose |
|---|---|
| `PHOTO3D_MODEL_PROVIDER` | `local`/`ollama`, `openai`, `gemini`, or `mock` |
| `PHOTO3D_API_KEY` | Explicit API key override for the selected cloud provider |
| `OPENAI_API_KEY` / `GEMINI_API_KEY` | Provider-specific cloud credentials |
| `PHOTO3D_BASE_URL` | OpenAI-compatible or local gateway base URL |
| `PHOTO3D_VISION_MODEL` / `PHOTO3D_CODER_MODEL` | Requested model identifiers |
| `OLLAMA_HOST` | Ollama server used by the doctor and local gateway |
| `PHOTO3D_BLENDER` / `SHAPEFORGE_BLENDER` / `BLENDER_PATH` | Blender executable override |
| `PHOTO3D_STORAGE_DIR` | Session output directory |

`photo-to-3d doctor` checks the provider selected by `PHOTO3D_MODEL_PROVIDER`,
including credentials and gateway/model availability; it does not treat an
unselected provider's key as pipeline readiness.

### 3. Reconstruct a 3D Model

```bash
# Reconstruct from casual snapshots
photo-to-3d build photos/front.jpg photos/side.jpg \
  --prompt "mid-century wooden coffee table" \
  --enable-critic
```

---

## 🛠️ CLI Reference

### `photo-to-3d build`
Executes the full reconstruction pipeline.

```bash
photo-to-3d build <image_paths...> [options]
```

| Flag | Description | Default |
| :--- | :--- | :--- |
| `-o, --output-dir` | Target directory for session artifacts | `out/sessions/<session_id>` |
| `-p, --prompt` | Textual hint describing the object category and details | `None` |
| `--engine` | Headless render engine: `WORKBENCH`, `EEVEE`, `CYCLES` | `WORKBENCH` |
| `--provider` | AI Model Provider: `local`, `ollama`, `openai`, `gemini` | `local` |
| `--vision-model` | Multimodal Vision model identifier | `qwen2-vl:7b` |
| `--coder-model` | Code generation model identifier | `qwen2.5-coder:7b` |
| `--enable-critic` | Activate Visual Critic comparison and iterative refinement | `False` |
| `--no-report` | Skip generating the interactive HTML inspection report | `False` |
| `--json` | Output machine-readable JSON payload to stdout | `False` |

### `photo-to-3d inspect`
Inspects an existing generation session and opens its diagnostic report.

```bash
# Display summary in terminal
photo-to-3d inspect out/sessions/session_abc123

# Launch interactive 3D report in your default browser
photo-to-3d inspect out/sessions/session_abc123 --open
```

### `photo-to-3d doctor`
Audits runtime dependencies, Blender availability, and AI API endpoints.

```bash
photo-to-3d doctor [--json]
```

---

## 🔍 Interactive Inspection Report

Every build session automatically generates an interactive HTML dashboard (`report.html`).
The report embeds session assets using relative paths, but the 3D viewer runtime is
loaded from Google's CDN, so offline or restrictive `file://` environments may
show the report without an interactive model viewer.

- **Interactive 3D Viewer:** Orbit, pan, and zoom the generated `.glb` asset directly in the browser via `<model-viewer>`.
- **Render Gallery:** Multi-angle canonical projections (Front, Right, Top, Isometric) and 360° turntable animations.
- **Visual Critic Inspection:** Side-by-side comparisons `[ Photo | 3D Render ]` alongside component-level evaluation scores.
- **Source Breakdown:** Normalized photos, silhouette masks, IoU metrics, scale evidence, stage timings, and generated ShapeForge scripts.

---

## 🏛️ Autonomous Agent Architecture

The studio combines three model-driven stages with deterministic compilation and execution:

ShapeForge is the canonical scene-construction package. Its Blender add-on remains
supported for measurement-driven authoring; `photo_to_3d.dsl` is now a compatibility
import surface for existing integrations and generated scenes.

1. **🛡️ Gatekeeper Agent (`GatekeeperStage`)**  
   Pre-generation suitability filter. Checks whether the subject is compatible with a supported parametric family and detects unsupported organic/fluid geometries (e.g. human faces, animals). Viewpoint limitations are reported as actionable advisories for fitting.

2. **📐 Vision Analyzer Agent (`AnalyzerStage`)**  
   Spatial reasoning model. First classifies the subject into a supported typed family (table, chair, shelf, architectural elements, and more), then fills that family's generated parameter schema. Unsupported categories use the explicit generic primitive fallback with lower confidence.

3. **🧩 Deterministic Compiler (`CoderStage`)**
   Validates family constraints, repairs bounded parameter violations, and translates the resulting decomposition into a fixed Python template powered by ShapeForge's canonical `SceneBuilder` boundary. No LLM-generated Python is executed. The legacy `photo_to_3d.dsl` import remains a compatibility shim during migration.

4. **⚙️ Blender Execution (`SandboxStage`)**
   Executes the deterministic script once in a temporary attempt directory and reports Blender failures explicitly; identical scripts are not retried through an LLM repair loop.

   This subprocess boundary is for timeout control and artifact isolation only,
   not a security sandbox. The executed script is fixed application-generated
   compiler output; untrusted user-authored Python is not accepted as input.

5. **🔍 Visual Critic Agent (`CriticStage`)**  
   Performs closed-loop quality control. Pairs rendered camera projections with matching source photos, computes objective silhouette IoU per view, uses the VLM for categorical observations, and executes a targeted single-turn refinement pass when needed.

---

## 🧪 Testing

The codebase maintains rigorous unit and end-to-end integration coverage across all pipeline stages:

```bash
# Run all photo-to-3d tests
pytest tests/test_photo_to_3d/

# Run specific stage test suites
pytest tests/test_photo_to_3d/test_e2e_pipeline.py -v   # Full E2E Orchestrator
pytest tests/test_photo_to_3d/test_critic.py -v         # Visual Critic & Refinement
pytest tests/test_photo_to_3d/test_silhouette.py -v     # Objective silhouette IoU benchmark
pytest tests/test_photo_to_3d/test_cli.py -v            # CLI & HTML Report Generator
```

---

## 📄 License

Distributed under the [Apache License 2.0](LICENSE).
