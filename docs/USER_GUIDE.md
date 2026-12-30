# ShapeForge & Photo-to-3D Studio — Technical User Guide

This document holds the detailed CLI reference, environment configuration,
editable geometry contracts, offline rebuild workflows, quality/hardware limits,
benchmarks, and test setup moved out of [`README.md`](../README.md).

## Contents

- [Installation and Environment](#installation-and-environment)
- [Text-to-3D Assembly Pipeline](#text-to-3d-assembly-pipeline)
- [Local Browser UI](#local-browser-ui)
- [Pass Control, Targeted Edits and Offline Rebuild](#pass-control-targeted-edits-and-offline-rebuild)
- [Geometry Authoring and Recipe v2](#geometry-authoring-and-recipe-v2)
- [Design Briefs, Requirements and Quality Profiles](#design-briefs-requirements-and-quality-profiles)
- [Parametric Scenes and Texture Library](#parametric-scenes-and-texture-library)
- [Photo-to-3D Studio](#photo-to-3d-studio)
- [Benchmarks and Hardware Calibration](#benchmarks-and-hardware-calibration)
- [Development and Blender Tests](#development-and-blender-tests)

---

## Installation and Environment

### Runtime requirements

- Python 3.12+ (locked dependencies in `uv.lock`)
- Blender 5.2 LTS+ (CI verifies Blender 5.2.5 LTS)
- Local LLM runtime (`llama.cpp` / `llm` launcher or Ollama) or OpenAI/Gemini API key

### Blender Python dependencies (`photo-to-3d build`)

Blender 5.2 bundles Python 3.13. For `photo-to-3d build` and Blender integration
tests, install the locked runtime dependencies into a separate Python 3.13
environment and expose its `site-packages` via `PHOTO3D_BLENDER_PYTHONPATH`:

```bash
blender_env=$(mktemp -d)
UV_PROJECT_ENVIRONMENT="$blender_env" uv sync --locked --python 3.13 --no-dev --no-install-project
export PHOTO3D_BLENDER_PYTHONPATH=$("$blender_env/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
```

### Environment variables

#### Photo-to-3D Studio

| Variable | Description |
| --- | --- |
| `PHOTO3D_MODEL_PROVIDER` | `local`, `ollama`, `openai`, `gemini`, or `mock` |
| `PHOTO3D_API_KEY` | Explicit API-key override for the selected cloud provider (takes precedence over provider-specific keys) |
| `OPENAI_API_KEY` | OpenAI credential when provider is `openai` |
| `GEMINI_API_KEY` | Gemini credential when provider is `gemini` |
| `PHOTO3D_BASE_URL` | Custom OpenAI-compatible or local gateway URL |
| `PHOTO3D_VISION_MODEL` | Vision model identifier (required for `openai` and `gemini`, since the default is an Ollama tag) |
| `PHOTO3D_CODER_MODEL` | Deprecated and ignored; compilation is deterministic |
| `OLLAMA_HOST` | Ollama server URL used by local operation and `photo-to-3d doctor` |
| `PHOTO3D_BLENDER` | Preferred Blender executable path |
| `SHAPEFORGE_BLENDER` | Alternate Blender executable path |
| `BLENDER_PATH` | Legacy Blender executable path |
| `PHOTO3D_BLENDER_PYTHONPATH` | Site-packages built for Blender's bundled Python (used by the photo Blender runner) |
| `PHOTO3D_STORAGE_DIR` | Default session output directory (default: `out/sessions`) |

#### ShapeForge assembly, tracing and assets

| Variable | Description |
| --- | --- |
| `SHAPEFORGE_BLENDER` | Blender executable path (default: autodetected on `PATH`) |
| `SHAPEFORGE_REQUIRE_BLENDER_ISOLATION` | Set to `1` to refuse export without full OS confinement |
| `SHAPEFORGE_TRACE_CONTENT` | Set to `0` on `make *-traced` targets to log allowlisted metadata only (default `1` on loopback tracing targets) |
| `LLAMA_ARG_MMPROJ` | Path to a matching `llama.cpp` vision projector (`.gguf`) for local `--visual-review` |
| `ASSEMBLY_VISUAL_REVIEW` | Set to `1` with `make a4` / `make a4-traced` to enable visual layout review |
| `SHAPEFORGE_ASSET_CATALOG` | Asset catalog index path (default: `assets/.shapeforge_catalog.json`) |
| `SHAPEFORGE_ASSET_LIBRARY` | Asset library directory (default: `assets/library`) |
| `SHAPEFORGE_TEXTURE_INDEX` | Local PBR texture index path (default: `assets/textures/.shapeforge_textures.json`) |

---

## Text-to-3D Assembly Pipeline

The assembly pipeline splits Text → 3D into explicit, verifiable stages (`A1`–`A4`)
with local launchers in `Makefile` (`scripts/t3d.py`) and direct `shapeforge` CLI
commands.

### Local launcher and Langfuse tracing

- `make t3d`, `make a1`, `make a2`, `make a3`, `make a4` start a dedicated local
  single-slot `llama.cpp` server (`llm -s -Q4u`, 30,000-token context, loopback
  only, keyed per run) and stop it automatically on exit.
- Each assembly call may spend up to 15,000 tokens on the reply; the previous
  request is erased from the slot before the next call so calls never share
  window state. When pointing the CLI at a manually started `llama.cpp` server,
  dedicate it to one run and restart it after any uncertain request or failed
  erase. There is no silent cloud fallback.
- For local tracing, start self-hosted Langfuse with `make langfuse-up` (Docker
  Compose required), then use `make t3d-traced` or `make a1-traced`..`make a4-traced`.
  Open `http://127.0.0.1:3000` using the initial login saved in
  `out/langfuse/.env`. Tracing is restricted to loopback endpoints
  (`localhost` / `127.0.0.1` / `::1`) and redacts credentials. Pass
  `SHAPEFORGE_TRACE_CONTENT=0` to emit allowlisted metadata only. Plain `make a4`
  and `make t3d` do not load tracing credentials.

### Stage commands (A1–A4)

1. **A1 — Plan (`make a1` / `shapeforge assembly-plan`)**

   ```bash
   shapeforge assembly-plan "A hand bell with a wooden handle, 16 cm tall" \
     --provider llamacpp --base-url http://127.0.0.1:8080/v1 --model <model-id> \
     -o out/bell-plan
   ```

   Writes `assembly_plan.json` (unique parts, instances, physical joints and
   anchors; dependency direction derived from the root) and `assembly_report.json`
   (dynamic DAG, briefs, trace ID). Does not start Blender or allocate meshes.

2. **A2 — Part geometry (`make a2` / `shapeforge assembly-geometry`)**

   Generates geometry per unique design (direct mesh, procedural operation list,
   or editable `recipe` v2). With `llamacpp`, calls are JSON-Schema
   grammar-constrained using the same budget constants; topology checks
   (self-intersections, winding, open meshes, anchor contact) are enforced
   locally and invalid fragments retry independently.

   Writes `assembly_geometry.json` and an inspection-only `parts.blend` (parts
   laid out separately, not assembled). Use `--no-blender` for JSON only.

3. **A3 — Part materials (`make a3` / `shapeforge assembly-materials`)**

   Each completed geometry step unlocks a separate material call using that
   design's surface brief (sRGB colors, roughness, metallic, optional noise,
   directional bands, or weave in local meters). Invalid materials retry without
   regenerating geometry.

   Writes `assembly_materials.json`, `parts.blend` (editable shader nodes), and
   `parts.glb` (baked color/roughness/normal maps for patterned materials;
   constant PBR values for uniform materials).

4. **A4 — Compose & export (`make a4` / `shapeforge assembly-compose`)**

   Chooses signed joint rolls (right-hand rule around outward child anchor
   normal), verifies opposing anchor normals, rejects positive-volume mesh
   intersections via an isolated native collision worker (allowing contact and
   overlapping bounding boxes), grounds the assembly, and exports
   `assembly_scene.json`, `assembly.blend`, `assembly.glb`, and
   `assembly_render.png`.

   After writing `assembly.glb`, the exporter re-reads the GLB and verifies its
   world-space bounds against the scene (`export.exported_glb` in
   `assembly_report.json`); any mismatch fails export before publication.

### Visual review and repair loops

- **Collision/joint repair:** If roll retries cannot resolve a verified
  collision or failed joint, `assembly-compose` returns the plan and conflicting
  instances to the planner. Compatible unchanged meshes and materials are reused.
- **Visual layout review (`--visual-review`):** With a vision-capable
  OpenAI-compatible endpoint (or local `llama.cpp` vision projector):

  ```bash
  LLAMA_ARG_MMPROJ=/path/to/mmproj.gguf ASSEMBLY_VISUAL_REVIEW=1 make a4
  ```

  The reviewer compares front, side, top, and three-quarter renders of the
  generated meshes at zero joint roll against expectations derived solely from
  the prompt (without seeing the plan). Rejections return to planning; visual
  rejections and composition conflicts share a budget of **5 replans per run**.
  An unavailable reviewer fails explicitly rather than skipping the check.
  Outputs are saved as `layout_review_*.png` and under
  `repair.rounds[].visual_review` / `repair.rounds[].route`.
  Note: a layout preview uses instance label colors (not final materials) and
  does **not** count as a final visual render verdict.

### Atomic publication, replay and isolation

- **Atomic staging:** Every A4 attempt writes into a private staging directory.
  Complete accepted bundles are published atomically to
  `<output>/accepted/<attempt-id>/`; rejected, unverified, and failed attempts go
  to `<output>/diagnostics/<attempt-id>/`. Each directory contains
  `assembly_report.json` and a SHA-256 artifact manifest.
- **Deterministic replay:** Use `--record-replay` on `assembly-compose` (or
  `scripts/t3d.py a4`) to save replies in the private attempt, and
  `--replay PATH` to reproduce the run without an LLM. Request fingerprints must
  match; mismatches fail rather than calling a provider. Treat replay files as
  sensitive since they contain raw model replies.
- **Isolation:** Assembly and offline rebuild accept only bounded scene
  documents, meshes, and procedural recipes — never executable code or external
  lighting assets. Set `SHAPEFORGE_REQUIRE_BLENDER_ISOLATION=1` to require full
  OS confinement for Blender export. Native collision checks run in a separate
  sandboxed worker (on macOS: network blocked, writes confined to workspace,
  restricted reads; macOS does not enforce an address-space limit for this
  worker).

---

## Local Browser UI

ShapeForge includes an optional local browser interface (`shapeforge ui` /
`make ui`) over `assembly-compose` for Text → 3D generation with live progress,
four verification verdicts, and an offline interactive `.glb` 3D viewer.

### Installation

The web stack (`fastapi`, `uvicorn`) is isolated in the optional `ui` extra so
base `shapeforge` installations stay dependency-free:

```bash
uv sync --locked --python 3.12 --extra ui
```

### Launching the UI

```bash
# Default loopback server on http://127.0.0.1:7860 with on-demand local LLM
make ui

# Customize host, port, output directory, or auto-open the browser
make ui UI_PORT=7861 UI_OUTPUT=out/ui UI_OPEN=1

# Same with local Langfuse tracing (requires `make langfuse-up` first)
make ui-traced

# Direct CLI invocation
uv run --locked --python 3.12 --extra ui shapeforge ui --open

# Point the UI at an external OpenAI-compatible or Ollama endpoint instead of local `llm`
uv run --locked --python 3.12 --extra ui shapeforge ui \
  --provider openai --base-url http://127.0.0.1:8080/v1 --model <model-id>
```

### CLI flags (`shapeforge ui`)

| Flag | Default | Description |
| --- | --- | --- |
| `--host` | `127.0.0.1` | Bind host; restricted to loopback (`127.0.0.1`, `localhost`, `::1`) unless `--allow-remote` is passed |
| `--port` | `7860` | TCP port |
| `--allow-remote` | off | Explicitly permit binding to a non-loopback network interface |
| `-o`, `--output-dir` | `out/ui` | Root directory for per-job output folders (`job-<id>/`) |
| `--open` | off | Open the local URL in the default browser after startup |
| `--llm-executable` | `llm` | Local launcher executable used in default on-demand mode |
| `--think-budget` | none | Override `LLAMA_ARG_THINK_BUDGET` for on-demand local LLM runs |
| `--visual-review` | off | Enable `--visual-review` during `assembly-compose` |
| `--no-blender` | off | Run `assembly-compose` without Blender export (UI falls back gracefully to diagnostics/report) |
| `--provider` | none | External provider (`local`, `ollama`, `openai`, `llamacpp`, `gemini`); switches out of on-demand local LLM mode |
| `--base-url` | none | External OpenAI-compatible API base URL (implies external mode) |
| `--model` | none | External model identifier (implies external mode) |
| `--api-key` | none | API key for external provider |

### On-demand LLM lifecycle and single-slot concurrency

- **No idle background model:** starting `shapeforge ui` does **not** spawn
  `llama-server`. Each submitted job launches a dedicated single-slot
  (`LLAMA_ARG_N_PARALLEL=1`, `LLAMA_ARG_CACHE_RAM=0`) local `llama.cpp` server
  on an ephemeral `127.0.0.1` port with a per-job `LLAMA_API_KEY`, runs
  `assembly-compose`, and terminates the entire process group
  (`SIGTERM` → timeout → `SIGKILL`) immediately after completion, failure,
  cancellation, or server shutdown.
- **Single-slot execution:** strictly **1 active job** runs at a time to match
  single-slot `llama.cpp` and unified-memory budgets; concurrent submissions
  receive HTTP `409 Conflict` with the active `job_id`.
- **Clean cancellation:** clicking **Cancel** sends `SIGINT` to
  `assembly-compose` (so checkpointing and Blender worker cleanup run) with
  timeout escalation to `SIGTERM`/`SIGKILL` and full LLM process-group teardown.

### Offline 3D viewer and security

- **100% offline frontend:** `src/shapeforge/ui/static/index.html` and the
  vendored Three.js `0.172.0` ESM modules (`src/shapeforge/ui/static/vendor/three/`,
  MIT) make zero external network/CDN requests.
- **Interactive 3D inspection:** loads exported `.glb` artifacts into a studio
  PBR viewport (`ACESFilmicToneMapping`, `SRGBColorSpace`, `RoomEnvironment`
  IBL, soft directional shadows, auto-centered on `Y=0` with metric grid,
  `OrbitControls`, `Reset View` / `R`, `Grid`, `Wireframe`, and `W × D × H` +
  triangle HUD). Previous WebGL geometries, materials, and textures are
  explicitly disposed between loads. When `.glb` is absent, unreadable, or WebGL
  is unavailable, the UI automatically falls back to `Render PNG` or `Report`.
- **Reload recovery:** refreshing the browser reconnects to an active job's SSE
  stream or restores the latest completed job's verdicts, logs, and artifacts.
- **File containment:** artifact endpoints serve files strictly inside the
  target job's output directory using canonical `resolve()` + `is_relative_to`,
  rejecting `..` traversal, escaping symlinks, and non-allowlisted extensions.

---

## Pass Control, Targeted Edits and Offline Rebuild

`assembly-compose` and `assembly-rebuild` expose full pass control, dry-run
cost estimation, revision browsing, deterministic local edits, and offline
verification.

Configuration precedence is strictly:
**`CLI > environment > saved settings > defaults`**.

### Common workflows

1. **Stop cleanly after a specific pass** (`--stop-after blockout|primary|secondary|micro`, exit code `4`):

   ```bash
   shapeforge assembly-compose "oak bench with two legs" \
     --quality preview --stop-after primary --seed 42 \
     --max-seconds 600 --max-triangles 4096 --max-map-size 512 \
     -o "out/bench-run"
   ```

2. **Preview nodes, cache hits, cost range and missing resources (`--dry-run`)**:

   ```bash
   shapeforge assembly-compose "oak bench with two legs" --dry-run
   shapeforge assembly-compose --resume out/bench-run --quality high --dry-run
   ```

3. **List revisions and stable part / instance IDs**:

   ```bash
   shapeforge assembly-compose --list-revisions -o out/bench-run
   ```

4. **Targeted local edits without calling an LLM**
   (`--edit-scope all-copies|this-instance|preserve-shape|material-only`):

   ```bash
   # Resize all copies of `top` and upgrade quality to high:
   shapeforge assembly-compose \
     --resume out/bench-run/accepted/<attempt-id>/assembly_scene.json \
     --target top --edit-scope all-copies --set width=0.9 \
     --quality high -o out/bench-run/rev2

   # Fork and recolor only one instance (`leg_l`), leaving `leg_r` untouched:
   shapeforge assembly-rebuild out/bench-run/rev2/assembly_scene.json \
     --target leg_l --edit-scope this-instance --set base_color=#2b4c7e \
     -o out/bench-run/rev3

   # Change material only while keeping geometry frozen:
   shapeforge assembly-rebuild out/bench-run/rev3/assembly_scene.json \
     --target top --edit-scope material-only --set roughness=0.35 \
     -o out/bench-run/rev4
   ```

5. **Relocation and offline rebuild (`--mode snapshot` vs `--mode recipe`)**:

   ```bash
   # Replay frozen snapshot (no LLM, simulator, or generative plugins) and verify BLEND/GLB round-trip:
   shapeforge assembly-rebuild moved/assembly_scene.json \
     --mode snapshot --verify-round-trip -o moved/rebuilt

   # Recompute from recipe with executor version verification (add --allow-executor-mismatch if intentional):
   shapeforge assembly-rebuild moved/assembly_scene.json \
     --mode recipe -o moved/recomputed

   # Makefile equivalents (literal-safe env passing for paths with spaces/quotes):
   make a4 QUALITY=high STOP_AFTER=primary OUTPUT="out/bench #1"
   make a4-rebuild SCENE="moved/assembly_scene.json" MODE=snapshot VERIFY_ROUND_TRIP=1 OUTPUT="moved/rebuilt"
   ```

### Autonomous HTML report

Each published attempt writes a self-contained local `user_report.html` (no
network/CDN calls, relative URL-encoded links; disable with `--no-html-report`)
containing:
- Four separate verdicts: **Built**, **Exported**, **Requirements**, **Visual**
- Failure diagnostics with measured values, targets, part IDs, and safe
  continuation commands
- Stage views, close-ups, baked maps, and revision diffs

### Exit codes

| Exit code | Meaning |
| --- | --- |
| `0` | Success / accepted |
| `1` | Technical failure (pipeline, export, or budget error) |
| `2` | Invalid input, contradiction, unknown target ID, or executor mismatch |
| `3` | Scene built technically, but not accepted (`rejected` / `unverified` under `--strict-acceptance`) |
| `4` | Deliberate clean stop after requested `--stop-after` pass (resumable checkpoint saved) |
| `130` | Interrupted (`SIGINT`), confirmed steps checkpointed and child processes stopped |

---

## Geometry Authoring and Recipe v2

### Baseline polygon budgets (`preview` profile)

- **Direct mesh:** up to **128 vertices / 252 triangles** per design
- **Procedural recipe:** up to **512 vertices / 1,020 triangles** per design
- **Revolve:** up to **1,026 vertices / 2,048 triangles** (8–64 segments; point
  cap scales with segment count, e.g. 128 points at 8 segments, 64 at 16, 21 at 48)
- **Placed assembly:** up to **8,192 triangles** including repeated instances
  (enforced identically during offline rebuild)

### Editable Recipe v2 contract

Use `method: "recipe"` with `"version": 2` for deterministic, non-rescaled,
editable feature graphs (current executor limits: 8 nodes, depth 6, 4 consumers
per result, 3 mesh-building operations).

```json
{
  "method": "recipe",
  "recipe": {
    "version": 2, "basis": "xyz", "transform": "identity",
    "parameters": {"thickness": 0.05},
    "inputs": {"border": {"outline": [[0,0],[0.6,0],[0.6,0.4],[0,0.4]]}},
    "regions": {"top": "cap:end"},
    "operations": [
      {"id":"plate","op":"extrude","inputs":{"profile":"border"},"result":"body",
       "params":{"axis":"z","depth_m":{"parameter":"thickness"}}},
      {"id":"edge","op":"select","inputs":{"body":"plate"},"result":"mask",
       "selector":{"region":"top"},"params":{}},
      {"id":"lip","op":"round","inputs":{"body":"plate","mask":"edge"},"result":"body",
       "params":{"amount_m":{"fraction":0.2,"of":"z"},"steps":3}},
      {"id":"foot","op":"bevel","inputs":{"body":"lip"},"result":"body",
       "selector":"cap:start","params":{"amount_m":0.005}}
    ],
    "output": "foot"
  }
}
```

Key rules:
- **Coordinates & transforms:** Version 2 never rescales geometry. `basis` maps
  local axes (`xyz`, `yzx`, `zxy`). `translate_to_origin` shifts the minimum
  corner to zero. Reference earlier node IDs only.
- **Selectors:** `cap:start`, `cap:end`, `rim` (both ends), `wall:outer`,
  `hole:0`.., `feature:<name>:<idx>`, `created_by`, `near_anchor`, `tag`, or
  axial midpoint `{"axis":"z","range_m":[a,b]}`.
- **Offline edits:** When editing a recipe in `assembly_scene.json` before
  `assembly-rebuild`, omit all four derived fields (`vertices_m`, `faces`,
  `surfaces`, `costs`) so they are regenerated cleanly.

### Supported feature operations

- **`extrude` + `profile2d` (curves & holes):**
  Planes `xy`, `yz`, `zx` (normals `z`, `x`, `y`); `origin_m` in XYZ; `depth_m`
  forward and optional `reverse_m` backward. Outer ring counterclockwise, holes
  clockwise (strictly inside, disjoint, non-nested), explicitly returning to
  start. Segments: `line`, `arc` (`via`, `end`), `quadratic` (`control`),
  `cubic` (`control1`, `control2`); optional `join` (`corner`, `tangent`,
  `curvature`), `contacts` (`0..1`), and accuracy bounds `chord_m`, `turn_deg`,
  `max_depth`.
- **`revolve`:**
  Bottom-up `profile` (`[radius_m, height_m]`) or evenly spaced `radii`.
  Optional `inner_profile` (e.g. hollow vessel) or constant `thickness_m` (tube),
  `center_m`, `segments` (up to 64), and partial sweep `angle_deg` (default
  `360`, seals `cut:start`/`cut:end`). Radius `0` closes a tip cleanly. Circular
  revolve requires equal transverse extents; use `loft` for ellipses.
- **`sweep`:**
  Open or `closed: true` Hermite `path` (`nodes` with `point_m`, optional
  `tangent_m` or `join: "corner"`, initial `normal`, optional `direction: "reverse"`,
  `range_m`, `twist_deg`, `sections` scaling/roll along normalized `at`, and
  sampling limits `chord_m`, `max_turn_deg`, `max_step_m`,
  `max_twist_deg_per_m`) with an inline or linked `profile2d`.
- **`loft` / `advanced_loft`:**
  `loft` joins elliptical or rounded rectangular sections (optional radial
  `wave`); `advanced_loft` takes increasing `sections` with `height_m`,
  `profile2d` (matching hole count/order), and optional explicit `landmarks`.
- **Deformations (`bend`, `twist`, `taper`, `curve_deform`):**
  Take `body`, `axis`, optional `center_m`, `range_m`, `fixed`
  (`both`|`start`|`end`|`none`), plus `angle_deg` (`bend`/`twist`),
  `scale: [x, y]` (`taper`), or open `path` (`curve_deform`). Optional recipe
  `free_anchors_m` reports transformed anchor coordinates in output `costs`.
- **Booleans (`difference`, `union`, `intersection`) and `bore`:**
  Drill through or blind holes via `bore` (`mode: "through"|"blind"`,
  `surface: "±x|±y|±z"`, `centers_m`, `diameter_m`, `margin_m`, `depth_m`,
  `min_wall_m`, `segments`), or combine a second local-meter solid via
  `inputs: {"body": "...", "tool": "..."}` with `params.feature`, optional
  `offset_m`, `material_from` (`body`|`tool`), and `components: "single"|"largest"`.
  Face contact can join solids but never counts as a cut; `allow_empty: true` is
  for standalone queries only.

---

## Design Briefs, Requirements and Quality Profiles

### User design brief (`--brief` / `BRIEF=`)

Optional structured input **visible to the model** on every planning pass. Keep
independent pass/fail checks in `--requirements`.

```json
{
  "schema_version": 1,
  "language": "en",
  "purpose": "Desk sign",
  "composition": ["one base", "one panel"],
  "relations": ["panel stands on the base"],
  "style": "Art Deco",
  "detail_priorities": ["silhouette", "fine grain"],
  "surfaces": {"sign": "satin walnut"},
  "view_distance_m": "75 cm",
  "role_map": {"sign": "panel"},
  "constraints": [
    {"id": "width", "kind": "exact", "axis": "x", "meters": "400 mm", "tolerance_m": "1 mm"},
    {"id": "depth", "kind": "range", "axis": "y", "min_m": "8 cm", "max_m": "12 cm"},
    {"id": "stack", "kind": "relative", "axis": "z",
     "terms": [{"part": "sign", "axis": "z"}, {"part": "base", "axis": "z"}]},
    {"id": "copies", "kind": "count", "part": "sign", "count": 1},
    {"id": "finish", "kind": "forbidden", "part": "sign", "pattern": "weave"},
    {"id": "edges", "kind": "preference", "detail": "slightly rounded edges"}
  ]
}
```

- Bare lengths are meters; `exact` and `relative` default to zero tolerance;
  `range` is inclusive; `preference` is advisory.
- `role_map` binds a stable role name to one exact planner design ID for both
  `--brief` and `--requirements` without altering replay requests. Unknown or
  ambiguous names fail.
- Contradictory whole-object dimensions/counts (English or Russian) fail before
  generation. Mandatory brief violations block publication even if independent
  checks pass.

### Independent requirements (`--requirements` / `STRICT_ACCEPTANCE=1`)

Checked deterministically against placed meshes and PBR recipes (never shown to
the model to steer geometry):

```json
{
  "schema_version": 1,
  "checks": [
    {"id": "width", "kind": "size", "axis": "x", "meters": 0.6, "tolerance_m": 0.005},
    {"id": "pad-count", "kind": "count", "part": "pad", "count": 1},
    {"id": "red-pad", "kind": "surface", "part": "pad", "base_color": "#cc0000", "rgb_tolerance": 20}
  ]
}
```

Supported check kinds: `size`, `count`, `thin_axis`, `joint` (real shared
contact face/area within tolerance), `round` (cross-section circularity),
`support` (`by` parts below at touching bounds, or `null` for ground contact),
`surface` (base color and/or `uniform|noise|bands|weave`), `section_span`,
`clearance` (minimum clear radius along centered axis), `texture`
(`min_rgb_delta` + `min_relief_m`), and `unverified` (explicit visual-only item).

Run strict A4 via `make`:

```bash
make a4 REQUIREMENTS=benchmarks/assembly_v1/requirements/plaque-single.json \
  STRICT_ACCEPTANCE=1 SEED=42
```

Without `--requirements`, passing inferred dimension checks leaves conformance
`unverified`. Re-verify a past report offline:

```bash
uv run --locked --python 3.12 python -c "
import json
from pathlib import Path
from shapeforge.assembly_acceptance import acceptance_summary
paths = Path('out/t3d').glob('run-*/*/*/assembly_report.json')
print(acceptance_summary(json.loads(max(paths, key=lambda p: p.stat().st_mtime).read_text())))
"
```

### Quality profiles and `RunBudget`

Select a versioned profile with `--quality preview|standard|high` (or
`make a4 QUALITY=standard`):
- `preview` enforces the baseline limits (8,192 assembly triangles, 512² bake,
  12 designs).
- Profiles are resolved once per run and may only lower caps; `assembly-rebuild`
  re-resolves the named profile and rejects tampered scene caps.
- `standard` and `high` record higher target bounds (`100K / 2048²` and
  `500K / 4096²` validated in binary `.sfsc` + Blender benchmarks; see
  [Hardware Calibration](#benchmarks-and-hardware-calibration)) while JSON v1 /
  RPC preview caps remain enforced where configured until upgraded.
- Every run tracks a `RunBudget` (model calls, retries, tokens, seconds,
  triangles, texels, bytes). Exhaustion stops cleanly with `budget_exceeded`,
  reporting the exhausted resource, remaining budget, and recovery options; the
  report records `budget.used`, `budget.reserved`, and `budget.elapsed_s`.

---

## Parametric Scenes and Texture Library

### Parametric Text → 3D (`shapeforge generative` & `rebuild`)

```bash
# Plan only (no Blender):
ollama pull qwen2.5:3b
shapeforge generative "A dining table 1.2m wide, 70cm deep and 75cm tall" \
  --plan-only -o out/table-plan

# Using a local llama.cpp server:
shapeforge generative "A dining room with table and 4 chairs" \
  --provider llamacpp --base-url http://127.0.0.1:8080/v1 --model <model-id> \
  --area 5x4m --constraints constraints.json --layout-rules layout.json -o out/dining
```

- `--constraints` accepts explicit counts/params (e.g.
  `{"counts":{"table":1,"chair":4},"params":{"table":{"width":"1.2m","depth":"70cm"}}}`)
  or an explicit `constraints.nodes` plan.
- `--layout-rules` reserves passages in meters, e.g.
  `{"circulation":[{"min":[-2.4,-1.7],"max":[-1.6,1.7]}]}`.
- An unavailable model fails rather than falling back; select the keyword
  baseline explicitly via `--deterministic --deterministic-reason "comparison"`.
- **Custom bed headboards:** `make t3d HEADBOARD=profile` (CLI:
  `--headboard profile`) generates an extruded, beveled 2D outline saved in
  `headboard_profile` (editable offline within the 6 cm mounting pocket).
  `HEADBOARD=mesh` is experimental direct-mesh generation; invalid custom
  geometry fails rather than substituting the stock headboard.
- **Offline rebuild:** Edit `plan.nodes[].params` or `count` in a copy of
  `scene_spec.json` and run:

  ```bash
  shapeforge rebuild out/dining/scene_spec.edited.json --output out/dining-edited
  ```

  Each export writes to a fresh `attempts/attempt-…/` directory so failed runs
  never overwrite prior good exports.

### Standalone scene & library CLI commands

- `shapeforge types` / `shapeforge describe <type>` — inspect available
  parametric structures and parameters.
- `shapeforge check <scene>` / `shapeforge build <scene>` / `shapeforge open <scene>` —
  validate, headless-build (`.blend`/`.glb`/render), or open interactively in Blender.
- `shapeforge install-addon` — install the ShapeForge Blender add-on.
- `shapeforge asset ...` — manage the local asset catalog (`compose` uses it).
- `shapeforge texture <scan|import|list|info|search|bundle|download>` — manage
  the local PBR texture library and offline bundles.

### Bundled oak texture and export contracts

- Set `params.top_material` / `params.leg_material` (table) or
  `headboard_material` (bed) to `oak_oiled_v1` in `scene_spec.json`, and
  optionally `params.top_bevel: "2mm"`. Grain direction follows tabletop width
  and vertical legs without stretching on resize. Missing texture files fail the
  build explicitly instead of substituting a flat color.
- Bundled 2K maps are [Oak Veneer 01](https://polyhaven.com/a/oak_veneer_01) by
  Jenelle van Heerden / Poly Haven ([CC0](https://polyhaven.com/license)) at a
  1.83 m tile size, with an oil-finish approximation (`KHR_materials_clearcoat`).
- **Export format notes:**
  - `.blend` packs image textures and keeps editable procedural node graphs.
  - `.glb` embeds baked base color, roughness, and normal maps; clearcoat
    requires viewer support for `KHR_materials_clearcoat`.
  - `.glb` does **not** store Blender camera, lights, world/HDRI, color
    management, or render settings (recorded under `render.glb_limitations`).

---

## Photo-to-3D Studio

### Pipeline stages

1. **Preprocessing:** normalizes images, builds contact sheets, estimates
   bounds, and writes CPU silhouette masks.
2. **Gatekeeper:** verifies subject suitability for supported parametric
   families (tables, chairs, shelves, walls, rooms, stairs, roofs, houses, etc.);
   missing viewpoints are reported as recommendations.
3. **Analyzer:** selects a family and fills its typed schema (constrained
   primitive fallback available at lower confidence).
4. **Compiler:** validates/repairs parameters and emits a fixed ShapeForge
   script (zero LLM-generated Python executed).
5. **Blender execution:** builds `.glb`, `.blend`, renders, and structured data.
6. **Critic (`--enable-critic`):** compares renders against source photos via
   per-view silhouette IoU and categorical feedback, applying at most one
   bounded refinement pass.

### CLI commands

```bash
# Diagnose provider, credentials, vision model, Blender, deps & storage:
photo-to-3d doctor
photo-to-3d doctor --json

# Reconstruct from photos (local Ollama or cloud provider):
PHOTO3D_MODEL_PROVIDER=openai OPENAI_API_KEY=sk-... \
  photo-to-3d build photos/front.jpg photos/side.jpg \
  --vision-model gpt-4o --prompt "mid-century wooden coffee table" --enable-critic

# Inspect an existing session:
photo-to-3d inspect out/sessions/<session-id> [--open]
```

Common `photo-to-3d build` options:

| Option | Purpose |
| --- | --- |
| `-o, --output-dir PATH` | Session output directory (default: `out/sessions/<id>`) |
| `-p, --prompt TEXT` | Subject or category hint |
| `--provider NAME` | Override `PHOTO3D_MODEL_PROVIDER` |
| `--vision-model NAME` | Override `PHOTO3D_VISION_MODEL` |
| `--coder-model NAME` | Deprecated and ignored |
| `--engine NAME` | `WORKBENCH`, `EEVEE`, or `CYCLES` |
| `--reference-dimension METERS` | Known physical dimension for metric scale |
| `--reference-axis AXIS` | `width`, `depth`, or `height` |
| `--enable-critic` | Enable silhouette IoU critic and bounded refinement |
| `--no-report` | Skip HTML report generation |
| `--json` | Emit machine-readable JSON output |

### Session layout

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

`session_manifest.json` records `scale_source`, `silhouette_iou`,
`silhouette_iou_by_view`, stage timings, degradations, and artifact paths.
Note: Photo-to-3D's `report.html` loads `<model-viewer>` from Google's CDN, so
offline or restrictive `file://` environments display the report without the
interactive 3D viewer. (By contrast, ShapeForge assembly's `user_report.html` is
fully offline.)

---

## Benchmarks and Hardware Calibration

### Assembly v1 corpus (`benchmarks/assembly_v1/`)

Hand-authored requirements and fixtures with a reserved holdout split
(`benchmarks/assembly_v1/protocol.json`):

```bash
python -m benchmarks.run_assembly candidates --output out/assembly-a11
python -m benchmarks.run_assembly live --case plaque-single --seed 42 --output out/assembly-a11
python -m benchmarks.run_assembly replay --case plaque-single --recording PATH --output out/assembly-a11
```

Live and replay default to the development split; `live --split holdout` runs
the entire reserved holdout set with its registered seeds (do not tune prompts
against holdout). Use `--baseline PATH` to compare matching modes and
configurations; preserve `ASSEMBLY_VISUAL_REVIEW=1` on replay if set during
recording.

### Parametric Text → 3D v1 (`benchmarks/generative_text_v1.json`)

```bash
llama-server --host 127.0.0.1 --port 18080 --model "$GGUF" \
  --alias qwen2.5-3b-instruct --ctx-size 8192 --parallel 1 --temp 0 --no-webui

uv run --locked --python 3.12 python benchmarks/run_generative_text.py \
  --suite benchmarks/generative_text_v1.json --output out/text-v1 \
  --provider llamacpp --base-url http://127.0.0.1:18080/v1 \
  --model qwen2.5-3b-instruct --blender "$(command -v blender)" --case-timeout 240
```

### Headboard silhouette comparison (`benchmarks/headboard_v1.json`)

```bash
uv run --locked --python 3.12 --extra tracing --env-file out/langfuse/client.env \
  python -m benchmarks.run_headboard --output out/headboard-v1 [--resume]
```

Reference findings (Qwen3.5-4B Q6_K, Blender 5.3.0): `HEADBOARD=profile`
matched 3/3 feasible silhouettes using ~8.6× fewer tokens than direct mesh
(`HEADBOARD=mesh`); stock remains default for standard beds.

### Local workstation hardware calibration (`benchmarks/run_f32_profile.py`)

Measured baseline on **Apple M1 Pro (16 GiB unified RAM, 8 cores, Blender 5.3.0,
Qwen3.5-4B Q6_K single-slot `NP=1`, 30k ctx)** is recorded in
`benchmarks/f32_m1_pro_baseline.json`:

- **Single-slot Qwen:** cold server boot ~2.9 s, warm request median ~1.3 s
  (~30 tok/s gen, ~145 tok/s prompt eval), verified slot erase ~1.7 ms.
- **Rendering backend note (macOS / Blender 5.3):** Cycles Metal GPU can stall
  in Apple's `MTLCompilerConnectionQueue` during cold kernel compilation; the
  `AUTO` policy keeps Cycles on CPU (evicting Qwen before baking/rendering cuts
  render cycle time by ~29%) and uses EEVEE Metal for fast GPU renders.
- **16 GiB unified memory guidance:** `preview` (8K tris / 512²) runs
  comfortably alongside a local 4B model (~288 MiB Blender RSS). For `standard`
  (100K tris / 2048², ~1.1 GiB Blender RSS) and especially `high` (500K tris /
  4096², ~3.7 GiB Blender RSS), evict the local LLM before baking/exporting on
  16 GiB machines; running LLM + `high` concurrently requires 32+ GiB RAM.

---

## Development and Blender Tests

CI (`.github/workflows/ci.yml`) runs Ruff, mypy, unit tests (70% coverage
gate), and Blender 5.2.5 LTS integration tests:

```bash
uv run --locked --python 3.12 ruff check src tests
uv run --locked --python 3.12 mypy src/photo_to_3d src/shapeforge
uv run --locked --python 3.12 pytest -q -m 'not blender'

# Including optional Web UI HTTP/SSE/API tests:
uv run --locked --python 3.12 --extra ui pytest -q -m 'not blender'
```

Run Blender integration tests (with `PHOTO3D_BLENDER_PYTHONPATH` configured as
shown in [Installation and Environment](#installation-and-environment)):

```bash
PHOTO3D_BLENDER_PYTHONPATH="$blender_site" \
  uv run --locked --python 3.12 pytest -q -m blender --no-cov -rs
```

Additional hygiene checks:

```bash
uv run --locked --python 3.12 python -m compileall -q src/photo_to_3d src/shapeforge
git diff --check
```
