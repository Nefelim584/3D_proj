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

Run `make t3d` from the repository root with `llm`, `uv`, and Blender available.
It starts the local `llm -s -Q4u` preset on an available loopback port with a
30,000-token context in a single slot, prompts for a scene description, and
runs generation. Each assembly call may spend up to 15,000 tokens on the reply;
the previous request is erased from the slot before the next call, so calls do
not share space in the window.
On success it prints the directory containing `render.png`, `scene.blend`,
and `scene.glb`. Outputs and `llm.log` are under `out/t3d/`. The command stops
the server it started when it exits.

For example, `Кровать` or `Bed` generates a parametric bed with a frame,
headboard, mattress and bedding. Specify the width, depth and overall height
in the prompt to change its dimensions.

For the experimental direct-mesh headboard, run `make t3d HEADBOARD=mesh`
(or `shapeforge generative --headboard mesh`). Describe the headboard's
silhouette in the prompt, for example “a bed with a headboard that peaks on
the left and slopes down to the right.” The model supplies only the headboard
vertices and triangles, not the bed frame or bedding. Invalid meshes stop
generation rather than falling back to the standard headboard. The accepted
mesh is saved in `scene_spec.json` for offline `rebuild`. To trace this stage,
use `make t3d-traced HEADBOARD=mesh`.

Use `make t3d-traced HEADBOARD=profile` (CLI: `--headboard profile`) to let
the model specify a 2D outline rather than triangles. ShapeForge extrudes it,
adds a bevel and keeps the full mounting edge. `headboard_profile` in the
saved bed parameters contains the normalized `outline` and the `thickness`
and `bevel` in meters. Edit the bed width or the profile thickness, then use
`rebuild`; thickness must stay within the bed's original mounting pocket
(6 cm for the standard bed). The frame, bedding and wood grain are unchanged.

A finish-only request such as “oak headboard and red duvet” can keep the
standard headboard in either mode. Describe a silhouette to ask for custom
geometry. Invalid custom geometry does not fall back to the standard part.

For local tracing, start the self-hosted Langfuse project with `make langfuse-up`
(Docker Compose required), then run `make a4-traced` or `make t3d-traced`. Open
[the local UI](http://127.0.0.1:3000) using the initial login saved in `out/langfuse/.env`.
The report stores `langfuse_trace_id`. Tracing is restricted to loopback endpoints
(`localhost` / `127.0.0.1` / `::1`) and records full `input` and `output` (prompts,
model messages, replies, schemas, and token usage) by default while redacting
credentials. Set `SHAPEFORGE_TRACE_CONTENT=0` (for example,
`SHAPEFORGE_TRACE_CONTENT=0 make a4-traced`) to restrict traces to allowlisted
metadata only. Plain `make a4` and `make t3d` do not load the tracing credentials.

### Plan an object from parts (A1)

Run `make a1-traced` to start the local Qwen launcher and enter a prompt, or
use `make a1` without Langfuse. With an already running llama.cpp endpoint:

```bash
shapeforge assembly-plan "A hand bell with a wooden handle, 16 cm tall" \
  --provider llamacpp --base-url http://127.0.0.1:8080/v1 --model <model-id> \
  -o out/bell-plan
```

`assembly_plan.json` records model-designed parts, instances and joint anchors
without selecting a family. The model describes physical joints; ShapeForge
indexes their anchors and derives the dependency direction from the root.
`assembly_report.json` records the dynamic DAG, one brief per unique part and
the trace ID when enabled. A1 does not
start Blender or allocate meshes; these files describe the work for geometry
generation. The original `generative` and `rebuild` commands are unchanged.

### Generate each part's geometry (A2)

Run `make a2-traced` (or `make a2` without Langfuse) with the local launcher.
On an already running endpoint, use `shapeforge assembly-geometry` with the
same provider and model flags as `assembly-plan`. The planner runs once, then
the model chooses a mesh, a procedural operation list or a feature graph for
each design. In a graph it plans the IDs and links first, then fills one
feature at a time. Invalid fragments are retried independently.

In the original one-shot format revolution profiles specify ratios and are fitted to the planned part's
dimensions. Direct mesh coordinates and extrusion outlines may use any
consistent local unit and origin: ShapeForge fits each part's geometry to its
own planned `size_m` box, so a model never has to place a part inside the whole
object. For a closed orientable mesh, ShapeForge aligns the face winding without
moving any vertices. Open meshes, flat axes and self-intersections still fail
validation.
The geometry model receives named local extents (`extent_m.x`, `.y`, `.z`)
alongside the shape brief, original prompt and contact interfaces. With the
local llama.cpp provider, each call is grammar-constrained: the reply
must match a JSON Schema built from the same budget constants. A string
where a coordinate pair belongs, a field outside `base`, or a profile longer
than the selected segment count cannot be emitted, so a retry spends its
attempt on shape rather than on repairing JSON. That schema describes one
closed solid, so it enforces shape but not topology: self-intersections, wrong
winding and bad anchors are still rejected locally.

For editable geometry use `method: "recipe"` with a version 2 `recipe`.
The following example makes a 0.6 × 0.4 × 0.05 m plate. A mask selects the
upper rim of the original body; the bottom bevel leaves the rounding intact.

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

Version 2 never rescales geometry. The basis lists local axes in part coordinates
(`xyz`, `yzx` or `zxy`). `translate_to_origin` explicitly shifts the minimum
corner to zero. A fraction names a part dimension. Extrusion starts at zero;
`depth_m` is a distance. An outline closes implicitly, cubic paths must return
to their start, and an open revolution profile gives `[radius_m,height_m]`,
not diameters. Loft sections give absolute height and two full widths.
Reference earlier IDs only. `rim` explicitly targets both ends; a single
surface can be selected by cap, `wall:outer`, `created_by`, `near_anchor`,
`tag` or `{"axis":"z","range_m":[a,b]}` (axial midpoint). The graph allows
eight nodes, depth six, four consumers per result and three mesh-building
operations under current executor limits. Offline rebuild accepts the recipe
alone or verifies the stored mesh, surface provenance and per-node costs
against a fresh build. After editing, omit all four derived fields
(`vertices_m`, `faces`, `surfaces`, `costs`) to regenerate them.

#### Curved profiles, openings and turns

In a `profile` or `extrude` feature, replace `outline` with `profile2d` to
keep editable curves and openings. These `extrude` parameters cut a circular
hole through a rectangular panel. The sketch lies 2 cm above the bottom:
`depth_m` extends 3 cm along its normal and `reverse_m` extends 2 cm back.

```json
{
  "axis": "z", "depth_m": 0.03, "reverse_m": 0.02,
  "profile2d": {
    "plane": "xy", "units": "m", "origin_m": [0,0,0.02],
    "outer": {"start":[0,0],"segments":[
      {"kind":"line","end":[0.6,0]}, {"kind":"line","end":[0.6,0.4]},
      {"kind":"line","end":[0,0.4]}, {"kind":"line","end":[0,0]}
    ]},
    "holes": [{"start":[0.2,0.2],"segments":[
      {"kind":"arc","via":[0.15,0.25],"end":[0.1,0.2]},
      {"kind":"arc","via":[0.15,0.15],"end":[0.2,0.2]}
    ]}]
  }
}
```

`origin_m` is in XYZ. Planes `xy`, `yz`, `zx` have normals `z`, `x`, `y`.
Return explicitly to each ring's start. The outer ring runs counterclockwise;
holes run clockwise, strictly inside, disjoint and not nested. Winding changes
are recorded in `costs`. A `quadratic` segment takes `control`, a `cubic`
takes `control1` and `control2`. Set `join` at the segment start to `corner`,
`tangent` or `curvature`; `contacts` lists parameter values between 0 and 1
that must survive sampling. `chord_m`, `turn_deg` and `max_depth` bound
subdivision. Unattainable accuracy fails rather than dropping contacts.
Use `hole:0`, `hole:1`, etc. as selectors. Surface `curves` carry ordered
vertex references, normalized arclength `u` and `length_m` for this revision.

For a vase, use `revolve` with two bottom-up meridians. The inner profile
starts above the base and reaches the lip; the opening stays clear.

```json
{
  "axis":"z", "segments":24, "center_m":[0.08,0.08],
  "profile":[[0.06,0],[0.08,0.09],[0.025,0.17],[0.025,0.2]],
  "inner_profile":[[0.055,0.01],[0.073,0.09],[0.018,0.17],[0.018,0.2]]
}
```

For equally spaced levels use `radii` **instead of** `profile`; `depth_m`
defaults to the part length along the axis. For a tube use `thickness_m`
instead of `inner_profile` to subtract a constant radial thickness. Radii,
thickness and depth can reference named dimensions or fractions. Interior
steps can share a height but must not double back. Do not retrace a cap.
`center_m` is in the two coordinates perpendicular to the axis. `angle_deg`
sweeps counterclockwise from the positive first coordinate, default 360°.
Partial turns have sealed `cut:start` and `cut:end` patches. To author an
ellipse, choose `loft` or draw the section explicitly; a complete turn must
fit its diameter on both axes.

For a curved handle use `sweep`. The example below spans 0.5 × 0.02 × 0.1 m.
Both end faces point down, centered at x = 0.02 and 0.48 m. Supply a linked
profile or an inline `profile2d` in the moving frame's XY plane.

```json
{
  "path": {
    "nodes": [
      {"point_m":[0.02,0.01,0],"tangent_m":[0,0,0.32]},
      {"point_m":[0.48,0.01,0],"tangent_m":[0,0,-0.32]}
    ],
    "normal":[0,1,0]
  },
  "profile2d": {
    "plane":"xy","units":"m",
    "outer":{"start":[-0.01,-0.02],"segments":[
      {"kind":"line","end":[0.01,-0.02]}, {"kind":"line","end":[0.01,0.02]},
      {"kind":"line","end":[-0.01,0.02]}, {"kind":"line","end":[-0.01,-0.02]}
    ]}
  }
}
```

`tangent_m` is a Hermite derivative. Omit it for smooth interpolation or set
`join:"corner"` for a sharp turn. `normal` sets the initial local X direction.
Set `direction:"reverse"` before choosing a `range_m` along the path. For
`closed:true` omit the repeated endpoint. Parallel transport distributes the
residual roll around the loop. The seam needs matching scale and orientation;
a closed sweep with holes would give disconnected shells and is rejected.
Use `chord_m`, `max_turn_deg`, `max_step_m` and `max_twist_deg_per_m` to
limit sampling error, turning, spacing and twist rate. `twist_deg` adds a
total roll. For a varying section use e.g. `sections` with keys
`{"at":0.5,"scale":[1.2,0.8],"roll_deg":15,"transition":"smooth"}`.
`at` is a fraction of path length. Wall `parameterization` gives stations
`s_m`, normalized `v` and each ring's perimeter `u` (including its seam).

`advanced_loft` takes an `axis` and increasing `sections` with `height_m`
and `profile2d` normal to that axis. Keep the same holes in the same order.
To override automatic matching, give each section `landmarks`: one list
of corresponding `[u,v]` points per ring in metres after origin offsets,
outer counterclockwise, holes clockwise. Use sampled corners or contacts.

`bend` and `twist` take `angle_deg`, `taper` takes `scale:[x,y]`, and
`curve_deform` takes an open `path`. All take a `body`, `axis`, optional
transverse `center_m`, and optional axial `range_m`. `fixed` defaults to
`both`; `start`, `end` and `none` release one or both end planes. Internal
range boundaries stay fixed. Straight extrusions get `steps` intervals
(default 8); other meshes use the authored samples. Assembly anchors must
still touch the finished solid. Optional recipe `free_anchors_m` maps names
to local XYZ points; transformed positions appear in the output node's
`costs`. Surface normals follow the order of each patch's triangles.

For holes in a plate, add a `difference` feature after the plate body.
This single cutter series drills from the +Z side. The cutter extends past
both extremes of the body by `margin_m`. To make a pocket instead, change
`mode` to `blind` and specify `depth_m` from the first surface hit.

```json
{
  "id":"drill","op":"difference","inputs":{"body":"core"},"result":"body",
  "params":{
    "feature":"mount","min_wall_m":0.008,
    "bore":{"mode":"through","surface":"+z","centers_m":[[0.1,0.2],[0.5,0.2]],
            "diameter_m":0.06,"margin_m":0.005,"segments":16}
  }
}
```

Centers are in XY for ±Z, YZ for ±X, ZX for ±Y. Use `feature:mount:0` to
select the first cut. `costs.drill.boolean` records the measured volume,
openings and blind depths. Edit `diameter_m` in the recipe-only geometry
(`method` and `recipe`) and run `assembly-rebuild` without an LLM. Do not
keep old cached arrays alongside a changed recipe.

For a shaped tool, make a second solid in the same local meters and pass
`inputs:{"body":"core","tool":"die"}` to `difference`, `union` or
`intersection`. Set `params.feature` and, if needed, `offset_m:[x,y,z]`
on the tool. `material_from` selects `body` (default) or `tool` as the
source for new patches. Only the result becomes a visible part. The
default `components:"single"` rejects fragments; `"largest"` explicitly
keeps the unique largest piece and reports discarded volumes. A face
contact can join solids but never counts as a cut. `allow_empty:true`
is for standalone intersection queries only, not assembly parts.

`assembly_geometry.json` stores the validated triangles in local meters,
including the operation list for procedural parts. `parts.blend` lays out
one mesh per unique design for inspection; it is **not** the assembled object.
Use `--no-blender` with `assembly-geometry` to write the JSON without a preview.

### Design surfaces for each part (A3)

Run `make a3-traced` (or `make a3` without Langfuse), or use
`shapeforge assembly-materials` with the same provider flags as A2. Each
successful geometry step unlocks a separate material request for that unique
part. The model specifies sRGB colors, roughness, metallic, and optionally
noise, directional bands or weave with real-world lengths in local meters.
Invalid materials are retried without regenerating valid geometry.

`assembly_materials.json` records those recipes. `parts.blend` keeps the
editable procedural nodes; `parts.glb` embeds baked color, roughness and normal
maps for applicable textures. Uniform materials export as constant PBR values.
The files show separated parts, not the assembled object. Use `--no-blender`
to save just the plan, geometry, material recipes and report.

### Compose and export the assembled object (A4)

Run `make a4-traced` (or `make a4` without Langfuse), or use
`shapeforge assembly-compose` with the same provider flags as A2. After every
part has geometry and a material, one additional model call chooses a signed
roll about the joint normal for every non-root instance. Fractional angles
are allowed; positive rolls follow the right-hand rule around the outward
child anchor normal (toward the parent). Silhouette asymmetry is part geometry,
not a joint rotation. ShapeForge checks that anchors meet with opposing
normals and rejects positive-volume mesh intersections, not mere contact
or overlapping bounding boxes. It grounds the assembled meshes and reports
differences from the planner's estimated envelope as warnings.
For direct joints with two long axes in the contact plane, the requested
parallel or perpendicular relationship leaves two possible rotations.
ShapeForge suggests a set of angles that keeps the part boxes clear when it
finds one. The final placement still has to pass the mesh and joint checks.

`assembly_scene.json` is the offline contract: the validated plan, each part's
mesh and material, and the solved instance transforms. Rebuild it with no model
calls:

```bash
shapeforge assembly-rebuild out/desk/accepted/<attempt-id>/assembly_scene.json --output out/desk/rebuilt
```

`assembly.blend`, `assembly.glb` and `assembly_render.png` show the assembled
object: parts keep their own materials, and the GLB still carries baked maps.
The exporter reads the GLB it just wrote and compares its world-space size with
the scene; the measured result lands in `export.exported_glb` of the report, and
a mismatch fails the export before publication. Offline rebuild runs the same
check, so a rebuilt scene proves its own geometry rather than inheriting trust.

Assembly and offline rebuild accept bounded scene documents, meshes and
procedural recipes, not executable code or external lighting assets. The local
launcher starts one keyed llama.cpp server per run. It uses loopback only and
stops the worker if cleanup cannot be confirmed. When pointing the CLI at a
manually started llama.cpp server, dedicate it to one assembly run and restart
it after an uncertain request or failed erase. There is no cloud fallback.

The export report records Blender's isolation status. Set
`SHAPEFORGE_REQUIRE_BLENDER_ISOLATION=1` to refuse export without full OS
confinement. Native collision checks run in a separate worker; on macOS its
profile blocks network access and writes outside the workspace and restricts
reads in user and temporary directories. macOS does not enforce an
address-space limit for this worker.

### Repair conflicted assemblies (A8)

Each geometry request receives the original prompt and that design's local
requirements. Outline validation names the offending source edges. Material
requests use only that design's `surface` brief when assigned, so a color for
one part doesn't carry over to its neighbors. The local planner supplies a
brief for every design. If a visible pattern is requested but the recipe is
uniform, the CLI reports a warning. A circular `revolve` needs equal transverse
dimensions; use `loft` for an oval. For evenly spaced rings, `revolve` accepts
`radii` instead of `profile` (for example, `[1, 1]` for a cylinder). The
saved recipe contains the expanded profile. The builder closes the ends automatically
and removes redundant radial samples on the cap disks.
The planner specifies a joint endpoint as an outward face normal and two
coordinates on that face, so it cannot contradict the face with a third
coordinate. Saved assembly plans still store three-dimensional anchors.

If allowed roll retries cannot resolve a verified collision or failed joint,
`assembly-compose` sends the planner the current plan and conflicting
instances. It allows up to five plan repairs in the same run. Unchanged meshes
are reused when they still satisfy revised anchors; unchanged material inputs
reuse the recipes. `assembly_report.json` records per-round calls, diagnostics
and reuse under `repair`. The retry budget is not a guarantee of matching a
free-text prompt; use independent requirements to check the resulting scene.

For a vision-capable OpenAI-compatible endpoint, add `--visual-review` to
`assembly-compose`. The reviewer derives expected shapes and spatial
relationships from the request without seeing the plan, then compares them to
front, side, top and three-quarter renders of the generated meshes at zero
joint roll. It runs after meshes and materials are ready, immediately before
composition. No Blender render is needed for this check.
A known parallel or perpendicular relation on a direct joint is also checked
against the solver: approval cannot bypass an impossible roll axis or a
specified end versus side contact. Mapped long-axis relationships are checked
again after the final joint rotations, not just in the preview.
A rejection returns to `Assembly Planning` without composing or exporting that
round. If only a mesh is wrong, the planner can keep the same plan and its
affected designs are regenerated with the review feedback. Unaffected
compatible meshes and materials can be reused.
Visual rejection and composition conflicts share **five replans per pipeline
run**. After that budget is spent, a further rejection stops the run. A model
call correcting an invalid reply is not a separate pipeline replan. Invalid
review replies are corrected locally before they can affect assembly.
The verdict is `approve` or `revise`, with visual evidence for either decision
and a concrete reason for a revision. An unavailable reviewer fails the
requested check rather than silently skipping it.
See `layout_review_*.png` and `repair.rounds[].visual_review` in the output.

For the local launcher, use a matching llama.cpp vision projector:

```bash
LLAMA_ARG_MMPROJ=/path/to/mmproj.gguf ASSEMBLY_VISUAL_REVIEW=1 make a4
```

Use the same variables with `make a4-traced` to see the PNG under
`Assembly Visual Layout Review` and in the vision model's input in Langfuse.
`Assembly Round` shows the budget and outcome; `Assembly Return to Planner`
shows the reason, affected instances, and target round. The JSON report
records the same decisions under `repair.rounds[].route`.

The preview shows actual silhouettes in a provisional pose. Its colors label
instances, not final materials; composition still checks collisions.

### Detail any assembly part (A9)

The model may author up to **128 vertices / 252 triangles** per direct mesh.
Most procedural recipes are tessellated locally to at most **512 vertices /
1,020 triangles** per design. A `revolve` can use up to **1,026 vertices /
2,048 triangles**: 128 profile points fit with 8 segments, 64 with 16, and 21
with 48. The point cap is enforced by the selected segment count, and the
error names the limit and asks for corners only. A placed assembly may use at
most **8,192 triangles**, including repeated instances. Offline rebuild
enforces the same mesh limits.

Use `curve_extrude` for a closed cubic Bézier silhouette and `round` for
multi-segment rounding on a convex extrusion's caps. `revolve` supports up to
64 segments; `loft` joins elliptical or rounded rectangular sections and can
add radial folds with `wave`. A `revolve` profile may end at radius `0` to close
that end in a point, as a cone tip does; an end thinner than one hundred-
thousandth of the widest radius is snapped to that point, because a smaller
ring would tessellate into zero-area triangles. Flat regions don't need a
higher polygon count.
The mesh is fitted to the planned dimensions and checked against its anchors
before composition. BLEND and GLB both contain the tessellated triangles.

### Pipeline checks, strict publication and replay (A5–A6, A11)

`shapeforge assembly-compose` reports assembly, export, and request
conformance separately. The `acceptance` field in `assembly_report.json`
records structural pipeline checks only.
These checks confirm that
the planner produced the decomposition, every part got its own geometry and
material call, the model chose each construction method without a family
fallback, the composition came from the model's joint decisions, the stored
bounds agree with the solved final size, and attempts plus validation errors
are recorded for each part. A final size that differs from the planned
envelope is reported as a warning in `assembly_scene.json`, not treated as a
failure: warning text is trace evidence, while bounds inconsistency is a bug.

#### User design brief (F02)

`make a4 BRIEF=project.json` or `shapeforge assembly-compose --brief project.json "A desk sign"`
adds design instructions to the original request on every planning pass. The
file is optional. It is **visible to the model**; keep acceptance data in the
separate `--requirements` file. For example:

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

Bare lengths are metres. `exact` and `relative` default to zero tolerance;
`range` includes both endpoints. A relative target is the sum of the reference
spans times their `factor` (default 1), plus `offset_m` (default 0). All spans
come from placed meshes. Copies with different reference spans leave the
equation unverified. `forbidden` excludes a material pattern on a present
design, not an absent ID. Preferences are advisory. Explicit whole-object
dimensions and total counts in English or Russian are checked for conflicts
before generation. Unclear prose is not a source of numeric tolerances.

`role_map` maps a stable role to one exact planner design ID, e.g. `sign` →
`panel`, for both files. Omit it for matching names. Mapping alone does not
change a replay's model requests. Unknown or ambiguous names fail; there is
no matching by colour, shape or size. `assembly_report.json` records the
original and normalized input (`design_brief`), identifiers and sources
(`design_record`), and `brief_validation`. Mandatory violations prevent
publication even if the independent checks pass. `verdicts` separates
technical completion, independent conformance and final visual assessment.
A layout preview is not a review of the final render: visual remains
`unverified` even for a technically accepted export.

#### Quality profiles and resource budget (F03)

`make a4 QUALITY=standard` (or `--quality` on `assembly-compose`) selects a
versioned `QualityProfile`. `preview` is byte-for-byte the historical limits:
8,192 assembly triangles, 128/252 direct-mesh vertices/triangles, 512/1,020
procedural, 8–64 ring segments, three recipe operations, 12 designs and a
512² bake. Profiles are resolved once per run and may only **lower** the caps
that freshly leave the profile module. `standard` and `high` currently record
their larger targets in the `deferred` list and run with the preview caps:
their ceilings stay disabled until F04 (binary scene format), F16 (validators)
and F32 (measurements) accept them. A scene records only the enforced caps;
`assembly-rebuild` re-resolves the named profile and a tampered scene fails to
parse instead of silently raising the executor limit.

The run also carries one `RunBudget`: model calls, retries, tokens, seconds,
triangles, texels and bytes. Each LLM call reserves two slots before reaching
the provider and settles real usage afterwards; export charges the placed
triangles and a textured part charges one baked map set. Cancellation and
partial settlement release the unused reservation. Exhaustion stops the step
with `budget_exceeded`, naming the resource, remaining amount and options
such as a coarser profile; the report keeps `budget.used`, `budget.reserved`
and `budget.elapsed_s` next to `metrics`. Array counts, subdivision depth and
whole texture sets are rejected by pre-flight checks before allocation.

#### Independent checks

Pass `--requirements requirements.json` to check independently specified
requirements against the placed meshes and assigned PBR recipes. Without
that file, the CLI checks unambiguous overall dimensions it can extract
deterministically, but passing inferred checks alone leaves conformance
`unverified`. A readable GLB does not imply that the prompt was satisfied.
For example:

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

`part` matches an exact design ID in `assembly_plan.json`. The planner is
asked to name designs by their role (singular English noun), not by material
or primitive shape. Only instance IDs distinguish copies. `size` measures a
world-axis span of every instance of that design, or the whole assembly if
`part` is omitted. `thin_axis` checks the smallest world-axis span of a panel.
`joint` measures where two designs actually touch along one world axis:
`{"id": "seat-joint", "kind": "joint", "a": "seat", "b": "leg", "axis": "z",
"meters": 0.42, "tolerance_m": 0.005}` requires a real contact face, a shared
contact area and a plane within tolerance, so a gap or an overlap fails even
when the parts are otherwise correct. `round` measures circularity of the
cross-section perpendicular to `axis` on the placed mesh; a square section or a
circle rescaled into an ellipse fails, which no uniform-looking `size_m` can
hide. `support` checks that the specified `by` parts are joined below the
supported parts at touching bounds, or checks ground contact if `by` is `null`.
It does not certify stability. `surface` checks the assigned base color and/or
pattern (`uniform`, `noise`, `bands`, `weave`), not lighting or rendered
appearance. `section_span` measures a mesh cut at `fraction` of the placed
part's world `axis` extent along a different `across` axis. `clearance`
checks the minimum clear radius through a part along its centered world axis,
including obstructions inside the opening. `texture` requires both a minimum
base-to-tint difference in at least one sRGB byte channel (`min_rgb_delta`)
and a minimum configured relief (`min_relief_m`). It does not certify the
visibility of the baked pattern under specific lighting.
Use `unverified` with a `detail` for requirements needing visual
review. Requirements do not select a family, supply geometry, or change the
model's plan.

Run strict A4 via the local launcher:

```bash
make a4 REQUIREMENTS=benchmarks/assembly_v1/requirements/plaque-single.json STRICT_ACCEPTANCE=1 SEED=42
```

The launcher rejects missing or invalid requirements before starting the
model. Direct CLI runs use `--requirements`, `--strict-acceptance` and `--seed`.
Strict acceptance requires successful export, structural checks and passing
independent requirements. `--no-blender` still evaluates placed meshes but
cannot publish an accepted result.

Each A4 attempt writes a private staging directory. A complete accepted
bundle appears atomically at `<output>/accepted/<attempt-id>/`; rejected,
unverified and failed attempts belong in `<output>/diagnostics/<attempt-id>/`.
For `make a4`, the output root is the launcher's new `run-*` directory. Each
published directory contains `assembly_report.json` and a manifest of
artifact names, sizes and SHA-256 digests. There are no current-result files
at the output root.

Use `--record-replay` on `assembly-compose` or `scripts/t3d.py a4` to keep
model replies in the private attempt. `assembly-compose --replay PATH` checks
request fingerprints and reproduces the run without an LLM; a changed prompt
or mismatched transcript fails rather than falling back to a provider. Treat
replay files as sensitive — they contain model output.

The versioned [assembly corpus](benchmarks/assembly_v1/corpus.json) has
hand-authored requirements and fixtures. Keep offline verdicts and real-model
measurements separate:

```bash
python -m benchmarks.run_assembly candidates --output out/assembly-a11
python -m benchmarks.run_assembly live --case plaque-single --seed 42 --output out/assembly-a11
python -m benchmarks.run_assembly replay --case plaque-single --recording PATH --output out/assembly-a11
```

The [evaluation protocol](benchmarks/assembly_v1/protocol.json) reserves a
holdout before any live run. Fixed candidates exercise both splits. Live
and replay runs default to development; `live --split holdout` requires
the entire reserved set and its registered seeds. Do not tune prompts
against these cases. `experiment.json` records selection, exclusion reasons,
views and the independent checks (lengths and tolerances in metres, RGB
tolerance in byte values, roundness as a relative error) before sampling.
The descriptive review notes do not count as machine-verified checks.

Use `--baseline PATH` to compare matching cases and configuration. Preserve
`ASSEMBLY_VISUAL_REVIEW=1` for replay if it was set when recording. Compare
`baseline.json` reports within a mode, not across live and recorded replies.
`first_pass_fraction` counts accepted or offline-verified runs without retry
calls over all selected runs, including failures. Stage summaries exclude
reused and skipped steps from their denominators. A missing token count is
unknown, not zero. Artifact bytes come from the publication manifest; GLB
texels count stored base-level images, not instances or color channels.
Step RSS snapshots are cumulative process high-water marks at the end of
each step, not isolated allocations. Peak process-tree RSS is sampled
separately, not a hard memory limit. Fixed seeds do
not guarantee identical outputs across binaries or model versions.

To re-verify a past run without another model call:

```bash
uv run --locked --python 3.12 python -c "
import json
from pathlib import Path
from shapeforge.assembly_acceptance import acceptance_summary

# Newest A11+ run. The launcher also prints the exact path as 'Report: <path>'.
paths = Path('out/t3d').glob('run-*/*/*/assembly_report.json')
report = json.loads(max(paths, key=lambda p: p.stat().st_mtime).read_text())
print(acceptance_summary(report))
"
```

Offline reproduction uses the saved scene, never the model. Pass the attempt
directory printed by the launcher:

```bash
shapeforge assembly-rebuild out/t3d/run-<id>/diagnostics/<attempt-id>/assembly_scene.json -o out/a5-rebuild
```

#### Pass control, targeted edits, relocation and offline rebuild (F30–F31)

`assembly-compose` and `assembly-rebuild` support pass control, deterministic local edits, dry-run preflight, and offline HTML reporting without adding separate per-pass CLIs. Configuration precedence is strictly **`CLI > environment > saved settings > defaults`**.

1. **Start and stop cleanly after a pass** (`--stop-after blockout|primary|secondary|micro`, exit code `4`):

```bash
shapeforge assembly-compose "oak bench with two legs" \
  --quality preview --stop-after primary --seed 42 \
  --max-seconds 600 --max-triangles 4096 --max-map-size 512 \
  -o "out/проект скамья (тест #1)"
```

2. **Preview nodes, cache hits, cost range and missing resources before running** (`--dry-run`):

```bash
shapeforge assembly-compose "oak bench with two legs" --dry-run
shapeforge assembly-compose --resume "out/проект скамья (тест #1)" --quality high --dry-run
```

3. **Browse revisions and stable part/instance IDs**:

```bash
shapeforge assembly-compose --list-revisions -o "out/проект скамья (тест #1)"
```

4. **Apply targeted edits without unnecessary LLM calls** (`all-copies`, `this-instance`, `preserve-shape`, `material-only`):

```bash
# Edit proportions of all copies of `top` and upgrade quality to high:
shapeforge assembly-compose \
  --resume "out/проект скамья (тест #1)/accepted/<attempt-id>/assembly_scene.json" \
  --target top --edit-scope all-copies --set width=0.9 \
  --quality high -o "out/проект скамья (тест #1)/rev2"

# Fork and recolor only one instance (`leg_l`), leaving `leg_r` untouched:
shapeforge assembly-rebuild "out/проект скамья (тест #1)/rev2/assembly_scene.json" \
  --target leg_l --edit-scope this-instance --set base_color=#2b4c7e \
  -o "out/проект скамья (тест #1)/rev3"

# Change only material while keeping geometry frozen:
shapeforge assembly-rebuild "out/проект скамья (тест #1)/rev3/assembly_scene.json" \
  --target top --edit-scope material-only --set roughness=0.35 \
  -o "out/проект скамья (тест #1)/rev4"
```

5. **Move exported files anywhere and verify offline rebuild** (`--mode snapshot` vs `--mode recipe`):

```bash
# Replay accepted frozen snapshot (forbids LLM, simulator & generative plugins) and verify BLEND/GLB after relocation:
shapeforge assembly-rebuild "moved/проект $literal 'ok'/assembly_scene.json" \
  --mode snapshot --verify-round-trip -o "moved/rebuilt"

# Recompute from recipe with explicit executor version verification:
shapeforge assembly-rebuild "moved/проект $literal 'ok'/assembly_scene.json" \
  --mode recipe -o "moved/recomputed"

# Or via Makefile with literal-safe variable passing:
make a4 QUALITY=high STOP_AFTER=primary OUTPUT="out/проект #1"
make a4-rebuild SCENE="moved/assembly_scene.json" MODE=snapshot VERIFY_ROUND_TRIP=1 OUTPUT="moved/rebuilt"
```

Each published attempt writes an autonomous local `user_report.html` (no network/CDN calls, relative URL-encoded links) showing the 4 verdicts separately (**Built**, **Exported**, **Requirements**, **Visual**), failure diagnostics with measurements/targets/part IDs and safe continuation commands, 4 stage views, close-ups, maps, and revision diffs.

| Exit code | Meaning |
| --- | --- |
| `0` | Success / accepted |
| `1` | Technical failure (pipeline, export, or budget error) |
| `2` | Invalid input, contradiction, unknown target ID, or executor mismatch |
| `3` | Scene built technically, but not accepted (`rejected` / `unverified` under `--strict-acceptance`) |
| `4` | Deliberate clean stop after requested `--stop-after` pass (checkpoint saved) |
| `130` | Interrupted (`SIGINT`), confirmed steps checkpointed and child processes stopped |

### Run the parametric pipeline directly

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

### Edit and rebuild a generated scene

A successful export also writes `scene_spec.json`. In a copy of that file, edit
`plan.nodes[].params` (for example, the table's `width` in meters) or the node's
`count`. Then rebuild into a new output directory:

```bash
shapeforge rebuild out/dining/scene_spec.edited.json --output out/dining-edited
```

Rebuild reuses the saved layout and render settings and does not call an LLM.
Both commands reject invalid geometry, out-of-bounds or intersecting placement,
missing supports, and blocked circulation before rendering. To reserve a
passage, pass `generative --layout-rules layout.json` with rectangle coordinates
in meters, for example `{"circulation":[{"min":[-2.4,-1.7],"max":[-1.6,1.7]}]}`.
The report links the new specification and exports and includes object transforms.
Each render/export is written to a fresh `attempts/attempt-…/` subdirectory. A
failed repeat in the same output directory does not overwrite the last successful
files, and its failure report does not claim those files as current outputs.

### Textured oak furniture

With an LLM provider, `shapeforge generative` first plans geometry and then
asks the same model to select presets and requested colors for the instantiated surfaces. For example:

```text
A 1.2 m wide, 70 cm deep, 75 cm tall dining table with an oiled oak top and black powder-coated metal legs.
```

The material step reports unsupported requests instead of substituting a
different finish. Explicit family material parameters in `--constraints` take
priority. `--plan-only` includes material selection, but skips Blender.
Deterministic and explicit-plan runs, including `rebuild`, make no material
model call. See `materials.assignments` and `materials.attempts` in the report.

For a bed, the headboard can use `headboard_material` independently of the
frame's `material`. A prompt such as “a single bed with an oiled oak headboard
and a red duvet” keeps the wood grain on the headboard and colors the cloth
without changing its finish. This works with either headboard geometry mode.

For a `table` node in `scene_spec.json`, set `params.top_material` and/or
`params.leg_material` to `oak_oiled_v1`, then run `shapeforge rebuild`. These
overrides inherit `params.material` when omitted. Set `params.top_bevel` to
`"2mm"` for a softened tabletop edge. The wood runs along the tabletop width
and vertically on the legs; changing dimensions does not stretch the texture.
The bundled 2K color, roughness and OpenGL normal maps are
[Oak Veneer 01](https://polyhaven.com/a/oak_veneer_01) by Jenelle van Heerden /
Poly Haven ([CC0](https://polyhaven.com/license)), at a tile size of 1.83 m.
The preset adds a light oil-finish approximation.

The saved specification keeps the material preset names, including their
versions, and the per-part overrides. Rebuild uses the same local materials
without calling a model; missing texture maps fail the build with a file path
instead of producing a flat-color substitute.

Exported `.blend` files pack the image textures. `.glb` embeds the base color,
roughness and normal maps; the oil finish uses `KHR_materials_clearcoat` and
requires viewer support. GLB does not contain the Blender camera, lights,
world/HDRI, color management or render settings. These limitations are listed
in `generative_report.json` under `render.glb_limitations`.

### Reproduce the local Text → 3D benchmark

Run [the v1 corpus](benchmarks/generative_text_v1.json) with Blender and a local
llama.cpp server. Use a new or empty output directory:

```bash
llama-server --host 127.0.0.1 --port 18080 --model "$GGUF" \
  --alias qwen2.5-3b-instruct --ctx-size 8192 --parallel 1 --temp 0 --no-webui
```

In another terminal:

```bash
uv run --locked --python 3.12 python benchmarks/run_generative_text.py \
  --suite benchmarks/generative_text_v1.json --output out/text-v1 \
  --provider llamacpp --base-url http://127.0.0.1:18080/v1 \
  --model qwen2.5-3b-instruct --blender "$(command -v blender)" --case-timeout 240
```

`summary.json` records per-case reports, checks and end-to-end times. The
benchmark checks object counts, effective dimensions and placement; export
checks cover GLB node content and BLEND/PNG signatures.

Reference run: Qwen2.5-3B-Instruct Q4_K_M GGUF (SHA-256
`626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d`),
llama.cpp build 12359 (`b1b770d90`), Blender 5.3.0, Cycles 160×120, two
samples, denoiser off. One run per prompt and mode:

| Metric | Qwen | Deterministic |
|---|---:|---:|
| Correct constraints on positive cases | 4/6 | 1/6 |
| Validated scenes with checked exports | 4/6 | 5/6 |
| Correct refusals | 3/3 | 3/3 |
| Cases passing all checks | 7/9 | 4/9 |
| Mean latency per case | 5.77 s | 0.74 s |

Qwen failed to plan the standalone dining-surface paraphrase and did not
produce a valid anchored box on the table.

To reproduce the edit on the model-generated dining room, stop the model
server after the benchmark. In a copy of
`out/text-v1/cases/llm/dining-room/scene_spec.json`, set `params.width` to
`1.5` on the `table` node and `count` to `3` on the `chair` node (both under
`plan.nodes`). Save as `out/text-v1/scene_spec.edited.json` and run:

```bash
uv run --locked --python 3.12 shapeforge rebuild \
  out/text-v1/scene_spec.edited.json --output out/text-v1/rebuilt
```

The reference rebuild made zero model calls. Reopening BLEND and importing
GLB in Blender confirmed that the table widened from 1.2 m to 1.5 m, the
chair count dropped from four to three, world bounds and positions matched
the reports, and the preview changed.

### Compare headboard geometry (X3)

Run the [headboard v1 corpus](benchmarks/headboard_v1.json) with local `llm` and Blender:

```bash
uv run --locked --python 3.12 --extra tracing --env-file out/langfuse/client.env \
  python -m benchmarks.run_headboard --output out/headboard-v1
```

Add `--resume` with the same output directory to reuse completed designs.
The benchmark fixes the bed (1.6 × 2.1 × 1.1 m), panel thickness (60 mm), oiled
oak, lighting, and camera. It bypasses planning and material selection to
measure only detail generation. It stops `llm` before rendering and replays
each distinct scene from its saved spec. `comparison.png` shows the renders;
`summary.json` records per-case measurements, model calls, and Langfuse trace IDs.

Reference: Qwen3.5-4B HauhauCS Aggressive Q6_K via llama.cpp; temperature 0,
seed 42, 1,200 output tokens per call; Blender 5.3.0. One result per case and mode.
Silhouette pass means the height error is at most 5% of the full panel height
at each of nine horizontal samples.

| Metric | Stock | Direct mesh | Extruded profile |
|---|---:|---:|---:|
| Feasible silhouettes matched | 0/3 | 0/3 | 3/3 |
| Impossible shape rejected without export | No | Yes | No |
| Exports and offline replay verified (of 4 cases) | 4 | 1 | 4 |
| Cases requiring a retry (of 4) | 0 | 4 | 0 |
| LLM tokens across the corpus | 0 | 22,168 | 2,584 |
| LLM time across the corpus | 0 s | 354.7 s | 26.5 s |
| Mean exported headboard triangles | 12 | 24 | 48 |

Use `HEADBOARD=profile` for custom planar silhouettes. Stock remains the default
for an ordinary bed; `HEADBOARD=mesh` remains experimental. On the impossible
request, the profile model substituted a valid sloping outline for the required
crossing. Geometric validation checks the submitted data, not whether the model
honored every requirement in the prompt.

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