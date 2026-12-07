# TODO — ShapeForge Agentic Architecture

*New architecture: Orchestrator + Tool-Agents + Function Calling*
*Created: 2026-11-28 · Last verified against code: 2026-12-07*

**Status legend:** `[x]` implemented and usable · `[~]` partial/scaffold · `[ ]` not implemented

---

## Current State

- The `photo-to-3d build` CLI now runs `AgentReconstructionPipeline` over the `ReconstructionAgent` DAG; `PhotoTo3DPipeline` remains as a compatibility/library path until Phase 9.2. `GenerativeAgent` runs planner → modeler → layout → render, `KitbashAgent` runs retrieval → composition → validation → render, `SDFAgent` generates/templates, validates, compiles, and builds meshes, and `GNAgent` optionally applies procedural materials (fake-daemon unit tests + real Blender tests). LLM tool routing works against the local model. Existing suite: **538 passed, 2 skipped** (`pytest -q`, 2026-12-07); the default coverage gate passes at **71.43%**.
- The agentic modules (`orchestrator.py`, `llm_clients.py`, `tool_validation.py`, `code_sandbox.py`, `code_api.py`, `code_agent.py`, `generative.py`, `assets.py`, `kitbash.py`, `sdf_safety.py`, `sdf_agent.py`, `gn.py`, `gn_library.py`, `gn_agent.py`, `procedural_materials.py`, `session.py`, `types.py`, `function_schemas.py`, `sdf*.py`, `marching_cubes.py`, `blender/daemon.py`, `blender/procedural_material.py`) are tracked and compile. The daemon/SDF/reconstruction/router/GN/code/generative/kitbash paths are wired internally; `Orchestrator` is exported from `shapeforge/__init__.py`, the kitbash branch runs through `shapeforge compose`, the parametric branch through `shapeforge generative`, the reconstruction DAG through `shapeforge reconstruct` and `photo-to-3d build`, and the catalog through `shapeforge asset`. `PhotoTo3DPipeline` remains only for compatibility until Phase 9.2.
- The daemon client, SDF sandbox/agent/executor, reconstruction DAG, router, validation, GN pipeline, code sandbox, generative pipeline, kitbash pipeline, session store, and LLM adapters are covered by unit tests and Blender integration tests. Automatic checkpointing from `execute_plan()` and resume remain open; generative and kitbash renderers require the caller to start the daemon.
- `BlenderDaemonClient` has a bounded request queue, concurrent callers, a health watchdog, and auto-restart; only the >1h soak gate remains. `add_primitive` no longer double-links the operator-created object; `import_asset` preserves the requested transform when parenting imported meshes.
- `generative.py`, `assets.py`, `kitbash.py`, `sdf_safety.py`, `sdf_agent.py`, `procedural_materials.py`, `gn_agent.py`, `orchestrator.py`, and `function_schemas.py` pass `ruff` and `mypy`; repo-wide checks still report pre-existing errors in other WIP modules (`structures/primitives.py`, `geometry.py`, `imaging/silhouette.py`): **47 ruff errors, 56 mypy errors in 7 files**.
- The configured coverage gate passes: **70.6%** (`pytest -q`); the largest remaining gaps are `sdf_examples.py`, `text_to_scene_prompts.py`, and CLI/report modules.

---

## Vision

**Orchestrator** (LLM planner) → **Function Calling** → **Specialized Tool-Agents** → **Blender Executor**

Пользователь говорит на естественном языке → Оркестратор понимает намерение → Декомпозирует в DAG шагов → Вызывает tool-агентов через function calling → Blender исполняет.

---

## Core Components

| Component | Responsibility | Interface |
|-----------|----------------|-----------|
| **Orchestrator** | Планирование, декомпозиция, выбор ветки, управление контекстом | Function calling → tool-агенты |
| **Blender Executor** | Единый function-calling интерфейс к Blender (daemon) | JSON-RPC / gRPC |
| **Tool-Agents** | Специализированные агенты с собственными промптами и тулзами | Function calling |

---

## Pipeline Branches (Ветки пайплайна)

```
                    ┌─────────────────────┐
                    │   ORCHESTRATOR      │
                    │  (Planner + Router) │
                    └──────────┬──────────┘
                               │
        ┌──────────────────────┼──────────────────────┐
        ▼                      ▼                      ▼
┌───────────────┐      ┌───────────────┐      ┌───────────────┐
│ RECONSTRUCTION│      │  GENERATIVE   │      │    KITBASH    │
│   PIPELINE    │      │   PIPELINE    │      │   PIPELINE    │
├───────────────┤      ├───────────────┤      ├───────────────┤
│ Photo→3D      │      │ Text→Parametric│     │ Asset Retrieval│
│ Gatekeeper→   │      │ Constraints→  │     │ Composer→      │
│ Analyzer→     │      │ Modeler→      │     │ Validator→     │
│ Modeler→Critic│      │ Layout→Render │     │ Layout→Render  │
└───────────────┘      └───────────────┘      └───────────────┘
        │                      │                      │
        └──────────────────────┼──────────────────────┘
                               ▼
                    ┌─────────────────────┐
                    │  ARBITRARY GEOMETRY │
                    │   (3 Sub-Pipelines) │
                    └──────────┬──────────┘
                               │
        ┌──────────────────────┼──────────────────────┐
        ▼                      ▼                      ▼
┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐
│ SDF/IMPLICIT     │  │ GEOMETRY NODES   │  │ CODE SANDBOX     │
│ PIPELINE         │  │ PIPELINE         │  │ PIPELINE         │
├──────────────────┤  ├──────────────────┤  ├──────────────────┤
│ Agent writes     │  │ Agent generates  │  │ Agent writes     │
│ SDF function     │  │ GN node tree JSON│  │ Safe Python code │
│ Marching cubes   │  │ Blender applies  │  │ bmesh/mathutils  │
│ → Mesh           │  │ → Mesh           │  │ → Mesh           │
└──────────────────┘  └──────────────────┘  └──────────────────┘
```

---

## Phase 0: Foundation (Core Infrastructure) — 🟡 partial

- [~] **0.1 Blender Daemon** — long-lived Blender process с JSON-RPC/gRPC интерфейсом
  - [x] JSON-RPC 2.0 server over stdio with request loop and structured errors (`blender/daemon.py`).
  - [x] 20 methods: `add_primitive`, `add_family`, `import_asset`, `add_custom_mesh`, `get_mesh`, `add_sdf_mesh`, `add_geometry_nodes`, `reload_geometry_nodes`, `add_code_mesh`, `boolean`, `bevel`, `transform`, `add_procedural_material`, `set_material`, `set_camera`, `set_lighting`, `render`, `export`, `health_check`, `clear_scene`.
  - [x] `add_family` builds any registry structure through `shapeforge.core.create` and `Builder`.
  - [x] `BlenderDaemonClient` starts Blender, performs JSON-RPC request/response matching, enforces per-call timeouts, drains stderr, and shuts the process down cleanly.
  - [x] Bounded request queue, concurrent callers, per-call timeouts, and response matching.
  - [x] Process watchdog with `health_check`, auto-restart with exponential backoff and restart limit.
  - [x] Fake-daemon tests cover concurrency, late responses, and crash recovery; Blender smoke test covers the real daemon.
  - [~] 5-second soak passed; the required >1 hour soak has not been run yet (`PHOTO3D_SOAK_SECONDS=3600`).
- [~] **0.2 Function Calling Schema** — единая OpenAPI/JSON Schema для всех tool-агентов
  - [x] 34 schemas across 5 categories (`blender` 20, `reconstruction` 4, `generative` 4, `kitbash` 3, `arbitrary_geometry` 3) and `export_openapi()`.
  - [x] Runtime validation through `ToolAgent.execute` and `tool_validation.py`.
  - [ ] No contract test that every daemon method matches its schema.
- [~] **0.3 Orchestrator Core** — planner + router, DAG execution, context management
  - [x] `ExecutionPlan` DAG, topological ordering, sequential executor, `{{step.field}}` artifact resolution.
  - [x] Keyword intent router for 6 branches: reconstruction, generative, kitbash, SDF, geometry nodes, code sandbox.
  - [x] Hardcoded plan templates for each branch.
  - [x] LLM tool router: `Orchestrator.run()` uses `run_with_llm` when a client is configured; fake-LLM tests cover tool calls, validation errors, error budget, legacy `function_call`, and `max_steps`.
  - [x] LLM JSON planning for the generative branch: `GenerativePlanner` validates/repairs plans for up to 3 attempts; the deterministic keyword planner is the no-LLM fallback.
  - [ ] `ExecutionPlan` generation stays template-based; no LLM-produced DAG, retries, parallel execution, or resume from checkpoint.
- [~] **0.4 Session/Context Store** — JSON файлы + in-memory, checkpointing
  - [x] JSON store with LRU cache, atomic writes, plan/context save/load, checkpoints, session listing and cleanup.
  - [x] Store/checkpoint/corruption/cleanup coverage in `tests/test_session.py`.
  - [ ] `execute_plan()` does not call `checkpoint()` automatically; resume path is untested.

---

## Phase 1: Reconstruction Pipeline (Photo→3D) — ✅ implemented

`ReconstructionAgent` now wraps the existing `photo_to_3d` stages. A scripted-vision integration test runs preprocessing, gatekeeper, analyzer, deterministic compilation, and real Blender execution end-to-end.

- [x] 1.1 **Gatekeeper Agent** — `gatekeeper_analyze` runs `PreprocessingStage` + `GatekeeperStage`.
- [x] 1.2 **Analyzer Agent** — `analyzer_decompose` runs `AnalyzerStage` and returns the serialized `ObjectDecomposition`.
- [x] 1.3 **Modeler Agent** — `modeler_build_scene` runs `CoderStage` + `SandboxStage`, producing `.blend`, `.glb`, and renders.
- [x] 1.4 **Critic Agent** — `critic_critique` runs `CriticStage` when renders and generated code exist.
- [x] 1.5 **Integration** — Orchestrator DAG passes image paths/artifacts between steps and stops on the first failed step.
- [x] 1.6 **CLI** — `shapeforge reconstruct photo.jpg --prompt "wooden chair"` runs the DAG through `Orchestrator`, passes provider/vision-model/reference-dimension/critic options, and writes `reconstruction_report.json`; covered by `tests/test_reconstruct_cli.py`.

---

## Phase 2: Generative Design Pipeline (Text→Parametric) — ✅ implemented

`GenerativeAgent` now runs a four-step DAG through `generative.py`; every stage is also callable directly. Unit tests use deterministic planning and a fake daemon; the Blender test renders a room with a table and four chairs.

- [x] 2.1 **Planner Agent** — `plan(prompt, constraints) → PlanDAG`
  - `GenerativePlanner` validates family names/params through the registry, unique ids, acyclic dependencies, roles, and placement modes.
  - LLM path requests strict JSON, repairs validation failures for up to 3 attempts; deterministic keyword/synonym planner (with counts, area parsing, indoor/outdoor inference) is the no-LLM fallback.
  - `PlanDAG` supports `count`, `depends_on`, `placement`, `environment`, and `area`.
- [x] 2.2 **Parametric Modeler Agent** — `instantiate(plan) → SceneSpec`
  - Instantiates through `shapeforge.core.create`, normalizes params to meters, computes local AABBs with `Group.world_bounds()`, expands counts into unique objects, and filters by family.
- [x] 2.3 **Layout Agent** — `layout(scene_spec, rules) → SceneSpec`
  - Deterministic modes: explicit, floor (grid search), wall snapping, anchor stacking, perimeter seating around a table, and seeded Poisson-disk scattering with grid fallback.
  - AABB collision avoidance, area clamping, and rectangular circulation keep-out (`rules["circulation"]`). This is a keep-out solver, not a full NavMesh.
  - Layout warnings are recorded in `SceneSpec.metadata["layout_warnings"]`; repeated runs on serialized scenes are deterministic.
- [x] 2.4 **Render Agent** — `render(scene, settings) → RenderResult`
  - Clears the daemon scene, builds each family through `add_family`, optional ground plane, bounds-fitted ¾ camera, three-point lighting, still render, GLB and BLEND export.
  - Verifies that the daemon actually wrote all three files; engines CYCLES/EEVEE/WORKBENCH.
  - Requires a started `BlenderDaemonClient`; daemon/CLI lifecycle remains Phase 7/9.
- [x] 2.5 **Integration** — `_plan_generative` wires planner → modeler → layout → render with `{{step.field}}` artifacts; `render_scene` was added to `GENERATIVE_FUNCTIONS`.
- [x] 2.6 **Tests** — `tests/test_generative_pipeline.py` (14 unit/integration tests) and `tests/test_generative_e2e_blender.py` (real Blender render). The daemon `add_primitive` double-link bug found by the ground-plane path is fixed.
- [ ] LLM planner is covered with a scripted client; no golden-prompt regression or local-model planning run yet.
- [x] CLI entry point: `shapeforge generative "<prompt>"` runs planner → modeler → layout → render through `Orchestrator` and writes `generative_report.json`.

---

## Phase 3: Kitbash/Assembly Pipeline (Asset Library) — ✅ implemented (lexical index)

`KitbashAgent` now runs retrieval → composition → validation → render. Assets are mesh files with JSON metadata sidecars; the renderer imports them through the Blender daemon. Unit tests use an in-memory catalog and fake daemon; the Blender test exports real GLBs, scans them, composes, validates, imports, and renders.

- [x] 3.1 **Asset Database** — `assets.py`
  - `AssetRecord`: id, path, category, style, tags, description, dimensions/bounds, anchors, placement constraints, content-hash version.
  - `AssetDatabase`: `scan()` over GLB/GLTF/OBJ/FBX/STL, sidecar metadata (`<name>.meta.json` or `<name>.glb.meta.json`), JSON catalog save/load, filters (category/style/surface/tags/max dimensions/height).
  - Search is field-weighted lexical (name/tags/category/style/description/path), deterministic, no embeddings; a vector backend can replace `search()` without changing callers.
  - [~] ChromaDB/embedding index not added: no ChromaDB dependency and no embedding provider in `llm_clients`; lexical search covers the current metadata-only library.
- [x] 3.2 **Retriever Agent** — `AssetRetriever` performs metadata search and MMR diversification (`diversify`, default on; `limit` validated).
- [x] 3.3 **Composer Agent** — `SceneComposer` reuses `SceneSpec`/`SceneLayout`:
  - hero/furniture/prop/wall/scatter roles, count expansion, deterministic element ordering, unique ids;
  - floor placement, wall snapping, anchor stacking (with row offsets for multiple anchored props), perimeter seating (`mode: around`), Poisson-disk scattering, circulation keep-out, AABB collision and bounds;
  - auto-derives elements when constraints omit them (furniture preferred as hero).
- [x] 3.4 **Validator Agent** — `SceneValidator` checks geometry, bounds, collision, floating objects, anchor support, and style coherence. Style issues are warnings; hard issues make `valid=False`. `validator_validate` is strict by default and raises before the render step on errors.
- [x] 3.5 **Integration**
  - `_plan_kitbash` wires retriever → composer → validator → render with artifact references; the render step reuses the generative agent's `render_scene`.
  - Daemon method `import_asset` (GLB/GLTF/OBJ/FBX/STL) parents imported meshes under a named root, preserves the requested transform, and returns mesh count/bounds.
  - `GenerativeRenderer` dispatches `family="asset"` objects to `import_asset`; `import_asset` is added to `BLENDER_FUNCTIONS`.
  - Default catalog: `SHAPEFORGE_ASSET_CATALOG` (default `assets/.shapeforge_catalog.json`), library: `SHAPEFORGE_ASSET_LIBRARY` (default `assets/library`).
- [x] 3.6 **Tests** — `tests/test_kitbash_pipeline.py` (12 unit/fake-daemon tests) and `tests/test_kitbash_e2e_blender.py` (real GLB export → scan → compose → validate → import → render). Layout ordering now places supported objects before scatter, so chairs are placed before trees.
- [x] 3.7 **CLI** — `shapeforge compose "<prompt>"` runs retriever → composer → validator → render through `Orchestrator`, supports `--catalog/--library/--filters/--constraints/--area/--seed`, and writes `render.png`, `scene.glb`, `scene.blend`, and `composition_report.json`; covered by `tests/test_compose_cli.py` (fake daemon) and the real-Blender path by `test_kitbash_e2e_blender.py`.
- [ ] Mesh bbox/anchor extraction and `.meta.json` generation from GLB remain backlog Phase G; dimensions must come from sidecars today.
- [x] CLI: `shapeforge asset scan|list|info|search` (backlog G.7–G.8).
- [ ] Asset import in scene TOML (`type = "asset"`) is not implemented (backlog G.1).

---

## Phase 4: Arbitrary Geometry — SDF/Implicit Pipeline — ✅ implemented

`sdf_safety.py` is the security boundary: generated SDF source is validated as a capability subset, compiled with empty builtins, and only then executed by the agent or the Blender daemon. `SDFAgent` now supports LLM generation with repair, templates, test-point evaluation, and `add_sdf_mesh` execution.

- [x] 4.1 **SDF Function Schema** — Python function signature + whitelisted math ops
  - [x] `SDF = Callable[[float, float, float], float]`; 16 primitives, 6 operations, 13 transforms in `sdf.py`.
  - [x] Strict AST validator: only `def sdf(x, y, z)` or module-level composition ending in `sdf`; no loops/comprehensions/lambdas/classes/try/with/global/del/dunder names; attribute access only through a small `math` facade.
  - [x] Imports are limited to `import math` and `from shapeforge.sdf import ...`, then stripped before compilation; the namespace has `__builtins__ = {}` and only whitelisted math/SDF callables.
  - [x] Limits: 20 KB source, 1000 AST nodes, numeric constants ≤ 1e6, pow exponent ≤ 32; `pow()` calls checked separately.
  - [~] This is an in-process capability sandbox, not an OS process sandbox; CPU cost is bounded by the AST/pow limits, not a wall-clock timeout.
- [x] 4.2 **SDF Agent** — промпт: "напиши SDF для X" → валидация → компиляция
  - [x] `generate`, `validate_sdf`, `compile_sdf`, primitive/operation/transform listing; test-point evaluation.
  - [x] LLM generation with strict source extraction and 3-attempt repair; template fallback for screw thread, gyroid, lattice, spiral, organic blob, default sphere.
  - [x] `add_sdf_mesh` integration with bounds/resolution/transform; `ArbitraryGeometryAgent.sdf_agent_generate` now dispatches to `SDFAgent`.
  - [x] Tests: `tests/test_sdf_safety.py` (26 cases with parametrized hostile sources) and `tests/test_sdf_agent.py` (templates, LLM repair, tool functions, fake daemon).
- [x] 4.3 **Marching Cubes Executor** — Blender side: adaptive octree, dual contouring, sharp features
  - [x] Adaptive octree and uniform grid, vertex interpolation, normals (`marching_cubes.py`).
  - [x] Max-depth leaves are sampled and marked before extraction; unit sphere at resolution 16 now emits 812 vertices / 1656 faces (was 22 triangles).
  - [x] Non-adaptive `adaptive_marching_cubes(adaptive=False)` returns a mesh.
  - [x] `dual_contouring` + `feature_threshold` implemented on a uniform grid via QEF; a sphere is closed and oriented (volume ≈ 4.09).
  - [x] `simplify_mesh()` uses vertex clustering; `remesh()` alternates midpoint subdivision and clustering.
  - [x] `marching_cubes_cell` uses marching tetrahedra for a watertight mesh; the inconsistent lookup tables were removed.
  - [x] `add_sdf_mesh` imports the shared executor; the inline naive implementation was deleted.
  - [x] Tests: `tests/test_marching_cubes.py` (6 tests) and the daemon SDF integration call.
- [x] 4.4 **SDF Library** — примитивы (sphere, box, cylinder), операции (union, diff, intersect, blend), трансформы
  - [x] Primitives: sphere, box, cylinder, cone, torus, plane, hex_prism, capsule, ellipsoid, gyroid, schwarz_p, schwarz_d, lattice, diamond_lattice, screw_thread, spiral.
  - [x] Operations: union, difference, intersection, smooth_union, smooth_difference, smooth_intersection.
  - [x] Transforms: translate, scale, uniform_scale, rotate_x/y/z, twist, bend, repeat, mirror, shell, offset, onion.
- [x] 4.5 **Examples** — screw thread, gyroid, lattice, organic forms
  - [x] 12 examples in `sdf_examples.py`: screw_thread, gyroid, lattice, diamond_lattice, organic_blob, rock, mechanical_part, repeating_pattern, morphing, shell, onion, spiral.
  - [x] All 12 examples validate and compile under `sdf_safety`; screw thread, gyroid, and cubic lattice are built through the real daemon at resolution 24 (`tests/test_sdf_examples_e2e_blender.py`). Unsafe source is rejected by the daemon.

---

## Phase 5: Arbitrary Geometry — Geometry Nodes Pipeline — ✅ implemented

- [x] 5.1 **GN Node Schema** — `GNTreeSpec` validates interface, node ids/types, socket names, links, acyclicity, output node, and version.
- [x] 5.2 **GN Agent** — `GNAgent` prompts the LLM for JSON, validates it, compiles it, and repairs errors for up to 3 attempts.
- [x] 5.3 **GN Compiler** — `build_geometry_nodes_tree` creates interface sockets, nodes, properties, defaults, and links; invalid properties/links raise typed errors instead of being skipped.
- [x] 5.4 **GN Library** — validated `cube`, `scatter`, `brick`, `deform`, and `subdivide` templates.
  - [x] `procedural_materials.py` defines versioned, validated wood/bark/stone/grass specs (colors, roughness, scale, detail, distortion, bump, seed).
  - [x] `blender/procedural_material.py` builds Principled + Texture Coordinate/Mapping + Wave/Noise/Voronoi + ColorRamp + Bump node trees.
  - [x] Daemon `add_procedural_material` creates and optionally assigns a material, returning node types; `GNAgent` accepts `material` and assigns it after `add_geometry_nodes`.
  - [x] Tests: spec/validation unit tests, fake-daemon GN material test, real-Blender test for all four materials plus a rendered wooden cube; `gn_agent_generate` schema carries `material`.
- [x] 5.5 **Versioning** — specs carry a version; `reload_geometry_nodes` swaps an object's node group in place and removes the old group when unused; material specs store `version` in a custom property.
- [ ] Material caching/deduplication and per-instance variation are not implemented; every call creates a new Blender material.

---

## Phase 6: Arbitrary Geometry — Code Sandbox Pipeline — ✅ implemented

- [x] 6.1 **Safe Subset Definition** — `SafeCodeValidator` rejects imports, dangerous names/attributes, classes/lambdas, and oversized ASTs.
- [x] 6.2 **Sandbox Executor** — `CodeSandbox` runs validated code in a separate headless Blender process with timeout, restricted builtins, vertex/face limits, and best-effort memory/CPU limits.
  - `add_code_mesh` in the persistent daemon now validates code and restricts builtins; it remains in-process, so `CodeSandbox` is the safe path for untrusted code.
- [x] 6.3 **Code Agent** — `CodeAgent` prompts the LLM, extracts Python, validates it, executes it, and repairs failures for up to 3 attempts.
- [x] 6.4 **API Surface** — `create_primitive`, `boolean_ops`, `extrude`, `bevel`, `array`, `curve_to_mesh` in `code_api.py`.
- [x] 6.5 **Debug/REPL** — non-interactive repair loop: the agent receives the sandbox error and retries with corrected code. No interactive REPL UI.

---

## Phase 7: Blender Function-Calling Interface — 🟡 server side only

- [~] 7.1 **Blender Daemon** — persistent process, request queue, health monitoring
  - [x] Persistent stdio loop, `health_check`, real async client, `add_family`.
  - [x] Bounded queue, concurrent callers, watchdog health checks, and auto-restart.
  - [~] Short soak passed; >1h soak pending.
- [x] 7.2 **Serialization** — Mesh ↔ JSON (vertices, faces, uvs, normals)
  - [x] `add_custom_mesh` accepts vertices, faces, uvs, normals; `export` supports GLB/GLTF/OBJ/FBX/STL/BLEND.
  - [x] `get_mesh` reads vertices/faces/UVs/normals/materials/transform, supports `world_space`; `tests/test_blender_daemon.py` covers readback and a write→read→write round-trip.
- [~] 7.3 **Error Handling** — structured errors, retry logic, partial results
  - [x] JSON-RPC parse/invalid-request/method-not-found/execution errors with traceback data; real async client.
  - [x] Opt-in per-RPC retries for transport failures (`retries`, `retry_delay`), plus `retry_on_timeout` for idempotent calls; JSON-RPC application errors are never retried.
  - [ ] No partial-result protocol.
- [ ] 7.4 **Performance** — batch operations, async execution, caching

---

## Phase 8: Orchestrator & Agent Framework — 🟡 router + base implemented

- [~] 8.1 **Orchestrator Prompt Engineering** — system prompt, few-shot examples для каждой ветки
  - [x] Per-agent `get_system_prompt()` and a router system prompt listing available tools.
  - [~] Tool-specific prompts exist, but there are no few-shot planning examples or prompt regression tests.
- [x] 8.2 **Function Calling Router** — OpenAI/Gemini/Ollama tool calling abstraction
  - [x] `LLMClient`, OpenAI-compatible client (OpenAI/Ollama/LM Studio), Gemini adapter, and `create_llm_client`.
  - [x] `Orchestrator.run_with_llm` executes tool calls, appends tool results, supports legacy `function_call`, and stops on `max_steps`.
  - [x] Verified against the local model: model called `echo(21)` and summarized the result.
- [x] 8.3 **Agent Base Class** — shared: prompt template, tool schema, validation, retries
  - [x] `ToolAgent.execute` validates arguments against the function schema before dispatch.
  - [x] Router returns validation/execution errors to the model and enforces `max_tool_errors`.
  - [x] `tool_validation.py` covers required fields, types, enums, arrays, nested objects, `oneOf`, and optional nulls.
- [~] 8.4 **Context Management** — session state, conversation history, artifact references
  - [x] `ExecutionContext`, variables, artifacts, `SessionStore` plan/context/checkpoint persistence.
  - [x] Router carries context into the system prompt and stores each tool result as an artifact.
  - [ ] Conversation history is only in-memory; automatic checkpointing is not wired into the executor.
- [ ] 8.5 **Evaluation/Harness** — golden prompts, regression tests для каждого агента
  - Router/validation tests exist; there is no golden-prompt suite for each agent.

---

## Phase 9: Migration & Cleanup — 🟡 partial

- [x] 9.1 **Migrate photo_to_3d** → новый function-calling pipeline — `photo-to-3d build` runs `AgentReconstructionPipeline` (Orchestrator + `ReconstructionAgent`); the adapter preserves `PipelineOutput` and `session_manifest.json`.
- [ ] 9.2 **Deprecate old linear orchestration** — retire the `PhotoTo3DPipeline` wrapper and move its tests to `BasePipeline`/`AgentReconstructionPipeline`; keep `pipeline/stages/`, `agents/`, and `sandbox/`, which the new agent pipeline reuses.
- [x] 9.3 **Update CLI** — `shapeforge compose`, `generative`, `asset`, `reconstruct` and `photo-to-3d build` all run through the new modules.
- [ ] 9.4 **Documentation** — architecture decision records, agent prompt library

---

## Priority Order (updated from actual gaps)

1. **Phase 0.1 residual** — run the manual >1h soak gate (`PHOTO3D_SOAK_SECONDS=3600`).
2. **Phase 9 remainder** — retire `PhotoTo3DPipeline`/old stages (9.2), write ADRs (9.4); CLI migration, mesh readback, and per-RPC retries are complete; Phase 7 partial-result protocol remains.
3. **Backlog G remainder + H** — `type = "asset"` TOML, GLB metadata extraction, asset cache; H.6–H.7 (vector backend) only when an embedding provider exists.
4. **LLM quality gates** — golden prompts, local-model generative/planner runs, prompt regression tests.

---

## Technical Decisions

| Decision | Current state | Next action |
|----------|---------------|-------------|
| Blender RPC | JSON-RPC over stdio server + async client + bounded queue + watchdog/auto-restart + opt-in per-RPC retries; 20 methods incl. `get_mesh` readback | run >1h soak; add a partial-result protocol |
| LLM Provider | OpenAI-compatible + Gemini adapter; router and generative planner execute tools; local model verified for routing, fake-LLM tests for planning | wire provider selection into CLI; golden-prompt tests |
| Generative layout | deterministic AABB/Poisson/wall/anchor/circulation solver in pure Python | add a real NavMesh/constraint solver if indoor scenes need it |
| Asset retrieval | JSON catalog + sidecar metadata + field-weighted lexical search + MMR; content-hash versions | add ChromaDB/embedding backend when an embedding provider exists; auto-extract GLB metadata |
| Asset import | daemon `import_asset` for GLB/GLTF/OBJ/FBX/STL under a named root; renderer dispatch; transform preserved | asset cache, TOML `type = "asset"`, bbox/anchor extraction |
| SDF Representation | capability sandbox (`sdf_safety.py`): strict AST subset, stripped imports, empty builtins, math facade, size/pow limits; in-process, not OS-isolated | add a subprocess/wall-clock sandbox if untrusted multi-tenant execution is required |
| GN Node Format | Formal `GNTreeSpec` + validator + compiler + library + versioned reload; procedural wood/bark/stone/grass materials via `add_procedural_material` | add material cache/dedupe and per-instance variation |
| Sandbox Isolation | Isolated Blender subprocess with AST whitelist, timeout, restricted builtins, and output limits; daemon `add_code_mesh` remains in-process but validated | route or disable the in-process `add_code_mesh` endpoint |
| State Persistence | JSON files + cache + checkpoints; executor does not checkpoint | call checkpoint from executor; add resume test |

---

## Success Criteria

- [~] Orchestrator правильно маршрутизирует 5+ типов запросов — deterministic keyword router covers 6 branches; reconstruction, generative, and kitbash branches run end-to-end DAG tests; SDF/GN/code agents have direct tests but not full DAG runs.
- [x] Text→parametric pipeline работает end-to-end — deterministic planner + registry modeler + deterministic layout + real Blender render/export (`tests/test_generative_e2e_blender.py`).
- [x] Kitbash pipeline работает end-to-end — GLB export → scan/sidecar metadata → MMR retrieval → composition → validation → `import_asset` → render (`tests/test_kitbash_e2e_blender.py`); retrieval is lexical, not ChromaDB.
- [~] LLM planner для генеративной ветки — strict JSON, validation, and 3-attempt repair covered with a scripted client; no golden-prompt suite or local-model planning run.
- [x] SDF pipeline генерирует валидные меши для screw thread, gyroid, lattice — capability sandbox, template/LLM agent, and real-daemon meshes at resolution 24 (`tests/test_sdf_examples_e2e_blender.py`); all 12 examples validate/compile.
- [x] GN pipeline строит brick / scattering / deformation — schema, compiler, agent, library templates, and procedural wood/bark/stone/grass materials are wired and Blender-tested (`tests/test_gn_material_e2e_blender.py`); per-instance material variation remains open.
- [x] Code sandbox исполняет bmesh код безопасно — AST whitelist + isolated Blender subprocess + limits; tested with cube, boolean, curve, timeout, and forbidden code.
- [x] Reconstruction pipeline работает end-to-end через новый интерфейс — scripted vision + real Blender test (`tests/test_reconstruction_e2e_blender.py`); real VLM/CLI wiring still pending.
- [x] Все существующие тесты проходят — 538 passed, 2 skipped (`pytest -q`, 2026-12-07, coverage 71.43%); daemon client, SDF sandbox/agent/executor, reconstruction DAG, router, validation, GN pipeline, code sandbox, generative pipeline, kitbash pipeline, the compose/generative/asset/reconstruct CLI paths, the photo-to-3d agent adapter, and mesh readback have unit/Blender coverage.
- [~] Blender daemon работает стабильно >1 час под нагрузкой — short soak passed; 1h run not performed.
- [~] Хотя бы один integration test на каждый новый модуль — agent pipelines and the daemon are covered; session/checkpoint storage still lacks integration coverage.
- [x] Orchestrator доступен через CLI — `shapeforge compose` (kitbash), `generative` (parametric), `reconstruct` (photo→3D), `asset` (catalog), and `photo-to-3d build` through `AgentReconstructionPipeline`.
