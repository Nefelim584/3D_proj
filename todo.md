# TODO — ShapeForge Evolution Roadmap

*Phased implementation: each phase = new feature + tests + regression check*

---

## Phase 0: Foundation (DONE ✅)

- [x] **Cycles/HDRI rendering** — `--engine CYCLES`, `--hdri`, `--samples`, denoiser
- [x] **Text-to-Scene generation** — `shapeforge generate "prompt"` with local LLM
- [x] **Few-shot prompting** — 3 built-in examples + asset directory loading
- [x] **TOML validation** — `Scene.load()` before render
- [x] **CLI integration** --build, --render, --glb, --blend flags

**Tests:** All existing tests pass (77% coverage)

---

## Phase 1: Procedural Generation Primitives (CURRENT FOCUS)

*Goal: Expand ShapeForge registry with cinematic primitives — no external assets needed*

### 1.1 Core Primitive Extensions
- [x] **Torus** — donuts, pipes, rings
- [x] **Pipe/HollowCylinder** — pipes, tubes, columns
- [x] **Lathe** — revolution profiles (vases, bowls, columns)
- [x] **Sweep** — profile along 3D path (Frenet frames)
- [ ] **Loft/Sweep** — extrude profile along path
- [ ] **Boolean Operations** — union, difference, intersection (via Blender modifiers)
- [ ] **BezierCurve / Path** — curved walls, roads, cables

### 1.2 Nature Primitives
- [x] **TreeProcedural** — multi-layer crown (3-5 cones), trunk taper, branch stubs
- [ ] **FoliageCluster** — scatter spheres/cones for bushes
- [ ] **GrassPatch** — procedural grass blades (thin boxes/cones)
- [ ] **RockProcedural** — ico-sphere + displacement noise
- [ ] **TerrainSlab** — heightmap-based displacement

### 1.3 Architecture Primitives
- [ ] **WallSegment** — with window/door cutouts (boolean)
- [ ] **WindowFrame** — frame + glass + sill + lintel
- [ ] **DoorFrame** — frame + door panel + handle
- [ ] **StairProcedural** — steps + risers + stringers + railing
- [ ] **RoofTile** — overlapping cone/box array
- [ ] **FenceProcedural** — posts + rails + pickets (parametric)

### 1.4 Material Enhancements
- [ ] **Procedural Wood** — noise-based grain, color variation
- [ ] **Procedural Bark** — cylindrical noise, vertical stretching
- [ ] **Procedural Stone** — voronoi + displacement
- [ ] **Procedural Grass** — gradient + noise
- [ ] **Material Variation** — per-instance random seed for color/roughness

### 1.5 Registration & CLI
- [x] Auto-register all new primitives in `shapeforge.structures`
- [x] `shapeforge types` shows new primitives
- [x] `shapeforge describe` works for new primitives
- [ ] Update few-shot examples in `text_to_scene_prompts.py`

### 1.6 Detail Pipeline (NEW)
- [x] **Bark Displacement** — Geometry Nodes noise displacement on trunks
- [ ] **Leaf Instancing** — Instance on Points for crown layers
- [ ] **Grass Particles** — Particle system on ground slabs
- [ ] **Moss on Vertical** — Normal-based instancing on fence/posts
- [ ] **Branch Curves** — Convert stubs to tapered curves
- [x] **CLI: `shapeforge detail`** — Post-process .blend with detail levels
- [x] **Detail Levels**: none/low/medium/high

**Tests for Phase 1:**
- [x] Unit test: each new primitive builds without error
- [x] Unit test: primitive parameters validation (min/max bounds)
- [x] Integration test: `shapeforge check scene_with_new_primitives.toml`
- [x] Integration test: `shapeforge build --render` with new primitives
- [x] Integration test: `shapeforge detail --level low` applies bark displacement
- [x] Regression: all Phase 0 tests still pass

---

## Phase 2: Asset Import & Management

*Goal: Import external GLB/OBJ as first-class Scene objects*

### 2.1 Asset Import Primitive
- [ ] `type = "asset"` in TOML with `path`, `scale`, `rotation`, `position`
- [ ] GLB/OBJ/FBX import via Blender's `import_scene.gltf` / `import_scene.obj`
- [ ] Auto-extract bounding box, materials, anchor points on import
- [ ] Cache imported assets (avoid re-import on rebuild)

### 2.2 Asset Metadata Sidecar
- [ ] `.meta.json` schema (id, category, style, tags, dimensions, anchor_points, placement_constraints)
- [ ] Auto-generate metadata on first import
- [ ] CLI: `shapeforge asset scan assets/` — batch generate metadata

### 2.3 Asset Library Management
- [ ] `shapeforge asset list` — show available assets with filters
- [ ] `shapeforge asset info <id>` — show metadata
- [ ] Asset versioning (hash-based)

**Tests for Phase 2:**
- [ ] Unit test: import GLB → creates correct mesh + materials
- [ ] Unit test: metadata extraction matches schema
- [ ] Integration test: scene with `type = "asset"` renders correctly
- [ ] Regression: Phase 0-1 tests pass

---

## Phase 3: Asset Library & RAG

*Goal: Build curated asset library with semantic search*

### 3.1 Asset Acquisition Pipeline
- [ ] Download scripts for Poly Haven, Kenney, AmbientCG, Quixel (free)
- [ ] Normalization: convert → GLB, center origin, metric scale, apply transforms
- [ ] Quality filters: polycount limits, texture resolution, UV validity

### 3.2 Metadata Enrichment
- [ ] Auto-tag: category, subcategory, style, materials from filename/path
- [ ] Manual curation: style tags (modern, rustic, scifi, fantasy)
- [ ] Anchor points: compute from mesh (bottom center, top surface, snap points)

### 3.3 Vector Index (RAG)
- [ ] ChromaDB / Qdrant local instance
- [ ] Embedding model: `sentence-transformers/all-MiniLM-L6-v2` (or local Ollama)
- [ ] Index fields: description + tags + style + materials + category
- [ ] MMR (Maximal Marginal Relevance) for diverse retrieval

### 3.4 CLI Tools
- [ ] `shapeforge asset index` — build/rebuild vector index
- [ ] `shapeforge asset search "rustic wooden table"` — semantic search demo
- [ ] `shapeforge asset stats` — library coverage by category/style

**Tests for Phase 3:**
- [ ] Unit test: asset search returns relevant results
- [ ] Unit test: MMR diversification works
- [ ] Integration test: full scan → normalize → index pipeline
- [ ] Regression: Phase 0-2 tests pass

---

## Phase 4: Agentic Scene Composition Pipeline

*Goal: Plan → Retrieve → Compose → Validate → Render*

### 4.1 Planner Agent
- [ ] LLM prompt: user query → structured JSON plan
- [ ] Plan schema: scene_type, key_elements[role, query, count], constraints
- [ ] Few-shot examples for different scene types (archviz, interior, exterior, scifi)

### 4.2 Retriever Agent
- [ ] Query vector DB for each plan element
- [ ] Filter by category, style compatibility
- [ ] Oversample (3x) → MMR diversify → select top-k

### 4.3 Composer (Algorithmic Layout Solver)
- [ ] **Hero placement** — center, oriented to camera
- [ ] **Ground/terrain** — full bounds coverage
- [ ] **Poisson disk sampling** — vegetation, rocks (min distance, exclude zones)
- [ ] **NavMesh/Constraint solver** — furniture inside rooms, on floor, clearance
- [ ] **Anchor snapping** — chair to table, lamp to table, props to surfaces
- [ ] **Collision avoidance** — bbox overlap check + resolution

### 4.4 Validator Agent
- [ ] Hard checks: collisions, bounds, floating objects, missing supports
- [ ] Soft checks (LLM): style coherence, visual balance, composition rules
- [ ] Auto-fix suggestions: "move tree 2m left", "rotate chair 90°"

### 4.5 Pipeline Orchestration
- [ ] `ShapeForgeScenePipeline` class: plan → retrieve → compose → validate → build
- [ ] Retry loop: validate → fix → re-compose (max 3 iterations)
- [ ] Checkpointing: save intermediate state (plan, retrieved, composed)

### 4.6 CLI Integration
- [ ] `shapeforge compose "cozy cabin in autumn forest"` — full pipeline
- [ ] `--plan-only`, `--retrieve-only`, `--dry-run` flags
- [ ] Output: `.blend`, `.glb`, `.png`, plus `composition_report.json`

**Tests for Phase 4:**
- [ ] Unit test: planner outputs valid JSON schema
- [ ] Unit test: composer places objects without collisions
- [ ] Unit test: Poisson disk respects min distance & exclude zones
- [ ] Integration test: full pipeline "wooden table with 4 chairs" → valid scene
- [ ] Integration test: pipeline "cabin in forest" → renders without errors
- [ ] Regression: Phase 0-3 tests pass

---

## Phase 5: Advanced Features & Polish

### 5.1 Lighting & Atmosphere
- [ ] Time-of-day HDRI auto-selection (golden hour, blue hour, noon, night)
- [ ] Volumetric fog / mist (Blender shader)
- [ ] God rays / light shafts

### 5.2 Camera & Composition
- [ ] Rule-of-thirds camera positioning
- [ ] Multiple camera angles (hero, wide, detail)
- [ ] Turntable / flythrough animation export

### 5.3 Post-Processing
- [ ] Blender compositor node setup (color grade, bloom, vignette)
- [ ] Denoiser optimization (OIDN vs OptiX)
- [ ] EXR multi-layer output (beauty, depth, normal, object ID)

### 5.4 Export & Integration
- [ ] USD export for Unreal/Unity/Houdini
- [ ] glTF extensions: KHR_lights_punctual, EXT_mesh_gpu_instancing
- [ ] LOD generation for distant assets

### 5.5 Developer Experience
- [ ] `shapeforge init` — scaffold project with assets/, scenes/, config.yaml
- [ ] Config file: default engine, samples, asset paths, LLM provider
- [ ] Watch mode: `shapeforge watch scene.toml` → auto-rebuild on change

**Tests for Phase 5:**
- [ ] Visual regression tests (compare renders to reference images)
- [ ] Performance benchmarks (polycount, render time, memory)
- [ ] Regression: all previous phases pass

---

## Test Strategy Summary

| Phase | New Tests | Regression Tests |
|-------|-----------|------------------|
| 1 | 15+ unit + 5 integration | Phase 0 |
| 2 | 8 unit + 3 integration | Phase 0-1 |
| 3 | 6 unit + 2 integration | Phase 0-2 |
| 4 | 10 unit + 5 integration | Phase 0-3 |
| 5 | 5 visual + 3 benchmarks | Phase 0-4 |

**Run command after each phase:**
```bash
.venv/bin/pytest -q --tb=short
```

---

## Progress Tracking

```
Phase 0: ████████████████████ 100% ✅
Phase 1: ████████████████░░░░  80% 🔄
Phase 2: ░░░░░░░░░░░░░░░░░░░░  0%
Phase 3: ░░░░░░░░░░░░░░░░░░░░  0%
Phase 4: ░░░░░░░░░░░░░░░░░░░░  0%
Phase 5: ░░░░░░░░░░░░░░░░░░░░  0%
```