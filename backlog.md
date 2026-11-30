# Backlog — ShapeForge & Photo-to-3D Studio

*Historical roadmap and deferred items, consolidated from the earlier remediation plan.*
*Last updated: 2026-11-30*

---

## Phase A: Silhouette Metric Calibration (Critical Path) ✅ COMPLETE

**Goal:** Make silhouette IoU a trustworthy quality signal that drives refinement correctly.

- [x] A.1 Normalize masks before IoU: crop to mask bbox, scale to common canvas (invariant to framing)
- [x] A.2 Replace corner-mean threshold with robust segmentation (Otsu / adaptive / learned)
- [x] A.3 Add mask confidence score; skip refinement when confidence < threshold
- [x] A.4 Decouple IoU from critic scores: keep `silhouette_iou` and `proportions_score` separate
- [x] A.5 Calibrate `min_acceptable_score` against benchmark set (Phase A.6)
- [x] A.6 Extend `tests/fixtures/silhouette_benchmark.json` with non-square, off-centre, textured-bg cases
- [x] A.7 Assert IoU invariance to pure framing/crop changes in tests

**Verification:** `pytest -q tests/test_photo_to_3d/test_silhouette.py tests/test_photo_to_3d/test_critic.py`

---

## Phase B: Material Measurement (High Value) ✅ COMPLETE

**Goal:** Measure PBR properties from source images instead of inferring from category priors.

- [x] B.1 Sample dominant colour per component region from original (non-autocontrast) images
- [x] B.2 Estimate roughness from specular highlight statistics (glint analysis)
- [x] B.3 Estimate metallic from highlight colour vs. diffuse colour
- [x] B.4 Correct for `ImageOps.autocontrast` applied during preprocessing when sampling (uses `color_reference_path`)
- [x] B.5 Validate sampled colours against renders in linear space (`ColorConverter.hex_to_linear_rgba`)
- [x] B.6 Remove colour/roughness/metallic from vision model output contract
- [x] B.7 Keep category priors only as labelled fallback with `scale_source`-style provenance

**Verification:** `pytest -q tests/test_photo_to_3d/test_materials.py tests/test_photo_to_3d/test_material_sampler.py`

---

## Phase C: Reference Dimension on Family Path (User-Facing Bug) ✅ COMPLETE

**Goal:** Make `--reference-dimension` work end-to-end on the primary (family) code path.

- [x] C.1 Thread `reference_dimension_m`, `reference_axis`, `focal_length_mm`, `subject_distance_m` into `decomposition_from_family`
- [x] C.2 Resolve scale through `resolve_scale` on family path (not just primitive fallback)
- [x] C.3 Define precedence: explicit user dim > metric family params > category prior
- [x] C.4 Rescale instantiated family so referenced axis matches measurement (not just relabel `meters_per_unit`)
- [x] C.5 Warn via degradation list when reference dim supplied but cannot be applied
- [x] C.6 Test: `--reference-dimension 1.4 --reference-axis width` changes metric width on family path

**Verification:** `pytest -q tests/test_photo_to_3d/test_scale.py`

---

## Phase D: Compiler Hardening (Correctness) ✅ COMPLETE

**Goal:** Eliminate remaining compiler failure modes and injection risks.

- [x] D.1 Implement `PLANE` branch in `_compile_component` (uses `builder.add_plane`)
- [x] D.2 Make shape dispatch exhaustive: raise typed error on unknown shape
- [x] D.3 Emit material/bevel/parent lines only when geometry line produced
- [x] D.4 Restrict `sanitize_components` to compiler-supported shapes; fallback to `BOX`
- [x] D.5 Enable `validate_assignment=True` on `ComponentSpec` and `ColorSpec` (already done)
- [x] D.6 Guard every `float(...)` coercion in `apply_critic_updates`; skip individual update on failure
- [x] D.7 Clamp critic proposals to family repair bounds (dimensions 0.0001–100, position ±100, roughness/metallic 0–1)
- [x] D.8 Keep family authoritative: express critic updates as family parameter deltas + re-derive, or mark `family` stale
- [x] D.9 Record rejected/clamped critic updates in critic artifact
- [x] D.10 Test hostile names: quotes, backslashes, newlines, comment markers → script rejected or safe AST
- [x] D.11 Test: zero/negative dims, non-numeric values, invalid hex from critic → caught

**Verification:** `pytest -q tests/test_photo_to_3d/test_coding.py tests/test_photo_to_3d/test_dsl_builder.py`

---

## Phase E: Blender Add-on & Integration Testing (Coverage Gap) ✅ COMPLETE

**Goal:** Exercise the Blender code path that has 0% coverage.

- [x] E.1 Add smoke test: `materialize_in_blender` with parenting → child world position unchanged
- [x] E.2 Add smoke test: `SceneBuilder` round-trip (Python → Blender → GLB → verify mesh counts)
- [x] E.3 Test `CYCLES` engine + HDRI rendering path (`--engine CYCLES --hdri assets/hdri/autumn_forest.hdr`)
- [x] E.4 Test turntable animation export (GIF + WebP)
- [x] E.5 Test bevel-before-boolean modifier ordering fix
- [x] E.6 Test `snap_to_ground` / `align_on_top_of` with rotated objects
- [x] E.7 Verify `.blend` file written and non-empty on success + timeout salvage

**Verification:** `pytest -q -m blender` (requires Blender installed)

---

## Phase F: Procedural Primitives Completion (Phase 1 Remainder) ✅ COMPLETE

**Goal:** Finish the cinematic primitives expansion.

| Primitive | Status | Blockers |
|-----------|--------|----------|
| BezierCurve / Path | ✅ | Curve-to-mesh pipeline implemented |
| FoliageCluster | ✅ | Scatter logic with random distribution |
| GrassPatch | ✅ | Procedural grass blades |
| RockProcedural | ✅ | Icosphere + noise displacement |
| TerrainSlab | ✅ | Heightmap-based displacement |
| WindowFrame | ✅ | Frame + glass + sill + lintel |
| DoorFrame | ✅ | Frame + door panel + handle |
| StairProcedural | ✅ | Steps + risers + stringers + railing |
| RoofTile | ✅ | Overlapping tile array |
| FenceProcedural | ✅ | Posts + rails + pickets |
| Boolean Operations | ❌ | Blender modifier integration (deferred) |
| Procedural Wood/Bark/Stone/Grass materials | ✅ | `procedural_materials.py` + daemon `add_procedural_material` + GN material assignment |
| Per-instance material variation | ❌ | Random seed propagation (deferred) |

**Verification:** `pytest -q tests/test_structures.py` + manual `shapeforge build --render`

---

## Phase G: Asset Import & Management (Phase 2) 🔄 NEXT

**Goal:** Import external GLB/OBJ/FBX as first-class Scene objects.

- [ ] G.1 `type = "asset"` in TOML with `path`, `scale`, `rotation`, `position`, `anchor`
- [~] G.2 GLB/OBJ/FBX import via Blender's `import_scene.gltf` / `import_scene.obj`
  - [x] Daemon `import_asset` handles GLB/GLTF/OBJ/FBX/STL under a named root, preserves the transform, and returns bounds/mesh count (used by the kitbash renderer).
  - [ ] Scene TOML `type = "asset"` and metadata extraction remain open.
- [ ] G.3 Auto-extract bounding box, materials, anchor points on import
- [ ] G.4 Cache imported assets (avoid re-import on rebuild)
- [ ] G.5 `.meta.json` schema: id, category, style, tags, dimensions, anchor_points, placement_constraints
- [ ] G.6 Auto-generate metadata on first import
- [ ] G.7 CLI: `shapeforge asset scan assets/` — batch generate metadata
- [ ] G.8 CLI: `shapeforge asset list` / `shapeforge asset info <id>`
- [ ] G.9 Asset versioning (hash-based)

**Verification:** Scene with `type = "asset"` renders correctly; asset CLI works

---

## Phase H: Asset Library & RAG (Phase 3)

**Goal:** Curated library with semantic search.

- [ ] H.1 Download scripts: Poly Haven, Kenney, AmbientCG, Quixel (free)
- [ ] H.2 Normalization pipeline: → GLB, center origin, metric scale, apply transforms
- [ ] H.3 Quality filters: polycount, texture resolution, UV validity
- [ ] H.4 Auto-tag from filename/path; manual curation for style tags
- [ ] H.5 Anchor points from mesh (bottom center, top surface, snap points)
- [ ] H.6 ChromaDB/Qdrant local instance + embedding model
- [ ] H.7 Index: description + tags + style + materials + category
- [ ] H.8 MMR diversification for retrieval
- [ ] H.9 CLI: `shapeforge asset index`, `shapeforge asset search "query"`, `shapeforge asset stats`

**Verification:** Semantic search returns relevant assets; MMR diversifies

---

## Phase I: Agentic Scene Composition (Phase 4)

**Goal:** Plan → Retrieve → Compose → Validate → Render pipeline.

- [ ] I.1 Planner Agent: user query → structured JSON plan (scene_type, key_elements[role, query, count], constraints)
- [ ] I.2 Retriever Agent: query vector DB per element, filter category/style, oversample → MMR → select top-k
- [ ] I.3 Composer: hero placement, ground coverage, Poisson disk (veg/rocks), NavMesh/constraint solver (furniture), anchor snapping, collision avoidance
- [ ] I.4 Validator Agent: hard checks (collisions, bounds, floating, missing supports) + soft LLM checks (style, balance)
- [ ] I.5 Pipeline orchestration: `ShapeForgeScenePipeline` with retry loop (max 3), checkpointing
- [ ] I.6 CLI: `shapeforge compose "cozy cabin in autumn forest"` — outputs `.blend`, `.glb`, `.png`, `composition_report.json`

**Verification:** "wooden table with 4 chairs" → valid scene; "cabin in forest" → renders without errors

---

## Phase J: Advanced Features & Polish (Phase 5)

- [ ] J.1 Time-of-day HDRI auto-selection (golden hour, blue hour, noon, night)
- [ ] J.2 Volumetric fog/mist (Blender shader)
- [ ] J.3 God rays / light shafts
- [ ] J.4 Rule-of-thirds camera positioning; multi-angle renders (hero, wide, detail)
- [ ] J.5 Turntable / flythrough animation export
- [ ] J.6 Blender compositor node setup (color grade, bloom, vignette)
- [ ] J.7 Denoiser optimization (OIDN vs OptiX)
- [ ] J.8 EXR multi-layer output (beauty, depth, normal, object ID)
- [ ] J.9 USD export for Unreal/Unity/Houdini
- [ ] J.10 glTF extensions: KHR_lights_punctual, EXT_mesh_gpu_instancing
- [ ] J.11 LOD generation for distant assets
- [ ] J.12 `shapeforge init` — scaffold project (assets/, scenes/, config.yaml)
- [ ] J.13 Config file: default engine, samples, asset paths, LLM provider
- [ ] J.14 Watch mode: `shapeforge watch scene.toml` → auto-rebuild

---

## Phase K: Infrastructure & Quality Gates (Ongoing)

- [ ] K.1 Sanitize Blender subprocess env: allowlist only `PYTHONPATH`, strip credentials
- [ ] K.2 Reuse single `httpx.AsyncClient` per provider with retry/backoff for 429/5xx
- [ ] K.3 Truncate response body in `ProviderAPIError` (manifest bloat)
- [ ] K.4 Module-level logging across pipeline; route stage diagnostics through it
- [ ] K.5 Replace remaining silent `except Exception: pass` with logged, typed handling
- [ ] K.6 Untrack `.coverage` and `.DS_Store` from git
- [ ] K.7 Visual regression tests (compare renders to reference images)
- [ ] K.8 Performance benchmarks (polycount, render time, memory)

---

## Test Strategy

| Phase | New Tests | Regression |
|-------|-----------|------------|
| A | 8 unit + 3 integration | All |
| B | 6 unit + 2 integration | All |
| C | 4 unit + 1 integration | All |
| D | 10 unit + 2 integration | All |
| E | 5 blender-marked | All |
| F | 15 unit + 5 integration | All |
| G | 8 unit + 3 integration | A-F |
| H | 6 unit + 2 integration | A-G |
| I | 10 unit + 5 integration | A-H |
| J | 5 visual + 3 benchmarks | A-I |
| K | 4 unit | All |

**Standard verification after each phase:**
```bash
.venv/bin/pytest -q --tb=short
ruff check src tests
mypy src/photo_to_3d src/shapeforge
```

---

## Progress Tracking

```
Phase A (Silhouette):     ████████████████████ 100% ✅
Phase B (Materials):      ████████████████████ 100% ✅
Phase C (Ref Dimension):  ████████████████████ 100% ✅
Phase D (Compiler):       ████████████████████ 100% ✅
Phase E (Blender Tests):  ████████████████████ 100% ✅
Phase F (Primitives):     ████████████████████ 100% ✅
Phase G (Asset Import):   ░░░░░░░░░░░░░░░░░░░░  0%
Phase H (Asset Library):  ░░░░░░░░░░░░░░░░░░░░  0%
Phase I (Composition):    ░░░░░░░░░░░░░░░░░░░░  0%
Phase J (Polish):         ░░░░░░░░░░░░░░░░░░░░  0%
Phase K (Infra):          ████████░░░░░░░░░░░░  40%
```

---

## Priority Order

1. **G** — Asset import & management (next major feature)
2. **H → I** — Asset library & agentic composition (major value adds)
3. **J** — Polish
4. **K** — Ongoing hygiene