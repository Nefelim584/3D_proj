# Remediation Plan: AI Photo-to-3D Studio

> ## ⚠️ Phase Workflow Rules
> 1. **Before starting each phase:** Clarify and align with the user on all debatable points, open questions, and architectural tradeoffs.
> 2. **During execution:** Strictly adhere to the planned tasks for the phase.
> 3. **After completing a phase:** Provide the user with exact commands to run tests and a suggested git commit message.

---

### Phase 1: The Default Execution Path Crashes Before Reaching Blender
*`SandboxStage` and `CriticStage` read a configuration attribute that does not exist, so any run that does not inject a mock runner dies with `AttributeError`.*
- [x] 1.1. Fix `context.config.blender.executable_path` → the field is named `executable` (`pipeline/stages/sandbox_stage.py:81`, `pipeline/stages/critic_stage.py:138`).
- [x] 1.2. Route executable resolution through the existing `BlenderConfig.resolve_executable()` instead of reading the raw optional field, so env vars and standard macOS paths are honoured.
- [x] 1.3. Delete `BlenderDetector.find_executable()` as the implicit default in `BlenderRunner.__init__`, or make the two resolution paths share one implementation; today there are two competing discovery mechanisms.
- [x] 1.4. Fail fast with a clear, actionable message when no Blender binary can be resolved, instead of constructing a runner that will fail later.
- [x] 1.5. Add a regression test that constructs `SandboxStage()` with no injected runner and asserts it reaches the runner boundary.

---

### Phase 2: The Test Suite Validates Mocks Instead of the System
*242 tests pass while the primary code path is broken. Every pipeline test injects `runner=mock_runner` or `sandbox=`, so the default construction branch has never executed once.*
- [x] 2.1. Audit `tests/test_photo_to_3d/` and catalogue which production branches are never reached because of injected doubles.
- [x] 2.2. Add default-construction tests for every stage that builds its own collaborators (`SandboxStage`, `CriticStage`, `GatekeeperStage`, `AnalyzerStage`).
- [x] 2.3. Add a smoke test that runs the full pipeline against a real Blender binary, skipped via marker when Blender is absent, so CI can opt in.
- [x] 2.4. Fix `test_build_command_writes_files`: it spawns `shapeforge.cli` in a subprocess that does not inherit `pythonpath = ["src"]` from `pytest.ini_options` and the package is not installed into `.venv`.
- [x] 2.5. Install the project into the development venv (`pip install -e .`) and document it, so subprocess-based tests stop depending on ambient `PYTHONPATH`.
- [x] 2.6. Introduce coverage measurement and set a floor that would have caught Phase 1.

---

### Phase 3: The `.blend` Artifact Is Promised but Never Written
*No `save_as_mainfile` or `save_mainfile` call exists anywhere in `src/`. `blend_path` is structurally always `None`.*
- [x] 3.1. Write the `.blend` file in `SCRIPT_EPILOGUE` using `job_input.output_blend_path` (`coding/compiler.py`).
- [x] 3.2. Report the saved path through `write_job_result(blend_path=...)`; the helper already accepts the argument and nothing passes it.
- [x] 3.3. Decide and document whether the `.blend` is saved before or after modifiers are applied by the GLB export, since export mutates the scene.
- [x] 3.4. Verify the salvage path in `BlenderRunner._salvage_partial_assets` now actually finds a blend file on timeout.
- [x] 3.5. Add a test asserting a non-empty `.blend` reaches `SessionPaths.blend_file` on a successful run.

---

### Phase 4: Render Settings Never Reach the Blender Process
*`--engine`, resolution, projection and turntable options are collected by the CLI, stored in `PipelineInput.render_settings`, and then discarded. The generated script constructs `RenderSettings()` with fresh defaults.*
- [x] 4.1. Add a render-settings field to `BlenderJobInput` (`blender/protocol.py`); `extra_params` exists but is never populated.
- [x] 4.2. Thread `context.input.render_settings` through `SandboxStage` → `SelfHealingSandbox.execute` → `BlenderJobInput`.
- [x] 4.3. Replace `settings = RenderSettings()` in `SCRIPT_EPILOGUE` with the settings carried by the job input.
- [x] 4.4. Implement the missing `CYCLES` branch in `setup_studio_environment`, or remove `CYCLES` from the CLI `choices` list rather than silently ignoring it.
- [x] 4.5. Add a test asserting that a non-default engine and resolution survive the round trip into the generated script.

---

### Phase 5: Parenting Corrupts Object Positions
*`materialize_in_blender` assigns `child_obj.parent = parent_obj` without clearing the parent inverse. DSL positions are absolute world coordinates, so Blender applies the parent transform on top and the child is displaced by the parent's offset.*
- [x] 5.1. Set `child_obj.matrix_parent_inverse = parent_obj.matrix_world.inverted()` when establishing hierarchy (`dsl/builder.py`, step 5 of `materialize_in_blender`).
- [x] 5.2. Apply parenting in topological order so a parent's world matrix is final before children are attached.
- [x] 5.3. Decide whether `ComponentSpec.position` is world-absolute or parent-relative, and state it in the field description; the schema currently does not say.
- [x] 5.4. Add a test that parents two components and asserts the child's resulting world position is unchanged.

---

### Phase 6: Geometry and Camera Helpers Produce Wrong Results
*Several DSL and rig helpers do something other than what their names and docstrings claim.*
- [x] 6.1. Fix `replicate_quad`: it creates four corner copies but leaves the template in `_objects`, yielding five objects. The coder prompt advertises "creates 4 legs".
- [x] 6.2. Fix auto-framing: `calculate_camera_distance` hardcodes `fov_degrees=39.6` while the camera is configured from `settings.focal_length_mm`. These agree only at the 50 mm default.
- [x] 6.3. Account for the render aspect ratio in framing; distance is derived from `max_extent` alone and will crop non-square outputs.
- [x] 6.4. Fix the "Standard 3-Point Light Rig": it deletes three light names but only creates key and fill. Add the rim light or correct the comment.
- [x] 6.5. Fix modifier stack ordering: bevels are added before booleans, then `modifier_apply` is called on the boolean, which Blender warns is not the first modifier.
- [x] 6.6. Make `snap_to_ground` and `align_on_top_of` account for rotation; they use the unrotated bounding box.
- [x] 6.7. Add geometric assertions for each helper rather than tests that only check object counts.

---

### Phase 7: Failures Are Silently Reported as Successes
*Every error path in the agent layer degrades into a result that looks like a pass, which makes the system undebuggable and the reports dishonest.*
- [x] 7.1. Remove the `VisualCriticAgent.critique` fallback that returns `overall_score=0.9, needs_refinement=False` on any exception — that is above the 0.85 acceptance threshold, so a crashed critic reads as "approved".
- [x] 7.2. Replace it with an explicit `critic_unavailable` state that is recorded in the manifest and excluded from scoring.
- [x] 7.3. Replace `except Exception: pass` in `CoderAgent.generate_script` and `refine_script` with logged, typed failures that still fall back but record *why*.
- [x] 7.4. Make `RepairAgent.repair_code` distinguish "model failed", "no code extracted" and "code rejected by validation" instead of returning `None` for all three.
- [x] 7.5. Stop swallowing `OSError` in `BasePipeline._log_message`; a pipeline that cannot write its own log should say so.
- [x] 7.6. Stop promoting `PROCESSING → SUCCESS` unconditionally at the end of `BasePipeline.run`; require that a stage actually produced a model.
- [x] 7.7. Surface a per-stage degradation list in `SessionManifest` and render it in the HTML report.

---

### Phase 8: The Critic Compares Unrelated Image Pairs
*`ViewPairer` matches renders to photos by `view_hint`, but the CLI constructs `ImageInput(path=path)` and nothing can ever set that field. It is always `UNKNOWN`, so pairing always falls through to "next unused source in list order".*
- [x] 8.1. Add a CLI mechanism to label input photos with a view (`front.jpg:front`, or a `--view` flag), so `view_hint` can be set at all.
- [x] 8.2. Make the fallback branch refuse to pair rather than pairing arbitrarily; a wrong pair actively degrades the model, an absent pair only skips refinement.
- [x] 8.3. Infer the view when unlabelled by comparing the render silhouette against each candidate photo silhouette, instead of relying on list order.
- [x] 8.4. Record the pairing confidence in the critic artifact so a low-confidence pair cannot drive a refinement.
- [x] 8.5. Add a test proving that unlabelled inputs no longer produce a `TOP`-render-to-front-photo pair.

---

### Phase 9: The Code Generation Layer Is Redundant Overhead
*`CoderAgent` falls back to `DecompositionCompiler` on every failure, and the compiler produces the same geometry deterministically from the same JSON. The LLM cannot express anything the compiler cannot, because booleans, replication and alignment are absent from the decomposition schema. The generated-code path can only lose.*
- [x] 9.1. Confirm with the user that structured output plus a deterministic compiler replaces Python code generation entirely.
- [x] 9.2. Delete `coding/coder_agent.py`, `coding/ast_validator.py` and `sandbox/repair_agent.py`.
- [x] 9.3. Collapse `SelfHealingSandbox` to a single deterministic execution; the three-tier strategy converges on the same compiler output, so retrying it reproduces the identical failure.
- [x] 9.4. Keep critic parameter patching against the decomposition schema in the deterministic compiler refinement path.
- [x] 9.5. Remove `CODER_SYSTEM_PROMPT`, `SCRIPT_HEADER` string assembly and `ensure_epilogue`; the script becomes a fixed template plus data.
- [x] 9.6. Update the README architecture section, which currently describes five agents including a Coder and a Repair agent.

---

### Phase 10: A Free-Form Primitive List Cannot Describe a Valid Object
*The schema lets the model emit roughly 50 independent numbers for a table. Pydantic validates that dimensions are positive; it cannot validate that legs touch the floor, reach the top, or do not intersect. Structured output removes crashes, not nonsense.*
- [x] 10.1. Adopt typed parametric families as the primary representation, using the existing `shapeforge.Structure` abstraction (`Table` is six numbers plus a material, with legs correct by construction).
- [x] 10.2. Generate JSON schemas automatically from `Structure` dataclass fields and their `ParamSpec` metadata, so the model fills a family rather than inventing a parts list.
- [x] 10.3. Split the vision call in two: first classify the family and symmetry, then fill that family's schema. Do not merge them.
- [x] 10.4. Wire the existing `Structure.validate()` constraints into the pipeline as a hard gate before any Blender invocation.
- [x] 10.5. Add a constraint-repair pass that clamps out-of-range values to the nearest valid configuration instead of rejecting the whole run.
- [x] 10.6. Keep the generic primitive path as an explicit fallback for categories with no family, and mark its output as lower confidence.
- [x] 10.7. Expand the family catalogue beyond furniture to cover the categories the Gatekeeper prompt already advertises as supported.

---

### Phase 11: Materials Are Guessed When They Could Be Measured
*Component colours come from the VLM as hex strings. The dominant colour of an image region is a measurement, not an inference.*
- [x] 11.1. Remove colour and finish from the vision model's output contract.
- [x] 11.2. Sample dominant colours per component region from the source photos and derive `hex_color` directly.
- [x] 11.3. Estimate roughness and metallic from specular highlight statistics, or fall back to a category prior, rather than asking the model.
- [x] 11.4. Correct for the `ImageOps.autocontrast` applied during preprocessing, which shifts the colours being sampled.
- [x] 11.5. Validate the sampled colours against the render in linear space, reusing `ColorConverter.hex_to_linear_rgba`.

---

### Phase 12: The Reported Scale Is Fabricated
*`normalize_to_unit_scale` divides everything so the largest dimension is exactly 1.0, yet `ComponentSpec.dimensions` is documented as "Physical dimensions in meters" and the README advertises dimensions.*
- [x] 12.1. Rename the normalized quantities to proportions and stop labelling them as meters.
- [x] 12.2. Introduce an explicit, optional metric scale resolved from evidence: a reference object, a user-supplied dimension, or EXIF focal length plus subject distance.
- [x] 12.3. Carry a `scale_source` field through to the manifest so a consumer can tell measured from assumed.
- [x] 12.4. Use category priors (a dining table is about 75 cm tall) as a labelled fallback, not as a silent default.
- [x] 12.5. Correct the README comparison table, which claims parametric CAD output without noting the absence of scale.

---

### Phase 13: Nothing in the Pipeline Measures the Photograph
*This is the core problem. There is no camera pose estimation, no segmentation, no multi-view consistency and no reprojection check. Geometry comes entirely from one VLM JSON response; the photos only ever act as prompt context.*
- [x] 13.1. Add subject segmentation to produce a binary silhouette per input photo, and wire in the already-written but unused `FocalCropper`.
- [x] 13.2. Render the candidate model from an approximated camera pose and compute silhouette IoU against each segmented photo.
- [x] 13.3. Replace the VLM critic's numeric score with this objective metric; keep the VLM only for categorical observations it can actually make.
- [x] 13.4. Fit the parametric family from Phase 10 by optimizing its handful of parameters against silhouette IoU with a bounded deterministic coordinate search.
- [x] 13.5. Reduce the vision model's role to family selection plus an optimizer seed, which is what it is actually good at.
- [x] 13.6. Estimate relative camera azimuth per photo so renders are compared against the matching viewpoint rather than a canonical one.
- [x] 13.7. Report the final IoU per view in the manifest and the HTML report as the headline quality number.
- [x] 13.8. Establish a benchmark set with known ground-truth dimensions to track whether changes actually improve accuracy.

---

### Phase 14: The Gatekeeper Demands Evidence the System Cannot Use
*Stage 2 rejects inputs with fewer than two distinct viewpoints, but there is no triangulation anywhere, so the second photo changes nothing except the contact sheet.*
- [x] 14.1. Drop the viewpoint-sufficiency rejection until Phase 13 gives extra views real influence on the geometry.
- [x] 14.2. Re-scope the Gatekeeper's primary question to "is there a parametric family for this subject?", which is a decision the system can act on.
- [x] 14.3. Make the organic-shape rejection cheap and local where possible, instead of spending a VLM call before any compute is committed.
- [x] 14.4. Keep viewpoint checks advisory and driven by the fitting inputs: the silhouette fitter accepts one view and reports missing-view limitations without applying a fixed minimum.
- [x] 14.5. Make `GatekeeperErrorCode` remedies specific, since the current advice asks for angles that would not be used.

---

### Phase 15: Two Unrelated Packages Solve the Same Problem
*`shapeforge` and `photo_to_3d` share zero imports, yet both build Blender scenes from primitives. `pyproject.toml` is named for one; the README documents only the other.*
- [x] 15.1. Decide with the user which scene-construction layer survives; ShapeForge is now the canonical boundary.
- [x] 15.2. Port whatever is uniquely valuable from `photo_to_3d.dsl.SceneBuilder` (safe bevel clamping, CSG cutter lifecycle) into the surviving layer.
- [x] 15.3. Replace the losing package implementation with compatibility wrappers, preserving existing imports while preventing a second implementation from diverging.
- [x] 15.4. Reconcile the distribution description and `[project.scripts]`: ShapeForge remains the distribution and CLI, while `photo-to-3d` is the studio entry point.
- [x] 15.5. Keep the Blender add-on in scope and document it as the measurement-driven ShapeForge authoring interface.

---

### Phase 16: Work Marked Delivered Was Never Wired In
*Several completed checkboxes in the previous plan correspond to code that no caller reaches, or to code that does not exist.*
- [x] 16.1. `FocalCropper` is written, exported and tested, and is now called by the preprocessing silhouette stage.
- [x] 16.2. `BlenderConfig.resolve_executable()` is reachable from default runner construction.
- [x] 16.3. Drop the stale Anthropic adapter claim; the supported cloud providers are OpenAI-compatible and Gemini.
- [x] 16.4. Document the actual CPU colour-threshold silhouette segmentation rather than claiming rembg background masking.
- [x] 16.5. Sweep for other exported-but-unused symbols across the `__init__.py` files; all declared exports resolve.
- [x] 16.6. Remove the leftover assistant-dialogue comments in `blender/runner.py`.

---

### Phase 17: Configuration and Credentials Are Disconnected
*`doctor` reports readiness based on environment variables the pipeline never reads.*
- [x] 17.1. Reconcile credential lookup: provider-specific keys and `PHOTO3D_API_KEY` now feed the same `AppConfig` path used by the pipeline.
- [x] 17.2. Make `doctor` validate the configuration the pipeline will actually construct, not a parallel guess at it.
- [x] 17.3. Fail clearly when a cloud provider is selected without a resolvable key, instead of building a provider with `api_key=None`.
- [x] 17.4. Have `doctor` probe the configured provider and requested model availability, rather than only checking an unrelated service.
- [x] 17.5. Document the full environment variable surface in the README.

---

### Phase 18: The Sandbox Provides No Isolation
*Generated scripts run via `blender -P` in an ordinary process with full `bpy` and `PYTHONPATH` pointed at the repository. The AST validator blocks `os` and `open`, but the project's own script header imports `pathlib`, so arbitrary file writes are one line away.*
- [x] 18.1. Treat isolation as outside the current threat model: post-Phase-9 execution is fixed compiler output plus structured data.
- [x] 18.2. Remove stale validator/security claims; no AST deny-list is presented as a protection boundary.
- [x] 18.3. Retain the real process-boundary controls that exist: explicit Blender executable resolution, timeout, termination, and per-attempt artifact directories.
- [x] 18.4. Describe the stage as deterministic subprocess execution, not as a security sandbox.

---

### Phase 19: The Documentation Describes a System That Does Not Exist
*Several README claims are contradicted by the code, and the remaining ones should be re-checked once the phases above land.*
- [x] 19.1. Keep the `.blend` output claim because Phase 3 is complete, and correct the pipeline diagram to use `GLB + BLEND`.
- [x] 19.2. Correct the test badge to the current verified baseline: 260 passed, 1 skipped.
- [x] 19.3. Remove the self-contained HTML claim; document the external `model-viewer` CDN dependency.
- [x] 19.4. Document that restrictive/offline `file://` environments may not load the CDN-backed model viewer.
- [x] 19.5. Rewrite the comparison table to reflect explicit scale provenance and objective silhouette metrics.
- [x] 19.6. Rewrite the architecture section to match the deterministic compiler, advisory Gatekeeper, and objective critic.
- [x] 19.7. Replace the placeholder clone URL and add the `LICENSE` file referenced by the badge.

---

### Phase 20: Components Sharing a Name Are Silently Discarded
*`DecompositionCompiler.compile` keys components by name in `all_comps` and marks `visited` by name, while `decomposition_from_family` copies ShapeForge part names verbatim. Families that repeat a part name lose most of their geometry and the run still reports success: `dining_set` emits 7 objects out of 41, `house` 4 out of 7, `room` 2 out of 5 — all four walls collapse into one `segment_1`.*
- [x] 20.1. Make component identity unique at construction: assign stable unique names in `decomposition_from_family` (`models/families.py:201`) using the structure's part path, not the bare `part.name`.
- [x] 20.2. Stop using the name as the deduplication key in `DecompositionCompiler.compile` (`coding/compiler.py:137-151`); order components by an index-based topological walk so identical names can never remove geometry.
- [x] 20.3. Reject duplicate names at the schema boundary with an `ObjectDecomposition` model validator, so a malformed decomposition fails loudly instead of silently shrinking.
- [x] 20.4. Make `parent` references resolve against the new unique identity, and fail validation when a parent name does not exist rather than dropping the link.
- [x] 20.5. Add a regression test that compiles every registered family and asserts the number of emitted `builder.add_*` calls equals `len(decomposition.components)`.
- [x] 20.6. Add a `dining_set` / `room` case to the Blender-marked smoke test so the object count is verified in a real scene, not only in the generated source.

---

### Phase 21: An Unhandled Primitive Shape Aborts the Whole Build
*`_compile_component` has branches for BOX, CYLINDER, SPHERE and CONE, but `PrimitiveShape` also defines `plane`, and `sanitize_components` happily maps a model's `"shape": "plane"` onto it. No geometry line is emitted, yet the material line still is, so the script calls `set_material` on an object that was never created and Blender fails the entire session with `ObjectNotFoundError: Object 'wall' not found in scene`.*
- [x] 21.1. Implement the `PLANE` branch in `_compile_component` (`coding/compiler.py:82-106`), or remove `PLANE` from `PrimitiveShape` if the builder has no counterpart.
- [x] 21.2. Make the shape dispatch exhaustive: raise a typed compiler error on an unknown shape instead of falling through to the material block.
- [x] 21.3. Emit the material, bevel and parent lines only when a geometry line was produced for that component.
- [x] 21.4. Restrict `sanitize_components` to shapes the compiler can actually build, falling back to `BOX` for the rest, so one vision response cannot fail a run.
- [x] 21.5. Add a parametrized test over every `PrimitiveShape` member asserting the compiled script both creates and materializes the object.

---

### Phase 22: Model-Controlled Strings Are Interpolated Into Executable Source
*The compiler builds Python by f-string concatenation, and `name` and `parent` originate from the vision model. `sanitize_components` normalizes only spaces and hyphens (`agents/analyzer.py:88-99`) and passes `parent` through raw (`agents/analyzer.py:145`), so a name containing a quote breaks the script or injects statements: `name="leg'); import os; os.system('...'); builder.add_box('x"` compiles into live code. The README's "no LLM-generated Python is executed" guarantee does not hold for the data embedded in the fixed template.*
- [x] 22.1. Decide with the user between escaping every interpolated literal with `repr()` and removing code generation entirely in favour of handing the decomposition to the Blender script as JSON.
- [x] 22.2. Constrain `ComponentSpec.name` and `parent` with a strict pattern validator (`^[a-z0-9_]+$`) at the schema level, so an unsafe value cannot reach the compiler from any caller.
- [x] 22.3. Sanitize `parent` on the same path as `name` in `sanitize_components`, including the uniquification applied in Phase 20.
- [x] 22.4. Quote or reject every remaining string interpolated into the template, including `hex_color` and the scene name.
- [x] 22.5. Add a test that feeds hostile names containing quotes, backslashes, newlines and comment markers, and asserts the compiled script is either rejected or parses to the expected AST with no extra statements.
- [x] 22.6. Correct the README claim so it describes the actual boundary: a fixed template plus validated, escaped data.

---

### Phase 23: Critic Refinement Bypasses Schema Validation
*`apply_critic_updates` assigns fields directly, and `ComponentSpec` does not enable `validate_assignment`, so the "all dimensions strictly positive" validator never runs on the refinement path. The critic can set zero or negative dimensions, out-of-range roughness, or a malformed hex colour. The bare `float(...)` conversions also raise on any non-numeric value from the model, and `family.parameters` is left untouched while the geometry it describes changes.*
- [x] 23.1. Enable `validate_assignment` on `ComponentSpec` and `ColorSpec`, or rebuild the updated component through `model_validate` instead of mutating it (`coding/compiler.py:164-196`).
- [x] 23.2. Guard every `float(...)` coercion over critic-supplied values and skip the individual update on failure rather than failing the stage.
- [x] 23.3. Clamp proposed dimensions and positions to the same bounded ranges the family repair pass uses, so a refinement cannot produce degenerate geometry.
- [x] 23.4. Keep the typed family authoritative: express critic updates as family parameter deltas and re-derive components, or mark `family` as stale and record that in the manifest.
- [x] 23.5. Record rejected and clamped critic updates in the critic artifact so a bad refinement is visible rather than silent.
- [x] 23.6. Add tests covering a zero dimension, a negative dimension, a non-numeric value and an invalid hex colour arriving from the critic.

---

### Phase 24: The User-Supplied Reference Dimension Never Reaches the Family Path
*`VisionAnalyzerAgent.analyze` accepts `reference_dimension_m`, `reference_axis`, `focal_length_mm` and `subject_distance_m`, but the family branch returns `decomposition_from_family(...)` without passing any of them (`agents/analyzer.py:192-216`). Scale is hardcoded to `FAMILY_PARAMETERS` with `meters_per_unit=1.0`. Since the family branch is the primary path after Phase 10, `--reference-dimension` is accepted by the CLI and silently ignored; only the legacy fallback honours it.*
- [x] 24.1. Thread the scale evidence arguments into `decomposition_from_family` and resolve scale through `resolve_scale` on the family path as well.
- [x] 24.2. Define precedence explicitly: an explicit user dimension outranks metric family parameters, and record which one won in `ScaleSpec.evidence`.
- [x] 24.3. Rescale the instantiated family so the referenced axis matches the supplied measurement, instead of only relabelling `meters_per_unit`.
- [x] 24.4. Warn through the degradation list when a reference dimension is supplied but cannot be applied, rather than discarding it quietly.
- [x] 24.5. Add a test asserting that `--reference-dimension 1.4 --reference-axis width` changes the resulting metric width on the family path.

---

### Phase 25: The Objective Metric Is Not Camera-Aligned yet Overrides the Critic
*`SilhouetteMetrics._mask_from_image` thresholds on the mean of four corner pixels with a fixed tolerance of 20 (`imaging/silhouette.py:36-49`), and `iou` resizes the render mask onto the source size with NEAREST, ignoring aspect ratio, framing and field of view (`imaging/silhouette.py:73-84`). The resulting number then overwrites `overall_score` and `proportions_score` and is compared against a 0.85 threshold (`pipeline/stages/critic_stage.py:131-134`), so on real photographs refinement triggers almost every time and pays for an extra Blender run.*
- [x] 25.1. Normalize both masks before comparison — crop to the mask bounding box and scale to a common canvas — so the IoU measures shape agreement rather than framing agreement.
- [x] 25.2. Replace the corner-mean threshold with a segmentation that tolerates textured backgrounds, and report a confidence for the mask itself.
- [x] 25.3. Treat a low-confidence mask the same way low pairing confidence is already treated: record a degradation and skip refinement instead of acting on a meaningless score.
- [x] 25.4. Recalibrate `min_acceptable_score` against the Phase 13.8 benchmark set rather than keeping the inherited 0.85.
- [x] 25.5. Stop overwriting `proportions_score` with the silhouette IoU; keep the objective metric and the categorical observations as separate fields.
- [x] 25.6. Extend `tests/fixtures/silhouette_benchmark.json` with non-square renders and off-centre subjects, and assert the IoU is invariant to pure framing changes.

---

### Phase 26: The Sandbox Still Promises More Than It Delivers
*Phase 18 re-scoped the sandbox to deterministic subprocess execution, but the code kept the old shape: `SelfHealingSandbox` loops `for attempt_idx in range(1, 2)` — exactly one iteration — and `SandboxResult.repair_failures` is never populated. The runner also hands Blender a full copy of `os.environ` (`blender/runner.py:116-123`), so provider API keys enter the child process for no reason.*
- [x] 26.1. Rename `SelfHealingSandbox` to match what it does, keeping a deprecated alias if any caller depends on the old name.
- [x] 26.2. Remove the single-iteration loop and the unused `repair_failures` field, or restore a real retry policy if one is wanted.
- [x] 26.3. Pass Blender an explicit environment allowlist instead of the full parent environment, so credentials stay in the parent process.
- [x] 26.4. Keep `PYTHONPATH` injection explicit and documented, since it is the one variable the child genuinely needs.
- [x] 26.5. Add a test asserting that `PHOTO3D_API_KEY` and `OPENAI_API_KEY` are absent from the environment handed to the subprocess.

---

### Phase 27: Nothing Enforces Quality Automatically
*There is no `.github` directory, no linter, no type checker and no pre-commit configuration. The coverage floor from Phase 2.6 lives in `addopts` (`pyproject.toml:33`), but the command the README documents is `pytest --no-cov`, which disables it. The test badge is maintained by hand. Every bug in Phases 20-25 survives the suite because the compiler has four tests and none of them count emitted objects.*
- [x] 27.1. Add a CI workflow running the test suite with coverage enforced on every push and pull request.
- [x] 27.2. Adopt `ruff` and `mypy` with a configuration committed to `pyproject.toml`, and fix or explicitly baseline the existing findings.
- [x] 27.3. Stop documenting `--no-cov` as the standard command in the README; make the enforced invocation the documented one.
- [x] 27.4. Run the Blender-marked suite in CI against a pinned Blender build, so the real execution path is exercised rather than skipped.
- [x] 27.5. Generate the test badge from the CI result instead of hand-editing the count.
- [x] 27.6. Add targeted tests for the compiler contract itself: object count, shape coverage, name escaping and parent ordering.

---

### Phase 28: Residual Coupling and Diagnostic Debt
*Phase 15 made ShapeForge canonical, but `shapeforge/scene_builder/builder.py` still imports `photo_to_3d.blender.bbox`, `photo_to_3d.materials.*` and `photo_to_3d.models.common`, while `photo_to_3d/dsl/__init__.py` re-exports ShapeForge with a wildcard — the two packages now depend on each other in both directions. Around that, diagnostics stayed thin: `logging` is used in exactly one module, `except Exception: pass` still hides the `result.json` parse failure in the runner, and a new `httpx.AsyncClient` is built per request with no retry policy.*
- [x] 28.1. Break the cycle: move `BoundingBox3D`, the colour and PBR helpers and `PrimitiveShape` into `shapeforge`, leaving `photo_to_3d` as the consumer.
- [x] 28.2. Replace the wildcard re-export in `photo_to_3d/dsl/__init__.py` with an explicit `__all__`, so the compatibility surface is known.
- [x] 28.3. Introduce module-level logging across the pipeline instead of `print` plus the session log file, and route stage diagnostics through it.
- [x] 28.4. Replace the remaining silent `except Exception: pass` blocks — notably the `result.json` parse in `blender/runner.py:198-200` — with logged, typed handling.
- [x] 28.5. Reuse a single `httpx.AsyncClient` per provider instance and add bounded retry with backoff for 429 and 5xx responses.
- [x] 28.6. Truncate the response body carried in `ProviderAPIError`, which currently reaches the manifest in full.
- [x] 28.7. Untrack `.coverage` and `.DS_Store`, which are committed despite being listed in `.gitignore`.
