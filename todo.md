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
- [ ] 16.1. `FocalCropper` is written, exported and tested but called by no pipeline stage — connect it in Phase 13 or delete it.
- [ ] 16.2. `BlenderConfig.resolve_executable()` is unreachable — resolved in Phase 1.
- [ ] 16.3. The previous plan claims an Anthropic adapter; `gateway/` contains only OpenAI-compatible and Gemini. Implement it or drop the claim.
- [ ] 16.4. The previous plan claims background masking via rembg or colour thresholding; neither is in the dependency list or the preprocessing stage.
- [ ] 16.5. Sweep for other exported-but-unused symbols across the `__init__.py` files.
- [ ] 16.6. Remove the leftover assistant-dialogue comments in `blender/runner.py` (`# (Question 1 -> Option A)` and similar).

---

### Phase 17: Configuration and Credentials Are Disconnected
*`doctor` reports readiness based on environment variables the pipeline never reads.*
- [ ] 17.1. Reconcile credential lookup: `cli/doctor.py` checks `OPENAI_API_KEY` / `GEMINI_API_KEY` / `ANTHROPIC_API_KEY`, while `AppConfig.from_env()` reads only `PHOTO3D_API_KEY`.
- [ ] 17.2. Make `doctor` validate the configuration the pipeline will actually construct, not a parallel guess at it.
- [ ] 17.3. Fail clearly when a cloud provider is selected without a resolvable key, instead of building a provider with `api_key=None`.
- [ ] 17.4. Have `doctor` probe the configured provider and the requested model names, rather than only checking that the Ollama server answers.
- [ ] 17.5. Document the full environment variable surface in the README, which currently names variables that have no effect.

---

### Phase 18: The Sandbox Provides No Isolation
*Generated scripts run via `blender -P` in an ordinary process with full `bpy` and `PYTHONPATH` pointed at the repository. The AST validator blocks `os` and `open`, but the project's own script header imports `pathlib`, so arbitrary file writes are one line away.*
- [ ] 18.1. Decide with the user whether isolation is a real requirement; after Phase 9 the only executed code is template plus data, and the threat model may be empty.
- [ ] 18.2. If it is not required, delete the validator and remove every security claim from the README and prompts rather than keeping a block list that does not hold.
- [ ] 18.3. If it is required, enforce it at the process boundary — a container, a restricted user, or a read-only filesystem — not with an AST deny list.
- [ ] 18.4. Either way, stop describing the stage as a security barrier while it validates only code the project itself generated.

---

### Phase 19: The Documentation Describes a System That Does Not Exist
*Several README claims are contradicted by the code, and the remaining ones should be re-checked once the phases above land.*
- [ ] 19.1. Remove the `.blend` output claim until Phase 3 lands, and the "GLB + Blend" pipeline diagram label with it.
- [ ] 19.2. Correct the test badge: it advertises 176 passed against an actual 242 passed, 1 failed, 1 skipped.
- [ ] 19.3. Stop describing the HTML report as self-contained while `model-viewer` is loaded from a Google CDN; vendor the script or drop the claim.
- [ ] 19.4. Verify the `model-viewer` GLB reference actually loads from a `file://` report, which browsers commonly block.
- [ ] 19.5. Rewrite the "Key Advantages" comparison table once Phase 12 and Phase 13 settle what the system genuinely measures.
- [ ] 19.6. Rewrite the five-agent architecture section to match the post-Phase-9 design.
- [ ] 19.7. Replace the placeholder clone URL and add the `LICENSE` file the badge links to.
