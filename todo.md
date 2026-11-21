# Development Plan: AI Photo-to-3D Studio

> ## ⚠️ Phase Workflow Rules
> 1. **Before starting each phase:** Clarify and align with the user on all debatable points, open questions, and architectural tradeoffs.
> 2. **During execution:** Strictly adhere to the planned tasks for the phase.
> 3. **After completing a phase:** Provide the user with exact commands to run tests and a suggested git commit message.

---

### Phase 1: Pipeline Skeleton & Core Data Contracts
*Foundational data structures, input/output contracts, and pipeline configuration.*
- [x] 1.1. Define Pydantic data schemas for pipeline input parameters (image list, metadata, render settings).
- [x] 1.2. Define data schemas for intermediate and output models (object decomposition, GLB paths, preview renders).
- [x] 1.3. Implement the application configuration module (Blender executable path, environment settings, timeouts).
- [x] 1.4. Create the base abstract pipeline interface and processing stage contracts.
- [x] 1.5. Write unit tests for data contracts, validation rules, and configuration loading.

---

### Phase 2: Headless Blender Execution Engine (CPU)
*Isolated execution of Blender processes without GUI, with output stream capturing.*
- [x] 2.1. Implement automated detection and validation of the Blender executable on host systems.
- [x] 2.2. Build a headless execution runner (`blender -b --python-expr / -P`) with process timeout controls.
- [x] 2.3. Implement a parameter exchange mechanism between the host Python environment and the Blender script (CLI/IPC).
- [x] 2.4. Develop a parser for `stdout` and `stderr` streams with error classification and status tracking.
- [x] 2.5. Write integration tests for headless process invocation, timeout handling, and error capture.

---

### Phase 3: Multi-View Camera Rig & Automated Rendering
*Automated studio lighting, camera positioning, and projection capture.*
- [x] 3.1. Implement center-of-mass calculation and automated camera framing (auto-framing).
- [x] 3.2. Configure a standardized neutral studio lighting setup for the CPU Workbench/Eevee engine.
- [x] 3.3. Create a multi-angle camera rig capturing fixed views (front, side, top, isometric 3/4).
- [x] 3.4. Implement 360-degree turntable sequence generation (frame sequence / GIF / MP4).
- [x] 3.5. Write tests verifying render execution and validating generated image artifacts.

---

### Phase 4: Geometric DSL — Primitives & Spatial Placement
*High-level procedural builder library for constructing parametric 3D bodies.*
- [x] 4.1. Implement the `SceneBuilder` class to manage active scene state and scene lifecycle.
- [x] 4.2. Implement methods for creating parametric primitives (box, cylinder, sphere, cone).
- [x] 4.3. Implement spatial alignment and snapping logic (absolute/relative coordinates, ground plane alignment).
- [x] 4.4. Build grouping and hierarchical parent-child relationship management.
- [x] 4.5. Write tests validating primitive creation, dimensions, and spatial coordinates.

---

### Phase 5: Geometric DSL — Modifiers & Boolean Operations
*Advanced geometry tooling: bevels, chamfers, and constructive solid geometry.*
- [x] 5.1. Implement safe beveling (`Bevel` modifier) with threshold clamps to avoid mesh overlapping.
- [x] 5.2. Implement constructive boolean operations (difference/cutout, union) with automatic cleanup of cutter bodies.
- [x] 5.3. Build symmetric replication utilities (Mirror/Array for table legs, shelves, handles).
- [x] 5.4. Implement mesh sanity validation (verifying non-empty geometries and consistent normals).
- [x] 5.5. Write tests for modifier application, boolean cutouts, and mesh integrity.

---

### Phase 6: PBR Materials & Color Palette Management
*Standardized materials, base colors, and scene export.*
- [x] 6.1. Establish a registry of standard PBR materials (matte plastic, wood, brushed metal, acrylic/glass).
- [x] 6.2. Implement color assignment via HEX/RGB codes with adjustable roughness and metallic values.
- [x] 6.3. Implement scene packaging and export to standard `.glb` / `.gltf` format.
- [x] 6.4. Build automated verification for exported GLB files (validating file header, buffers, and nodes).
- [x] 6.5. Write tests for material assignments and structural validity of exported GLB files.

---

### Phase 7: Input Image Preprocessing & Normalization
*Preparing casual smartphone photos for optimal consumption by Vision models.*
- [x] 7.1. Implement image loading, format validation (JPEG, PNG, WEBP), and EXIF rotation correction.
- [x] 7.2. Normalize image resolutions, aspect ratios, and contrast across input sets.
- [x] 7.3. Construct a unified multi-view contact sheet (collage/grid) for single-pass multi-image prompting.
- [x] 7.4. Implement local background masking (rembg or color thresholding) to isolate object silhouettes.
- [x] 7.5. Write tests handling corrupted, rotated, and mismatched image inputs.

---

### Phase 8: Model Gateway for Local LLMs & Cloud APIs
*Unified client adapter supporting Ollama, llama.cpp, and external AI providers.*
- [x] 8.1. Define an abstract model provider interface supporting text and multimodal (Vision) payloads.
- [x] 8.2. Implement an adapter for local models via Ollama / llama.cpp API (Qwen2-VL, Qwen2.5-Coder).
- [x] 8.3. Implement adapters for cloud providers (OpenAI, Gemini, Anthropic) with model fallback support.
- [x] 8.4. Build a strict JSON extractor capable of extracting valid schemas from conversational markdown responses.
- [x] 8.5. Write unit tests with mocked API responses and malformed payload recovery.

---

### Phase 9: Gatekeeper Agent & Object Feasibility Filter
*Pre-generation screening: validating object type suitability and viewpoint sufficiency.*
- [x] 9.1. Design classification prompts to detect unsupported shapes (organic bodies, human faces, fluid forms).
- [x] 9.2. Implement viewpoint sufficiency assessment (determining whether angles provide enough geometric cues).
- [x] 9.3. Generate actionable user feedback when images are insufficient (specifying which angles to retake).
- [x] 9.4. Implement graceful pipeline early-exit logic with clear user status messages.
- [x] 9.5. Write tests for the gatekeeper classifier using curated sets of supported and unsupported images.

---

### Phase 10: Vision Geometry Analyzer & Object Decomposition
*Deconstructing image sets into structured parametric representations.*
- [x] 10.1. Develop VLM prompts for extracting object bounding boxes and overall aspect ratios.
- [x] 10.2. Decompose objects into structural components (parts list, shape types, positions, orientations).
- [x] 10.3. Extract dominant color codes and surface finishes for each decomposed component.
- [x] 10.4. Validate structural semantic graphs (checking coordinate consistency and preventing impossible overlaps).
- [x] 10.5. Write tests validating decomposition schemas against benchmark JSON responses.

---

### Phase 11: Coder Agent & DSL Script Generator
*Translating parametric specifications into executable Python DSL scripts.*
- [ ] 11.1. Design coder prompts containing `SceneBuilder` documentation, constraints, and import rules.
- [ ] 11.2. Generate clean Python scripts directly from decomposition schemas without external dependencies.
- [ ] 11.3. Implement static code validation using Python AST to detect illegal calls or syntax errors.
- [ ] 11.4. Ensure mandatory pipeline calls exist in generated code (export invocation and render commands).
- [ ] 11.5. Write tests for code generation across reference benchmark objects (table, chair, shelving unit).

---

### Phase 12: Code Execution Sandbox & Self-Healing Runtime
*Safe script execution and automated runtime error correction.*
- [ ] 12.1. Implement isolated script execution in isolated temporary directories with automatic cleanup.
- [ ] 12.2. Capture runtime Python and Blender stack traces during script execution.
- [ ] 12.3. Build a repair agent prompt passing faulty code and error traces to generate corrected scripts.
- [ ] 12.4. Implement an automatic retry mechanism (up to 2 retries) upon execution failures.
- [ ] 12.5. Write tests simulating runtime execution failures and verifying automated self-healing.

---

### Phase 13: End-to-End Core Pipeline (MVP)
*Integrating all core components into a single automated execution pipeline.*
- [ ] 13.1. Build the full-cycle orchestrator: Images -> Gatekeeper -> Vision Decomposition -> Code Generation -> Blender Render & GLB.
- [ ] 13.2. Implement session management saving intermediate artifacts (JSON, generated scripts, logs) in session folders.
- [ ] 13.3. Assemble the final result payload containing paths to all generated artifacts and metadata.
- [ ] 13.4. Implement robust signal/error handling ensuring clean exits and informative diagnostics.
- [ ] 13.5. Write an end-to-end integration test running the complete pipeline against a sample image set.

---

### Phase 14: Visual Critic Agent & Iterative Feedback Loop
*Comparing rendered views against source photos to apply targeted refinements.*
- [ ] 14.1. Pair rendered camera projections with their closest matching source photos.
- [ ] 14.2. Develop visual critic prompts evaluating proportional accuracy, missing details, and color fidelity.
- [ ] 14.3. Translate critic feedback into concrete modification instructions for the Coder agent.
- [ ] 14.4. Implement a single-turn refinement cycle (updating script parameters, re-rendering, and re-exporting).
- [ ] 14.5. Write tests validating critique generation and verified script update execution.

---

### Phase 15: Command Line Interface (CLI) & Inspection Reports
*User-facing command line tooling and visual summary reports.*
- [ ] 15.1. Build CLI commands (`build`, `inspect`, `doctor`) with flexible argument and flag parsing.
- [ ] 15.2. Add terminal progress indicators and structured step-by-step logging.
- [ ] 15.3. Implement an interactive HTML summary report viewer showcasing input photos, renders, and the 3D model.
- [ ] 15.4. Build an environment diagnostics command (`doctor`) checking Blender, local model availability, and Python versions.
- [ ] 15.5. Write tests for CLI argument parsing, execution paths, and HTML report generation.
