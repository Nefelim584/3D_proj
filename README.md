# AI Photo-to-3D Studio

An intelligent system for reconstructing 3D models from a few casual photographs without requiring heavy GPUs or dense point-cloud generation networks.

---

## 🎯 Concept & Purpose

A user takes 3–4 casual smartphone photos of an object from different angles (front, side, perspective) and supplies them to the system.

Instead of attempting to generate raw, noisy meshes using heavy 3D diffusion models (which require expensive GPU servers with tens of gigabytes of VRAM), the system uses an **agentic approach and procedural modeling**:

1. **Vision AI:** Analyzes the camera angles, evaluates object geometry, proportions, and colors, and decomposes the object into structured constructive components.
2. **Coder AI:** Generates clean, parametric code powered by the Blender Python API and a dedicated geometric modeling library (DSL).
3. **Blender Execution Engine (CPU):** Builds geometry, applies materials, executes bevels and cuts, and renders verification views using standard CPU resources.
4. **Visual Feedback Loop:** A visual critic agent compares the resulting renders with the source photos and makes targeted adjustments to the code when needed.

The final output is a clean, optimized 3D asset in `.glb` / `.blend` format, along with a multi-angle preview package.

---

## 💡 Key Principles

* **Zero-GPU / CPU-First:** The tool is designed to run locally on standard hardware. Procedural construction and rendering run on CPU, while AI inference can use lightweight local models ($\le$8B parameters via Ollama/llama.cpp) or external cloud APIs.
* **Clean Topology vs. Hallucinations:** Models are constructed using parametric geometric primitives, bevels, boolean operations, and logical hierarchies, avoiding deformed, non-manifold voxel blobs.
* **Closed-Loop Verification:** The system inspects its own work by rendering the generated model from camera positions matching the original photos and validating visual similarity.
* **Upfront Pipeline Orchestration:** The agent identifies the object type before generation starts. If the geometry is unsupported (e.g., human faces, living creatures, organic shapes), the system informs the user before running compute tasks.

---

## 🛡️ Robust Geometry & Modeling Guardrails

To prevent common AI coding pitfalls when generating parametric 3D scenes, the system enforces automated geometric safeguards:

* **Automatic Bevel Clamping:** When an AI agent specifies a bevel radius that exceeds part thickness (for instance, a 10 cm bevel on a 5 cm board), the DSL automatically calculates the maximum safe geometric limit (`radius <= min(dimensions) / 2 * 0.95`) and clamps it. This prevents mesh self-intersection, overlapping geometry, and inverted normals.
* **Automated Boolean Cutter Lifecycle:** Constructive Solid Geometry (CSG) operations manage cutter bodies automatically. Once an aperture, slot, or notch is carved out (`boolean_cut`), the cutter body is applied and unlinked from the scene, eliminating phantom mesh artifacts in final renders and exported GLB assets.
* **Explicit Parametric Replication:** Symmetrical features (table legs, shelves, arrayed slats) are managed through declarative DSL replicators (`replicate_mirror`, `replicate_quad`, `replicate_linear`), ensuring all parts exist with exact world bounds in the Python scene graph.

---

## 🔄 High-Level Workflow

1. **Input:** Ingestion of 3–4 casual photos from arbitrary angles.
2. **Scene Analysis:** Object classification, viewpoint sufficiency check, and spatial blueprinting.
3. **Structure Synthesis:** Conversion of visual cues into a parametric specification (parts, coordinates, dimensions, materials).
4. **Build & Export:** Code generation, headless Blender execution, asset export (`.glb`), and preview rendering.
5. **Quality Inspection:** Visual comparison against source photos and final asset delivery.
