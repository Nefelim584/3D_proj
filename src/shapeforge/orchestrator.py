"""ShapeForge Orchestrator Core.

The Orchestrator is the central planner and router that:
1. Understands user intent from natural language
2. Decomposes tasks into DAG of steps
3. Routes to appropriate tool-agents via function calling
4. Manages execution context and state
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime
from typing import Any

from shapeforge.assembly_agent import (
    compose_assembly,
    design_assembly_part,
    generate_assembly_material,
    generate_assembly_part,
    geometry_still_fits,
    material_inputs,
    plan_assembly,
    review_assembly_layout,
)
from shapeforge.assembly_measurements import MeasuredAssemblyClient
from shapeforge.assets import AssetDatabase, default_asset_database
from shapeforge.blender.client import BlenderDaemonClient
from shapeforge.function_schemas import get_schemas_by_category
from shapeforge.generative import (
    GenerativeError,
    GenerativeModeler,
    GenerativePlanner,
    GenerativeRenderer,
    SceneLayout,
    detail_headboards,
    select_scene_materials,
)
from shapeforge.kitbash import AssetRetriever, KitbashError, SceneComposer, SceneValidator
from shapeforge.llm_clients import LLMClient, LLMError
from shapeforge.quality_profile import ProfileError, resolve_profile, use_profile
from shapeforge.session import SessionStore
from shapeforge.tool_validation import ToolValidationError, validate_arguments
from shapeforge.tracing import observation
from shapeforge.types import (
    ExecutionContext,
    ExecutionPlan,
    PipelineBranch,
    PipelineStep,
    StepStatus,
)

logger = logging.getLogger("shapeforge.orchestrator")
_MAX_ASSEMBLY_REPLANS = 5




# ─── Agent Interface ────────────────────────────────────────────────────────


class ToolAgent(ABC):
    """Base class for all tool-agents."""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self.functions: dict[str, Callable] = {}

    @abstractmethod
    def get_system_prompt(self) -> str:
        """Get the system prompt for this agent."""
        pass

    @abstractmethod
    def get_function_schemas(self) -> list[dict[str, Any]]:
        """Get function schemas this agent can call."""
        pass

    def register_function(self, name: str, func: Callable) -> None:
        """Register a callable function."""
        self.functions[name] = func

    async def execute(self, function_name: str, params: dict[str, Any], context: ExecutionContext) -> Any:
        """Validate arguments and execute a registered function."""
        if function_name not in self.functions:
            raise ValueError(f"Function {function_name} not registered in agent {self.name}")
        schema = next(
            (
                item
                for item in self.get_function_schemas()
                if item.get("name") == function_name
            ),
            None,
        )
        if schema is not None:
            validate_arguments(schema.get("parameters", {}), params)
        return await self.functions[function_name](params, context)


# ─── Built-in Agents ────────────────────────────────────────────────────────


class BlenderAgent(ToolAgent):
    """Agent for direct Blender operations via daemon."""

    def __init__(self, daemon_client: BlenderDaemonClient):
        super().__init__("blender", "Direct Blender operations")
        self.daemon = daemon_client
        # Register all Blender functions
        for fname in [
            "add_primitive", "add_family", "import_asset", "add_custom_mesh", "get_mesh", "add_sdf_mesh",
            "add_geometry_nodes", "reload_geometry_nodes", "add_code_mesh", "boolean", "bevel", "transform",
            "add_procedural_material", "set_material",
            "set_camera", "set_lighting", "render", "export", "health_check", "clear_scene"
        ]:
            self.register_function(fname, self._make_daemon_call(fname))

    def _make_daemon_call(self, func_name: str) -> Callable:
        async def caller(params: dict[str, Any], context: ExecutionContext) -> Any:
            return await self.daemon.call(func_name, params)
        return caller

    def get_system_prompt(self) -> str:
        return """You are the Blender Agent. You execute low-level Blender operations
via the ShapeForge Blender Daemon. You can create primitives, custom meshes, SDF meshes,
Geometry Nodes, run code, apply modifiers, transform objects, set materials, cameras,
lighting, render, and export."""

    def get_function_schemas(self) -> list[dict[str, Any]]:
        return get_schemas_by_category("blender")


class ReconstructionError(RuntimeError):
    """A reconstruction stage failed or rejected the input."""


class ReconstructionAgent(ToolAgent):
    """Agent for the photo-to-3D reconstruction pipeline.

    The function-calling surface wraps the existing Photo-to-3D stages so the
    orchestrator can run preprocessing, gatekeeping, analysis, deterministic
    compilation, Blender execution, and criticism as a DAG.
    """

    def __init__(
        self,
        config=None,
        preprocessing=None,
        gatekeeper=None,
        analyzer=None,
        coder=None,
        sandbox=None,
        critic=None,
    ) -> None:
        super().__init__("reconstruction", "Photo-to-3D reconstruction pipeline")
        self.config = config
        self._preprocessing = preprocessing
        self._gatekeeper = gatekeeper
        self._analyzer = analyzer
        self._coder = coder
        self._sandbox = sandbox
        self._critic = critic
        self._contexts: dict[str, Any] = {}
        self.register_function("gatekeeper_analyze", self._gatekeeper_analyze)
        self.register_function("analyzer_decompose", self._analyzer_decompose)
        self.register_function("modeler_build_scene", self._modeler_build_scene)
        self.register_function("critic_critique", self._critic_critique)

    # ─── Stage plumbing ────────────────────────────────────────────────

    def _stage(self, name: str):
        from photo_to_3d.pipeline.stages.analyzer_stage import AnalyzerStage
        from photo_to_3d.pipeline.stages.coder_stage import CoderStage
        from photo_to_3d.pipeline.stages.critic_stage import CriticStage
        from photo_to_3d.pipeline.stages.gatekeeper_stage import GatekeeperStage
        from photo_to_3d.pipeline.stages.preprocessing_stage import PreprocessingStage
        from photo_to_3d.pipeline.stages.sandbox_stage import SandboxStage

        stages = {
            "preprocessing": (self._preprocessing, PreprocessingStage),
            "gatekeeper": (self._gatekeeper, GatekeeperStage),
            "analyzer": (self._analyzer, AnalyzerStage),
            "coder": (self._coder, CoderStage),
            "sandbox": (self._sandbox, SandboxStage),
            "critic": (self._critic, CriticStage),
        }
        current, factory = stages[name]
        if current is None:
            current = factory()
            stages[name] = (current, factory)
            if name == "preprocessing":
                self._preprocessing = current
            elif name == "gatekeeper":
                self._gatekeeper = current
            elif name == "analyzer":
                self._analyzer = current
            elif name == "coder":
                self._coder = current
            elif name == "sandbox":
                self._sandbox = current
            elif name == "critic":
                self._critic = current
        return current

    def _get_context(self, params: dict[str, Any], context: ExecutionContext):
        from pathlib import Path

        from photo_to_3d.config import AppConfig
        from photo_to_3d.models.input import ImageInput, PipelineInput
        from photo_to_3d.pipeline.base import StageContext

        session_id = context.session_id
        cached = self._contexts.get(session_id)
        if cached is not None:
            return cached

        config = self.config or AppConfig.from_env()
        variables = context.variables
        output_dir = params.get("output_dir") or variables.get("output_dir")
        image_paths = params.get("image_paths") or variables.get("image_paths") or []
        if not image_paths:
            raise ReconstructionError("image_paths are required for reconstruction")

        images = [ImageInput(path=Path(path)) for path in image_paths]
        input_data = PipelineInput(
            session_id=session_id,
            images=images,
            object_prompt=params.get("prompt") or variables.get("prompt") or context.user_prompt,
            reference_dimension_m=params.get(
                "reference_dimension_m", variables.get("reference_dimension_m")
            ),
            reference_axis=params.get("reference_axis", variables.get("reference_axis", "height")),
            exif_focal_length_mm=params.get("focal_length_mm", variables.get("focal_length_mm")),
            subject_distance_m=params.get(
                "subject_distance_m", variables.get("subject_distance_m")
            ),
            output_dir=Path(output_dir) if output_dir else None,
        )
        paths = config.create_session_paths(session_id, custom_output_dir=input_data.output_dir)
        paths.ensure_directories()
        stage_context = StageContext(input=input_data, config=config, paths=paths)
        self._contexts[session_id] = stage_context
        return stage_context

    async def _run_stage(self, context, stage_name: str):
        stage = self._stage(stage_name)
        context = await stage.execute(context)
        if context.status.value in {"failed", "rejected", "cancelled"}:
            raise ReconstructionError(context.error_message or f"{stage_name} failed")
        return context

    def stage_context(self, session_id: str):
        """Return the cached :class:`StageContext` for a reconstruction session."""
        return self._contexts.get(session_id)

    # ─── Function-calling methods ──────────────────────────────────────

    async def _gatekeeper_analyze(
        self, params: dict[str, Any], context: ExecutionContext
    ) -> dict[str, Any]:
        stage_context = self._get_context(params, context)
        if not stage_context.metadata.get("normalized_images"):
            stage_context = await self._run_stage(stage_context, "preprocessing")
        stage_context = await self._run_stage(stage_context, "gatekeeper")
        self._contexts[context.session_id] = stage_context
        return {
            "passed": True,
            "gatekeeper": stage_context.metadata.get("gatekeeper", {}),
            "image_paths": [str(image.path) for image in stage_context.input.images],
            "contact_sheet_path": stage_context.metadata.get("contact_sheet_path"),
        }

    async def _analyzer_decompose(
        self, params: dict[str, Any], context: ExecutionContext
    ) -> dict[str, Any]:
        stage_context = self._get_context(params, context)
        if params.get("contact_sheet_path"):
            stage_context.metadata["contact_sheet_path"] = params["contact_sheet_path"]
        hint = params.get("hint")
        if hint:
            stage_context.input.object_prompt = hint
        if stage_context.decomposition is None:
            stage_context = await self._run_stage(stage_context, "analyzer")
        self._contexts[context.session_id] = stage_context

        decomposition = stage_context.decomposition
        if decomposition is None:
            raise ReconstructionError("AnalyzerStage produced no decomposition")
        return {
            "decomposition": decomposition.model_dump(mode="json"),
            "decomposition_path": str(stage_context.paths.decomposition_file),
            "scale": decomposition.scale.model_dump(mode="json"),
            "family": (
                decomposition.family.model_dump(mode="json")
                if decomposition.family is not None
                else None
            ),
        }

    async def _modeler_build_scene(
        self, params: dict[str, Any], context: ExecutionContext
    ) -> dict[str, Any]:
        from photo_to_3d.models.decomposition import ObjectDecomposition

        stage_context = self._get_context(params, context)
        payload = params.get("decomposition")
        if payload:
            stage_context.decomposition = ObjectDecomposition.model_validate(payload)
        if stage_context.decomposition is None:
            raise ReconstructionError("modeler_build_scene requires a decomposition")

        stage_context = await self._run_stage(stage_context, "coder")
        stage_context = await self._run_stage(stage_context, "sandbox")
        self._contexts[context.session_id] = stage_context
        return {
            "script_path": str(stage_context.paths.script_file),
            "model_path": str(stage_context.model_path) if stage_context.model_path else None,
            "blend_path": str(stage_context.blend_path) if stage_context.blend_path else None,
            "renders": [str(render.path) for render in stage_context.renders],
            "generated_code": stage_context.generated_code,
        }

    async def _critic_critique(
        self, params: dict[str, Any], context: ExecutionContext
    ) -> dict[str, Any]:
        from pathlib import Path

        from photo_to_3d.models.common import ViewType
        from photo_to_3d.models.decomposition import ObjectDecomposition
        from photo_to_3d.models.output import RenderArtifact

        stage_context = self._get_context(params, context)
        payload = params.get("decomposition")
        if payload:
            stage_context.decomposition = ObjectDecomposition.model_validate(payload)
        render_paths = params.get("render_paths") or []
        if render_paths and not stage_context.renders:
            stage_context.renders = [
                RenderArtifact(view_name=ViewType.UNKNOWN, path=Path(path), width=1, height=1)
                for path in render_paths
            ]
        if not stage_context.renders or not stage_context.generated_code:
            return {
                "critic_unavailable": True,
                "reason": "critic_critique requires renders and generated_code",
            }

        stage_context = await self._run_stage(stage_context, "critic")
        self._contexts[context.session_id] = stage_context
        return {
            "critic_evaluation": stage_context.metadata.get("critic_evaluation"),
            "critic_score": stage_context.metadata.get("critic_score"),
            "silhouette_iou": stage_context.metadata.get("silhouette_iou"),
            "refinement_applied": stage_context.metadata.get("refinement_applied"),
        }

    def get_system_prompt(self) -> str:
        return """You are the Reconstruction Agent. You run the photo-to-3D pipeline:
1. Gatekeeper: check images for reconstruction suitability
2. Analyzer: decompose images into a parametric object decomposition
3. Modeler: compile the decomposition deterministically and build it in Blender
4. Critic: compare renders with the source photos and optionally refine"""

    def get_function_schemas(self) -> list[dict[str, Any]]:
        return get_schemas_by_category("reconstruction")



class GenerativeAgent(ToolAgent):
    """Agent for text-to-parametric generative design."""

    def __init__(self, daemon_client: Any = None, llm_client: LLMClient | None = None) -> None:
        super().__init__("generative", "Text-to-parametric generative design")
        self.daemon = daemon_client
        self.llm_client = llm_client
        self.planner = GenerativePlanner(llm_client)
        self.modeler = GenerativeModeler()
        self.layout = SceneLayout()
        self.renderer = GenerativeRenderer(daemon_client)
        self.register_function("planner_plan", self._planner_plan)
        self.register_function("assembly_plan", self._assembly_plan)
        self.register_function("assembly_visual_review", self._assembly_visual_review)
        self.register_function("assembly_part_design", self._assembly_part_design)
        self.register_function("assembly_part_geometry", self._assembly_part_geometry)
        self.register_function("assembly_part_material", self._assembly_part_material)
        self.register_function("assembly_compose", self._assembly_compose)
        self.register_function("headboard_detail", self._headboard_detail)
        self.register_function("parametric_modeler_instantiate", self._parametric_modeler_instantiate)
        self.register_function("materials_select", self._materials_select)
        self.register_function("layout_arrange", self._layout_arrange)
        self.register_function("render_scene", self._render_scene)

    async def _planner_plan(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        prompt = str(params.get("prompt") or context.user_prompt or "").strip()
        if not prompt:
            raise GenerativeError("prompt is required")
        constraints = params.get("constraints") or {}
        trace = dict(context.variables.get("planning") or {})
        context.metadata["planning"] = trace
        plan = await self.planner.plan(prompt, constraints, trace=trace)
        return {
            "plan": plan.to_dict(),
            "node_count": len(plan.nodes),
            "environment": plan.environment,
        }

    async def _assembly_plan(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        prompt = context.user_prompt.strip()
        if not prompt:
            raise GenerativeError("prompt is required")
        trace: dict[str, Any] = {}
        context.metadata["assembly_planning"] = trace
        try:
            plan = await plan_assembly(self.llm_client, prompt, trace, repair=params.get("repair"))
        except (GenerativeError, LLMError) as exc:
            trace["error"] = str(exc)
            raise
        return {"assembly_plan": plan}

    async def _assembly_visual_review(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        planner = context.get_artifact(params["planner"])
        trace: dict[str, Any] = {}
        context.metadata["visual_review"] = trace
        if intent := context.variables.get("_visual_layout_intent"):
            trace["layout_intent"] = intent
        try:
            result = await review_assembly_layout(
                self.llm_client, context.user_prompt, planner["assembly_plan"], _assembly_geometries(context), trace,
            )
            if result["verdict"] == "revise":
                trace["plan_conflict"] = {
                    "source": "visual_review",
                    "instances": result["instances"],
                    "diagnostic": result["diagnostic"],
                    "zero_roll_size_m": trace["zero_roll_size_m"],
                    "expected_layout": trace["layout_intent"]["expected_layout"],
                    "observed_layout": trace["observed_layout"],
                    "geometry_only": result["geometry_only"],
                    "axis_constraints": result["axis_constraints"],
                }
                raise GenerativeError(f"layout review requires revision: {result['diagnostic']}")
        except (GenerativeError, LLMError) as exc:
            trace["error"] = str(exc)
            raise
        return {"layout_review": result}

    async def _assembly_part_design(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        planner = context.get_artifact(params["planner"])
        part_id = params["part"]
        brief = await design_assembly_part(self.llm_client, planner["assembly_plan"], part_id)
        return {"part_id": part_id, "brief": brief}

    async def _assembly_part_geometry(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        planner = context.get_artifact(params["planner"])
        part_id = params["part"]
        trace: dict[str, Any] = {}
        context.metadata.setdefault("geometry", {})[part_id] = trace
        plan = planner["assembly_plan"]
        cache = context.variables.get("_assembly_cache")
        feedback = cache["geometry_feedback"].get(part_id) if cache else None
        if feedback is None and cache is not None and (previous := cache["geometry"].get(part_id)) is not None:
            part = next(p for p in plan["parts"] if p["id"] == part_id)
            if geometry_still_fits(part, cache["parts"][part_id], previous["geometry"]):
                _record_assembly_reuse(trace, cache, "geometry", part_id)
                return previous
        try:
            mesh = await generate_assembly_part(
                self.llm_client, plan, part_id, trace, prompt=context.user_prompt, review_feedback=feedback,
            )
        except (GenerativeError, LLMError) as exc:
            trace["error"] = str(exc)
            raise
        return {"part_id": part_id, "geometry": mesh}

    async def _assembly_part_material(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        planner = context.get_artifact(params["planner"])
        part = context.get_artifact(params["geometry"])
        part_id = part["part_id"]
        trace: dict[str, Any] = {}
        context.metadata.setdefault("materials", {})[part_id] = trace
        plan = planner["assembly_plan"]
        cache = context.variables.get("_assembly_cache")
        if cache is not None and (previous := cache["materials"].get(part_id)) is not None:
            current_part = next(p for p in plan["parts"] if p["id"] == part_id)
            original = material_inputs(cache["parts"][part_id], cache["geometry"][part_id]["geometry"])
            if original == material_inputs(current_part, part["geometry"]):
                _record_assembly_reuse(trace, cache, "materials", part_id)
                return previous
        try:
            material = await generate_assembly_material(
                self.llm_client, context.user_prompt, plan, part_id, part["geometry"], trace,
            )
        except (GenerativeError, LLMError) as exc:
            trace["error"] = str(exc)
            raise
        return {"part_id": part_id, "material": material}

    async def _assembly_compose(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        planner = context.get_artifact(params["planner"])
        geometries = _assembly_geometries(context)
        trace: dict[str, Any] = {}
        context.metadata["composition"] = trace
        try:
            result = await compose_assembly(
                self.llm_client, planner["assembly_plan"], geometries, trace, prompt=context.user_prompt,
                axis_constraints=context.metadata.get("visual_review", {}).get("axis_constraints")
                or context.metadata["assembly_planning"].get("axis_constraints"),
            )
        except (GenerativeError, LLMError) as exc:
            trace["error"] = str(exc)
            raise
        return result

    async def _headboard_detail(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        trace: dict[str, Any] = {}
        context.metadata["geometry"] = trace
        plan = await detail_headboards(params["plan"], self.llm_client, trace, mode=params["mode"])
        return {"plan": plan.to_dict()}

    async def _parametric_modeler_instantiate(
        self, params: dict[str, Any], context: ExecutionContext
    ) -> dict[str, Any]:
        payload = params.get("plan")
        if not payload:
            raise GenerativeError("plan is required")
        scene = self.modeler.instantiate(payload, families=params.get("families") or None)
        return {
            "scene_spec": scene.to_dict(),
            "object_count": len(scene.objects),
        }

    async def _materials_select(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        trace: dict[str, Any] = {}
        context.metadata["materials"] = trace
        planning = context.metadata.get("planning", {})
        client = self.llm_client if planning.get("mode") == "llm" else None
        scene = await select_scene_materials(params["scene_spec"], params["plan"], client, trace)
        return {"scene_spec": scene.to_dict()}

    async def _layout_arrange(
        self, params: dict[str, Any], context: ExecutionContext
    ) -> dict[str, Any]:
        payload = params.get("scene_spec")
        if not payload:
            raise GenerativeError("scene_spec is required")
        scene = self.layout.arrange(payload, params.get("rules") or {}, strict=True)
        return {
            "scene_spec": scene.to_dict(),
            "object_count": len(scene.objects),
            "warnings": list(scene.metadata.get("layout_warnings", [])),
        }

    async def _render_scene(
        self, params: dict[str, Any], context: ExecutionContext
    ) -> dict[str, Any]:
        from pathlib import Path

        payload = params.get("scene_spec")
        if not payload:
            raise GenerativeError("scene_spec is required")
        if "blender_executable" in context.variables and not getattr(self.daemon, "is_running", False):
            from photo_to_3d.config import BlenderConfig

            executable = context.variables["blender_executable"] or BlenderConfig().resolve_executable()
            if executable is None:
                raise GenerativeError("Blender not found. Install it or set SHAPEFORGE_BLENDER=/path/to/blender")
            await self.daemon.start_daemon(blender_executable=str(executable))
        output_dir = params.get("output_dir") or (
            Path("out") / "generative" / context.session_id
        )
        result = await self.renderer.render(
            payload,
            output_dir=output_dir,
            settings=params.get("settings") or {},
            daemon_client=self.daemon,
            session_id=context.session_id,
        )
        return result.to_dict()

    def get_system_prompt(self) -> str:
        return """You are the Generative Agent. You handle text-to-parametric design:
1. Planner: Create a validated PlanDAG from the prompt and constraints
2. Parametric Modeler: Instantiate registry families and compute their bounds
3. Materials: Select validated presets for object surfaces without changing geometry
4. Layout: Place objects on the floor, against walls, around anchors, or by scattering
5. Render: Build the scene in Blender, frame a camera, render and export GLB/BLEND"""

    def get_function_schemas(self) -> list[dict[str, Any]]:
        return get_schemas_by_category("generative")


class KitbashAgent(ToolAgent):
    """Agent for asset-based kitbash/assembly pipeline."""

    def __init__(
        self,
        database: AssetDatabase | None = None,
        daemon_client: Any = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        super().__init__("kitbash", "Asset-based kitbash/assembly pipeline")
        self.database = database or AssetDatabase()
        self.daemon = daemon_client
        self.llm_client = llm_client
        self.retriever = AssetRetriever(self.database)
        self.composer = SceneComposer()
        self.validator = SceneValidator()
        self.register_function("retriever_search", self._retriever_search)
        self.register_function("composer_compose", self._composer_compose)
        self.register_function("validator_validate", self._validator_validate)

    async def _retriever_search(
        self, params: dict[str, Any], context: ExecutionContext
    ) -> dict[str, Any]:
        query = str(params.get("query") or context.user_prompt or "").strip()
        if not query:
            raise KitbashError("query is required")
        assets = self.retriever.search(
            query,
            filters=params.get("filters") or {},
            limit=params.get("limit", 20),
            diversify=bool(params.get("diversify", True)),
        )
        return {"assets": [asset.to_dict() for asset in assets], "count": len(assets)}

    async def _composer_compose(
        self, params: dict[str, Any], context: ExecutionContext
    ) -> dict[str, Any]:
        payload = params.get("assets")
        if not payload:
            raise KitbashError("assets are required")
        scene = self.composer.compose(
            payload,
            constraints=params.get("constraints") or {},
            area=params.get("area"),
        )
        return {
            "scene_spec": scene.to_dict(),
            "object_count": len(scene.objects),
            "warnings": list(scene.metadata.get("layout_warnings", [])),
            "elements": scene.metadata.get("composition", {}).get("elements", []),
        }

    async def _validator_validate(
        self, params: dict[str, Any], context: ExecutionContext
    ) -> dict[str, Any]:
        payload = params.get("scene_spec")
        if not payload:
            raise KitbashError("scene_spec is required")
        report = self.validator.validate(payload, checks=params.get("checks") or None)
        if bool(params.get("strict", True)) and not report.valid:
            errors = [issue.message for issue in report.issues if issue.severity == "error"]
            raise KitbashError("validation failed: " + "; ".join(errors))
        return {**report.to_dict(), "scene_spec": payload}

    def get_system_prompt(self) -> str:
        return """You are the Kitbash Agent. You handle asset-based assembly:
1. Retriever: Search the asset catalog with metadata search and MMR diversification
2. Composer: Place assets with the shared deterministic layout engine
3. Validator: Check collisions, bounds, floating objects, anchors, and style coherence"""

    def get_function_schemas(self) -> list[dict[str, Any]]:
        return get_schemas_by_category("kitbash")


class ArbitraryGeometryAgent(ToolAgent):
    """Agent for arbitrary geometry generation (SDF, GN, Code)."""

    def __init__(
        self,
        daemon_client: BlenderDaemonClient,
        llm_client: LLMClient | None = None,
        code_agent=None,
        gn_agent=None,
        sdf_agent=None,
    ):
        super().__init__("arbitrary_geometry", "Arbitrary geometry generation")
        self.daemon = daemon_client
        self.llm_client = llm_client
        self.code_agent = code_agent
        self.gn_agent = gn_agent
        self.sdf_agent = sdf_agent
        self.register_function("sdf_agent_generate", self._sdf_agent_generate)
        self.register_function("gn_agent_generate", self._gn_agent_generate)
        self.register_function("code_agent_generate", self._code_agent_generate)

    async def _sdf_agent_generate(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        from shapeforge.sdf_agent import SDFAgent

        description = str(params.get("description") or "").strip()
        sdf_code = params.get("sdf_code")
        if not description and not sdf_code:
            raise ValueError("description or sdf_code is required")
        agent = self.sdf_agent or SDFAgent(
            llm_client=self.llm_client,
            daemon_client=self.daemon,
        )
        return await agent.generate(
            description,
            sdf_code=sdf_code,
            primitives=params.get("primitives") or [],
            operations=params.get("operations") or [],
            name=str(params.get("name") or f"sdf_{uuid.uuid4().hex[:8]}"),
            bounds=params.get("bounds"),
            resolution=params.get("resolution", 64),
            transform=params.get("transform"),
        )

    async def _gn_agent_generate(
        self, params: dict[str, Any], context: ExecutionContext
    ) -> dict[str, Any]:
        from shapeforge.gn_agent import GNAgent

        description = str(params.get("description", "")).strip()
        node_tree = params.get("node_tree")
        if not description and node_tree is None:
            raise ValueError("description or node_tree is required")
        try:
            version = int(params.get("version", 1))
        except (TypeError, ValueError) as exc:
            raise ValueError("version must be an integer") from exc

        agent = self.gn_agent or GNAgent(
            llm_client=self.llm_client,
            daemon_client=self.daemon,
        )
        result = await agent.generate(
            description or "geometry nodes tree",
            node_tree=node_tree,
            name=str(params.get("name", "gn_object")),
            version=version,
            material=params.get("material"),
        )
        return result

    async def _code_agent_generate(
        self, params: dict[str, Any], context: ExecutionContext
    ) -> dict[str, Any]:
        from pathlib import Path

        from shapeforge.code_agent import CodeAgent

        description = str(params.get("description", "")).strip()
        python_code = params.get("python_code")
        if not description and not python_code:
            raise ValueError("description or python_code is required")

        output_dir = params.get("output_dir") or (
            Path("out") / "code_sandbox" / f"code_{uuid.uuid4().hex[:8]}"
        )
        agent = self.code_agent or CodeAgent(llm_client=self.llm_client)
        result = await agent.generate(
            description or "custom geometry",
            output_dir,
            python_code=python_code,
            name=str(params.get("name", "code_mesh")),
        )
        return {
            "success": result.success,
            "object_id": result.object_id,
            "glb_path": str(result.glb_path) if result.glb_path else None,
            "blend_path": str(result.blend_path) if result.blend_path else None,
            "vertex_count": result.vertex_count,
            "face_count": result.face_count,
            "attempts": result.attempts,
            "error": result.error,
            "code": result.code,
            "duration_seconds": result.duration_seconds,
        }

    def get_system_prompt(self) -> str:
        return """You are the Arbitrary Geometry Agent. You generate geometry through three sub-pipelines:
1. SDF/Implicit: Write SDF functions, triangulated via marching cubes
2. Geometry Nodes: Generate GN node trees, executed natively in Blender
3. Code Sandbox: Write safe Python/bmesh code, executed in Blender"""

    def get_function_schemas(self) -> list[dict[str, Any]]:
        return get_schemas_by_category("arbitrary_geometry")


# ─── Orchestrator ───────────────────────────────────────────────────────────


def profile_from_context(context: dict[str, Any] | None) -> Any:
    """One enforced profile per run; an invalid name must fail before any model call."""
    name = (context or {}).get("quality_profile", "preview")
    if not isinstance(name, str):
        raise ProfileError("quality_profile must be a profile name")
    return resolve_profile(name) if name != "preview" else None


def _record_assembly_reuse(
    trace: dict[str, Any], cache: dict[str, Any], stage: str, part_id: str,
) -> None:
    previous = cache["traces"][stage][part_id]
    trace.update({key: previous[key] for key in ("method", "pattern", "warnings") if key in previous})
    trace.update(attempts=0, validation_errors=[], reused_from_round=previous.get("reused_from_round", cache["round"]))


def _assembly_round(context: ExecutionContext, round_number: int, plan: dict[str, Any] | None) -> dict[str, Any]:
    metadata = context.metadata

    def summary(trace: dict[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in trace.items() if key != "rejected_payloads"}

    planning = summary(metadata["assembly_planning"])
    visual_review = metadata.get("visual_review")
    composition = summary(metadata.get("composition", {}))
    parts = {
        stage: {part_id: summary(trace) for part_id, trace in metadata.get(stage, {}).items()}
        for stage in ("geometry", "materials")
    }
    traces = (planning, visual_review or {}, composition, *parts["geometry"].values(), *parts["materials"].values())
    return {
        "round": round_number,
        "model_calls": sum(trace.get("model_calls", trace.get("attempts", 0)) for trace in traces),
        "retries_within_round": sum(max(0, trace.get("attempts", 0) - 1) for trace in traces),
        "planning": planning, "composition": composition, **parts,
        **({"visual_review": visual_review} if visual_review is not None else {}),
        **({"plan": plan} if plan is not None else {}),
    }


def _assembly_geometries(context: ExecutionContext) -> dict[str, dict[str, Any]]:
    return {
        artifact["part_id"]: artifact["geometry"]
        for artifact in context.artifacts.values()
        if "geometry" in artifact and "part_id" in artifact
    }


def _assembly_cache(
    previous: ExecutionContext, plan: dict[str, Any], round_number: int, conflict: dict[str, Any],
) -> dict[str, Any]:
    affected = set(conflict["instances"]) if conflict.get("geometry_only") else set()
    return {
        "round": round_number,
        "parts": {part["id"]: part for part in plan["parts"]},
        "geometry": {a["part_id"]: a for a in previous.artifacts.values() if "geometry" in a},
        "geometry_feedback": {
            instance["part"]: conflict["diagnostic"] for instance in plan["instances"] if instance["id"] in affected
        },
        "materials": {a["part_id"]: a for a in previous.artifacts.values() if "material" in a},
        "traces": previous.metadata,
    }


def _step_evidence(
    step: PipelineStep, params: dict[str, Any], context: ExecutionContext, result: Any, *, include_content: bool,
) -> dict[str, Any]:
    """Keep validation evidence in metadata; attach results only in content mode."""
    evidence: dict[str, Any] = {"result": result} if include_content else {}
    section = None
    key = None
    if step.function == "assembly_plan":
        section = "assembly_planning"
    elif step.function == "assembly_visual_review":
        section = "visual_review"
    elif step.function == "assembly_part_geometry":
        section, key = "geometry", params.get("part")
    elif step.function == "assembly_part_material":
        section = "materials"
        geometry = context.get_artifact(params["geometry"]) if "geometry" in params else None
        if geometry is not None:
            key = geometry["part_id"]
        elif isinstance(result, dict):
            key = result.get("part_id")
    elif step.function == "assembly_compose":
        section = "composition"
    if section is not None:
        traces = context.metadata.get(section)
        if isinstance(traces, dict):
            trace = traces.get(key) if key is not None else traces
        else:
            trace = traces
        if isinstance(trace, dict):
            if include_content and section == "visual_review" and (preview := trace.get("preview_png")):
                # The Langfuse SDK uploads data URIs as media, linked to this observation.
                evidence["layout_preview"] = f"data:image/png;base64,{preview}"
            evidence["trace"] = (
                {key: value for key, value in trace.items() if key != "preview_png"}
                if section == "visual_review" else trace
            )
    return evidence


class Orchestrator:
    """Main orchestrator that plans, routes, and executes pipelines."""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        *,
        daemon_client: Any = None,
        asset_database: AssetDatabase | None = None,
        reconstruction_config: Any = None,
    ):
        self.llm_client = llm_client
        self.daemon_client = (
            daemon_client if daemon_client is not None else BlenderDaemonClient()
        )
        self.asset_database = asset_database
        self.reconstruction_config = reconstruction_config
        self.agents: dict[str, ToolAgent] = {}
        self._register_default_agents()
        self.session_store = SessionStore()

    def _register_default_agents(self) -> None:
        """Register default tool-agents."""
        database = (
            self.asset_database
            if self.asset_database is not None
            else default_asset_database()
        )
        self.agents["blender"] = BlenderAgent(self.daemon_client)
        self.agents["reconstruction"] = ReconstructionAgent(config=self.reconstruction_config)
        self.agents["generative"] = GenerativeAgent(self.daemon_client, llm_client=self.llm_client)
        self.agents["kitbash"] = KitbashAgent(
            database,
            daemon_client=self.daemon_client,
            llm_client=self.llm_client,
        )
        self.agents["arbitrary_geometry"] = ArbitraryGeometryAgent(
            self.daemon_client, llm_client=self.llm_client
        )

    def register_agent(self, agent: ToolAgent) -> None:
        """Register a custom tool-agent."""
        self.agents[agent.name] = agent

    def classify_intent(self, prompt: str) -> PipelineBranch:
        """Classify user intent to determine pipeline branch."""
        prompt_lower = prompt.lower()

        # Reconstruction keywords
        if any(kw in prompt_lower for kw in ["photo", "image", "reconstruct", "3d from", "picture"]):
            return PipelineBranch.RECONSTRUCTION

        # Generative keywords
        if any(kw in prompt_lower for kw in ["design", "create", "generate", "parametric", "procedural"]):
            return PipelineBranch.GENERATIVE

        # Kitbash keywords
        if any(kw in prompt_lower for kw in ["asset", "kitbash", "assemble", "library", "place", "arrange"]):
            return PipelineBranch.KITBASH

        # Arbitrary geometry keywords
        if any(kw in prompt_lower for kw in ["sdf", "signed distance", "implicit", "marching cubes"]):
            return PipelineBranch.SDF
        if any(kw in prompt_lower for kw in ["geometry nodes", "gn ", "node tree"]):
            return PipelineBranch.GEOMETRY_NODES
        if any(kw in prompt_lower for kw in ["bmesh", "python code", "script", "custom mesh"]):
            return PipelineBranch.CODE_SANDBOX

        # Default to generative for open-ended prompts
        return PipelineBranch.GENERATIVE

    def create_plan(
        self,
        prompt: str,
        branch: PipelineBranch | None = None,
        context: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> ExecutionPlan:
        """Create execution plan from user prompt."""
        if branch is None:
            branch = self.classify_intent(prompt)

        session_id = session_id or str(uuid.uuid4())[:8]
        plan = ExecutionPlan(
            session_id=session_id,
            user_prompt=prompt,
            branch=branch,
            metadata=context or {},
        )

        # Build plan based on branch
        if branch == PipelineBranch.RECONSTRUCTION:
            plan.steps = self._plan_reconstruction(prompt, session_id, context)
        elif branch == PipelineBranch.GENERATIVE:
            plan.steps = self._plan_generative(prompt, session_id, context)
        elif branch == PipelineBranch.ASSEMBLY:
            plan.steps = [PipelineStep(
                id=f"{session_id}_planner",
                name="Assembly Planning",
                agent="generative",
                function="assembly_plan",
            )]
        elif branch == PipelineBranch.KITBASH:
            plan.steps = self._plan_kitbash(prompt, session_id, context)
        elif branch in (PipelineBranch.SDF, PipelineBranch.GEOMETRY_NODES, PipelineBranch.CODE_SANDBOX):
            plan.steps = self._plan_arbitrary_geometry(prompt, session_id, branch)
        else:
            plan.steps = self._plan_generative(prompt, session_id)

        return plan

    def _plan_reconstruction(
        self,
        prompt: str,
        session_id: str,
        context: dict[str, Any] | None = None,
    ) -> list[PipelineStep]:
        """Plan for reconstruction pipeline."""
        context = context or {}
        image_paths = context.get("image_paths", [])
        output_dir = context.get("output_dir")
        reference_dimension_m = context.get("reference_dimension_m")
        reference_axis = context.get("reference_axis", "height")

        gatekeeper_id = f"{session_id}_gatekeeper"
        analyzer_id = f"{session_id}_analyzer"
        modeler_id = f"{session_id}_modeler"

        steps = [
            PipelineStep(
                id=gatekeeper_id,
                name="Gatekeeper Analysis",
                agent="reconstruction",
                function="gatekeeper_analyze",
                params={
                    "image_paths": image_paths,
                    "prompt": prompt,
                    "output_dir": output_dir,
                    "reference_dimension_m": reference_dimension_m,
                    "reference_axis": reference_axis,
                },
            ),
            PipelineStep(
                id=analyzer_id,
                name="Vision Decomposition",
                agent="reconstruction",
                function="analyzer_decompose",
                params={
                    "image_paths": f"{{{{{gatekeeper_id}.image_paths}}}}",
                    "hint": prompt,
                    "output_dir": output_dir,
                    "reference_dimension_m": reference_dimension_m,
                    "reference_axis": reference_axis,
                },
                depends_on=[gatekeeper_id],
            ),
            PipelineStep(
                id=modeler_id,
                name="Deterministic Build",
                agent="reconstruction",
                function="modeler_build_scene",
                params={
                    "decomposition": f"{{{{{analyzer_id}.decomposition}}}}",
                    "output_dir": output_dir,
                },
                depends_on=[analyzer_id],
            ),
        ]
        if context.get("enable_critic"):
            steps.append(
                PipelineStep(
                    id=f"{session_id}_critic",
                    name="Visual Critic",
                    agent="reconstruction",
                    function="critic_critique",
                    params={
                        "render_paths": f"{{{{{modeler_id}.renders}}}}",
                        "reference_paths": image_paths,
                        "decomposition": f"{{{{{analyzer_id}.decomposition}}}}",
                        "output_dir": output_dir,
                    },
                    depends_on=[modeler_id],
                )
            )
        return steps

    def _plan_generative(
        self,
        prompt: str,
        session_id: str,
        context: dict[str, Any] | None = None,
    ) -> list[PipelineStep]:
        """Plan for generative pipeline."""
        context = context or {}
        planner_id = f"{session_id}_planner"
        modeler_id = f"{session_id}_modeler"
        materials_id = f"{session_id}_materials"
        layout_id = f"{session_id}_layout"
        render_id = f"{session_id}_render"

        render_params: dict[str, Any] = {"scene_spec": f"{{{{{layout_id}.scene_spec}}}}"}
        if context.get("render_settings"):
            render_params["settings"] = context["render_settings"]
        if context.get("output_dir"):
            render_params["output_dir"] = context["output_dir"]

        steps = [
            PipelineStep(
                id=planner_id,
                name="Execution Planning",
                agent="generative",
                function="planner_plan",
                params={"prompt": prompt, "constraints": context.get("constraints") or {}},
            ),
        ]
        plan_id = planner_id
        if (detail_mode := context.get("headboard")) in {"mesh", "profile"}:
            plan_id = f"{session_id}_geometry"
            steps.append(PipelineStep(
                id=plan_id,
                name="Geometry Detail",
                agent="generative",
                function="headboard_detail",
                params={"plan": f"{{{{{planner_id}.plan}}}}", "mode": detail_mode},
                depends_on=[planner_id],
            ))
        steps.extend([
            PipelineStep(
                id=modeler_id,
                name="Parametric Instantiation",
                agent="generative",
                function="parametric_modeler_instantiate",
                params={"plan": f"{{{{{plan_id}.plan}}}}"},
                depends_on=[plan_id],
            ),
            PipelineStep(
                id=materials_id,
                name="Material Selection",
                agent="generative",
                function="materials_select",
                params={
                    "plan": f"{{{{{plan_id}.plan}}}}",
                    "scene_spec": f"{{{{{modeler_id}.scene_spec}}}}",
                },
                depends_on=[plan_id, modeler_id],
            ),
        ])
        if context.get("plan_only"):
            return steps
        steps.extend([
            PipelineStep(
                id=layout_id,
                name="Layout Arrangement",
                agent="generative",
                function="layout_arrange",
                params={
                    "scene_spec": f"{{{{{materials_id}.scene_spec}}}}",
                    "rules": context.get("layout_rules") or {},
                },
                depends_on=[materials_id],
            ),
            PipelineStep(
                id=render_id,
                name="Render & Export",
                agent="generative",
                function="render_scene",
                params=render_params,
                depends_on=[layout_id],
            ),
        ])
        return steps

    def _plan_kitbash(
        self,
        prompt: str,
        session_id: str,
        context: dict[str, Any] | None = None,
    ) -> list[PipelineStep]:
        """Plan for kitbash pipeline."""
        context = context or {}
        retriever_id = f"{session_id}_retriever"
        composer_id = f"{session_id}_composer"
        validator_id = f"{session_id}_validator"
        render_id = f"{session_id}_render"

        composer_params: dict[str, Any] = {
            "assets": f"{{{{{retriever_id}.assets}}}}",
            "constraints": context.get("constraints") or {},
        }
        if context.get("area"):
            composer_params["area"] = context["area"]

        render_params: dict[str, Any] = {
            "scene_spec": f"{{{{{validator_id}.scene_spec}}}}"
        }
        if context.get("render_settings"):
            render_params["settings"] = context["render_settings"]
        if context.get("output_dir"):
            render_params["output_dir"] = context["output_dir"]

        steps = [
            PipelineStep(
                id=retriever_id,
                name="Asset Retrieval",
                agent="kitbash",
                function="retriever_search",
                params={
                    "query": prompt,
                    "filters": context.get("filters") or {},
                    "limit": int(context.get("asset_limit", 20)),
                    "diversify": bool(context.get("diversify", True)),
                },
            ),
            PipelineStep(
                id=composer_id,
                name="Scene Composition",
                agent="kitbash",
                function="composer_compose",
                params=composer_params,
                depends_on=[retriever_id],
            ),
            PipelineStep(
                id=validator_id,
                name="Validation",
                agent="kitbash",
                function="validator_validate",
                params={
                    "scene_spec": f"{{{{{composer_id}.scene_spec}}}}",
                    "checks": context.get("checks")
                    or ["collision", "bounds", "floating", "anchor", "style", "geometry"],
                },
                depends_on=[composer_id],
            ),
            PipelineStep(
                id=render_id,
                name="Render & Export",
                agent="generative",
                function="render_scene",
                params=render_params,
                depends_on=[validator_id],
            ),
        ]
        return steps

    def _plan_arbitrary_geometry(self, prompt: str, session_id: str, branch: PipelineBranch) -> list[PipelineStep]:
        """Plan for arbitrary geometry pipelines."""
        if branch == PipelineBranch.SDF:
            func = "sdf_agent_generate"
        elif branch == PipelineBranch.GEOMETRY_NODES:
            func = "gn_agent_generate"
        else:
            func = "code_agent_generate"

        steps = [
            PipelineStep(
                id=f"{session_id}_geometry",
                name=f"{branch.value.title()} Generation",
                agent="arbitrary_geometry",
                function=func,
                params={"description": prompt},
            ),
        ]
        return steps

    async def execute_plan(self, plan: ExecutionPlan) -> ExecutionContext:
        """Execute an execution plan."""
        compose_stage = plan.branch == PipelineBranch.ASSEMBLY and plan.metadata.get("assembly_stage") == "compose"
        if not compose_stage:
            context = self._execution_context(plan)
            await self._execute_steps(plan, context)
            return self._finish_plan(plan, context)

        rounds = []
        # Each repair starts with just the planner; the final DAG contains only the latest round's steps.
        planner = plan.steps[0]
        context = self._execution_context(plan)
        for round_number in range(1, _MAX_ASSEMBLY_REPLANS + 2):
            budget = {
                "used": round_number - 1,
                "remaining": _MAX_ASSEMBLY_REPLANS - (round_number - 1),
                "limit": _MAX_ASSEMBLY_REPLANS,
            }
            with observation("Assembly Round", {"round": round_number, "replan_budget": budget}) as span:
                await self._execute_steps(plan, context)
                previous = context.artifacts.get(planner.id, {}).get("assembly_plan")
                current = _assembly_round(context, round_number, previous)
                review = context.metadata.get("visual_review", {})
                conflict = review.get("plan_conflict")
                source = "visual_review"
                if conflict is None:
                    conflict = context.metadata.get("composition", {}).get("plan_conflict")
                    source = "composition"
                route: dict[str, Any]
                if previous is not None and conflict is not None:
                    route = {"source": source, "instances": conflict["instances"], "reason": conflict["diagnostic"]}
                    if conflict.get("geometry_only"):
                        route["geometry_only"] = True
                    if budget["remaining"]:
                        route.update(action="replan", target=planner.name, next_round=round_number + 1)
                    else:
                        route["action"] = "budget_exhausted"
                elif error := context.metadata.get("error"):
                    route = {"action": "failed", "source": context.metadata.get("failed_step"), "reason": error}
                else:
                    route = {"action": "complete"}
                current["replan_budget"] = budget
                current["route"] = route
                rounds.append(current)
                if span is not None:
                    span.update(output={
                        "route": route,
                        "model_calls": current["model_calls"],
                        **({"visual_verdict": review["verdict"]} if "verdict" in review else {}),
                    })
                if route["action"] == "replan":
                    with observation("Assembly Return to Planner", route) as handoff:
                        if handoff is not None:
                            handoff.update(output={"remaining": budget["remaining"] - 1})
            if route["action"] != "replan":
                break
            repaired = replace(
                planner, params={**planner.params, "repair": {"plan": previous, "conflict": conflict}},
                status=StepStatus.PENDING, result=None, error=None, started_at=None, completed_at=None,
            )
            plan.steps[:] = [repaired]
            cache = _assembly_cache(context, previous, round_number, conflict)
            context = self._execution_context(plan)
            context.variables["_assembly_cache"] = cache
            if intent := review.get("layout_intent"):
                context.variables["_visual_layout_intent"] = intent
        context.variables.pop("_assembly_cache", None)
        context.variables.pop("_visual_layout_intent", None)
        context.metadata["assembly_repair"] = {
            "replans": len(rounds) - 1,
            "max_replans": _MAX_ASSEMBLY_REPLANS,
            "model_calls": sum(item["model_calls"] for item in rounds),
            "retry_calls": rounds[0]["retries_within_round"] + sum(item["model_calls"] for item in rounds[1:]),
            "rounds": rounds,
        }
        return self._finish_plan(plan, context)

    @staticmethod
    def _execution_context(plan: ExecutionPlan) -> ExecutionContext:
        return ExecutionContext(
            session_id=plan.session_id,
            user_prompt=plan.user_prompt,
            branch=plan.branch,
            variables=dict(plan.metadata),
        )

    async def _execute_steps(self, plan: ExecutionPlan, context: ExecutionContext) -> None:
        completed: set[str] = set()
        settled = 0
        assembly_stage = context.variables.get("assembly_stage") if plan.branch == PipelineBranch.ASSEMBLY else None
        assembly_geometry = assembly_stage in ("geometry", "materials", "compose")

        while settled < len(plan.steps):
            ready_steps = plan.get_ready_steps(completed)
            if not ready_steps:
                if assembly_geometry:
                    # Descendants of failed stages cannot run.
                    for pending in plan.steps:
                        if pending.status == StepStatus.PENDING:
                            pending.status = StepStatus.SKIPPED
                    break
                # Check for failed steps
                failed = [s for s in plan.steps if s.status == StepStatus.FAILED]
                if failed:
                    raise RuntimeError(f"Plan execution failed: {[f'{s.name}: {s.error}' for s in failed]}")
                break

            # Execute ready steps (could be parallelized)
            for step in ready_steps:
                if assembly_geometry and isinstance(self.llm_client, MeasuredAssemblyClient):
                    with self.llm_client.measure_step(step.function) as sample:
                        await self._execute_step(step, context)
                        trace = _step_evidence(step, step.params, context, step.result, include_content=False)
                        detail = trace.get("trace", {})
                        sample.update(name=step.name, status=step.status.value, reused="reused_from_round" in detail,
                                      retries=max(0, detail.get("attempts", 0) - 1))
                        if errors := detail.get("validation_errors"):
                            sample["first_error"] = errors[0]
                else:
                    await self._execute_step(step, context)
                settled += 1
                if step.status == StepStatus.COMPLETED:
                    completed.add(step.id)
                    context.set_artifact(step.id, step.result)
                    if plan.branch == PipelineBranch.ASSEMBLY and step.function == "assembly_plan":
                        self._add_assembly_steps(
                            plan, step, assembly_geometry,
                            assembly_stage in ("materials", "compose"), assembly_stage == "compose",
                        )
                elif step.status == StepStatus.FAILED:
                    context.metadata.setdefault("failed_step", step.name)
                    context.metadata.setdefault("error", step.error)
                    if assembly_geometry and step.function in ("assembly_part_geometry", "assembly_part_material"):
                        continue
                    for pending in plan.steps:
                        if pending.status == StepStatus.PENDING:
                            pending.status = StepStatus.SKIPPED
                    return

    @staticmethod
    def _add_assembly_steps(
        plan: ExecutionPlan, planner: PipelineStep, geometry: bool, materials: bool,
        composition: bool = False,
    ) -> None:
        material_steps: list[str] = []
        for part in planner.result["assembly_plan"]["parts"]:
            part_id = part["id"]
            mesh_step_id = f"{plan.session_id}_part_{part_id}"
            plan.steps.append(PipelineStep(
                id=mesh_step_id,
                name=f"Part {'Geometry' if geometry else 'Design'}: {part_id}",
                agent="generative",
                function="assembly_part_geometry" if geometry else "assembly_part_design",
                params={"planner": planner.id, "part": part_id},
                depends_on=[planner.id],
            ))
            if materials:
                material_step_id = f"{plan.session_id}_material_{part_id}"
                material_steps.append(material_step_id)
                plan.steps.append(PipelineStep(
                    id=material_step_id,
                    name=f"Part Material: {part_id}",
                    agent="generative",
                    function="assembly_part_material",
                    params={"planner": planner.id, "geometry": mesh_step_id},
                    depends_on=[mesh_step_id],
                ))
        if composition:
            dependencies = material_steps
            if plan.metadata.get("visual_review"):
                review_id = f"{plan.session_id}_layout_review"
                plan.steps.append(PipelineStep(
                    id=review_id,
                    name="Assembly Visual Layout Review",
                    agent="generative",
                    function="assembly_visual_review",
                    params={"planner": planner.id},
                    depends_on=material_steps,
                ))
                dependencies = [review_id]
            plan.steps.append(PipelineStep(
                id=f"{plan.session_id}_compose",
                name="Assembly Composition",
                agent="generative",
                function="assembly_compose",
                params={"planner": planner.id},
                depends_on=dependencies,
            ))

    def _finish_plan(self, plan: ExecutionPlan, context: ExecutionContext) -> ExecutionContext:
        if plan.branch == PipelineBranch.ASSEMBLY:
            context.metadata["steps"] = [
                {"id": step.id, "name": step.name, "depends_on": step.depends_on, "status": step.status.value}
                for step in plan.steps
            ]
            self.session_store.save_plan(plan)
        return context

    async def _execute_step(self, step: PipelineStep, context: ExecutionContext) -> None:
        """Execute a single pipeline step."""
        logger.info(f"Executing step: {step.name} ({step.agent}.{step.function})")
        step.status = StepStatus.RUNNING
        step.started_at = datetime.now()

        agent = self.agents.get(step.agent)
        if not agent:
            step.status = StepStatus.FAILED
            step.error = f"Agent not found: {step.agent}"
            return

        try:
            # Resolve parameter references from context
            resolved_params = self._resolve_params(step.params, context)
            with observation(step.name, resolved_params) as span:
                try:
                    step.result = await agent.execute(step.function, resolved_params, context)
                finally:
                    if span is not None:
                        span.update(output=_step_evidence(
                            step, resolved_params, context, step.result, include_content=span.include_content,
                        ))
                step.status = StepStatus.COMPLETED
        except Exception as e:
            if step.agent == "generative" and isinstance(e, (GenerativeError, LLMError)):
                logger.info("Step %s refused: %s", step.name, e)
            else:
                logger.exception("Step %s failed", step.name)
            step.status = StepStatus.FAILED
            step.error = str(e)
        finally:
            step.completed_at = datetime.now()

    def _resolve_params(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        """Resolve parameter references like {{step_id.field}}."""

        def resolve_value(value: Any) -> Any:
            if isinstance(value, str):
                # Match {{step_id.field}} pattern; step ids may contain hyphens.
                matches = re.findall(r"\{\{([^{}.]+)\.(\w+)\}\}", value)
                for step_id, field in matches:
                    artifact = context.get_artifact(step_id)
                    if artifact and isinstance(artifact, dict) and field in artifact:
                        return artifact[field]
            elif isinstance(value, dict):
                return {k: resolve_value(v) for k, v in value.items()}
            elif isinstance(value, list):
                return [resolve_value(v) for v in value]
            return value

        return {k: resolve_value(v) for k, v in params.items()}

    async def run(
        self,
        prompt: str,
        branch: PipelineBranch | None = None,
        context: dict[str, Any] | None = None,
    ) -> ExecutionContext:
        with use_profile(quality) if (quality := profile_from_context(context)) else nullcontext():
            return await self._run_with_context(prompt, branch, context)

    async def _run_with_context(
        self,
        prompt: str,
        branch: PipelineBranch | None,
        context: dict[str, Any] | None,
    ) -> ExecutionContext:
        """High-level run: use the LLM router when configured, else a plan."""
        if self.llm_client is not None and branch is None:
            return await self.run_with_llm(prompt, context=context)
        plan = self.create_plan(prompt, branch, context)
        self.session_store.save_plan(plan)
        return await self.execute_plan(plan)

    # ─── Function-calling router ────────────────────────────────────────

    def _tool_schemas(self) -> list[dict[str, Any]]:
        """Collect unique function schemas from all registered agents."""
        schemas: dict[str, dict[str, Any]] = {}
        for agent in self.agents.values():
            for schema in agent.get_function_schemas():
                name = schema.get("name")
                if isinstance(name, str) and name not in schemas:
                    schemas[name] = schema
        return list(schemas.values())

    def _find_tool_agent(self, function_name: str) -> ToolAgent | None:
        for agent in self.agents.values():
            if function_name in agent.functions:
                return agent
        return None

    async def _dispatch_tool(
        self,
        function_name: str,
        arguments: dict[str, Any],
        context: ExecutionContext,
    ) -> Any:
        agent = self._find_tool_agent(function_name)
        if agent is None:
            raise ToolValidationError(f"Unknown tool: {function_name}")
        return await agent.execute(function_name, arguments, context)

    @staticmethod
    def _extract_message(response: dict[str, Any]) -> dict[str, Any]:
        choices = response.get("choices") or []
        if not choices:
            raise LLMError("LLM response contains no choices")
        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise LLMError("LLM response contains no message")
        return message

    @staticmethod
    def _extract_tool_calls(message: dict[str, Any]) -> list[dict[str, Any]]:
        calls = message.get("tool_calls") or []
        if not calls and message.get("function_call"):
            calls = [{
                "id": "legacy_function_call",
                "type": "function",
                "function": message["function_call"],
            }]
        return [call for call in calls if isinstance(call, dict)]

    def _router_system_prompt(self, functions: list[dict[str, Any]]) -> str:
        names = ", ".join(schema["name"] for schema in functions)
        return (
            "You are the ShapeForge orchestrator. Use the provided tools to satisfy the "
            "user's 3D request. Call one or more tools, inspect their results, and iterate. "
            "Only call tools that are declared. When the task is complete, answer without "
            f"a tool call. Available tools: {names}."
        )

    async def run_with_llm(
        self,
        prompt: str,
        *,
        context: dict[str, Any] | None = None,
        max_steps: int = 8,
        max_tool_errors: int = 4,
    ) -> ExecutionContext:
        """Run a real function-calling loop with the configured LLM client."""
        if self.llm_client is None:
            raise LLMError("No LLM client configured")

        execution = ExecutionContext(
            session_id=str(uuid.uuid4())[:8],
            user_prompt=prompt,
            branch=self.classify_intent(prompt),
            variables=dict(context or {}),
        )
        functions = self._tool_schemas()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._router_system_prompt(functions)},
        ]
        if context:
            messages.append({
                "role": "system",
                "content": "Session context (JSON): " + json.dumps(context, default=str),
            })
        messages.append({"role": "user", "content": prompt})

        for step in range(max_steps):
            response = await self.llm_client.chat_with_functions(messages, functions)
            message = self._extract_message(response)
            tool_calls = self._extract_tool_calls(message)
            if not tool_calls:
                execution.metadata["assistant_response"] = message.get("content", "")
                break

            messages.append({
                "role": "assistant",
                "content": message.get("content") or "",
                "tool_calls": tool_calls,
            })

            for index, call in enumerate(tool_calls):
                function = call.get("function") or {}
                name = str(function.get("name", ""))
                raw_arguments = function.get("arguments", "{}")
                call_id = str(call.get("id") or f"call_{step}_{index}")
                try:
                    arguments = (
                        json.loads(raw_arguments)
                        if isinstance(raw_arguments, str)
                        else dict(raw_arguments)
                    )
                    if not isinstance(arguments, dict):
                        raise ToolValidationError("tool arguments must be a JSON object")
                    result = await self._dispatch_tool(name, arguments, execution)
                    payload: dict[str, Any] = {"ok": True, "result": result}
                except Exception as exc:
                    payload = {"ok": False, "error": str(exc)}
                    execution.metadata.setdefault("tool_errors", []).append({
                        "tool": name,
                        "error": str(exc),
                    })

                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": name,
                    "content": json.dumps(payload, default=str),
                })
                execution.set_artifact(f"tool_{step}_{index}_{name}", payload)

                if len(execution.metadata.get("tool_errors", [])) > max_tool_errors:
                    execution.metadata["tool_retry_limit_reached"] = True
                    return execution
        else:
            execution.metadata["max_steps_reached"] = True

        return execution

    async def aclose(self) -> None:
        """Release the LLM client's network resources."""
        if self.llm_client is not None:
            await self.llm_client.aclose()


# ─── Main Entry Point ───────────────────────────────────────────────────────


async def main():
    """Demo entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="ShapeForge Orchestrator")
    parser.add_argument("prompt", nargs="?", help="User prompt")
    parser.add_argument("--branch", choices=[b.value for b in PipelineBranch], help="Force pipeline branch")
    parser.add_argument("--list-sessions", action="store_true", help="List saved sessions")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    orchestrator = Orchestrator()

    if args.list_sessions:
        sessions = orchestrator.session_store.list_sessions()
        for s in sessions:
            print(s)
        return

    if not args.prompt:
        parser.print_help()
        return

    branch = PipelineBranch(args.branch) if args.branch else None
    context = await orchestrator.run(args.prompt, branch)
    print(f"Session: {context.session_id}")
    print(f"Branch: {context.branch.value}")
    print(f"Artifacts: {list(context.artifacts.keys())}")


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())