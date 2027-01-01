"""ShapeForge Orchestrator Core.

The Orchestrator is the central planner and router that:
1. Understands user intent from natural language
2. Decomposes tasks into DAG of steps
3. Routes to appropriate tool-agents via function calling
4. Manages execution context and state
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any

from shapeforge.assembly import AssemblyPlan
from shapeforge.assembly_agent import (
    _AssemblyRefusal,
    _conflict_signature,
    _geometry_input,
    compose_assembly,
    design_assembly_part,
    generate_assembly_material,
    generate_assembly_part,
    geometry_still_fits,
    material_inputs,
    read_scene,
    review_assembly_layout,
    shared_material,
    verify_scene,
)
from shapeforge.assembly_blockout import BlockoutError, build_blockout, envelope_offenders
from shapeforge.assembly_cache import AssemblyCache, CacheError, Identity, Record
from shapeforge.assembly_measurements import MeasuredAssemblyClient, code_identity
from shapeforge.assembly_passes import (
    Executor,
    NodeRecord,
    Outcome,
    Pass,
    StepKey,
    design_reuse,
    digest_inputs,
    execution_summary,
    gate_blocks,
    instance_placements,
    validate_steps,
)
from shapeforge.assembly_planning import (
    compile_plan,
    decide,
    expand_planning,
    planning_step,
    prepare_decision_input,
)
from shapeforge.assembly_repair import (
    PATCH_FIELDS,
    BlockoutLock,
    FailureKind,
    Owner,
    Stop,
    classify_failure,
    edit_pose,
    repair_packet,
    route_owner,
    structure_digest,
    violations_from_blockout,
)
from shapeforge.assets import AssetDatabase, default_asset_database
from shapeforge.blender.client import BlenderDaemonClient
from shapeforge.function_schemas import get_schemas_by_category
from shapeforge.generative import (
    GenerativeError,
    GenerativeModeler,
    GenerativePlanner,
    GenerativeRenderer,
    SceneLayout,
    _ModelRefusal,
    detail_headboards,
    select_scene_materials,
)
from shapeforge.kitbash import AssetRetriever, KitbashError, SceneComposer, SceneValidator
from shapeforge.llm_clients import LLMClient, LLMError
from shapeforge.primary_acceptance import accept_composition, briefs_from_plan
from shapeforge.quality_profile import (
    BudgetExceeded,
    ProfileError,
    RunBudget,
    active_profile,
    resolve_profile,
    use_profile,
)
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
_MAX_PLAN_REPLANS = 3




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
        self.register_function("assembly_decision", self._assembly_decision)
        self.register_function("assembly_plan", self._assembly_plan)
        self.register_function("assembly_visual_review", self._assembly_visual_review)
        self.register_function("assembly_part_design", self._assembly_part_design)
        self.register_function("assembly_part_geometry", self._assembly_part_geometry)
        self.register_function("assembly_part_material", self._assembly_part_material)
        self.register_function("assembly_compose", self._assembly_compose)
        self.register_function("assembly_placement_check", self._assembly_placement_check)
        self.register_function("assembly_blockout", self._assembly_blockout)
        self.register_function("assembly_part_detail", self._assembly_part_detail)
        self.register_function("assembly_part_soft", self._assembly_part_soft)
        self.register_function("assembly_primary", self._assembly_primary)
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

    async def _assembly_decision(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        return await decide(context.variables["_assembly_client"], params, context)

    async def _assembly_plan(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        return compile_plan(context)

    async def _assembly_visual_review(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        planner = context.get_artifact(params["planner"])
        trace: dict[str, Any] = {}
        context.metadata["visual_review"] = trace
        if intent := context.variables.get("_visual_layout_intent"):
            trace["layout_intent"] = intent
        try:
            result = await review_assembly_layout(
                context.variables["_assembly_client"], context.user_prompt, planner["assembly_plan"],
                _assembly_geometries(context), trace,
            )
            if result["verdict"] == "revise":
                trace["plan_conflict"] = {
                    "source": "visual_review",
                    "instances": result["instances"],
                    "diagnostic": result["diagnostic"],
                    "expected": trace["layout_intent"]["expected_layout"],
                    "measured": {
                        "observed_layout": trace["observed_layout"],
                        "zero_roll_size_m": trace["zero_roll_size_m"],
                    },
                    "tolerance": None,
                    "zero_roll_size_m": trace["zero_roll_size_m"],
                    "expected_layout": trace["layout_intent"]["expected_layout"],
                    "observed_layout": trace["observed_layout"],
                    "geometry_only": result["geometry_only"],
                    "axis_constraints": result["axis_constraints"],
                }
                raise GenerativeError(f"layout review requires revision: {result['diagnostic']}")
            # FIX-12: two more independent passes over the same views. The first says
            # what is in them without being told, the second compares that reading to
            # the request. Neither sees the generator's own answers.
            image = trace["preview_png"]
            reading = await read_scene(context.variables["_assembly_client"], image, trace)
            verdict = await verify_scene(
                context.variables["_assembly_client"], context.user_prompt, reading, trace,
            )
            # A verdict is only a pass when the scene was recognised and matched; an
            # unobservable property stays unverified instead of becoming approval.
            if verdict["unobservable"]:
                trace["scene_status"] = "unverified"
            elif verdict["matches"]:
                trace["scene_status"] = "approved"
            else:
                trace["scene_status"] = "rejected"
                trace["plan_conflict"] = {
                    "source": "visual_review", "instances": result["instances"],
                    "diagnostic": "; ".join(verdict["discrepancies"]),
                    "expected": trace["layout_intent"]["expected_layout"],
                    "measured": {
                        "observed_layout": reading["arrangement"],
                        "zero_roll_size_m": trace["zero_roll_size_m"],
                    },
                    "tolerance": None,
                    "zero_roll_size_m": trace["zero_roll_size_m"],
                    "expected_layout": trace["layout_intent"]["expected_layout"],
                    "observed_layout": reading["arrangement"],
                    "geometry_only": True,
                    "axis_constraints": result["axis_constraints"],
                }
                raise GenerativeError(
                    f"scene does not match the intent: {'; '.join(verdict['discrepancies'])}"
                )
        except (GenerativeError, LLMError) as exc:
            trace["error"] = str(exc)
            from .visual_critic import VisualReviewDiagnostic, classify_visual_call_error

            if (unavail := classify_visual_call_error(exc)) is not None:
                trace.setdefault("scene_status", "unverified")
                trace["visual_diagnostic"] = VisualReviewDiagnostic(
                    requested=True,
                    available=False,
                    status="unavailable",
                    reason=unavail,
                    detail=str(exc),
                ).to_dict()
            raise
        return {"layout_review": result}

    async def _assembly_part_design(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        planner = context.get_artifact(params["planner"])
        part_id = params["part"]
        brief = await design_assembly_part(context.variables["_assembly_client"], planner["assembly_plan"], part_id)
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
            # A rejection names this design's mesh, so feedback always rebuilds it.
            if part_id in cache["parts"] and geometry_still_fits(part, cache["parts"][part_id], previous["geometry"]):
                _record_assembly_reuse(trace, cache, "geometry", part_id)
                trace["cache_reason"] = (
                    "geometry still fits revised plan (preserved from checkpoint)"
                    if cache.get("source") == "checkpoint"
                    else f"geometry still fits revised plan (reused from round {cache['round']})"
                )
                return previous
        feedback_text = feedback["condition"] if isinstance(feedback, dict) else feedback
        repair_info = feedback if isinstance(feedback, dict) else None
        try:
            mesh = await generate_assembly_part(
                context.variables["_assembly_client"], plan, part_id, trace,
                prompt=next(p["purpose"] for p in plan["parts"] if p["id"] == part_id),
                review_feedback=feedback_text, repair=repair_info,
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
        if part.get("maps"):
            trace["maps"] = part["maps"]
        plan = planner["assembly_plan"]
        current = next((p for p in plan["parts"] if p["id"] == part_id), None)
        # A design whose finish matches one already decided shares that material, so
        # two pillows of one fabric cost one call and a red duvet never gives its
        # colour to a neighbour.
        decided_materials = context.metadata.setdefault("material_assignments", {})
        if current is not None:
            source = shared_material(current, list(plan["parts"]))
            if source is not None and source in decided_materials:
                trace["shared_with"] = source
                decided_materials[part_id] = decided_materials[source]
                return {"part_id": part_id, "material": decided_materials[source]}
        cache = context.variables.get("_assembly_cache")
        if ("ledger" not in part and cache is not None
                and (previous := cache["materials"].get(part_id)) is not None
                and part_id in cache["parts"] and part_id in cache["geometry"]):
            current_part = next(p for p in plan["parts"] if p["id"] == part_id)
            original = material_inputs(cache["parts"][part_id], cache["geometry"][part_id]["geometry"])
            if original == material_inputs(current_part, part["geometry"]):
                _record_assembly_reuse(trace, cache, "materials", part_id)
                trace["cache_reason"] = (
                    "material inputs unchanged (preserved from checkpoint)"
                    if cache.get("source") == "checkpoint"
                    else f"material inputs unchanged (reused from round {cache['round']})"
                )
                return previous
        try:
            material = await generate_assembly_material(
                context.variables["_assembly_client"], plan["name"], plan, part_id, part["geometry"], trace,
            )
        except (GenerativeError, LLMError) as exc:
            trace["error"] = str(exc)
            raise
        decided_materials[part_id] = material
        return {"part_id": part_id, "material": material}

    async def _assembly_blockout(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        """Fix the proportions and the silhouette verdict before anything is refined.

        The blockout is a cheap box per design: it proves the plan's sizes and
        the joint layout are sane, and it publishes the gates that later passes
        read. It never calls a model, so a rejected blockout costs nothing but
        the plan itself.
        """
        planner = context.get_artifact(params["planner"])
        assembly = planner["assembly_plan"]
        try:
            # The envelope is a request, not an estimate: only the profile's own
            # modelling allowance may widen it, never a silent fraction.
            blockout = build_blockout(
                AssemblyPlan.model_validate(assembly),
                envelope_tolerance_m=_envelope_tolerance_m(assembly),
            )
        except (BlockoutError, ValueError) as exc:
            raise GenerativeError(f"blockout cannot be built: {exc}") from exc
        report = blockout.report()
        # A proxy is never the artifact: the record says so and the export path
        # only accepts a validated mesh, so a draft cannot leak into a release.
        assert report["can_publish"] is False
        gates = dict(context.metadata.get("gates") or {})
        gates["silhouette"] = "ok" if blockout.verdict.accepted else "rejected"
        # Only a proven violation is a structural refusal here; a proxy overlap
        # is a candidate the precise pass resolves, so it cannot stop the plan.
        gates["solid"] = "rejected" if blockout.verdict.proven else "ok"
        context.metadata["gates"] = gates
        # The revision must be accepted before the second pass. A clean blockout is
        # accepted automatically; a revision with candidates waits for the gate
        # decision so a human or the F09 step can change it first.
        accepted = blockout.verdict.accepted
        if accepted and not blockout.accepted:
            blockout = blockout.accept(note="clean first pass")
            report = blockout.report()
        deferred_envelope_axes = [
            axis for axis, name in enumerate("xyz")
            if any(
                item.check == "envelope" and item.severity == "possible"
                and item.chain and item.chain[0].startswith(f"plan.size_m[{name}]")
                for item in blockout.conflicts
            )
        ]
        trace = {
            "status": blockout.verdict.status,
            "accepted": accepted,
            "revision": report["revision"],
            "acceptance_note": report["acceptance_note"],
            "proxies": report["proxies"], "poses": report["poses"],
            "proven": list(blockout.verdict.proven),
            "possible": list(blockout.verdict.possible),
            "advisory": list(blockout.verdict.advisory),
            "tasks": [item.task for item in blockout.conflicts if item.task],
            "deferred_envelope_axes": deferred_envelope_axes,
            "size_m": report["size_m"], "gates": gates,
        }
        # The lock freezes what the first pass fixed; later passes must request a
        # revision to leave it, and a manual pose edit is validated against it.
        lock = BlockoutLock(
            joints=tuple(f"{joint.parent.instance}->{joint.child.instance}" for joint in
                         AssemblyPlan.model_validate(assembly).joints),
            anchor_frames={item.node: item.axis for item in
                           (context.metadata.get("design") or {}).get("interfaces", ())},
            move_region_m=quality_move_region(context),
            sizes_m={part.id: part.size_m for part in AssemblyPlan.model_validate(assembly).parts},
            tolerance_m=0.001,
        )
        trace["lock"] = lock.model_dump(mode="json")
        violations = violations_from_blockout(blockout)
        trace["violations"] = [item.model_dump(mode="json") for item in violations]
        context.metadata["blockout"] = trace
        if blockout.verdict.proven:
            # Hand the rejection to the decision that owns it: an envelope overflow
            # is a sizing question, so the next round revises dimensions rather
            # than re-deriving the whole plan from the transcript.
            offenders = envelope_offenders(
                AssemblyPlan.model_validate(assembly), _envelope_tolerance_m(assembly),
            )
            if offenders:
                affected = sorted({name for names in offenders.values() for name in names})
                tol = _envelope_tolerance_m(assembly)
                context.variables["_axis_failure"] = (assembly, {
                    "source": "envelope", "instances": affected,
                    "diagnostic": "; ".join(blockout.verdict.proven),
                    "expected": {"size_m": list(assembly["size_m"])},
                    "measured": {"size_m": list(report["size_m"])},
                    "tolerance": tol,
                })
            raise GenerativeError(
                "blockout rejected the plan: " + "; ".join(blockout.verdict.proven)
            )
        return {"status": blockout.verdict.status, "gates": gates,
                "designs": len(blockout.proxies), "size_m": report["size_m"]}

    async def _assembly_primary(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        """Solve once before DETAIL. Preserve the same joint choices for final export."""
        result = await self._assembly_compose(params, context)
        return {"settings": result["settings"], "scene": result["composition"],
                "acceptance": context.metadata["primary_acceptance"]}

    async def _assembly_part_detail(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        from .assembly_agent import refine_assembly_part

        plan = context.get_artifact(params["planner"])["assembly_plan"]
        primary = context.get_artifact(params["primary"])
        part_id = params["part"]
        trace: dict[str, Any] = {}
        context.metadata.setdefault("details", {})[part_id] = trace
        return await refine_assembly_part(
            context.variables["_assembly_client"], plan, part_id, _assembly_geometries(context), primary, trace,
        )

    async def _assembly_part_soft(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        """Simulate one soft design and publish the accepted render mesh.

        A rigid design never reaches this function: the DAG only creates the
        step when the plan asks for cloth, so geometry cost stays where it was.
        """
        from .soft_body import (
            Attachment,
            Frame,
            Physics,
            SoftError,
            SoftSpec,
            prepare_colliders,
            render_mesh,
            run,
        )

        plan = context.get_artifact(params["planner"])["assembly_plan"]
        part_id = params["part"]
        part = next(item for item in plan["parts"] if item["id"] == part_id)
        intent = part.get("soft")
        if not intent:
            raise ValueError(f"{part_id} declares no soft-body intent")
        trace: dict[str, Any] = {}
        context.metadata.setdefault("soft", {})[part_id] = trace
        # ``size_m`` is the finished part. The shell adds one thickness overall
        # to the outline, so the cloth is narrower by exactly that.
        thickness = float(intent.get("thickness_m", 0.002))
        sizes = dict(zip("xyz", part["size_m"], strict=True))
        bounds = [sizes["x"] - thickness, sizes["y"] - thickness, sizes["z"]]
        spec = SoftSpec(kind=intent["kind"], bounds_m=bounds,
                        thickness_m=thickness,
                        sim_edge_m=intent["sim_edge_m"], fold_frequency_m=intent.get("fold_frequency_m"),
                        attachments=[Attachment(region=["sheet"], vertex_range=[low, high])
                                     for low, high in intent.get("attachments", ())],
                        physics=Physics(frames=intent.get("frames", 60), substeps=intent.get("substeps", 5)))
        meshes = _assembly_geometries(context)
        colliders = prepare_colliders(
            {name: meshes[name] for name in intent.get("colliders", ()) if name in meshes},
            [name for name in intent.get("colliders", ())], thickness_m=spec.thickness_m,
        )
        # The executable travels in variables, like the daemon start does.
        blender = context.variables.get("blender_executable") or "blender"
        snapshot, report = await run(spec, colliders, blender)
        if snapshot is None:
            raise SoftError(f"{part_id}: simulation produced no snapshot")
        final = render_mesh(Frame(snapshot.frame, snapshot.vertices), spec,
                            render_edge_m=intent["render_edge_m"], hem_m=intent.get("hem_m", 0.0),
                            colliders=colliders)
        # The plan declares the finished envelope, and the shell's rim can push
        # a fraction of a millimetre past the cloth. Scale the finished surface
        # onto that envelope exactly, the same way a sampled field is fitted, so
        # the export cannot disagree with the plan about the part's size.
        raw = [tuple(p) for p in final["vertices_m"]]
        low = [min(p[i] for p in raw) for i in range(3)]
        span = [max(p[i] for p in raw) - low[i] for i in range(3)]
        target = part["size_m"]
        placed = [[(p[0] - low[0]) * (target[0] / span[0]) if span[0] else 0.0,
                   (p[1] - low[1]) * (target[1] / span[1]) if span[1] else 0.0,
                   (p[2] - low[2]) * (target[2] / span[2]) if span[2] else 0.0] for p in raw]
        geometry = context.get_artifact(params["geometry"])["geometry"]
        rebuilt = {**geometry, "vertices_m": placed, "faces": final["faces"],
                   "soft": {"snapshot": {"solver": snapshot.solver, "frame": snapshot.frame,
                                         "converged": snapshot.converged},
                            "render_edge_m": final["render_edge_m"], "hem_m": final["hem_m"],
                            "thickness_m": final["thickness_m"]}}
        trace.update(report)
        # The finished extent is measured here, so the report can state it even
        # when the shell's rim pushes a fraction of a millimetre past the plan.
        trace["extent_m"] = [round(max(p[i] for p in placed), 9) for i in range(3)]
        return {"part_id": part_id, "geometry": rebuilt, "soft": trace}

    async def _assembly_placement_check(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        """Verify one placement reuses its design's geometry instead of rebuilding it.

        The expensive geometry node belongs to the design; this node only
        proves the instance points at it and that the plan really reuses one
        mesh, so four identical supports cost one geometry call.
        """
        planner = context.get_artifact(params["planner"])
        geometry = context.get_artifact(params["geometry"])
        design, instance_id = params["design"], params["instance"]
        if geometry["part_id"] != design:
            raise GenerativeError(
                f"placement {instance_id!r} resolved design {design!r} to geometry of "
                f"{geometry['part_id']!r}")
        assembly = planner["assembly_plan"]
        same_design = [item for item in assembly["instances"] if item["part"] == design]
        trace = {"design": design, "instance": instance_id,
                 "shared_instances": len(same_design),
                 "geometry_calls_saved": max(0, len(same_design) - 1)}
        context.metadata.setdefault("placements", {})[instance_id] = trace
        return {"instance": instance_id, "part_id": design, "geometry": geometry["geometry"],
                "shared_instances": len(same_design)}


    async def _assembly_compose(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        planner = context.get_artifact(params["planner"])
        geometries = _assembly_geometries(context)
        if "primary" in params:
            from .composition import compose, parse_joint_placements

            settings = context.get_artifact(params["primary"])["settings"]
            plan = AssemblyPlan.model_validate(planner["assembly_plan"])
            scene = compose(plan, parse_joint_placements(settings, plan), geometries)
            return {"settings": settings, "composition": scene.to_dict()}
        trace: dict[str, Any] = {}
        context.metadata["composition"] = trace
        try:
            result = await compose_assembly(
                context.variables.get("_assembly_client", self.llm_client), planner["assembly_plan"], geometries, trace,
                prompt=planner["assembly_plan"]["name"],
                axis_constraints=context.metadata.get("visual_review", {}).get("axis_constraints")
                or context.metadata["assembly_planning"].get("axis_constraints"),
            )
        except (GenerativeError, LLMError) as exc:
            trace["error"] = str(exc)
            raise
        assembly_plan = planner["assembly_plan"]
        deferred_axes = (context.metadata.get("blockout") or {}).get("deferred_envelope_axes") or ()
        if deferred_axes:
            measured_size = result["composition"]["size_m"]
            planned_size = assembly_plan["size_m"]
            tol = _envelope_tolerance_m(assembly_plan)
            overflows = [
                f"composed scene on {'xyz'[axis]} spans {measured_size[axis]:.4f} m, "
                f"beyond the planned {planned_size[axis]:.4f} m by {measured_size[axis] - planned_size[axis]:.4f} m"
                for axis in deferred_axes
                if measured_size[axis] - planned_size[axis] > max(tol, abs(planned_size[axis]) * 0.02)
            ]
            if overflows:
                offenders = envelope_offenders(AssemblyPlan.model_validate(assembly_plan), tol)
                affected = sorted({name for names in offenders.values() for name in names}) or [assembly_plan["root"]]
                diagnostic = "; ".join(overflows)
                trace["error"] = diagnostic
                context.variables["_axis_failure"] = (assembly_plan, {
                    "source": "envelope",
                    "instances": affected,
                    "diagnostic": diagnostic,
                    "expected": {"size_m": list(planned_size)},
                    "measured": {"size_m": list(measured_size)},
                    "tolerance": tol,
                })
                raise GenerativeError("composition exceeded the planned envelope: " + diagnostic)
        self._accept_primary(result["composition"], geometries, context, assembly_plan)
        return result

    def _accept_primary(self, composition: Any, geometries: dict[str, Any],
                        context: ExecutionContext, plan: dict[str, Any] | None = None) -> None:
        """Publish the F16 verdict from the real placed meshes.

        Without this the ``primary`` gate has no producer and every tracked run
        would block the detail pass forever. A rejected shape is recorded as a
        verdict, not raised: the caller decides whether to stop or re-plan.
        """
        # The planner's own text is the brief source. A missing brief for a
        # design yields "unverified", never a silent pass.
        briefs = context.metadata.get("primary_briefs") or briefs_from_plan(plan or {})
        verdict = accept_composition(composition, geometries, briefs)
        gates = dict(context.metadata.get("gates") or {})
        gates["primary"] = verdict["verdict"]
        context.metadata["gates"] = gates
        context.metadata["primary_acceptance"] = verdict
        if verdict["locks"]:
            context.metadata["primary_locks"] = verdict["locks"]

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
    previous = cache["traces"].get(stage, {}).get(part_id, {})
    trace.update({key: previous[key] for key in ("method", "pattern", "warnings") if key in previous})
    source = "checkpoint" if cache.get("source") == "checkpoint" else previous.get("reused_from_round", cache["round"])
    trace.update(attempts=0, validation_errors=[], reused_from_round=source)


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
    details = metadata.get("details", {})
    traces = (planning, visual_review or {}, composition, *parts["geometry"].values(), *parts["materials"].values(),
              *details.values())
    return {
        "round": round_number,
        "model_calls": sum(trace.get("model_calls", trace.get("attempts", 0)) for trace in traces),
        "retries_within_round": sum(trace.get("retries", max(0, trace.get("attempts", 0) - 1)) for trace in traces),
        "nodes": metadata.get("nodes", []),
        "planning": planning, "composition": composition, **parts,
        **({"details": details} if details else {}),
        **({"visual_review": visual_review} if visual_review is not None else {}),
        **({"plan": plan} if plan is not None else {}),
    }


def _compact_conflict(conflict: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(conflict, dict):
        return None
    keys = ("source", "scope_id", "instances", "diagnostic", "expected", "measured", "tolerance", "geometry_only")
    return {key: conflict[key] for key in keys if key in conflict}


def _compact_node(entry: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "key": entry.get("key"),
        "node": entry.get("node"),
        "scope_id": entry.get("scope_id"),
        "status": entry.get("status"),
    }
    if entry.get("outcome"):
        out["outcome"] = entry["outcome"]
    if entry.get("duration_s") is not None:
        out["duration_s"] = round(float(entry["duration_s"]), 3)
    if entry.get("cost"):
        out["cost"] = entry["cost"]
    if entry.get("retry_reason"):
        out["retry_reason"] = entry["retry_reason"]
    if entry.get("error"):
        out["error"] = entry["error"]
    return out


def _compact_round_diagnostics(
    round_entry: dict[str, Any], conflict: dict[str, Any] | None = None,
) -> dict[str, Any]:
    nodes = round_entry.get("nodes") or []
    failed_nodes = [_compact_node(n) for n in nodes if n.get("status") == "failed"]
    planning = round_entry.get("planning") or {}
    payload: dict[str, Any] = {
        "round": round_entry["round"],
        "model_calls": round_entry["model_calls"],
        "retries_within_round": round_entry["retries_within_round"],
        "route": round_entry.get("route"),
        "steps_count": len(nodes),
        "validation_errors": list(planning.get("validation_errors") or []),
    }
    if compact := _compact_conflict(conflict):
        payload["conflict"] = compact
    if failed_nodes:
        payload["failed_nodes"] = failed_nodes
    return payload


def _write_assembly_diagnostics(path: Path, payload: dict[str, Any]) -> None:
    """Persist an atomic incremental diagnostic snapshot for live/interrupted runs."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        logger.warning("Failed to write assembly diagnostics to %s: %s", path, exc)


def _resume_identity() -> dict[str, Any]:
    """The identities a checkpoint must match to be resumable."""
    identity = code_identity()
    return {"identity": identity["code_sha256"], "profile": "preview", "schema": _CACHE_SCHEMA}


def _invalidate_subtree(
    plan: ExecutionPlan, step_id: str, *, reasons: dict[str, str] | None = None, root_reason: str | None = None,
) -> list[str]:
    """Mark one node and every dependent node pending, recording why each was invalidated."""
    by_id = {step.id: step for step in plan.steps}
    pending = {step_id}
    if reasons is not None and root_reason is not None:
        reasons.setdefault(step_id, root_reason)
    changed = True
    while changed:
        changed = False
        for step in plan.steps:
            if step.id in pending:
                continue
            hit = [dep for dep in step.depends_on if dep in pending]
            if hit:
                pending.add(step.id)
                if reasons is not None:
                    parent_label = by_id[hit[0]].key or hit[0]
                    reasons.setdefault(step.id, f"upstream dependency changed: {parent_label}")
                changed = True
    invalidated: list[str] = []
    for step in plan.steps:
        if step.id in pending:
            step.status = StepStatus.PENDING
            step.result = None
            step.outcome = None
            step.error = None
            step.started_at = step.completed_at = None
            invalidated.append(step.id)
    return invalidated


#: Only pure decisions can be restored. Compilation and checks republish their gates on every run.
_CACHEABLE_FUNCTIONS = frozenset({"assembly_decision", "assembly_part_geometry", "assembly_part_material"})
_CACHE_SCHEMA = 1


def _dependency_keys(context: ExecutionContext, depends_on: list[str]) -> list[str]:
    """Cache keys of a node's parents, so a parent's change invalidates the child."""
    found: list[str] = []
    for dependency in depends_on:
        key = (context.metadata.get("cache_keys") or {}).get(dependency)
        if isinstance(key, str):
            found.append(key)
    return found


def _cache_files(result: object) -> dict[str, bytes]:
    """Serialize a node result for storage; only JSON-safe validated data is kept."""
    if not isinstance(result, dict):
        raise TypeError("only dict results can be cached")
    return {"result.json": json.dumps(result, sort_keys=True, default=str).encode()}


def _cache_payload(cache: AssemblyCache, record: Record) -> dict[str, Any]:
    """Read the restored payload; a corrupt file must behave as a miss, not a crash."""
    if record.path is None or not record.artifacts:
        raise CacheError("a restored record needs a path and at least one artifact")
    path = cache.resolve(f"{Path(record.path).parent}/{next(iter(record.artifacts))}")
    return json.loads(path.read_text(encoding="utf-8"))


def _assembly_trace_for(context: ExecutionContext, step: PipelineStep) -> dict[str, Any] | None:
    """The per-node trace the agent functions already write into metadata."""
    if step.function == "assembly_decision":
        return context.metadata.get("decision_traces", {}).get(step.id)
    part_id = step.params.get("part") or step.params.get("instance")
    if not isinstance(part_id, str):
        return None
    bucket = {
        "assembly_part_geometry": "geometry",
        "assembly_part_material": "materials",
        "assembly_part_detail": "details",
        "assembly_placement_check": "placements",
    }.get(step.function)
    if bucket is None:
        return None
    found = context.metadata.get(bucket)
    return found.get(part_id) if isinstance(found, dict) else None


def _assembly_geometries(context: ExecutionContext) -> dict[str, dict[str, Any]]:
    meshes = {}
    # Later stages refine an earlier one: the simulated surface must win over
    # the plain mesh it replaced, and a detailed one over the primary mesh.
    rank: dict[str, int] = {}
    for artifact in context.artifacts.values():
        if "geometry" not in artifact or "part_id" not in artifact or "instance" in artifact:
            continue
        geometry = artifact["geometry"]
        score = (2 if "soft" in geometry else 1 if "ledger" in artifact or "details" in geometry else 0)
        part_id = artifact["part_id"]
        if part_id not in meshes or score >= rank.get(part_id, -1):
            meshes[part_id] = geometry
            rank[part_id] = score
    return meshes


def _envelope_tolerance_m(assembly: dict[str, Any]) -> float:
    """How far a solved layout may differ from the planned envelope.

    A metre is the acceptance threshold from P0, so the allowance is a small
    fraction of the smallest declared extent with a floor; anything larger is
    a real fault the blockout must prove.
    """
    smallest = min(max(float(value), 0.0) for value in assembly.get("size_m", ())) or 0.0
    return max(0.002, smallest * 0.02)


def _assembly_cache(
    previous: ExecutionContext, plan: dict[str, Any] | None, round_number: int, conflict: dict[str, Any],
    *, source: str = "round",
) -> dict[str, Any]:
    affected = set(conflict.get("instances") or ()) if conflict.get("geometry_only") else set()
    plan_parts = (plan or {}).get("parts", ())
    plan_instances = (plan or {}).get("instances", ())
    geometry_feedback: dict[str, Any] = {}
    if conflict.get("geometry_only"):
        target_parts = {
            instance["part"] for instance in plan_instances if instance["id"] in affected
        }
        if part_id := conflict.get("part_id"):
            target_parts.add(part_id)
        for part_id in target_parts:
            geometry_feedback[part_id] = repair_packet(
                scope_id=part_id,
                condition=conflict["diagnostic"],
                expected=conflict.get("expected") or conflict.get("expected_layout") or conflict["diagnostic"],
                measured=conflict.get("measured") or (
                    {k: conflict[k] for k in ("observed_layout", "zero_roll_size_m", "bounds_m") if k in conflict}
                    or None
                ),
                tolerance=conflict.get("tolerance"),
                allowed_fields=sorted(PATCH_FIELDS[Owner.GEOMETRY]),
                conflict={k: conflict[k] for k in ("source", "instances", "diagnostic") if k in conflict},
            )
    return {
        "round": round_number, "source": source, "plan": plan, "conflict": conflict,
        "decisions": {key: previous.artifacts[key] for key in previous.metadata.get("decision_traces", {})
                      if key in previous.artifacts},
        "parts": {part["id"]: part for part in plan_parts},
        "geometry": {a["part_id"]: a for a in previous.artifacts.values()
                     if isinstance(a, dict) and "geometry" in a and "instance" not in a and "ledger" not in a},
        "geometry_feedback": geometry_feedback,
        "materials": {a["part_id"]: a for a in previous.artifacts.values()
                      if isinstance(a, dict) and "material" in a},
        "traces": previous.metadata,
    }


def _apply_condition_change(
    plan: ExecutionPlan, context: ExecutionContext, changed: Mapping[str, Any],
) -> tuple[list[str], dict[str, str]]:
    """Invalidate from the first affected decision when the user edits one condition."""
    session = plan.session_id
    by_id = {step.id: step for step in plan.steps}
    reasons: dict[str, str] = {}
    first_affected: list[str] = []

    def mark(step_id: str, reason: str) -> None:
        if step_id not in by_id:
            return
        first_affected.append(by_id[step_id].key or step_id)
        for invalidated_id in _invalidate_subtree(plan, step_id, reasons=reasons, root_reason=reason):
            context.artifacts.pop(invalidated_id, None)
            context.step_results.pop(invalidated_id, None)

    if "prompt" in changed and isinstance(changed["prompt"], str):
        plan.user_prompt = changed["prompt"]
        context.user_prompt = changed["prompt"]
        mark(f"{session}_a1_intent_root", "condition changed: prompt")
        return first_affected, reasons

    intent_id = f"{session}_a1_intent_root"
    intent = context.artifacts.get(intent_id)
    if not isinstance(intent, dict):
        mark(intent_id, "condition changed: intent unavailable")
        return first_affected, reasons

    updated_intent = json.loads(json.dumps(intent))
    target = str(changed.get("target") or "").strip()
    if "forbidden" in changed:
        updated_intent["forbidden"] = list(changed["forbidden"])
    reqs = updated_intent.setdefault("requirements", [])
    matched_req: dict[str, Any] | None = None
    if target:
        for req in reqs:
            if str(req.get("target", "")).casefold() == target.casefold():
                matched_req = req
                break
        if matched_req is None:
            next_index = len(reqs) + 1
            existing_ids = {str(r.get("id")) for r in reqs}
            while f"r{next_index}" in existing_ids:
                next_index += 1
            matched_req = {"id": f"r{next_index}", "target": target, "source": "explicit"}
            reqs.append(matched_req)

    edited_fields = [k for k in changed if k not in ("target", "prompt", "forbidden")]
    for field in edited_fields:
        value = changed[field]
        if matched_req is not None:
            if field == "size_m" and isinstance(value, (list, tuple)) and len(value) == 3:
                matched_req["dimensions"] = [float(value[0]), float(value[1]), float(value[2])]
            elif value is None:
                matched_req.pop(field, None)
            else:
                matched_req[field] = value

    # Persist the updated intent back onto both the artifact and the recorded step.
    context.artifacts[intent_id] = updated_intent
    if intent_id in by_id:
        by_id[intent_id].result = updated_intent

    finish_fields = {"color", "material", "pattern"}
    inventory = context.artifacts.get(f"{session}_a1_inventory_root") or {}
    designs = [d["id"] for d in inventory.get("designs", ())]
    target_designs = (
        [d["id"] for d in inventory.get("designs", ())
         if target.casefold() in (d["id"].casefold(), str(d.get("role", "")).casefold())]
        if target else []
    )
    if not target_designs and target in designs:
        target_designs = [target]

    summary = ", ".join(f"{k}={changed[k]!r}" for k in changed)
    reason = f"condition changed: {summary}"

    if "forbidden" in changed or any(k in ("shape", "constraint") for k in edited_fields):
        mark(f"{session}_a1_construction_root", reason)
        return first_affected, reasons

    if "count" in edited_fields:
        mark(f"{session}_a1_children_root", reason)
        return first_affected, reasons

    if edited_fields and set(edited_fields) <= finish_fields and target_designs:
        # Finish-only edit: recompile plan metadata in place (CPU) and invalidate
        # only the affected material step(s) and their downstream dependents.
        planner_id = f"{session}_planner"
        if planner_id in by_id and by_id[planner_id].status == StepStatus.COMPLETED:
            recompiled = compile_plan(context)
            context.artifacts[planner_id] = recompiled
            by_id[planner_id].result = recompiled
        decided = context.metadata.get("material_assignments")
        if isinstance(decided, dict):
            for design in target_designs:
                decided.pop(design, None)
        for design in target_designs:
            mat_id = f"{session}_material_{design}"
            if mat_id in by_id:
                mark(mat_id, reason)
        if not first_affected:
            mark(planner_id, reason)
        return first_affected, reasons

    if any(k in ("dimensions", "size_m") for k in edited_fields):
        if target.casefold() in ("", "root") or not target_designs:
            mark(f"{session}_a1_envelope_root", reason)
            return first_affected, reasons
        for design in target_designs:
            dim_id = f"{session}_a1_dimensions_{design}"
            if dim_id in by_id:
                mark(dim_id, reason)
        if not first_affected:
            mark(f"{session}_a1_envelope_root", reason)
        return first_affected, reasons

    if "relief" in edited_fields:
        for design in target_designs:
            detail_id = f"{session}_a1_details_{design}"
            if detail_id in by_id:
                mark(detail_id, reason)
        if not first_affected:
            mark(f"{session}_a1_inventory_root", reason)
        return first_affected, reasons

    mark(f"{session}_a1_construction_root", reason)
    return first_affected, reasons


def quality_move_region(context: ExecutionContext) -> float:
    """How far a manual correction may move a pose without a lock revision."""
    return float((context.metadata or {}).get("move_region_m", 0.05))


def _halt_reached(step: PipelineStep, context: ExecutionContext) -> bool:
    """True when the caller asked to stop right after this node.

    The stop is a deliberate interruption for a manual pose edit, not a failure:
    the step stays completed and the plan is persisted by the normal checkpoint.
    """
    # Run controls arrive in ``variables`` from the CLI context; metadata holds
    # what the run itself recorded.
    target = (context.variables or {}).get("stop_after") or (context.metadata or {}).get("stop_after")
    return (bool(target) and step.pass_name == target and step.status == StepStatus.COMPLETED
            and step.function != "assembly_decision")


def _step_evidence(
    step: PipelineStep, params: dict[str, Any], context: ExecutionContext, result: Any, *, include_content: bool,
) -> dict[str, Any]:
    """Keep validation evidence in metadata; attach sanitized results only in content mode."""
    from .runtime_perf import sanitize_for_context_or_log

    evidence: dict[str, Any] = (
        {"result": sanitize_for_context_or_log(result)} if include_content else {}
    )
    section = None
    key = None
    if step.function == "assembly_plan":
        section = "assembly_planning"
    elif step.function == "assembly_decision":
        section, key = "decision_traces", step.id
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
    elif step.function == "assembly_part_detail":
        section, key = "details", params["part"]
    elif step.function == "assembly_part_soft":
        section, key = "soft", params["part"]
    elif step.function in ("assembly_compose", "assembly_primary"):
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

    def _apply_pose_edit(self, context: ExecutionContext) -> None:
        """Apply the manual pose edit recorded before the run was continued.

        The edit is re-validated against the recorded lock, so an out-of-region
        move is refused even when the caller supplies it directly.
        """
        edit = (context.metadata or {}).get("pose_edit")
        if not edit:
            return
        # Apply once: the edit is an event, not a per-round effect.
        if (context.metadata.get("blockout") or {}).get("pose_edits"):
            return
        lock_data = (context.metadata.get("blockout") or {}).get("lock")
        poses = (context.metadata.get("blockout") or {}).get("poses")
        if lock_data is None or poses is None:
            raise GenerativeError("a pose edit needs the recorded blockout and its lock")
        lock = BlockoutLock.model_validate(lock_data)
        updated, verdict = edit_pose(
            lock, poses, edit["instance"], approved=bool(edit.get("approved")), **edit["fields"],
        )
        context.metadata["blockout"]["poses"] = updated
        context.metadata["blockout"]["pose_edits"] = [
            *(context.metadata["blockout"].get("pose_edits") or []),
            {"instance": edit["instance"], "fields": edit["fields"], "verdict": verdict.value},
        ]

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        *,
        daemon_client: Any = None,
        asset_database: AssetDatabase | None = None,
        reconstruction_config: Any = None,
        session_store: SessionStore | None = None,
    ):
        self.llm_client = llm_client
        self.daemon_client = (
            daemon_client if daemon_client is not None else BlenderDaemonClient()
        )
        self.asset_database = asset_database
        self.reconstruction_config = reconstruction_config
        self.agents: dict[str, ToolAgent] = {}
        self._register_default_agents()
        self.session_store = session_store if session_store is not None else SessionStore()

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
            plan.steps = [planning_step(session_id)]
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

    async def resume(
        self,
        session_id: str,
        *,
        expected: dict[str, Any] | None = None,
        changed: Mapping[str, Any] | None = None,
    ) -> ExecutionContext:
        """Continue a persisted DAG from its last valid node.

        This is a real resume, not a fresh run that happens to hit the cache:

        * the saved plan and its step statuses are loaded, so completed nodes
          keep their results and are not re-run;
        * code, profile and schema identities are compared with the ones the
          checkpoint recorded, and a mismatch raises instead of pretending the
          old artifacts are current;
        * every referenced cache key is verified, and a missing or damaged one
          makes that node and its descendants pending again;
        * execution then continues from the earliest still-pending node.
        """
        from .assembly_cache import check_compatibility

        plan = self.session_store.load_plan(session_id)
        if plan is None:
            raise ValueError(f"no saved plan for session {session_id!r}")
        checkpoint = self.session_store.latest_checkpoint(session_id)
        if checkpoint is None:
            raise ValueError(f"session {session_id!r} has no checkpoint to resume from")
        identity = checkpoint.get("codes") or {}
        check_compatibility(identity, expected or _resume_identity())

        cache_root = checkpoint.get("variables", {}).get("assembly_cache_dir")
        context = self._execution_context(plan)
        context.metadata["cache_keys"] = dict(checkpoint.get("cache_keys") or {})
        context.metadata["gates"] = dict(checkpoint.get("gates") or {})
        for name, value in checkpoint.get("artifacts", {}).items():
            if isinstance(value, dict) and value.get("$reference"):
                continue  # heavy payload: restored from its cache key when needed
            context.artifacts[name] = value

        if cache_root:
            cache = AssemblyCache(cache_root)
            context.variables["assembly_cache_dir"] = cache_root
            for step in plan.steps:
                if step.status != StepStatus.COMPLETED:
                    continue
                key = (checkpoint.get("cache_keys") or {}).get(step.id)
                if key is None or cache.verify_key(key):
                    continue
                # A damaged reference invalidates this node; its descendants follow.
                _invalidate_subtree(plan, step.id)

        # Restore both the artifacts and the small planning metadata that later
        # steps read; a plan-only restore would fail on the first round summary.
        for name, value in (checkpoint.get("metadata") or {}).items():
            if isinstance(value, (dict, list, str, int, float, bool)) and not (
                isinstance(value, dict) and value.get("$reference")
            ):
                context.metadata[name] = value
        for step in plan.steps:
            if step.status == StepStatus.COMPLETED:
                context.set_artifact(step.id, step.result)
        pre_resume_plan = (context.artifacts.get(f"{plan.session_id}_planner") or {}).get("assembly_plan")
        first_affected: list[str] = []
        invalidation_reasons: dict[str, str] = {}
        if changed:
            # Keep a checkpoint reuse snapshot before invalidation so unaffected
            # parts keep their geometry/material even when an upstream plan step
            # re-runs to recompute dependent poses.
            if pre_resume_plan is not None:
                context.variables["_assembly_cache"] = _assembly_cache(
                    context, pre_resume_plan, 0, {"source": "condition_change", "instances": []},
                    source="checkpoint",
                )
            first_affected, invalidation_reasons = _apply_condition_change(plan, context, changed)
            context.variables["_invalidation_reasons"] = invalidation_reasons
        preserved = [
            step for step in plan.steps
            if step.status == StepStatus.COMPLETED and step.result is not None
        ]
        nodes_before = len(context.metadata.get("nodes") or [])
        context.metadata["resumed_from"] = checkpoint.get("step_id")
        # Execute the restored context directly: ``execute_plan`` builds a fresh one
        # from the plan and would discard the restored artifacts and metadata.
        await self._execute_steps(plan, context)
        context.variables.pop("_assembly_cache", None)
        context.variables.pop("_invalidation_reasons", None)
        ran_nodes = (context.metadata.get("nodes") or [])[nodes_before:]
        cached_summary = [
            {
                "key": step.key,
                "node": step.params.get("node", step.function),
                "scope_id": (
                    step.params.get("scope_id") or step.params.get("part") or step.params.get("instance") or "root"
                ),
                "source": "checkpoint",
                "reason": "unchanged inputs (preserved from checkpoint)",
            }
            for step in preserved
        ]
        called_summary = []
        for entry in ran_nodes:
            if entry.get("cached"):
                cached_summary.append({
                    "key": entry.get("key"),
                    "node": entry.get("node"),
                    "scope_id": entry.get("scope_id"),
                    "source": entry.get("cache_source", "cache"),
                    "reason": entry.get("cache_reason") or "cached result reused",
                })
            else:
                called_summary.append({
                    "key": entry.get("key"),
                    "node": entry.get("node"),
                    "scope_id": entry.get("scope_id"),
                    "reason": entry.get("call_reason") or "executed",
                })
        context.metadata["resume_summary"] = {
            "changed": dict(changed) if changed else None,
            "first_affected": first_affected,
            "called": called_summary,
            "cached": cached_summary,
        }
        return self._finish_plan(plan, context)

    async def execute_plan(self, plan: ExecutionPlan) -> ExecutionContext:
        """Execute an execution plan."""
        if plan.branch != PipelineBranch.ASSEMBLY:
            context = self._execution_context(plan)
            await self._execute_steps(plan, context)
            return self._finish_plan(plan, context)

        rounds = []
        round_diagnostics: list[dict[str, Any]] = []
        context = self._execution_context(plan)
        client = self._assembly_client()
        seen_conflicts: dict[str, int] = {}
        accepted: tuple[ExecutionContext, dict[str, Any] | None] | None = None
        last_accepted: dict[str, Any] | None = None
        previous_source: str | None = None
        assembly_stage = plan.metadata.get("assembly_stage")
        default_replans = _MAX_PLAN_REPLANS if assembly_stage == "plan" else _MAX_ASSEMBLY_REPLANS
        raw_limit = plan.metadata.get("max_replans")
        max_replans = default_replans if raw_limit is None else max(0, int(raw_limit))
        raw_diag = plan.metadata.get("diagnostics_path")
        diag_path = Path(raw_diag) if raw_diag else None
        started = time.monotonic()
        for round_number in range(1, max_replans + 2):
            budget = {
                "used": round_number - 1,
                "remaining": max_replans - (round_number - 1),
                "limit": max_replans,
            }
            logger.info(
                "[assembly round %d/%d] start stage=%s remaining_replans=%d",
                round_number, max_replans + 1, assembly_stage or "plan", budget["remaining"],
            )
            with observation("Assembly Round", {"round": round_number, "replan_budget": budget}) as span:
                context.variables["_assembly_client"] = client
                context.variables["_assembly_round"] = round_number
                context.variables["_assembly_max_replans"] = max_replans
                context.variables["_assembly_started"] = started
                context.variables["_assembly_completed_rounds"] = round_diagnostics
                before = client.model_calls
                await self._execute_steps(plan, context)
                previous = context.artifacts.get(f"{plan.session_id}_planner", {}).get("assembly_plan")
                current = _assembly_round(context, round_number, previous)
                current["model_calls"] = client.model_calls - before
                review = context.metadata.get("visual_review", {})
                conflict = review.get("plan_conflict")
                source = "visual_review"
                if conflict is None:
                    conflict = context.metadata.get("composition", {}).get("plan_conflict")
                    source = "composition"
                if conflict is None:
                    for part_trace in current["geometry"].values():
                        if conflict := part_trace.get("plan_conflict"):
                            source = conflict.get("source", "geometry")
                            break
                if failure := context.variables.pop("_axis_failure", None):
                    failed_plan, conflict = failure
                    if failed_plan is not None:
                        previous = failed_plan
                    source = conflict["source"]
                route: dict[str, Any]
                if conflict is not None:
                    if previous is not None:
                        state_sig: Any = _conflict_signature(previous)
                    else:
                        owner_node = route_owner(source, geometry_only=bool(conflict.get("geometry_only")))
                        owner_scope = conflict.get("scope_id", "root")
                        owner_art = context.artifacts.get(f"{plan.session_id}_a1_{owner_node}_{owner_scope}")
                        state_sig = (
                            owner_art if owner_node == "construction"
                            else structure_digest(owner_art, []) if isinstance(owner_art, dict)
                            else owner_art
                        )
                    stamp = digest_inputs([
                        source,
                        sorted(conflict.get("instances") or ()),
                        conflict.get("scope_id"),
                        conflict["diagnostic"],
                        state_sig,
                    ])
                    failure_kind = classify_failure(
                        source=source, error=conflict["diagnostic"], conflict=conflict,
                    ).value
                    route = {
                        "source": source,
                        "instances": list(conflict.get("instances") or ()),
                        "reason": conflict["diagnostic"],
                        "failure_kind": failure_kind,
                    }
                    if conflict.get("geometry_only"):
                        route["geometry_only"] = True
                    if stamp in seen_conflicts:
                        is_cycle = len(seen_conflicts) > 1 and seen_conflicts[stamp] < round_number - 1
                        route["action"] = "cycle" if is_cycle else "no_progress"
                        route["stop_reason"] = Stop.CYCLE.value if is_cycle else Stop.REPEATED.value
                    elif budget["remaining"]:
                        target = route_owner(source, geometry_only=bool(conflict.get("geometry_only")))
                        route.update(action="replan", target=target, next_round=round_number + 1)
                    else:
                        route["action"] = "budget_exhausted"
                        route["stop_reason"] = Stop.BUDGET.value
                    seen_conflicts.setdefault(stamp, round_number)
                elif exhausted := context.metadata.get("budget_exceeded"):
                    # A spent budget is not a rejected plan: say which resource ran
                    # out and leave the unfinished node named, rather than blaming a
                    # check that never ran.
                    route = {
                        "action": "budget_exhausted",
                        "stop_reason": Stop.BUDGET.value,
                        "failure_kind": classify_failure(source="budget", outcome="blocked").value,
                        "source": "budget",
                        "reason": exhausted.get("code", "budget_exceeded"),
                        "resource": exhausted.get("resource"),
                        "unfinished": context.metadata.get("unfinished"),
                    }
                elif error := context.metadata.get("error"):
                    failed_outcome = next(
                        (s.outcome for s in plan.steps if s.status == StepStatus.FAILED and s.outcome),
                        None,
                    )
                    failure_kind = classify_failure(
                        source=context.metadata.get("failed_step"), error=error, outcome=failed_outcome,
                    ).value
                    route = {
                        "action": "failed",
                        "stop_reason": (
                            Stop.BUDGET.value
                            if failure_kind == FailureKind.BUDGET_EXHAUSTED.value
                            else Stop.INVALID.value
                            if failure_kind == FailureKind.FORMAT_ERROR.value
                            else (failed_outcome or "failed")
                        ),
                        "failure_kind": failure_kind,
                        "source": context.metadata.get("failed_step"),
                        "reason": error,
                    }
                else:
                    route = {"action": "complete", "stop_reason": Stop.FIXED.value if round_number > 1 else "complete"}
                    if previous_source is not None:
                        route["verified_previous_source"] = previous_source
                if previous is not None and (
                    route["action"] == "complete"
                    or (context.metadata.get("blockout") or {}).get("accepted")
                    or any(isinstance(v, dict) and "geometry" in v for v in context.artifacts.values())
                ):
                    blockout_meta = context.metadata.get("blockout") or {}
                    has_comp = any(isinstance(v, dict) and "composition" in v for v in context.artifacts.values())
                    has_geom = any(isinstance(v, dict) and "geometry" in v for v in context.artifacts.values())
                    stage = (
                        "compose" if has_comp
                        else "geometry" if has_geom
                        else "blockout" if blockout_meta.get("accepted")
                        else "plan"
                    )
                    last_accepted = {
                        "round": round_number,
                        "revision": blockout_meta.get("revision") or digest_inputs(previous),
                        "stage": stage,
                        "plan": previous,
                        "gates": dict(context.metadata.get("gates") or {}),
                    }
                current["replan_budget"] = budget
                current["route"] = route
                rounds.append(current)
                round_diagnostics.append(_compact_round_diagnostics(current, conflict))
                logger.info(
                    "[assembly round %d/%d] action=%s source=%s target=%s calls=%d retries=%d stop=%s%s",
                    round_number,
                    max_replans + 1,
                    route["action"],
                    route.get("source") or "-",
                    route.get("target") or "-",
                    current["model_calls"],
                    current["retries_within_round"],
                    route.get("stop_reason") or "-",
                    f" reason={str(route['reason'])[:200]}" if route.get("reason") else "",
                )
                if diag_path is not None:
                    diag_status = (
                        "running" if route["action"] == "replan"
                        else "ok" if route["action"] == "complete"
                        else "failed"
                    )
                    _write_assembly_diagnostics(diag_path, {
                        "schema_version": 1,
                        "status": diag_status,
                        "session_id": plan.session_id,
                        "prompt": plan.user_prompt,
                        "stage": assembly_stage or "plan",
                        "updated_at": datetime.now().isoformat(timespec="seconds"),
                        "elapsed_s": round(time.monotonic() - started, 2),
                        "round": round_number,
                        "max_replans": max_replans,
                        "model_calls_total": sum(item["model_calls"] for item in rounds),
                        "stop_reason": route.get("stop_reason") or route["action"],
                        "failure_kind": route.get("failure_kind"),
                        "rounds": list(round_diagnostics),
                    })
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
            previous_source = source
            plan.steps[:] = [planning_step(plan.session_id)]
            # A round that failed while planning has no produced artifacts; keep the
            # last round that actually built geometry as the reuse base, or every
            # unaffected part would be regenerated after one rejected attempt.
            if any(isinstance(value, dict) and "geometry" in value for value in context.artifacts.values()):
                accepted = (context, previous)
            source_context, source_plan = accepted if accepted is not None else (context, previous)
            cache = _assembly_cache(source_context, source_plan, round_number, conflict)
            context = self._execution_context(plan)
            context.variables["_assembly_cache"] = cache
            if intent := review.get("layout_intent"):
                context.variables["_visual_layout_intent"] = intent
        for key in (
            "_assembly_cache",
            "_visual_layout_intent",
            "_assembly_round",
            "_assembly_max_replans",
            "_assembly_started",
            "_assembly_completed_rounds",
        ):
            context.variables.pop(key, None)
        final_route = rounds[-1]["route"]
        context.metadata["assembly_repair"] = {
            "replans": len(rounds) - 1,
            "max_replans": max_replans,
            "model_calls": sum(item["model_calls"] for item in rounds),
            "retry_calls": rounds[0]["retries_within_round"] + sum(item["model_calls"] for item in rounds[1:]),
            "stop_reason": final_route.get("stop_reason") or final_route["action"],
            "failure_kind": final_route.get("failure_kind"),
            "last_accepted_revision": last_accepted,
            "rounds": rounds,
        }
        if last_accepted is not None:
            context.metadata["last_accepted_revision"] = last_accepted
        return self._finish_plan(plan, context)

    def _assembly_client(self) -> MeasuredAssemblyClient:
        if isinstance(self.llm_client, MeasuredAssemblyClient):
            client = self.llm_client
            if client.budget is None:
                client.budget = RunBudget(active_profile().budget)
            return client
        if self.llm_client is None:
            raise GenerativeError("assembly requires an LLM provider")
        return MeasuredAssemblyClient(self.llm_client, budget=RunBudget(active_profile().budget))

    @staticmethod
    def _execution_context(plan: ExecutionPlan) -> ExecutionContext:
        return ExecutionContext(
            session_id=plan.session_id,
            user_prompt=plan.user_prompt,
            branch=plan.branch,
            variables=dict(plan.metadata),
        )

    async def _execute_steps(self, plan: ExecutionPlan, context: ExecutionContext) -> None:
        # A resumed plan already has completed nodes; seeding this set from the
        # real statuses keeps their dependants runnable instead of looking blocked.
        completed: set[str] = {
            step.id for step in plan.steps
            if step.status is StepStatus.COMPLETED and step.result is not None
        }
        settled = len(completed)
        assembly_stage = context.variables.get("assembly_stage") if plan.branch == PipelineBranch.ASSEMBLY else None
        assembly_geometry = assembly_stage in ("geometry", "materials", "compose")
        if plan.branch == PipelineBranch.ASSEMBLY:
            # A graph of pure local steps needs no provider; only nodes that ask the
            # model create the metered client.
            if "_assembly_client" not in context.variables and any(
                step.executor == Executor.LLM.value for step in plan.steps
            ):
                context.variables["_assembly_client"] = self._assembly_client()
            context.metadata.setdefault("assembly_planning", {
                "attempts": 0, "retries": 0, "validation_errors": [],
                "limits": {"depth": active_profile().planning_depth, "nodes": active_profile().planning_nodes},
            })
            context.metadata.setdefault("decision_traces", {})
            context.metadata.setdefault("revisions", {}).update({
                s.id: digest_inputs(s.result) for s in plan.steps if s.id in completed
            })

        from .runtime_perf import (
            QueueKind,
            ResourceScheduler,
            compute_critical_path_priorities,
            executor_to_queue,
        )

        scheduler = context.variables.get("_resource_scheduler")
        if not isinstance(scheduler, ResourceScheduler):
            scheduler = ResourceScheduler(
                allow_independent_parallel=bool(plan.metadata.get("parallel_independent_resources", False)),
                control_measurement_id=plan.metadata.get("control_measurement_id"),
            )
            context.variables["_resource_scheduler"] = scheduler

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

            # A resumed run applies the recorded manual correction before any
            # second-pass node is scheduled, so geometry is built from edited poses.
            self._apply_pose_edit(context)
            priorities = compute_critical_path_priorities(plan.steps)
            ready_steps = sorted(
                ready_steps,
                key=lambda item: (-priorities.get(item.id, 0.0), plan.steps.index(item)),
            )

            async def _run_scheduled(target_step: PipelineStep) -> dict[str, Any]:
                step_sample: dict[str, Any] = {}
                q_kind = executor_to_queue(target_step.executor)
                prio = priorities.get(target_step.id, 0.0)

                async def _exec() -> None:
                    nonlocal step_sample
                    step_client = context.variables.get("_assembly_client")
                    if plan.branch == PipelineBranch.ASSEMBLY and step_client is not None:
                        with step_client.measure_step(target_step.function, key=target_step.key) as step_sample:
                            await self._execute_step(target_step, context)
                            trace = _step_evidence(
                                target_step, target_step.params, context, target_step.result, include_content=False,
                            )
                            detail = trace.get("trace", {})
                            if "reused_from_round" in detail:
                                target_step.outcome = Outcome.CACHED.value
                            if errors := detail.get("validation_errors"):
                                step_sample["first_error"] = errors[0]
                    else:
                        await self._execute_step(target_step, context)

                await scheduler.run(q_kind, _exec, priority=prio, label=target_step.key or target_step.name)
                return step_sample

            # Only overlap independent non-LLM ready steps when explicitly enabled after control measurements.
            can_parallel = (
                scheduler.allow_independent_parallel
                and len(ready_steps) > 1
                and all(executor_to_queue(s.executor) != QueueKind.LLM_VLM for s in ready_steps)
                and not any(s.function in ("assembly_decision", "assembly_plan") for s in ready_steps)
            )
            if can_parallel:
                samples_by_id = dict(
                    zip(
                        (s.id for s in ready_steps),
                        await asyncio.gather(*(_run_scheduled(s) for s in ready_steps)),
                        strict=True,
                    )
                )
            else:
                samples_by_id = {}

            for step in ready_steps:
                client = context.variables.get("_assembly_client")
                sample = samples_by_id[step.id] if can_parallel else await _run_scheduled(step)
                sample.update(name=step.name, status=step.status.value,
                              reused=step.outcome == Outcome.CACHED.value)
                settled += 1
                if plan.branch == PipelineBranch.ASSEMBLY and step.status == StepStatus.COMPLETED:
                    context.set_artifact(step.id, step.result)
                    try:
                        if step.function == "assembly_decision":
                            expand_planning(plan, step, context)
                        elif step.function == "assembly_plan":
                            self._add_assembly_steps(
                                plan, step, assembly_geometry,
                                assembly_stage in ("materials", "compose"), assembly_stage == "compose",
                            )
                            validate_steps(plan.steps)
                    except (GenerativeError, ValueError) as exc:
                        step.status, step.error = StepStatus.FAILED, str(exc)
                        context.artifacts.pop(step.id)
                        context.step_results.pop(step.id)
                        step.result = None
                        context.metadata["unfinished"] = str(exc)
                        sample["status"] = step.status.value
                self._record_node(plan, step, context, sample)
                if plan.branch == PipelineBranch.ASSEMBLY:
                    round_num = int(context.variables.get("_assembly_round", 1))
                    err_detail = (
                        f" err={str(step.error)[:160]}" if step.error
                        else f" first_err={str(sample['first_error'])[:160]}" if sample.get("first_error")
                        else ""
                    )
                    logger.info(
                        "[assembly r%d] %s status=%s outcome=%s calls=%d dur=%.1fs%s",
                        round_num,
                        step.key or step.name,
                        step.status.value,
                        step.outcome or "-",
                        int(sample.get("model_calls", 0)),
                        float(sample.get("elapsed_s", 0.0)),
                        err_detail,
                    )
                    if raw_diag := context.variables.get("diagnostics_path"):
                        nodes_list = context.metadata.get("nodes") or []
                        started_ts = context.variables.get("_assembly_started")
                        elapsed_s = round(time.monotonic() - started_ts, 2) if started_ts is not None else None
                        _write_assembly_diagnostics(Path(raw_diag), {
                            "schema_version": 1,
                            "status": "running",
                            "session_id": plan.session_id,
                            "prompt": plan.user_prompt,
                            "stage": assembly_stage or "plan",
                            "updated_at": datetime.now().isoformat(timespec="seconds"),
                            "elapsed_s": elapsed_s,
                            "round": round_num,
                            "max_replans": int(context.variables.get("_assembly_max_replans", _MAX_ASSEMBLY_REPLANS)),
                            "model_calls_total": client.model_calls if client is not None else 0,
                            "rounds": list(context.variables.get("_assembly_completed_rounds") or []),
                            "current_round": {
                                "round": round_num,
                                "steps_completed": settled,
                                "steps_total": len(plan.steps),
                                "last_step": _compact_node(nodes_list[-1]) if nodes_list else {
                                    "key": step.key, "name": step.name, "status": step.status.value,
                                    "outcome": step.outcome, "error": step.error,
                                },
                                "validation_errors": list(
                                    (context.metadata.get("assembly_planning") or {}).get("validation_errors") or []
                                ),
                                "nodes": [_compact_node(n) for n in nodes_list],
                            },
                        })
                if plan.branch == PipelineBranch.ASSEMBLY and assembly_geometry:
                    # Persist a resumable position after every settled node, so a
                    # crash loses at most the node in flight.
                    context.metadata["_completed_steps"] = [
                        item for item in plan.steps if item.status == StepStatus.COMPLETED
                    ]
                    context.metadata["code_identity"] = code_identity()["code_sha256"]
                    context.metadata["cache_schema"] = _CACHE_SCHEMA
                    self.session_store.save_plan(plan)
                    self.session_store.checkpoint(context, step.id)
                if _halt_reached(step, context):
                    # A deliberate stop for the manual first-pass correction. The
                    # checkpoint above already holds this node's verdicts, so a
                    # resumed run continues instead of being blocked by empty gates.
                    # Return, not break: the outer ``while`` would otherwise keep
                    # scheduling and mark every remaining node skipped.
                    context.metadata["halted_after"] = step.id
                    context.metadata["halt_reason"] = "manual first-pass correction"
                    return
                if step.status == StepStatus.COMPLETED:
                    completed.add(step.id)
                    if plan.branch != PipelineBranch.ASSEMBLY:
                        context.set_artifact(step.id, step.result)
                    if isinstance(step.result, dict) and (step.result.get("reused_from_round")
                                                          or (step.result.get("reused") is True)):
                        step.outcome = Outcome.CACHED.value
                    if step.function == "assembly_placement_check":
                        # Every placement is validated against the shared design, which
                        # is what "the layout is acceptable" means.
                        gates = dict(context.metadata.get("gates") or {})
                        gates["layout"] = "ok"
                        context.metadata["gates"] = gates
                    if step.function == "assembly_compose":
                        # Composition is what accepts (or rejects) the placed layout,
                        # so it publishes that verdict for later passes to read.
                        gates = dict(context.metadata.get("gates") or {})
                        gates["layout"] = "ok" if not (step.result or {}).get("validation_errors") else "rejected"
                        context.metadata["gates"] = gates
                elif step.outcome == Outcome.BLOCKED.value and step.function == "assembly_part_detail":
                    context.metadata.setdefault("failed_step", step.name)
                    context.metadata.setdefault("error", step.error)
                elif step.status == StepStatus.FAILED:
                    context.metadata.setdefault("failed_step", step.name)
                    context.metadata.setdefault("error", step.error)
                    if "budget_exceeded" in context.metadata or "unfinished " in (step.error or ""):
                        context.metadata.setdefault("unfinished", step.key)
                    elif assembly_geometry and step.function in ("assembly_part_geometry", "assembly_part_material"):
                        continue
                    for pending in plan.steps:
                        if pending.status == StepStatus.PENDING:
                            pending.status = StepStatus.SKIPPED
                    return

    @staticmethod
    def _cache_identity(step: PipelineStep, context: ExecutionContext) -> tuple[AssemblyCache | None, Identity | None]:
        """Cache identity for a node, or ``(None, None)`` when caching is off.

        Only validated, serializable results are cached; a placement check is a
        pure verification and never needs a stored payload.
        """
        root = context.variables.get("assembly_cache_dir")
        if not root or step.key is None or step.function not in _CACHEABLE_FUNCTIONS:
            return None, None
        if step.function == "assembly_decision":
            trace = _assembly_trace_for(context, step)
            if trace is None or context.variables.get("_assembly_cache"):
                return None, None
            fingerprint = trace["input_digest"]
        else:
            plan = context.get_artifact(step.params["planner"])["assembly_plan"]
            if step.function == "assembly_part_material":
                artifact = context.get_artifact(step.params["geometry"])
                if "ledger" in artifact:
                    return None, None
                part = next(p for p in plan["parts"] if p["id"] == artifact["part_id"])
                fingerprint = digest_inputs([plan["name"], material_inputs(part, artifact["geometry"])])
            else:
                part_id = step.params["part"]
                feedback = context.variables.get("_assembly_cache", {}).get("geometry_feedback", {}).get(part_id)
                if feedback:
                    return None, None
                # Own design and own contacts only: a neighbor repaired alone must
                # not invalidate this mesh; dependent poses are recomputed apart.
                fingerprint = digest_inputs(_geometry_input(plan, part_id))
        cache = AssemblyCache(root)
        profile = (context.variables.get("quality_profile") or "preview")
        try:
            identity = Identity(
                operation=step.key, operation_version=1,
                schema_version=_CACHE_SCHEMA, profile=str(profile),
                seed=int(context.variables.get("seed") or 0),
                input_digest=fingerprint,
                dependencies=tuple(sorted(_dependency_keys(context, step.depends_on)))
                if step.function == "assembly_part_material" else (),
                executor=step.executor or "",
                # The executor version is the content hash of the code that
                # produces the artifact, so a code change invalidates results
                # written by an older builder rather than silently reusing them.
                executor_version=code_identity()["code_sha256"],
            )
        except (TypeError, ValueError):
            return None, None
        return cache, identity

    @staticmethod
    def _record_node(
        plan: ExecutionPlan, step: PipelineStep, context: ExecutionContext, sample: dict[str, Any],
    ) -> None:
        """Append one NodeRecord: inputs, timing, cost, retry reason, checks, artifacts."""
        if plan.branch != PipelineBranch.ASSEMBLY or step.key is None:
            return
        duration = None
        if step.started_at and step.completed_at:
            duration = max(0.0, (step.completed_at - step.started_at).total_seconds())
        trace = _assembly_trace_for(context, step)
        artifacts: list[str] = []
        checks: dict[str, str] = {}
        if isinstance(step.result, dict):
            if isinstance(part_id := step.result.get("part_id"), str):
                artifacts.append(f"design:{part_id}")
            if "geometry" in step.result:
                artifacts.append("geometry")
            if "material" in step.result:
                artifacts.append("material")
            if "composition" in step.result:
                artifacts.append("composition")
            if isinstance(step.result.get("gates"), dict):
                checks.update({name: str(value) for name, value in step.result["gates"].items()})
        if isinstance(trace, dict):
            if isinstance(attempts := trace.get("attempts"), int) and attempts > 1:
                checks.setdefault("attempts", str(attempts))
            if errors := trace.get("validation_errors"):
                checks.setdefault("last_error", str(errors[-1])[:300])
        record = NodeRecord(
            key=step.key, name=step.name, pass_name=step.pass_name or "",
            executor=step.executor or "", scope=step.params.get("scope_id") or step.params.get("part")
            or step.params.get("instance") or "root",
            status=step.status.value,
            order=len(context.metadata.get("nodes") or []),
            started_s=duration and (step.started_at.timestamp() if step.started_at else None),
            duration_s=duration,
            input_digest=(trace or {}).get("input_digest"),
            cost={k: sample[k] for k in ("model_calls", "prompt_tokens", "completion_tokens")
                  if sample.get(k) is not None},
            retry_reason=(str(trace["validation_errors"][-1])[:200]
                          if isinstance(trace, dict) and trace.get("validation_errors") else None),
            artifacts=artifacts, checks=checks, outcome=step.outcome, error=step.error,
        )
        revisions = context.metadata["revisions"]
        parents = {key: revisions[key] for key in step.depends_on}
        calls, retries = sample.get("model_calls", 0), sample.get("retries", 0)
        cached = step.outcome == Outcome.CACHED.value
        check = step.executor == Executor.VISION or step.function in ("assembly_blockout", "assembly_placement_check",
                                                                    "assembly_plan")
        entry = record.to_dict()
        entry.update(node=step.params.get("node", step.function), scope_id=record.scope, input_revisions=parents,
                     input_digest=record.input_digest or digest_inputs([step.key, list(parents.values())]),
                     decisions=0 if check else calls - retries, retries=retries,
                     checks_run=max(1, calls - retries) if check else 0, cached=cached)
        if cached:
            entry["cache_source"] = (trace or {}).get("reused_from_round", "disk")
            entry["cache_reason"] = (
                (trace or {}).get("cache_reason")
                or ("matching input digest in disk cache" if entry["cache_source"] == "disk"
                    else f"reused from round {entry['cache_source']}")
            )
        else:
            inv_reasons = context.variables.get("_invalidation_reasons") or {}
            if step.id in inv_reasons:
                entry["call_reason"] = inv_reasons[step.id]
            elif (cache := context.variables.get("_assembly_cache")) is not None:
                entry["call_reason"] = f"repaired for {cache['conflict'].get('source', 'conflict')}"
            else:
                entry["call_reason"] = "initial execution"
        if step.status == StepStatus.COMPLETED:
            entry["revision"] = revisions[step.id] = digest_inputs(step.result)
        context.metadata.setdefault("nodes", []).append(entry)

    @staticmethod
    def _add_assembly_steps(
        plan: ExecutionPlan, planner: PipelineStep, geometry: bool, materials: bool,
        composition: bool = False,
    ) -> None:
        """Expand the plan into pass-based nodes.

        One node per *design*, never per instance: four identical supports are
        four placements of one geometry node. Materials hang off the design, and
        composition depends on them. A required gate may stop a later pass before
        its first expensive node runs.
        """
        assembly = planner.result["assembly_plan"]
        designs = [part["id"] for part in assembly["parts"]]
        reuse = design_reuse(assembly)
        geometry_steps: list[str] = []
        material_steps: list[str] = []

        def declare(step: PipelineStep) -> None:
            """Append a node, or reuse the recorded one with the same deterministic id.

            A resumed planner re-runs, and the whole pass graph is already in the
            plan; appending it twice would duplicate every key. A node that failed
            or was skipped is retried, since its parent was just republished.
            """
            existing = next((item for item in plan.steps if item.id == step.id), None)
            if existing is None:
                plan.steps.append(step)
            elif existing.status in (StepStatus.FAILED, StepStatus.SKIPPED):
                existing.status, existing.result = StepStatus.PENDING, None
                existing.error, existing.outcome = None, None
                existing.started_at = existing.completed_at = None

        # Declarations follow pass order: blockout, geometry, placements, detail, surface.
        # A blockout fixes proportions cheaply; detail refines only after its gates.
        blockout_id = f"{plan.session_id}_blockout"
        declare(PipelineStep(
            id=blockout_id,
            name="Assembly Blockout",
            agent="generative",
            function="assembly_blockout",
            params={"planner": planner.id},
            depends_on=[planner.id],
            pass_name=Pass.BLOCKOUT.value,
            key=str(StepKey(Pass.BLOCKOUT, assembly.get("name") or "assembly", "volume")),
            executor=Executor.CPU.value,
        ))

        for part_id in designs:
            # A design brief is still primary construction: it is bounded by the
            # blockout's proportions and precedes any detail refinement.
            key = StepKey(Pass.BUILD_PRIMARY, part_id, "geometry" if geometry else "design")
            mesh_step_id = f"{plan.session_id}_part_{part_id}"
            declare(PipelineStep(
                id=mesh_step_id,
                name=f"Part {'Geometry' if geometry else 'Design'}: {part_id}",
                agent="generative",
                function="assembly_part_geometry" if geometry else "assembly_part_design",
                params={"planner": planner.id, "part": part_id, "blockout": blockout_id},
                # The blockout fixes proportions before any design work, geometry or not.
                depends_on=[blockout_id],
                pass_name=Pass.BUILD_PRIMARY.value,
                key=str(key),
                executor=Executor.LLM.value,
            ))
            geometry_steps.append(mesh_step_id)

        # Placements are checked per instance, and they share the design's geometry.
        placement_steps: list[str] = []
        for placement in instance_placements(assembly):
            instance_id, design = placement["instance"], placement["design"]
            if not geometry:
                continue
            source = f"{plan.session_id}_part_{design}"
            key = StepKey(Pass.BUILD_PRIMARY, instance_id, "placement", f"reuse:{design}")
            placement_id = f"{plan.session_id}_placement_{instance_id}"
            declare(PipelineStep(
                id=placement_id,
                name=f"Placement Check: {instance_id}",
                agent="generative",
                function="assembly_placement_check",
                params={"planner": planner.id, "instance": instance_id, "design": design,
                        "geometry": source, "reuse_count": reuse.get(design, 0)},
                depends_on=[source],
                pass_name=Pass.BUILD_PRIMARY.value,
                key=str(key),
                executor=Executor.CPU.value,
            ))
            placement_steps.append(placement_id)

        detail_parts = [part for part in assembly["parts"] if part.get("detail")] if geometry else []
        extra: dict[str, str] = {}
        if detail_parts:
            primary_id = f"{plan.session_id}_primary"
            extra["primary"] = primary_id
            declare(PipelineStep(
                id=primary_id, name="Primary Acceptance", agent="generative", function="assembly_primary",
                params={"planner": planner.id}, depends_on=placement_steps, pass_name=Pass.BUILD_PRIMARY.value,
                key=str(StepKey(Pass.BUILD_PRIMARY, "assembly", "accept")), executor=Executor.LLM.value,
            ))
            # Serialize edits: validation sees the latest accepted neighbours.
            previous_id = primary_id
            for part in detail_parts:
                part_id = part["id"]
                index = designs.index(part_id)
                detail_id = f"{plan.session_id}_detail_{part_id}"
                declare(PipelineStep(
                    id=detail_id, name=f"Detail Refinement: {part_id}", agent="generative",
                    function="assembly_part_detail",
                    params={"planner": planner.id, "part": part_id, **extra},
                    depends_on=[previous_id], pass_name=Pass.DETAIL.value,
                    key=str(StepKey(Pass.DETAIL, part_id, "detail")), executor=Executor.LLM.value,
                ))
                geometry_steps[index] = detail_id
                previous_id = detail_id

        soft_parts = [part for part in assembly["parts"] if part.get("soft")] if geometry else []
        if soft_parts:
            if "primary" not in extra:
                primary_id = f"{plan.session_id}_primary"
                extra["primary"] = primary_id
                declare(PipelineStep(
                    id=primary_id, name="Primary Acceptance", agent="generative", function="assembly_primary",
                    params={"planner": planner.id}, depends_on=placement_steps,
                    pass_name=Pass.BUILD_PRIMARY.value,
                    key=str(StepKey(Pass.BUILD_PRIMARY, "assembly", "accept")), executor=Executor.LLM.value,
                ))
                previous_id = primary_id
            for part in soft_parts:
                part_id = part["id"]
                index = designs.index(part_id)
                soft_id = f"{plan.session_id}_soft_{part_id}"
                declare(PipelineStep(
                    id=soft_id, name=f"Soft Simulation: {part_id}", agent="generative",
                    function="assembly_part_soft",
                    params={"planner": planner.id, "part": part_id, "geometry": geometry_steps[index],
                            **extra},
                    depends_on=list(dict.fromkeys([geometry_steps[index], previous_id])),
                    pass_name=Pass.DETAIL.value,
                    key=str(StepKey(Pass.DETAIL, part_id, "soft")), executor=Executor.CPU.value,
                ))
                geometry_steps[index] = soft_id
                previous_id = soft_id

        if materials:
            for part_id, mesh_step_id in zip(designs, geometry_steps, strict=True):
                material_step_id = f"{plan.session_id}_material_{part_id}"
                material_steps.append(material_step_id)
                declare(PipelineStep(
                    id=material_step_id,
                    name=f"Part Material: {part_id}",
                    agent="generative",
                    function="assembly_part_material",
                    params={"planner": planner.id, "geometry": mesh_step_id},
                    depends_on=list(dict.fromkeys([mesh_step_id, previous_id])) if detail_parts else [mesh_step_id],
                    pass_name=Pass.SURFACE.value,
                    key=str(StepKey(Pass.SURFACE, part_id, "material")),
                    executor=Executor.LLM.value,
                ))

        if composition:
            dependencies = material_steps + placement_steps
            if plan.metadata.get("visual_review"):
                review_id = f"{plan.session_id}_layout_review"
                declare(PipelineStep(
                    id=review_id,
                    name="Assembly Visual Layout Review",
                    agent="generative",
                    function="assembly_visual_review",
                    params={"planner": planner.id},
                    depends_on=dependencies,
                    pass_name=Pass.REVIEW.value,
                    key=str(StepKey(Pass.REVIEW, assembly.get("name") or "assembly", "layout")),
                    executor=Executor.VISION.value,
                ))
                dependencies = [review_id]
            declare(PipelineStep(
                id=f"{plan.session_id}_compose",
                name="Assembly Composition",
                agent="generative",
                function="assembly_compose",
                params={"planner": planner.id, **extra},
                depends_on=dependencies,
                pass_name=Pass.EXPORT.value,
                key=str(StepKey(Pass.EXPORT, assembly.get("name") or "assembly", "compose")),
                executor=Executor.CPU.value,
            ))

    def _finish_plan(self, plan: ExecutionPlan, context: ExecutionContext) -> ExecutionContext:
        scheduler = context.variables.pop("_resource_scheduler", None)
        if scheduler is not None and hasattr(scheduler, "snapshot"):
            context.metadata["runtime_perf"] = {"scheduler": scheduler.snapshot()}
        if plan.branch == PipelineBranch.ASSEMBLY:
            context.variables.pop("_assembly_client", None)
            context.metadata["steps"] = [
                {
                    "id": step.id, "name": step.name, "depends_on": step.depends_on,
                    "status": step.status.value,
                    **({"pass": step.pass_name} if step.pass_name else {}),
                    **({"key": step.key} if step.key else {}),
                    **({"executor": step.executor} if step.executor else {}),
                    **({"outcome": step.outcome} if step.outcome else {}),
                }
                for step in plan.steps
            ]
            context.metadata["execution"] = execution_summary(plan.steps)
            self.session_store.save_plan(plan)
        return context

    async def _execute_step(self, step: PipelineStep, context: ExecutionContext) -> None:
        """Execute a single pipeline step."""
        logger.info(f"Executing step: {step.name} ({step.agent}.{step.function})")
        if step.pass_name is not None:
            # A pass boundary is a real stop, not a label: an expensive pass
            # does not start until silhouette, solid and layout are accepted.
            verdicts = context.metadata.get("gates") or {}
            reason = gate_blocks(Pass(step.pass_name), checks=verdicts, strict=bool(verdicts))
            if reason is not None:
                step.status = StepStatus.SKIPPED
                step.outcome = Outcome.BLOCKED.value
                step.error = reason
                step.started_at = step.completed_at = datetime.now()
                logger.info("Step %s blocked: %s", step.name, reason)
                return
        step.status = StepStatus.RUNNING
        step.started_at = datetime.now()

        agent = self.agents.get(step.agent)
        if not agent:
            step.status = StepStatus.FAILED
            step.error = f"Agent not found: {step.agent}"
            return

        try:
            resolved_params = self._resolve_params(step.params, context)
            if step.function == "assembly_decision" and step.executor == Executor.LLM.value:
                request, base_request = prepare_decision_input(step.params, context)
                resolved_params["input"] = request
                base_digest = digest_inputs(base_request)
                input_digest = base_digest if request is base_request else digest_inputs(request)
                context.metadata["decision_traces"][step.id] = {
                    "attempts": 0,
                    "validation_errors": [],
                    "input_digest": input_digest,
                    "base_input_digest": base_digest,
                }
            cache, identity = self._cache_identity(step, context)
            if cache is not None and identity is not None and (hit := cache.lookup(identity)) is not None:
                step.result = _cache_payload(cache, hit)
                context.metadata.setdefault("cache_keys", {})[step.id] = identity.key
                step.status = StepStatus.COMPLETED
                step.outcome = Outcome.CACHED.value
                return
            with observation(step.name, resolved_params) as span:
                try:
                    step.result = await agent.execute(step.function, resolved_params, context)
                finally:
                    if span is not None:
                        span.update(output=_step_evidence(
                            step, resolved_params, context, step.result, include_content=span.include_content,
                        ))
                step.status = StepStatus.COMPLETED
                if cache is not None and identity is not None:
                    record = cache.store(identity, _cache_files(step.result))
                    # The session index keeps only the reference, never the payload.
                    self.session_store.record_revision(context.session_id, identity.key, {
                        "operation": identity.operation, "path": record.path,
                        "digest": record.digest, "artifacts": record.artifacts,
                        "state": record.state.value,
                    })
                    context.metadata.setdefault("cache_keys", {})[step.id] = identity.key
        except Exception as e:
            if isinstance(e, BudgetExceeded):
                context.metadata["budget_exceeded"] = e.detail()
                step.outcome = Outcome.BLOCKED.value
            elif (
                step.agent == "generative"
                and isinstance(e, GenerativeError)
                and "output token limit" in str(e).casefold()
            ):
                logger.info("Step %s reached output token limit: %s", step.name, e)
                step.outcome = Outcome.BLOCKED.value
            elif step.agent == "generative" and isinstance(e, (_AssemblyRefusal, _ModelRefusal)):
                logger.info("Step %s refused: %s", step.name, e)
                # A model refusal is a verdict, not a crash: keep it distinct.
                step.outcome = Outcome.REFUSED.value
            elif step.agent == "generative" and isinstance(e, (GenerativeError, LLMError)):
                logger.info("Step %s failed: %s", step.name, e)
            elif isinstance(e, asyncio.CancelledError):
                step.outcome = Outcome.CANCELLED.value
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