"""Pipeline stage evaluating rendered 3D models and performing single-turn refinement."""

import shutil
from collections.abc import Sequence
from pathlib import Path

from photo_to_3d.agents.critic import VisualCriticAgent
from photo_to_3d.blender.runner import BlenderRunner
from photo_to_3d.coding.compiler import DecompositionCompiler
from photo_to_3d.gateway.factory import ModelGatewayFactory
from photo_to_3d.imaging.critic_pairing import ViewPairer
from photo_to_3d.imaging.preprocessor import NormalizedImage
from photo_to_3d.imaging.silhouette import SilhouetteMetrics
from photo_to_3d.models.common import PipelineStatus
from photo_to_3d.models.decomposition import ObjectDecomposition
from photo_to_3d.models.input import ImageInput
from photo_to_3d.pipeline.base import PipelineStage, StageContext
from photo_to_3d.pipeline.stages.sandbox_stage import SandboxStage
from photo_to_3d.sandbox.execution_sandbox import SandboxResult, SelfHealingSandbox


class CriticStage(PipelineStage):
    """Inspects rendered 3D projections against source photos and applies targeted refinements."""

    def __init__(
        self,
        critic_agent: VisualCriticAgent | None = None,
        sandbox: SelfHealingSandbox | None = None,
        runner: BlenderRunner | None = None,
        min_acceptable_score: float = 0.75,
        max_refinements: int = 1,
        enabled: bool = True,
        name: str = "CriticStage",
    ) -> None:
        super().__init__(name=name)
        self.critic_agent = critic_agent
        self.sandbox = sandbox
        self.runner = runner
        self.min_acceptable_score = min_acceptable_score
        self.max_refinements = max_refinements
        self.enabled = enabled

    async def execute(self, context: StageContext) -> StageContext:
        if not self.enabled:
            return context

        if context.status != PipelineStatus.PROCESSING:
            return context

        if not context.renders or not context.generated_code:
            return context

        # 1. Instantiate agents if not injected, owning the provider lifetime.
        if self.critic_agent:
            return await self._critique(context, self.critic_agent)

        provider = ModelGatewayFactory.create(context.config.models)
        try:
            return await self._critique(
                context,
                VisualCriticAgent(
                    provider=provider,
                    vision_model=context.config.models.resolve_vision_model(),
                    timeout_seconds=context.config.models.timeout_seconds,
                ),
            )
        finally:
            await provider.aclose()

    async def _critique(
        self, context: StageContext, critic_agent: VisualCriticAgent
    ) -> StageContext:
        # 2. Pair source photos with rendered views
        norm_images_meta = context.metadata.get("normalized_images")
        source_candidates: Sequence[NormalizedImage | ImageInput]
        if norm_images_meta:
            source_candidates = [
                NormalizedImage.model_validate(item) for item in norm_images_meta
            ]
        else:
            source_candidates = context.input.images

        critic_dir = context.paths.artifacts_dir / "critic"
        pairs = ViewPairer.pair_views(
            source_images=source_candidates,
            renders=context.renders,
            output_dir=critic_dir,
            generate_comparison_images=True,
        )

        if not pairs:
            return context

        # 3. Compute objective silhouette metrics before asking the VLM for
        # categorical observations. The VLM cannot override this numeric score.
        silhouette_scores: dict[str, float] = {}
        view_azimuths: dict[str, float] = {}
        mask_confidences: dict[str, float] = {}
        silhouette_by_source = {
            str(item.get("normalized_path")): Path(item["silhouette_path"])
            for item in (norm_images_meta or [])
            if item.get("normalized_path") and item.get("silhouette_path")
        }
        for pair in pairs:
            mask_path = silhouette_by_source.get(str(pair.source_photo_path))
            if norm_images_meta and (not mask_path or not mask_path.is_file()):
                mask_path = critic_dir / f"mask_{pair.source_photo_path.stem}.png"
                try:
                    SilhouetteMetrics.segment(pair.source_photo_path, mask_path)
                except (OSError, ValueError):
                    continue
            if not mask_path or not mask_path.is_file():
                continue
            try:
                silhouette_scores[pair.view_name.value] = SilhouetteMetrics.iou(
                    mask_path, pair.render_image_path
                )
                mask_confidences[pair.view_name.value] = SilhouetteMetrics.confidence(mask_path)
                view_azimuths[pair.view_name.value] = SilhouetteMetrics.estimate_azimuth(
                    pair.view_name
                )
            except (OSError, ValueError):
                continue
        objective_score = (
            sum(silhouette_scores.values()) / len(silhouette_scores)
            if silhouette_scores
            else None
        )
        context.metadata["silhouette_iou_by_view"] = silhouette_scores
        context.metadata["view_azimuth_by_view"] = view_azimuths
        if objective_score is not None:
            context.metadata["silhouette_iou"] = round(objective_score, 6)
        context.metadata["mask_confidence_by_view"] = mask_confidences

        # Determine if any mask is reliable enough to drive refinement
        reliable_views = {
            view: conf for view, conf in mask_confidences.items()
            if conf >= SilhouetteMetrics.MIN_MASK_CONFIDENCE
        }
        any_reliable = len(reliable_views) > 0

        # 4. Perform categorical Visual Critique
        evaluation = await critic_agent.critique(
            pairs=pairs,
            decomposition=context.decomposition,
        )
        pairing_confidence = min((pair.similarity_score for pair in pairs), default=0.0)
        evaluation.pairing_confidence = pairing_confidence
        evaluation.silhouette_iou = objective_score
        evaluation.silhouette_iou_by_view = silhouette_scores
        evaluation.view_azimuth_by_view = view_azimuths
        evaluation.mask_confidence_by_view = mask_confidences
        if objective_score is not None:
            evaluation.overall_score = round(objective_score, 6)
            # Do NOT overwrite proportions_score with silhouette IoU (A.5)
            # proportions_score remains the VLM's categorical assessment
            if not any_reliable:
                evaluation.needs_refinement = False
                context.degradations.append("CriticStage:low_mask_confidence")
            else:
                evaluation.needs_refinement = objective_score < self.min_acceptable_score
        # Save critique artifact
        critique_file = context.paths.artifacts_dir / "critic_evaluation.json"
        critique_file.parent.mkdir(parents=True, exist_ok=True)
        critique_file.write_text(evaluation.model_dump_json(indent=2), encoding="utf-8")

        context.metadata["critic_evaluation"] = evaluation.model_dump()
        context.metadata["critic_pairs_count"] = len(pairs)
        context.metadata["pairing_confidence"] = pairing_confidence

        if evaluation.critic_unavailable:
            context.degradations.append("CriticStage:critic_unavailable")
            context.metadata["critic_unavailable"] = True
            context.metadata["critic_failure_reason"] = evaluation.failure_reason
            context.metadata.pop("critic_score", None)
            context.metadata["refinement_applied"] = False
            return context

        context.metadata["critic_score"] = evaluation.overall_score

        if pairing_confidence < 0.55:
            context.degradations.append("CriticStage:low_pairing_confidence")
            context.metadata["refinement_applied"] = False
            return context

        # 5. Check whether refinement is required
        if not evaluation.needs_refinement or evaluation.overall_score >= self.min_acceptable_score:
            context.metadata["refinement_applied"] = False
            return context

        if self.max_refinements <= 0:
            context.metadata["refinement_applied"] = False
            return context

        if context.decomposition is None:
            # Refinement recompiles structured parameters; there is nothing to adjust.
            context.degradations.append("CriticStage:no_decomposition_to_refine")
            context.metadata["refinement_applied"] = False
            return context

        # 6. Execute Single-Turn Refinement Cycle
        updated_decomp = DecompositionCompiler.apply_critic_updates(
            context.decomposition, evaluation
        )
        refined_code = DecompositionCompiler.compile(updated_decomp)
        gen_type = "deterministic_compiler_refinement"

        # Keep the refined script as a diagnostic artifact, but leave the published
        # script, decomposition and model untouched until the refinement succeeds.
        refined_script_dest = context.paths.artifacts_dir / "scene_refined.py"
        refined_script_dest.write_text(refined_code, encoding="utf-8")

        # Re-run sandbox with refined code
        sandbox = self.sandbox
        if not sandbox:
            resolved_executable = (
                self.runner.executable
                if self.runner and getattr(self.runner, "executable", None)
                else context.config.blender.resolve_executable()
            )
            if not resolved_executable:
                context.status = PipelineStatus.FAILED
                context.error_message = (
                    "Blender executable could not be resolved for refinement. Install Blender "
                    "and ensure `blender` is on PATH, set PHOTO3D_BLENDER/SHAPEFORGE_BLENDER/"
                    "BLENDER_PATH to the binary, or configure blender.executable."
                )
                return context

            runner = self.runner or BlenderRunner(
                executable=resolved_executable,
                default_timeout=context.config.blender.timeout_seconds,
            )
            sandbox = SelfHealingSandbox(
                runner=runner,
                cleanup_on_success=context.config.storage.clean_intermediate_on_success,
            )

        # Stage the refinement in its own subtree. Sharing the session scratch
        # directory would let a failed attempt salvage the first pass's artifacts
        # and republish them as if they were newly produced.
        staging_dir = context.paths.artifacts_dir / "refinement"
        staging_dir.mkdir(parents=True, exist_ok=True)

        res = await sandbox.execute(
            session_id=f"{context.paths.session_id}_refinement",
            session_dir=staging_dir,
            initial_code=refined_code,
            decomposition=updated_decomp,
            timeout_seconds=context.config.blender.timeout_seconds,
            final_model_dest=staging_dir / "model.glb",
            final_blend_dest=staging_dir / "scene.blend",
            final_renders_dest=staging_dir / "renders",
            final_script_dest=staging_dir / "scene.py",
            render_settings=context.input.render_settings,
        )

        context.metadata["refinement_applied"] = True
        context.metadata["refinement_generator"] = gen_type
        context.metadata["refinement_success"] = res.success

        if not res.success:
            # The first pass already produced the published artifacts; keep them.
            context.degradations.append("CriticStage:refinement_failed")
            context.metadata["refinement_error"] = res.error_message
            return context

        self._publish_refinement(context, res, updated_decomp, refined_code)
        return context

    @staticmethod
    def _publish_refinement(
        context: StageContext,
        res: SandboxResult,
        decomposition: ObjectDecomposition,
        refined_code: str,
    ) -> None:
        """Promote a successful refinement over the first-pass session artifacts."""
        context.decomposition = decomposition
        context.paths.decomposition_file.parent.mkdir(parents=True, exist_ok=True)
        context.paths.decomposition_file.write_text(
            decomposition.model_dump_json(indent=2), encoding="utf-8"
        )
        context.paths.script_file.write_text(refined_code, encoding="utf-8")
        context.generated_code = res.final_code or refined_code

        if res.model_path and res.model_path.is_file():
            shutil.copy2(res.model_path, context.paths.model_file)
            context.model_path = context.paths.model_file
        if res.blend_path and res.blend_path.is_file():
            shutil.copy2(res.blend_path, context.paths.blend_file)
            context.blend_path = context.paths.blend_file

        published_renders: list[Path] = []
        if res.renders:
            context.paths.renders_dir.mkdir(parents=True, exist_ok=True)
            for render_file in res.renders:
                if not render_file.is_file():
                    continue
                destination = context.paths.renders_dir / render_file.name
                if render_file.resolve() != destination.resolve():
                    shutil.copy2(render_file, destination)
                published_renders.append(destination)
        if published_renders:
            context.renders = [
                SandboxStage._path_to_render_artifact(path) for path in published_renders
            ]
