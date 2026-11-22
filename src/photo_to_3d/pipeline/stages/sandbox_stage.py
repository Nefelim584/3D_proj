"""Pipeline stage executing the deterministic SceneBuilder script in Blender."""

from pathlib import Path
from typing import Optional

from photo_to_3d.blender.runner import BlenderRunner
from photo_to_3d.gateway.factory import ModelGatewayFactory
from photo_to_3d.materials.sampler import MaterialSampler
from photo_to_3d.models.common import PipelineStatus, ViewType
from photo_to_3d.models.output import RenderArtifact
from photo_to_3d.pipeline.base import PipelineStage, StageContext
from photo_to_3d.sandbox.execution_sandbox import SelfHealingSandbox


class SandboxStage(PipelineStage):
    """Pipeline stage executing SceneBuilder scripts inside Blender with self-healing retries."""

    def __init__(
        self,
        sandbox: Optional[SelfHealingSandbox] = None,
        runner: Optional[BlenderRunner] = None,
        name: str = "SandboxStage",
    ) -> None:
        super().__init__(name=name)
        self.sandbox = sandbox
        self.runner = runner

    @staticmethod
    def _path_to_render_artifact(path: Path) -> RenderArtifact:
        """Constructs a RenderArtifact from a rendered file path."""
        stem_lower = path.stem.lower()
        matched_view = ViewType.UNKNOWN

        for candidate in (
            ViewType.FRONT,
            ViewType.BACK,
            ViewType.LEFT,
            ViewType.RIGHT,
            ViewType.TOP,
            ViewType.BOTTOM,
            ViewType.ISOMETRIC,
            ViewType.TURNTABLE,
        ):
            if candidate.value in stem_lower:
                matched_view = candidate
                break

        is_anim = path.suffix.lower() in {".gif", ".webp", ".mp4"}
        if is_anim and matched_view == ViewType.UNKNOWN:
            matched_view = ViewType.TURNTABLE

        width, height = 512, 512
        if path.is_file():
            try:
                from PIL import Image

                with Image.open(path) as img:
                    width, height = img.size
            except Exception:
                pass

        return RenderArtifact(
            view_name=matched_view,
            path=path,
            width=width,
            height=height,
            is_animation=is_anim,
        )

    async def execute(self, context: StageContext) -> StageContext:
        if context.status == PipelineStatus.FAILED:
            return context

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
                    "Blender executable could not be resolved. Install Blender and ensure "
                    "`blender` is on PATH, set PHOTO3D_BLENDER/SHAPEFORGE_BLENDER/BLENDER_PATH "
                    "to the binary, or configure blender.executable."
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

        context.paths.ensure_directories()

        res = await sandbox.execute(
            session_id=context.paths.session_id,
            session_dir=context.paths.session_dir,
            initial_code=context.generated_code,
            decomposition=context.decomposition,
            timeout_seconds=context.config.blender.timeout_seconds,
            final_model_dest=context.paths.model_file,
            final_blend_dest=context.paths.blend_file,
            final_renders_dest=context.paths.renders_dir,
            final_script_dest=context.paths.script_file,
            render_settings=context.input.render_settings,
        )

        context.metadata["sandbox_attempts"] = len(res.attempts)
        context.metadata["sandbox_salvaged"] = res.salvaged
        context.metadata["sandbox_strategies"] = [a.strategy for a in res.attempts]
        if res.repair_failures:
            context.metadata["repair_failures"] = res.repair_failures
            context.degradations.extend(
                f"SandboxStage:repair_unavailable:{reason}" for reason in res.repair_failures
            )

        if res.success:
            context.model_path = res.model_path
            context.blend_path = res.blend_path
            context.generated_code = res.final_code
            context.renders = [self._path_to_render_artifact(p) for p in res.renders]
            if res.renders and context.decomposition:
                try:
                    errors = {
                        component.name: MaterialSampler.validate_against_render(
                            component.color, res.renders[0]
                        )
                        for component in context.decomposition.components
                    }
                    context.metadata["material_validation"] = {
                        "space": "linear_rgb",
                        "reference_render": str(res.renders[0]),
                        "mean_error": round(sum(errors.values()) / len(errors), 6)
                        if errors
                        else 0.0,
                        "per_component": errors,
                    }
                except (OSError, ValueError) as exc:
                    context.metadata["material_validation_error"] = str(exc)

            if res.final_attempt:
                context.metadata["final_strategy"] = res.final_attempt.strategy
                context.metadata["final_attempt_number"] = res.final_attempt.attempt_number
        else:
            context.status = PipelineStatus.FAILED
            context.error_message = (
                f"Blender execution failed after {len(res.attempts)} attempt(s): "
                f"{res.error_message or 'Unknown error'}"
            )
            if res.salvaged:
                context.model_path = res.model_path
                context.blend_path = res.blend_path
                context.renders = [self._path_to_render_artifact(p) for p in res.renders]

        return context
