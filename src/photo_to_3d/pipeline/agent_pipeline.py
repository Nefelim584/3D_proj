"""Function-calling Photo-to-3D pipeline backed by the ShapeForge Orchestrator.

The stage implementations are the same ones used by :class:`PhotoTo3DPipeline`;
this adapter runs them through the ``ReconstructionAgent`` DAG and keeps the
``PipelineOutput`` / ``session_manifest.json`` contract used by the CLI and the
HTML report.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Any

from photo_to_3d.config import AppConfig
from photo_to_3d.models.common import PipelineStatus
from photo_to_3d.models.input import PipelineInput
from photo_to_3d.models.output import PipelineOutput
from photo_to_3d.pipeline.base import BasePipeline, StageContext


class AgentReconstructionPipeline(BasePipeline):
    """Run the reconstruction DAG while preserving the Photo-to-3D output contract."""

    def __init__(
        self,
        config: AppConfig | None = None,
        enable_critic: bool = False,
        orchestrator_factory: Callable[[], Any] | None = None,
    ) -> None:
        super().__init__(config=config, stages=[])
        self.enable_critic = enable_critic
        self._orchestrator_factory = orchestrator_factory

    def _make_orchestrator(self):
        if self._orchestrator_factory is not None:
            return self._orchestrator_factory()
        from shapeforge.assets import AssetDatabase
        from shapeforge.orchestrator import Orchestrator

        return Orchestrator(
            reconstruction_config=self.config,
            asset_database=AssetDatabase(),
        )

    async def run(self, input_data: PipelineInput) -> PipelineOutput:
        from shapeforge.types import PipelineBranch

        start_time = time.time()
        paths = self.config.create_session_paths(
            session_id=input_data.session_id,
            custom_output_dir=input_data.output_dir,
        )
        paths.ensure_directories()
        self._log_message(
            paths,
            f"Session '{input_data.session_id}' initialized (function-calling pipeline).",
        )

        orchestrator = self._make_orchestrator()
        context: dict[str, Any] = {
            "image_paths": [str(image.path) for image in input_data.images],
            "output_dir": str(paths.session_dir),
            "prompt": input_data.object_prompt or "",
            "reference_dimension_m": input_data.reference_dimension_m,
            "reference_axis": input_data.reference_axis,
            "focal_length_mm": input_data.exif_focal_length_mm,
            "subject_distance_m": input_data.subject_distance_m,
            "enable_critic": self.enable_critic,
        }
        plan = orchestrator.create_plan(
            input_data.object_prompt or "object",
            branch=PipelineBranch.RECONSTRUCTION,
            context=context,
            session_id=input_data.session_id,
        )

        stage_context: StageContext | None = None
        stage_timings: dict[str, float] = {}
        stages_executed: list[str] = []
        try:
            execution = await orchestrator.execute_plan(plan)
        except asyncio.CancelledError:
            stage_context = StageContext(
                input=input_data,
                config=self.config,
                paths=paths,
                start_time=start_time,
                status=PipelineStatus.CANCELLED,
                error_message="Pipeline execution cancelled.",
            )
        except Exception as exc:
            stage_context = StageContext(
                input=input_data,
                config=self.config,
                paths=paths,
                start_time=start_time,
                status=PipelineStatus.FAILED,
                error_message=f"Error in function-calling pipeline: {exc}",
            )
        else:
            agent = orchestrator.agents.get("reconstruction")
            stage_context = (
                agent.stage_context(input_data.session_id) if agent is not None else None
            )
            if stage_context is None:
                stage_context = StageContext(
                    input=input_data,
                    config=self.config,
                    paths=paths,
                    start_time=start_time,
                )
            for step in plan.steps:
                if step.started_at is None:
                    continue
                stages_executed.append(step.name)
                if step.completed_at is not None:
                    stage_timings[step.name] = round(
                        (step.completed_at - step.started_at).total_seconds(),
                        3,
                    )
            error = execution.metadata.get("error")
            if error:
                if not stage_context.error_message:
                    stage_context.error_message = str(error)
                if stage_context.status == PipelineStatus.PROCESSING:
                    stage_context.status = PipelineStatus.FAILED
        finally:
            await orchestrator.aclose()

        assert stage_context is not None
        stage_context.start_time = start_time
        return self._finalize(
            stage_context,
            input_data,
            paths,
            start_time,
            stage_timings,
            stages_executed,
        )
