"""Base abstractions and execution contracts for the Photo-to-3D pipeline."""

import asyncio
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from photo_to_3d.config import AppConfig, SessionPaths
from photo_to_3d.models.common import PipelineStatus
from photo_to_3d.models.decomposition import ObjectDecomposition
from photo_to_3d.models.input import PipelineInput
from photo_to_3d.models.output import PipelineOutput, RenderArtifact


class StageContext(BaseModel):
    """Execution state passed sequentially through each pipeline stage."""

    input: PipelineInput
    config: AppConfig
    paths: SessionPaths
    decomposition: Optional[ObjectDecomposition] = None
    generated_code: Optional[str] = None
    renders: list[RenderArtifact] = Field(default_factory=list)
    model_path: Optional[Path] = None
    blend_path: Optional[Path] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    status: PipelineStatus = PipelineStatus.PROCESSING
    error_message: Optional[str] = None
    start_time: float = Field(default_factory=time.time)

    model_config = {"arbitrary_types_allowed": True}


class PipelineStage(ABC):
    """Abstract processing unit in the 3D generation lifecycle."""

    def __init__(self, name: Optional[str] = None) -> None:
        self.name = name or self.__class__.__name__

    @abstractmethod
    async def execute(self, context: StageContext) -> StageContext:
        """Executes stage logic and returns the updated context."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}: {self.name}>"


class BasePipeline:
    """Sequential orchestrator executing a series of pipeline stages."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        stages: Optional[list[PipelineStage]] = None,
    ) -> None:
        self.config = config or AppConfig()
        self.stages: list[PipelineStage] = stages or []

    def add_stage(self, stage: PipelineStage) -> "BasePipeline":
        """Appends a new processing stage to the pipeline."""
        self.stages.append(stage)
        return self

    async def run(self, input_data: PipelineInput) -> PipelineOutput:
        """Asynchronously executes the configured pipeline stages in order."""
        start_time = time.time()
        paths = self.config.create_session_paths(
            session_id=input_data.session_id,
            custom_output_dir=input_data.output_dir,
        )
        paths.ensure_directories()

        context = StageContext(
            input=input_data,
            config=self.config,
            paths=paths,
            start_time=start_time,
        )

        for stage in self.stages:
            try:
                context = await stage.execute(context)
                if context.status in {PipelineStatus.FAILED, PipelineStatus.REJECTED}:
                    break
            except Exception as exc:
                context.status = PipelineStatus.FAILED
                context.error_message = f"Error in stage '{stage.name}': {str(exc)}"
                break

        if context.status == PipelineStatus.PROCESSING:
            context.status = PipelineStatus.SUCCESS

        elapsed = time.time() - start_time

        return PipelineOutput(
            session_id=input_data.session_id,
            status=context.status,
            model_path=context.model_path,
            blend_path=context.blend_path,
            script_path=paths.script_file if paths.script_file.exists() else None,
            decomposition=context.decomposition,
            renders=context.renders,
            error_message=context.error_message,
            execution_time_seconds=round(elapsed, 3),
        )

    def run_sync(self, input_data: PipelineInput) -> PipelineOutput:
        """Synchronously executes the pipeline via an event loop."""
        return asyncio.run(self.run(input_data))
