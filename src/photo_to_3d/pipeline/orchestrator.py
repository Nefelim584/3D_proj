"""Full-cycle Photo-to-3D orchestrator integrating all stages from photos to rendered 3D model."""

from typing import Optional

from photo_to_3d.config import AppConfig
from photo_to_3d.pipeline.base import BasePipeline, PipelineStage
from photo_to_3d.pipeline.stages.analyzer_stage import AnalyzerStage
from photo_to_3d.pipeline.stages.coder_stage import CoderStage
from photo_to_3d.pipeline.stages.gatekeeper_stage import GatekeeperStage
from photo_to_3d.pipeline.stages.preprocessing_stage import PreprocessingStage
from photo_to_3d.pipeline.stages.sandbox_stage import SandboxStage


class PhotoTo3DPipeline(BasePipeline):
    """Full-cycle Photo-to-3D pipeline orchestrator.

    Executes the standard end-to-end workflow:
        Images -> Preprocessing -> Gatekeeper -> Vision Decomposition -> Code Generation -> Blender Sandbox & Render
    """

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        stages: Optional[list[PipelineStage]] = None,
        preprocessing_stage: Optional[PipelineStage] = None,
        gatekeeper_stage: Optional[PipelineStage] = None,
        analyzer_stage: Optional[PipelineStage] = None,
        coder_stage: Optional[PipelineStage] = None,
        sandbox_stage: Optional[PipelineStage] = None,
    ) -> None:
        resolved_config = config or AppConfig()

        if stages is not None:
            configured_stages = stages
        else:
            configured_stages = [
                preprocessing_stage or PreprocessingStage(),
                gatekeeper_stage or GatekeeperStage(),
                analyzer_stage or AnalyzerStage(),
                coder_stage or CoderStage(),
                sandbox_stage or SandboxStage(),
            ]

        super().__init__(config=resolved_config, stages=configured_stages)

    @classmethod
    def create_default(cls, config: Optional[AppConfig] = None) -> "PhotoTo3DPipeline":
        """Builds a standard Photo-to-3D pipeline instance."""
        return cls(config=config)
