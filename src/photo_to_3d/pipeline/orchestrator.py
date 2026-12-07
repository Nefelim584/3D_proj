"""Full-cycle Photo-to-3D orchestrator integrating all stages from photos to rendered 3D model."""


from photo_to_3d.config import AppConfig
from photo_to_3d.pipeline.base import BasePipeline, PipelineStage
from photo_to_3d.pipeline.stages.analyzer_stage import AnalyzerStage
from photo_to_3d.pipeline.stages.coder_stage import CoderStage
from photo_to_3d.pipeline.stages.critic_stage import CriticStage
from photo_to_3d.pipeline.stages.gatekeeper_stage import GatekeeperStage
from photo_to_3d.pipeline.stages.preprocessing_stage import PreprocessingStage
from photo_to_3d.pipeline.stages.sandbox_stage import SandboxStage


class PhotoTo3DPipeline(BasePipeline):
    """Full-cycle Photo-to-3D pipeline orchestrator.

    Kept as a compatibility/library path until Phase 9.2. The ``photo-to-3d build``
    CLI now runs :class:`photo_to_3d.pipeline.agent_pipeline.AgentReconstructionPipeline`,
    which executes the same stages through the ShapeForge Orchestrator.

    Executes the standard end-to-end workflow:
        Images -> Preprocessing -> Gatekeeper -> Vision Decomposition -> Code Generation
        -> Blender Sandbox & Render (-> Optional Visual Critic)
    """

    def __init__(
        self,
        config: AppConfig | None = None,
        stages: list[PipelineStage] | None = None,
        preprocessing_stage: PipelineStage | None = None,
        gatekeeper_stage: PipelineStage | None = None,
        analyzer_stage: PipelineStage | None = None,
        coder_stage: PipelineStage | None = None,
        sandbox_stage: PipelineStage | None = None,
        critic_stage: PipelineStage | None = None,
        enable_critic: bool = False,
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
            if enable_critic or critic_stage is not None:
                configured_stages.append(critic_stage or CriticStage())

        super().__init__(config=resolved_config, stages=configured_stages)

    @classmethod
    def create_default(
        cls, config: AppConfig | None = None, enable_critic: bool = False
    ) -> "PhotoTo3DPipeline":
        """Builds a standard Photo-to-3D pipeline instance."""
        return cls(config=config, enable_critic=enable_critic)

    @classmethod
    def create_with_critic(
        cls, config: AppConfig | None = None
    ) -> "PhotoTo3DPipeline":
        """Builds a Photo-to-3D pipeline instance with visual critic refinement enabled."""
        return cls(config=config, enable_critic=True)
