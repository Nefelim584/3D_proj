"""Pipeline stage running Gatekeeper screening before 3D generation."""

from pathlib import Path
from typing import Optional

from photo_to_3d.agents.gatekeeper import GatekeeperAgent
from photo_to_3d.gateway.factory import ModelGatewayFactory
from photo_to_3d.models.common import PipelineStatus
from photo_to_3d.pipeline.base import PipelineStage, StageContext


class GatekeeperStage(PipelineStage):
    """Pipeline processing stage evaluating object suitability and viewpoint sufficiency."""

    def __init__(
        self,
        agent: Optional[GatekeeperAgent] = None,
        name: str = "GatekeeperStage",
    ) -> None:
        super().__init__(name=name)
        self.agent = agent

    async def execute(self, context: StageContext) -> StageContext:
        agent = self.agent
        if not agent:
            # Instantiate provider from application configuration
            provider = ModelGatewayFactory.create(context.config.models)
            agent = GatekeeperAgent(
                provider=provider,
                vision_model=context.config.models.vision_model,
                timeout_seconds=context.config.models.timeout_seconds,
            )

        # Collect image paths (prefer preprocessed normalized images if available in context)
        norm_images = context.metadata.get("normalized_images")
        if norm_images:
            images = [Path(n["normalized_path"]) for n in norm_images]
        else:
            images = [img.path for img in context.input.images]

        assessment = await agent.assess(images)
        context.metadata["gatekeeper"] = assessment.model_dump()

        if not assessment.passed:
            code_str = (
                assessment.primary_error_code.value
                if assessment.primary_error_code
                else "REJECTED"
            )
            context.status = PipelineStatus.REJECTED
            context.error_message = f"[{code_str}] {assessment.diagnostic_message}"

        return context
