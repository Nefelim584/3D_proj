"""Pipeline stage generating and saving the SceneBuilder Python script."""

from typing import Optional

from photo_to_3d.coding.ast_validator import CodeSecurityValidator
from photo_to_3d.coding.coder_agent import CoderAgent
from photo_to_3d.gateway.factory import ModelGatewayFactory
from photo_to_3d.models.common import PipelineStatus
from photo_to_3d.pipeline.base import PipelineStage, StageContext


class CoderStage(PipelineStage):
    """Pipeline stage translating ObjectDecomposition into a validated Python script."""

    def __init__(
        self,
        agent: Optional[CoderAgent] = None,
        use_llm: bool = True,
        name: str = "CoderStage",
    ) -> None:
        super().__init__(name=name)
        self.agent = agent
        self.use_llm = use_llm

    async def execute(self, context: StageContext) -> StageContext:
        if not context.decomposition:
            context.status = PipelineStatus.FAILED
            context.error_message = "CoderStage requires a valid ObjectDecomposition in context."
            return context

        agent = self.agent
        if not agent:
            provider = ModelGatewayFactory.create(context.config.models)
            agent = CoderAgent(
                provider=provider,
                coder_model=context.config.models.coder_model,
                use_llm=self.use_llm,
                timeout_seconds=context.config.models.timeout_seconds,
            )

        code_str, generator_type = await agent.generate_script(context.decomposition)

        # Validate security AST
        is_safe, violations = CodeSecurityValidator.validate(code_str)
        if not is_safe:
            context.status = PipelineStatus.FAILED
            context.error_message = f"Generated script failed security validation: {', '.join(violations)}"
            return context

        # Save script to session artifacts (artifacts/scene.py)
        context.paths.script_file.parent.mkdir(parents=True, exist_ok=True)
        context.paths.script_file.write_text(code_str, encoding="utf-8")

        context.generated_code = code_str
        context.metadata["script_generator"] = generator_type
        context.metadata["script_path"] = str(context.paths.script_file)

        return context
