"""Pipeline stage generating and saving the SceneBuilder Python script."""

from photo_to_3d.coding.compiler import DecompositionCompiler
from photo_to_3d.models.common import PipelineStatus
from photo_to_3d.pipeline.base import PipelineStage, StageContext


class CoderStage(PipelineStage):
    """Pipeline stage translating ObjectDecomposition into a validated Python script."""

    def __init__(
        self,
        name: str = "CoderStage",
    ) -> None:
        super().__init__(name=name)

    async def execute(self, context: StageContext) -> StageContext:
        if not context.decomposition:
            context.status = PipelineStatus.FAILED
            context.error_message = "CoderStage requires a valid ObjectDecomposition in context."
            return context

        code_str = DecompositionCompiler.compile(context.decomposition)

        # Save script to session artifacts (artifacts/scene.py)
        context.paths.script_file.parent.mkdir(parents=True, exist_ok=True)
        context.paths.script_file.write_text(code_str, encoding="utf-8")

        context.generated_code = code_str
        context.metadata["script_generator"] = "deterministic_compiler"
        context.metadata["script_path"] = str(context.paths.script_file)

        return context
