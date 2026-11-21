"""Pipeline stage deconstructing input images into an ObjectDecomposition."""

from pathlib import Path
from typing import Optional

from photo_to_3d.agents.analyzer import DecompositionGranularity, VisionAnalyzerAgent
from photo_to_3d.gateway.factory import ModelGatewayFactory
from photo_to_3d.imaging.contact_sheet import ContactSheetBuilder
from photo_to_3d.models.decomposition import ObjectDecomposition
from photo_to_3d.pipeline.base import PipelineStage, StageContext


class AnalyzerStage(PipelineStage):
    """Pipeline processing stage decomposing input photographs into a 3D parametric blueprint."""

    def __init__(
        self,
        agent: Optional[VisionAnalyzerAgent] = None,
        granularity: DecompositionGranularity = DecompositionGranularity.MACRO,
        name: str = "AnalyzerStage",
    ) -> None:
        super().__init__(name=name)
        self.agent = agent
        self.granularity = granularity

    async def execute(self, context: StageContext) -> StageContext:
        agent = self.agent
        if not agent:
            provider = ModelGatewayFactory.create(context.config.models)
            agent = VisionAnalyzerAgent(
                provider=provider,
                vision_model=context.config.models.vision_model,
                granularity=self.granularity,
                timeout_seconds=context.config.models.timeout_seconds,
            )

        # 1. Locate or synthesize contact sheet grid
        contact_sheet_path = context.metadata.get("contact_sheet_path")
        if not contact_sheet_path or not Path(contact_sheet_path).is_file():
            # Build contact sheet automatically from input images
            raw_images = [img.path for img in context.input.images]
            out_sheet = context.paths.artifacts_dir / "contact_sheet.png"
            labels = [f"Angle {i + 1}: {img.view_hint.value}" for i, img in enumerate(context.input.images)]
            contact_sheet_path = ContactSheetBuilder.create_grid(
                images=raw_images,
                output_path=out_sheet,
                labels=labels,
                tile_size=(512, 512),
                columns=2,
            )
            context.metadata["contact_sheet_path"] = str(contact_sheet_path)
        else:
            contact_sheet_path = Path(contact_sheet_path)

        # 2. Locate primary frontal image
        primary_idx = context.metadata.get("primary_front_index", 0)
        if primary_idx < len(context.input.images):
            primary_path = context.input.images[primary_idx].path
        else:
            primary_path = context.input.images[0].path if context.input.images else None

        # 3. Perform Vision Decomposition
        decomposition = await agent.analyze(
            contact_sheet_path=contact_sheet_path,
            primary_image_path=primary_path,
            object_hint=context.input.object_prompt,
        )

        # 4. Save decomposition to session artifacts
        context.paths.decomposition_file.parent.mkdir(parents=True, exist_ok=True)
        context.paths.decomposition_file.write_text(
            decomposition.model_dump_json(indent=2), encoding="utf-8"
        )

        context.decomposition = decomposition
        context.metadata["decomposition"] = decomposition.model_dump()

        return context
