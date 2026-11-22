"""Pipeline stage performing image validation, EXIF correction, resolution normalization, and contact sheet generation."""

import time
from pathlib import Path
from typing import Optional

from photo_to_3d.imaging.contact_sheet import ContactSheetBuilder
from photo_to_3d.imaging.preprocessor import (
    ImageNormalizationConfig,
    ImagePreprocessor,
)
from photo_to_3d.imaging.silhouette import SilhouetteMetrics
from photo_to_3d.models.common import PipelineStatus
from photo_to_3d.pipeline.base import PipelineStage, StageContext


class PreprocessingStage(PipelineStage):
    """Normalizes input images, validates readability, and creates a unified contact sheet."""

    def __init__(
        self,
        config: Optional[ImageNormalizationConfig] = None,
        create_contact_sheet: bool = True,
        name: str = "PreprocessingStage",
    ) -> None:
        super().__init__(name=name)
        self.config = config or ImageNormalizationConfig()
        self.create_contact_sheet = create_contact_sheet

    async def execute(self, context: StageContext) -> StageContext:
        if not context.input.images:
            context.status = PipelineStatus.FAILED
            context.error_message = "No input images provided in pipeline input."
            return context

        start_t = time.time()
        context.paths.inputs_dir.mkdir(parents=True, exist_ok=True)
        context.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)

        try:
            # 1. Normalize batch of images
            normalized_list = ImagePreprocessor.process_batch(
                items=context.input.images,
                output_dir=context.paths.inputs_dir,
                config=self.config,
            )

            silhouette_dir = context.paths.artifacts_dir / "silhouettes"
            for normalized in normalized_list:
                source_for_mask = normalized.color_reference_path or normalized.normalized_path
                mask_path = silhouette_dir / f"{normalized.normalized_path.stem}_mask.png"
                normalized.silhouette_path = SilhouetteMetrics.segment(
                    source_for_mask, mask_path
                )

            context.metadata["normalized_images"] = [
                n.model_dump() for n in normalized_list
            ]
            context.metadata["image_count"] = len(normalized_list)

            # 2. Build contact sheet if requested
            if self.create_contact_sheet and normalized_list:
                sheet_dest = context.paths.artifacts_dir / "contact_sheet.png"
                labels = [
                    f"View {i + 1}: {n.view_hint.value if hasattr(n.view_hint, 'value') else str(n.view_hint)}"
                    for i, n in enumerate(normalized_list)
                ]
                paths = [n.normalized_path for n in normalized_list]
                cols = 2 if len(paths) <= 4 else 3
                sheet_path = ContactSheetBuilder.create_grid(
                    images=paths,
                    output_path=sheet_dest,
                    labels=labels,
                    tile_size=(512, 512),
                    columns=cols,
                )
                context.metadata["contact_sheet_path"] = str(sheet_path)

            elapsed = round(time.time() - start_t, 3)
            context.metadata["preprocessing"] = {
                "duration_seconds": elapsed,
                "processed_images": len(normalized_list),
                "reoriented_count": sum(1 for n in normalized_list if n.was_reoriented),
                "resized_count": sum(1 for n in normalized_list if n.was_resized),
            }

        except Exception as exc:
            context.status = PipelineStatus.FAILED
            context.error_message = f"Image preprocessing failed: {str(exc)}"

        return context
