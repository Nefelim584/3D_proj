import asyncio
import json

from PIL import Image

from photo_to_3d.agents.analyzer import VisionAnalyzerAgent
from photo_to_3d.config import AppConfig, StorageConfig
from photo_to_3d.gateway.factory import MockModelProvider
from photo_to_3d.models.input import ImageInput, PipelineInput
from photo_to_3d.models.scale import ScaleSource, resolve_scale
from photo_to_3d.pipeline.base import BasePipeline
from photo_to_3d.pipeline.stages.analyzer_stage import AnalyzerStage


def test_scale_resolution_prioritizes_user_reference():
    scale = resolve_scale(
        "furniture/table",
        width=1.0,
        depth=0.5,
        height=0.45,
        reference_dimension_m=0.75,
        reference_axis="height",
        focal_length_mm=50,
        subject_distance_m=2,
    )
    assert scale.source == ScaleSource.USER_PROVIDED
    assert scale.meters_per_unit == 0.75 / 0.45


def test_scale_resolution_uses_exif_when_no_user_reference():
    scale = resolve_scale(
        "unclassified/prop",
        width=1.0,
        depth=0.5,
        height=0.4,
        focal_length_mm=50,
        subject_distance_m=2,
    )
    assert scale.source == ScaleSource.EXIF_ESTIMATE
    assert scale.meters_per_unit == 1.44


def test_scale_resolution_labels_category_prior_and_unknown_fallback():
    prior = resolve_scale("furniture/table", width=1, depth=0.5, height=0.46875)
    unknown = resolve_scale("organic/prop", width=1, depth=0.5, height=0.4)
    assert prior.source == ScaleSource.CATEGORY_PRIOR
    assert prior.meters_per_unit == 1.6
    assert unknown.source == ScaleSource.PROPORTION_ONLY
    assert unknown.meters_per_unit is None


def test_manifest_carries_scale_source(tmp_path):
    image = tmp_path / "input.png"
    Image.new("RGB", (40, 40), "gray").save(image)
    response = json.dumps(
        {
            "category": "furniture/table",
            "description": "table",
            "bounding_box": {"width": 2, "depth": 1, "height": 0.9},
            "components": [
                {
                    "name": "top",
                    "shape": "box",
                    "dimensions": [2, 1, 0.1],
                    "position": [0, 0, 0.85],
                }
            ],
        }
    )
    agent = VisionAnalyzerAgent(provider=MockModelProvider(response_text=response))
    pipeline = BasePipeline(
        config=AppConfig(storage=StorageConfig(base_dir=tmp_path))
    ).add_stage(AnalyzerStage(agent=agent))
    output = asyncio.run(
        pipeline.run(
            PipelineInput(
                images=[ImageInput(path=image)],
                reference_dimension_m=0.75,
                output_dir=tmp_path / "session",
            )
        )
    )
    manifest = json.loads(output.manifest_path.read_text())
    assert manifest["scale_source"] == "user_provided"
    assert manifest["meters_per_unit"] == 0.75 / 0.45
