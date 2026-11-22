"""Unit tests for the Vision Geometry Analyzer Agent and object decomposition."""

import asyncio
import json
from pathlib import Path
import pytest
from PIL import Image

from photo_to_3d.agents.analyzer import DecompositionGranularity, VisionAnalyzerAgent
from photo_to_3d.agents.analyzer_prompts import build_analyzer_prompt
from photo_to_3d.config import AppConfig, StorageConfig
from photo_to_3d.gateway.factory import MockModelProvider
from photo_to_3d.models.common import PipelineStatus, PrimitiveShape, ViewType
from photo_to_3d.models.input import ImageInput, PipelineInput
from photo_to_3d.pipeline.base import BasePipeline, StageContext
from photo_to_3d.pipeline.stages.analyzer_stage import AnalyzerStage


class TestAnalyzerPrompts:
    def test_build_analyzer_prompt_macro(self):
        prompt = build_analyzer_prompt(granularity=DecompositionGranularity.MACRO)
        assert "4 to 10 major constructive solids" in prompt
        assert "UNIT SCALE" in prompt
        assert "MAXIMUM bounding box dimension is exactly 1.0" in prompt

    def test_build_analyzer_prompt_detailed(self):
        prompt = build_analyzer_prompt(granularity=DecompositionGranularity.DETAILED, user_hint="Oak desk")
        assert "secondary visible trim" in prompt
        assert "Oak desk" in prompt


class TestUnitScaleNormalization:
    def test_normalize_to_unit_scale(self):
        raw_data = {
            "bounding_box": {"width": 2.0, "depth": 1.0, "height": 0.8},
            "components": [
                {
                    "name": "top",
                    "shape": "box",
                    "dimensions": [2.0, 1.0, 0.1],
                    "position": [0.0, 0.0, 0.75],
                    "bevel_radius": 0.02,
                }
            ],
        }
        scaled = VisionAnalyzerAgent.normalize_to_unit_scale(raw_data)

        # Scale factor is 1.0 / 2.0 = 0.5
        bbox = scaled["bounding_box"]
        assert bbox["width"] == 1.0
        assert bbox["depth"] == 0.5
        assert bbox["height"] == 0.4

        comp = scaled["components"][0]
        assert comp["dimensions"] == [1.0, 0.5, 0.05]
        assert comp["position"] == [0.0, 0.0, 0.375]
        assert comp["bevel_radius"] == 0.01


class TestComponentSanitization:
    def test_sanitize_duplicate_names(self):
        raw_components = [
            {"name": "leg", "shape": "cylinder", "dimensions": [0.05, 0.05, 0.8]},
            {"name": "leg", "shape": "cylinder", "dimensions": [0.05, 0.05, 0.8]},
            {"name": "leg", "shape": "cylinder", "dimensions": [0.05, 0.05, 0.8]},
        ]
        sanitized = VisionAnalyzerAgent.sanitize_components(raw_components)

        names = [c.name for c in sanitized]
        assert names == ["leg", "leg_1", "leg_2"]
        assert sanitized[0].shape == PrimitiveShape.CYLINDER

    def test_sanitize_invalid_dimensions(self):
        raw_components = [
            {"name": "bad_part", "shape": "box", "dimensions": [-0.5, 0.0, 1.0]}
        ]
        sanitized = VisionAnalyzerAgent.sanitize_components(raw_components)
        assert all(d > 0 for d in sanitized[0].dimensions)


class TestVisionAnalyzerAgent:
    @pytest.fixture
    def sample_images(self, tmp_path):
        sheet = tmp_path / "sheet.png"
        front = tmp_path / "front.png"
        Image.new("RGB", (200, 200), color="white").save(sheet)
        Image.new("RGB", (200, 200), color="white").save(front)
        return sheet, front

    def test_analyzer_full_pipeline(self, sample_images):
        sheet, front = sample_images
        benchmark_response = json.dumps({
            "category": "furniture/table",
            "description": "Coffee table with top and 4 legs",
            "bounding_box": {"width": 1.2, "depth": 0.6, "height": 0.45},
            "estimated_symmetry": "mirror_x",
            "components": [
                {
                    "name": "tabletop",
                    "shape": "box",
                    "dimensions": [1.2, 0.6, 0.04],
                    "position": [0.0, 0.0, 0.43],
                    "rotation": [0.0, 0.0, 0.0],
                    "color": {"hex_color": "#8B4513", "roughness": 0.4, "metallic": 0.0},
                    "bevel_radius": 0.01,
                    "parent": None,
                },
                {
                    "name": "leg_front_left",
                    "shape": "cylinder",
                    "dimensions": [0.04, 0.04, 0.41],
                    "position": [-0.45, -0.25, 0.205],
                    "color": {"hex_color": "#1A1A1A", "roughness": 0.8, "metallic": 0.2},
                }
            ],
            "notes": ["Legs inset slightly from edge"]
        })

        mock_provider = MockModelProvider(response_text=benchmark_response)
        agent = VisionAnalyzerAgent(provider=mock_provider)

        decomp = asyncio.run(
            agent.analyze(
                contact_sheet_path=sheet,
                primary_image_path=front,
                object_hint="Wooden table",
            )
        )

        assert decomp.category == "furniture/table"
        # Verify unit scaling: max dimension was 1.2 -> scaled by 1/1.2 = 0.8333...
        assert decomp.bounding_box.width == 1.0
        assert decomp.bounding_box.depth == 0.5
        assert len(decomp.components) == 2
        assert decomp.components[0].name == "tabletop"
        assert decomp.components[0].color.hex_color == "#8B4513"
        assert decomp.components[1].shape == PrimitiveShape.CYLINDER


class TestAnalyzerStageIntegration:
    def test_analyzer_stage_execution(self, tmp_path):
        # Create 2 input images
        in_img1 = tmp_path / "cam_0.png"
        in_img2 = tmp_path / "cam_1.png"
        Image.new("RGB", (100, 100), color="blue").save(in_img1)
        Image.new("RGB", (100, 100), color="red").save(in_img2)

        benchmark_response = json.dumps({
            "category": "furniture/shelf",
            "description": "Two tier shelf",
            "bounding_box": {"width": 1.0, "depth": 0.4, "height": 0.8},
            "components": [
                {
                    "name": "shelf_top",
                    "shape": "box",
                    "dimensions": [1.0, 0.4, 0.02],
                    "position": [0, 0, 0.79],
                }
            ]
        })
        mock_provider = MockModelProvider(response_text=benchmark_response)
        agent = VisionAnalyzerAgent(provider=mock_provider)

        config = AppConfig(storage=StorageConfig(base_dir=tmp_path))
        pipeline = BasePipeline(config=config).add_stage(AnalyzerStage(agent=agent))

        inp = PipelineInput(
            images=[
                ImageInput(path=in_img1, view_hint=ViewType.FRONT),
                ImageInput(path=in_img2, view_hint=ViewType.RIGHT),
            ],
            output_dir=tmp_path / "session_run",
        )

        output = asyncio.run(pipeline.run(inp))
        assert output.status == PipelineStatus.FAILED
        assert "without producing a model" in (output.error_message or "")
        assert output.decomposition is not None
        assert output.decomposition.category == "furniture/shelf"
        assert (tmp_path / "session_run" / "artifacts" / "decomposition.json").is_file()
