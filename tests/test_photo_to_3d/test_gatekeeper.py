"""Unit tests for the two-stage Gatekeeper Agent and pipeline early-exit logic."""

import asyncio
import json
from pathlib import Path
import pytest

from photo_to_3d.agents.gatekeeper import GatekeeperAgent
from photo_to_3d.agents.gatekeeper_protocol import (
    GatekeeperErrorCode,
    ObjectSuitabilityResult,
    ViewpointSufficiencyResult,
)
from photo_to_3d.config import AppConfig, StorageConfig
from photo_to_3d.gateway.base import BaseModelProvider
from photo_to_3d.gateway.protocol import ModelRequest, ModelResponse
from photo_to_3d.models.common import PipelineStatus, ViewType
from photo_to_3d.models.input import ImageInput, PipelineInput
from photo_to_3d.pipeline.base import BasePipeline, PipelineStage, StageContext
from photo_to_3d.pipeline.stages.gatekeeper_stage import GatekeeperStage


class SequentialMockProvider(BaseModelProvider):
    """Mock provider returning a sequence of scripted JSON responses."""

    def __init__(self, responses: list[str]) -> None:
        super().__init__(name="SequentialMock")
        self.responses = list(responses)
        self.call_history: list[ModelRequest] = []

    async def generate(self, request: ModelRequest) -> ModelResponse:
        self.call_history.append(request)
        if not self.responses:
            raise RuntimeError("No more mock responses available in queue.")
        reply = self.responses.pop(0)
        return ModelResponse(content=reply, model=request.model)


class SentinelStage(PipelineStage):
    """Marker stage verifying whether pipeline proceeded past the gatekeeper."""

    async def execute(self, context: StageContext) -> StageContext:
        context.metadata["sentinel_executed"] = True
        return context


@pytest.fixture
def dummy_images(tmp_path):
    p1 = tmp_path / "img1.png"
    p2 = tmp_path / "img2.png"
    p1.touch()
    p2.touch()
    return [p1, p2]


class TestStage1Suitability:
    def test_suitability_pass_furniture(self, dummy_images):
        resp = json.dumps({
            "is_supported": True,
            "detected_category": "furniture/table",
            "is_organic": False,
            "approximation_allowed": True,
            "error_code": None,
            "reason": "Coffee table with straight legs and rectangular top"
        })
        provider = SequentialMockProvider([resp])
        agent = GatekeeperAgent(provider=provider)

        result = asyncio.run(agent.evaluate_suitability(dummy_images))
        assert result.is_supported is True
        assert result.detected_category == "furniture/table"
        assert result.error_code is None
        assert result.approximation_allowed is True

    def test_suitability_reject_organic_cat(self, dummy_images):
        resp = json.dumps({
            "is_supported": False,
            "detected_category": "organic/animal",
            "is_organic": True,
            "approximation_allowed": False,
            "error_code": "ERR_ORGANIC_SHAPE",
            "reason": "Living cat cannot be modeled with geometric solids"
        })
        provider = SequentialMockProvider([resp])
        agent = GatekeeperAgent(provider=provider)

        result = asyncio.run(agent.evaluate_suitability(dummy_images))
        assert result.is_supported is False
        assert result.is_organic is True
        assert result.error_code == GatekeeperErrorCode.ERR_ORGANIC_SHAPE

    def test_suitability_reject_human_face(self, dummy_images):
        resp = json.dumps({
            "is_supported": False,
            "detected_category": "organic/human_face",
            "is_organic": True,
            "error_code": "ERR_FACE_OR_BODY",
            "reason": "Human portrait"
        })
        provider = SequentialMockProvider([resp])
        agent = GatekeeperAgent(provider=provider)

        result = asyncio.run(agent.evaluate_suitability(dummy_images))
        assert result.is_supported is False
        assert result.error_code == GatekeeperErrorCode.ERR_FACE_OR_BODY


class TestStage2Viewpoints:
    def test_viewpoints_pass(self, dummy_images):
        resp = json.dumps({
            "angles_sufficient": True,
            "estimated_coverage_degrees": 270.0,
            "primary_front_index": 0,
            "missing_angles": [],
            "error_codes": [],
            "reason": "Front, side, and isometric angles provided"
        })
        provider = SequentialMockProvider([resp])
        agent = GatekeeperAgent(provider=provider)

        result = asyncio.run(agent.evaluate_viewpoints(dummy_images))
        assert result.angles_sufficient is True
        assert result.estimated_coverage_degrees == 270.0
        assert len(result.error_codes) == 0

    def test_viewpoints_reject_single_angle(self, dummy_images):
        resp = json.dumps({
            "angles_sufficient": False,
            "estimated_coverage_degrees": 45.0,
            "primary_front_index": 0,
            "missing_angles": ["back", "left", "right"],
            "error_codes": ["ERR_INSUFFICIENT_VIEWS", "NEED_SIDE_VIEW"],
            "reason": "Only a single front view provided"
        })
        provider = SequentialMockProvider([resp])
        agent = GatekeeperAgent(provider=provider)

        result = asyncio.run(agent.evaluate_viewpoints(dummy_images))
        assert result.angles_sufficient is False
        assert GatekeeperErrorCode.ERR_INSUFFICIENT_VIEWS in result.error_codes
        assert GatekeeperErrorCode.NEED_SIDE_VIEW in result.error_codes


class TestTwoStageGatekeeperFlow:
    def test_gatekeeper_skips_stage2_if_stage1_fails(self, dummy_images):
        # Only Stage 1 response queued; Stage 2 should never be called
        resp_stage1_fail = json.dumps({
            "is_supported": False,
            "detected_category": "organic/dog",
            "error_code": "ERR_ORGANIC_SHAPE",
            "reason": "Pet animal"
        })
        provider = SequentialMockProvider([resp_stage1_fail])
        agent = GatekeeperAgent(provider=provider)

        assessment = asyncio.run(agent.assess(dummy_images))
        assert assessment.passed is False
        assert assessment.viewpoints is None
        assert assessment.primary_error_code == GatekeeperErrorCode.ERR_ORGANIC_SHAPE
        assert len(provider.call_history) == 1  # Exactly 1 call made!

    def test_gatekeeper_runs_both_stages_on_pass(self, dummy_images):
        resp_stage1_pass = json.dumps({
            "is_supported": True,
            "detected_category": "electronics/monitor",
            "error_code": None,
        })
        resp_stage2_pass = json.dumps({
            "angles_sufficient": True,
            "estimated_coverage_degrees": 360.0,
            "error_codes": [],
        })
        provider = SequentialMockProvider([resp_stage1_pass, resp_stage2_pass])
        agent = GatekeeperAgent(provider=provider)

        assessment = asyncio.run(agent.assess(dummy_images))
        assert assessment.passed is True
        assert assessment.suitability.is_supported is True
        assert assessment.viewpoints is not None and assessment.viewpoints.angles_sufficient is True
        assert len(provider.call_history) == 2  # Exactly 2 calls made!

    def test_insufficient_views_are_advisory_after_suitability_passes(self, dummy_images):
        resp_stage1 = json.dumps({
            "is_supported": True,
            "detected_category": "furniture/table",
        })
        resp_stage2 = json.dumps({
            "angles_sufficient": False,
            "error_codes": ["ERR_INSUFFICIENT_VIEWS", "NEED_SIDE_VIEW"],
            "reason": "Only a frontal view was provided.",
        })
        provider = SequentialMockProvider([resp_stage1, resp_stage2])
        assessment = asyncio.run(GatekeeperAgent(provider=provider).assess(dummy_images))

        assert assessment.passed is True
        assert assessment.viewpoint_advisory is True
        assert any("side" in recommendation for recommendation in assessment.recommendations)

    def test_local_category_guard_rejects_obvious_organic_subject(self, dummy_images):
        response = json.dumps({
            "is_supported": True,
            "detected_category": "organic/dog",
            "is_organic": False,
        })
        assessment = asyncio.run(
            GatekeeperAgent(provider=SequentialMockProvider([response])).assess(dummy_images)
        )

        assert assessment.passed is False
        assert assessment.primary_error_code == GatekeeperErrorCode.ERR_ORGANIC_SHAPE


class TestPipelineGatekeeperStage:
    def test_pipeline_rejection_halts_gracefully(self, tmp_path):
        img_path = tmp_path / "photo.png"
        img_path.touch()

        # Mock agent that rejects
        resp_reject = json.dumps({
            "is_supported": False,
            "detected_category": "organic/face",
            "error_code": "ERR_FACE_OR_BODY",
            "reason": "Human face rejected"
        })
        provider = SequentialMockProvider([resp_reject])
        agent = GatekeeperAgent(provider=provider)

        pipeline = (
            BasePipeline(config=AppConfig(storage=StorageConfig(base_dir=tmp_path)))
            .add_stage(GatekeeperStage(agent=agent))
            .add_stage(SentinelStage())
        )

        pipeline_input = PipelineInput(
            images=[ImageInput(path=img_path, view_hint=ViewType.FRONT)],
            output_dir=tmp_path / "sess",
        )

        output = asyncio.run(pipeline.run(pipeline_input))
        assert output.status == PipelineStatus.REJECTED
        assert output.is_success is False
        assert "[ERR_FACE_OR_BODY]" in (output.error_message or "")

    def test_pipeline_approval_proceeds_to_next_stage(self, tmp_path):
        img_path = tmp_path / "table.png"
        img_path.touch()

        resp_s1 = json.dumps({"is_supported": True, "detected_category": "furniture/table"})
        resp_s2 = json.dumps({"angles_sufficient": True, "error_codes": []})
        provider = SequentialMockProvider([resp_s1, resp_s2])
        agent = GatekeeperAgent(provider=provider)

        pipeline = (
            BasePipeline(config=AppConfig(storage=StorageConfig(base_dir=tmp_path)))
            .add_stage(GatekeeperStage(agent=agent))
            .add_stage(SentinelStage())
        )

        pipeline_input = PipelineInput(
            images=[ImageInput(path=img_path, view_hint=ViewType.FRONT)],
            output_dir=tmp_path / "sess",
        )

        output = asyncio.run(pipeline.run(pipeline_input))
        assert output.status == PipelineStatus.FAILED
        assert output.is_success is False
        assert "without producing a model" in (output.error_message or "")
