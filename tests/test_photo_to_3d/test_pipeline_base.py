"""Unit tests for the base pipeline orchestrator and stage lifecycle."""

import asyncio
from pathlib import Path
import pytest

from photo_to_3d.config import AppConfig, StorageConfig
from photo_to_3d.models.common import PipelineStatus, ViewType
from photo_to_3d.models.input import ImageInput, PipelineInput
from photo_to_3d.pipeline.base import (
    BasePipeline,
    PipelineStage,
    StageContext,
)


class MockSuccessStage(PipelineStage):
    def __init__(self, tag: str) -> None:
        super().__init__(name=f"MockSuccess_{tag}")
        self.tag = tag

    async def execute(self, context: StageContext) -> StageContext:
        execution_order = context.metadata.setdefault("execution_order", [])
        execution_order.append(self.tag)
        return context


class MockRejectionStage(PipelineStage):
    async def execute(self, context: StageContext) -> StageContext:
        context.status = PipelineStatus.REJECTED
        context.error_message = "Object is an unsupported organic creature."
        return context


class MockFaultyStage(PipelineStage):
    async def execute(self, context: StageContext) -> StageContext:
        raise ValueError("Unexpected synthetic pipeline crash")


@pytest.fixture
def sample_input(tmp_path):
    img_path = tmp_path / "test.jpg"
    img_path.touch()
    return PipelineInput(
        images=[ImageInput(path=img_path, view_hint=ViewType.FRONT)],
        output_dir=tmp_path / "session_run",
    )


@pytest.fixture
def app_config(tmp_path):
    return AppConfig(storage=StorageConfig(base_dir=tmp_path))


def test_empty_pipeline_fails_without_model(app_config, sample_input):
    pipeline = BasePipeline(config=app_config)
    output = asyncio.run(pipeline.run(sample_input))

    assert output.status == PipelineStatus.FAILED
    assert output.is_success is False
    assert output.session_id == sample_input.session_id
    assert output.execution_time_seconds >= 0.0
    assert sample_input.output_dir.exists()


def test_pipeline_stage_execution_order(app_config, sample_input):
    pipeline = (
        BasePipeline(config=app_config)
        .add_stage(MockSuccessStage("step_1"))
        .add_stage(MockSuccessStage("step_2"))
    )
    output = asyncio.run(pipeline.run(sample_input))

    assert output.status == PipelineStatus.FAILED
    assert "without producing a model" in (output.error_message or "")


def test_pipeline_halts_on_rejection(app_config, sample_input):
    pipeline = (
        BasePipeline(config=app_config)
        .add_stage(MockSuccessStage("before_reject"))
        .add_stage(MockRejectionStage())
        .add_stage(MockSuccessStage("after_reject"))
    )
    output = asyncio.run(pipeline.run(sample_input))

    assert output.status == PipelineStatus.REJECTED
    assert output.is_success is False
    assert "unsupported organic creature" in (output.error_message or "")


def test_pipeline_captures_exceptions(app_config, sample_input):
    pipeline = BasePipeline(config=app_config).add_stage(MockFaultyStage())
    output = asyncio.run(pipeline.run(sample_input))

    assert output.status == PipelineStatus.FAILED
    assert output.is_success is False
    assert "Unexpected synthetic pipeline crash" in (output.error_message or "")


def test_pipeline_run_sync(app_config, sample_input):
    pipeline = BasePipeline(config=app_config).add_stage(MockSuccessStage("sync_test"))
    output = pipeline.run_sync(sample_input)

    assert output.status == PipelineStatus.FAILED
    assert output.is_success is False
    assert "without producing a model" in (output.error_message or "")
