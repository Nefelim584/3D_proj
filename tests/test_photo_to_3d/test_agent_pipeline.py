"""Tests for the Orchestrator-backed Photo-to-3D pipeline adapter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from photo_to_3d.config import AppConfig
from photo_to_3d.models.common import PipelineStatus, ViewType
from photo_to_3d.models.families import decomposition_from_family
from photo_to_3d.models.input import ImageInput, PipelineInput
from photo_to_3d.models.output import RenderArtifact
from photo_to_3d.pipeline.agent_pipeline import AgentReconstructionPipeline
from photo_to_3d.pipeline.base import PipelineStage, StageContext
from shapeforge.assets import AssetDatabase
from shapeforge.orchestrator import Orchestrator, ReconstructionAgent


class FakePreprocessing(PipelineStage):
    async def execute(self, context: StageContext) -> StageContext:
        sheet = context.paths.artifacts_dir / "contact_sheet.png"
        sheet.write_bytes(b"sheet")
        normalized = context.paths.inputs_dir / "normalized.png"
        normalized.write_bytes(b"normalized")
        context.metadata["normalized_images"] = [
            {"normalized_path": str(normalized), "color_reference_path": str(normalized)}
        ]
        context.metadata["contact_sheet_path"] = str(sheet)
        return context


class FakeGatekeeper(PipelineStage):
    def __init__(self, passed: bool = True) -> None:
        super().__init__(name="FakeGatekeeper")
        self.passed = passed

    async def execute(self, context: StageContext) -> StageContext:
        context.metadata["gatekeeper"] = {
            "passed": self.passed,
            "diagnostic_message": "ok" if self.passed else "rejected",
        }
        if not self.passed:
            context.status = PipelineStatus.REJECTED
            context.error_message = "[ERR_UNSUPPORTED_TYPE] rejected"
        return context


class FakeAnalyzer(PipelineStage):
    async def execute(self, context: StageContext) -> StageContext:
        context.decomposition = decomposition_from_family(
            "table",
            {"width": 1.2, "depth": 0.7, "height": 0.75},
            confidence=1.0,
        )
        context.paths.decomposition_file.write_text(
            context.decomposition.model_dump_json(indent=2), encoding="utf-8"
        )
        return context


class FakeCoder(PipelineStage):
    async def execute(self, context: StageContext) -> StageContext:
        context.generated_code = "# deterministic scene script\n"
        context.paths.script_file.write_text(context.generated_code, encoding="utf-8")
        return context


class FakeSandbox(PipelineStage):
    async def execute(self, context: StageContext) -> StageContext:
        context.model_path = context.paths.model_file
        context.model_path.write_bytes(b"glb")
        context.blend_path = context.paths.blend_file
        context.blend_path.write_bytes(b"blend")
        render_path = context.paths.renders_dir / "front.png"
        render_path.write_bytes(b"png")
        context.renders = [
            RenderArtifact(view_name=ViewType.FRONT, path=render_path, width=1, height=1)
        ]
        return context


class FakeCritic(PipelineStage):
    async def execute(self, context: StageContext) -> StageContext:
        context.metadata["critic_evaluation"] = {"overall_score": 0.8}
        context.metadata["critic_score"] = 0.8
        context.metadata["silhouette_iou"] = 0.75
        return context


def make_pipeline(tmp_path: Path, *, gatekeeper_passed: bool = True) -> AgentReconstructionPipeline:
    config = AppConfig()

    def factory() -> Orchestrator:
        orchestrator = Orchestrator(
            reconstruction_config=config,
            asset_database=AssetDatabase(),
        )
        orchestrator.agents["reconstruction"] = ReconstructionAgent(
            config=config,
            preprocessing=FakePreprocessing(),
            gatekeeper=FakeGatekeeper(passed=gatekeeper_passed),
            analyzer=FakeAnalyzer(),
            coder=FakeCoder(),
            sandbox=FakeSandbox(),
            critic=FakeCritic(),
        )
        return orchestrator

    return AgentReconstructionPipeline(
        config=config,
        enable_critic=True,
        orchestrator_factory=factory,
    )


@pytest.fixture
def image_path(tmp_path: Path) -> Path:
    path = tmp_path / "input.png"
    Image.new("RGB", (16, 16), (120, 120, 120)).save(path)
    return path


def test_agent_pipeline_writes_manifest_and_output(tmp_path: Path, image_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    output_dir = tmp_path / "out"
    input_data = PipelineInput(
        session_id="agent-session",
        images=[ImageInput(path=image_path)],
        object_prompt="wooden table",
        output_dir=output_dir,
    )

    output = make_pipeline(tmp_path).run_sync(input_data)

    assert output.status == PipelineStatus.SUCCESS
    assert output.model_path is not None and output.model_path.is_file()
    assert output.blend_path is not None and output.blend_path.is_file()
    assert output.script_path is not None and output.script_path.is_file()
    assert output.manifest_path is not None and output.manifest_path.is_file()
    assert output.decomposition is not None
    assert output.decomposition.family is not None
    assert output.decomposition.family.type == "table"
    assert len(output.renders) == 1
    assert output.silhouette_iou == 0.75

    manifest = json.loads(output.manifest_path.read_text(encoding="utf-8"))
    assert manifest["session_id"] == "agent-session"
    assert manifest["status"] == "success"
    assert manifest["stages_executed"]
    assert manifest["artifacts"]["model_glb"]
    assert manifest["artifacts"]["scene_blend"]
    assert manifest["artifacts"]["contact_sheet"]
    assert manifest["renders"]


def test_agent_pipeline_preserves_gatekeeper_rejection(
    tmp_path: Path, image_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    input_data = PipelineInput(
        session_id="rejected-session",
        images=[ImageInput(path=image_path)],
        output_dir=tmp_path / "out",
    )

    output = make_pipeline(tmp_path, gatekeeper_passed=False).run_sync(input_data)

    assert output.status == PipelineStatus.REJECTED
    assert output.error_message is not None
    assert "ERR_UNSUPPORTED_TYPE" in output.error_message
    assert output.manifest_path is not None
    manifest = json.loads(output.manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "rejected"
    assert manifest["stages_executed"] == ["Gatekeeper Analysis"]
