"""Tests for the Photo-to-3D function-calling agent and its orchestrator DAG."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from PIL import Image

from photo_to_3d.config import AppConfig
from photo_to_3d.models.common import PipelineStatus, ViewType
from photo_to_3d.models.families import decomposition_from_family
from photo_to_3d.models.output import RenderArtifact
from photo_to_3d.pipeline.base import PipelineStage, StageContext
from shapeforge.orchestrator import Orchestrator, ReconstructionAgent, ReconstructionError
from shapeforge.types import ExecutionContext, PipelineBranch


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
        context.metadata["critic_evaluation"] = {"overall_score": 0.8, "needs_refinement": False}
        context.metadata["critic_score"] = 0.8
        context.metadata["silhouette_iou"] = 0.75
        context.metadata["refinement_applied"] = False
        return context


@pytest.fixture
def image_path(tmp_path: Path) -> Path:
    path = tmp_path / "input.png"
    Image.new("RGB", (16, 16), (120, 120, 120)).save(path)
    return path


@pytest.fixture
def execution_context(image_path: Path, tmp_path: Path) -> ExecutionContext:
    return ExecutionContext(
        session_id="session1",
        user_prompt="wooden table",
        branch=PipelineBranch.RECONSTRUCTION,
        variables={"image_paths": [str(image_path)], "output_dir": str(tmp_path / "out")},
    )


def make_agent(**overrides) -> ReconstructionAgent:
    stages = {
        "preprocessing": FakePreprocessing(),
        "gatekeeper": FakeGatekeeper(),
        "analyzer": FakeAnalyzer(),
        "coder": FakeCoder(),
        "sandbox": FakeSandbox(),
        "critic": FakeCritic(),
    }
    stages.update(overrides)
    return ReconstructionAgent(config=AppConfig(), **stages)


def test_reconstruction_agent_runs_all_stages(execution_context):
    agent = make_agent()

    async def scenario():
        gatekeeper = await agent.execute(
            "gatekeeper_analyze",
            {"image_paths": [str(execution_context.variables["image_paths"][0])]},
            execution_context,
        )
        assert gatekeeper["passed"] is True
        assert gatekeeper["contact_sheet_path"]

        analyzer = await agent.execute(
            "analyzer_decompose",
            {"image_paths": gatekeeper["image_paths"], "hint": "table"},
            execution_context,
        )
        assert analyzer["decomposition"]["family"]["type"] == "table"

        modeler = await agent.execute(
            "modeler_build_scene",
            {"decomposition": analyzer["decomposition"]},
            execution_context,
        )
        assert Path(modeler["model_path"]).is_file()
        assert Path(modeler["blend_path"]).is_file()
        assert len(modeler["renders"]) == 1

        critic = await agent.execute(
            "critic_critique",
            {
                "render_paths": modeler["renders"],
                "reference_paths": gatekeeper["image_paths"],
                "decomposition": analyzer["decomposition"],
            },
            execution_context,
        )
        assert critic["critic_score"] == 0.8
        assert critic["silhouette_iou"] == 0.75

    asyncio.run(scenario())


def test_gatekeeper_rejection_raises(execution_context):
    agent = make_agent(gatekeeper=FakeGatekeeper(passed=False))

    with pytest.raises(ReconstructionError, match="ERR_UNSUPPORTED_TYPE"):
        asyncio.run(
            agent.execute(
                "gatekeeper_analyze",
                {"image_paths": [str(execution_context.variables["image_paths"][0])]},
                execution_context,
            )
        )


def test_orchestrator_runs_reconstruction_dag(image_path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    orchestrator = Orchestrator()
    orchestrator.agents["reconstruction"] = make_agent()

    plan = orchestrator.create_plan(
        "wooden table",
        branch=PipelineBranch.RECONSTRUCTION,
        context={"image_paths": [str(image_path)], "output_dir": str(tmp_path / "out"), "enable_critic": True},
    )
    assert [step.function for step in plan.steps] == [
        "gatekeeper_analyze",
        "analyzer_decompose",
        "modeler_build_scene",
        "critic_critique",
    ]

    context = asyncio.run(orchestrator.execute_plan(plan))

    assert "failed_step" not in context.metadata
    assert len(context.artifacts) == 4
    assert all(step.status.value == "completed" for step in plan.steps)


def test_orchestrator_stops_after_gatekeeper_rejection(image_path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    orchestrator = Orchestrator()
    orchestrator.agents["reconstruction"] = make_agent(gatekeeper=FakeGatekeeper(passed=False))

    plan = orchestrator.create_plan(
        "organic subject",
        branch=PipelineBranch.RECONSTRUCTION,
        context={"image_paths": [str(image_path)], "output_dir": str(tmp_path / "out")},
    )
    context = asyncio.run(orchestrator.execute_plan(plan))

    assert context.metadata["failed_step"] == "Gatekeeper Analysis"
    assert plan.steps[0].status.value == "failed"
    assert all(step.status.value == "skipped" for step in plan.steps[1:])
