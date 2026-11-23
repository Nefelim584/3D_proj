"""Audit: production collaborators previously hidden by injected test doubles.

Catalogued default-construction branches:
- SandboxStage: creates BlenderRunner/SelfHealingSandbox
- CriticStage: creates critic/coder agents and a sandbox runner
- GatekeeperStage: creates provider-backed GatekeeperAgent
- AnalyzerStage: creates provider-backed VisionAnalyzerAgent
"""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from photo_to_3d.agents.analyzer_prompts import DecompositionGranularity
from photo_to_3d.agents.gatekeeper_protocol import (
    GatekeeperAssessment,
    ObjectSuitabilityResult,
)
from photo_to_3d.config import AppConfig
from photo_to_3d.models.common import ViewType
from photo_to_3d.models.decomposition import (
    BoundingBox,
    ComponentSpec,
    ObjectDecomposition,
)
from photo_to_3d.models.input import ImageInput, PipelineInput
from photo_to_3d.models.output import RenderArtifact
from photo_to_3d.pipeline.base import StageContext
from photo_to_3d.pipeline.stages.analyzer_stage import AnalyzerStage
from photo_to_3d.pipeline.stages.critic_stage import CriticStage
from photo_to_3d.pipeline.stages.gatekeeper_stage import GatekeeperStage


def make_context(tmp_path: Path) -> StageContext:
    image = tmp_path / "front.jpg"
    image.write_bytes(b"image")
    config = AppConfig(storage={"base_dir": tmp_path / "sessions"})
    paths = config.create_session_paths("default-construction")
    paths.ensure_directories()
    return StageContext(
        input=PipelineInput(images=[ImageInput(path=image, view_hint=ViewType.FRONT)]),
        config=config,
        paths=paths,
    )


def make_provider_double() -> MagicMock:
    """Stand-in for a BaseModelProvider, including its async close contract."""
    provider = MagicMock()
    provider.aclose = AsyncMock()
    return provider


def make_decomposition() -> ObjectDecomposition:
    return ObjectDecomposition(
        category="furniture/table",
        description="A simple table",
        bounding_box=BoundingBox(width=1.0, depth=0.6, height=0.75),
        components=[
            ComponentSpec(
                name="top",
                dimensions=(1.0, 0.6, 0.05),
                position=(0.0, 0.0, 0.725),
            )
        ],
    )


def test_gatekeeper_stage_default_construction(tmp_path, monkeypatch):
    context = make_context(tmp_path)
    provider = make_provider_double()
    factory = MagicMock(return_value=provider)
    monkeypatch.setattr(
        "photo_to_3d.pipeline.stages.gatekeeper_stage.ModelGatewayFactory.create",
        factory,
    )

    agent = MagicMock()
    agent.assess = AsyncMock(
        return_value=GatekeeperAssessment(
            passed=True,
            suitability=ObjectSuitabilityResult(
                is_supported=True,
                detected_category="furniture/table",
            ),
        )
    )
    agent_factory = MagicMock(return_value=agent)
    monkeypatch.setattr(
        "photo_to_3d.pipeline.stages.gatekeeper_stage.GatekeeperAgent",
        agent_factory,
    )

    asyncio.run(GatekeeperStage().execute(context))

    factory.assert_called_once_with(context.config.models)
    agent_factory.assert_called_once()
    provider.aclose.assert_awaited_once()


def test_analyzer_stage_default_construction(tmp_path, monkeypatch):
    context = make_context(tmp_path)
    contact_sheet = tmp_path / "contact-sheet.png"
    contact_sheet.write_bytes(b"contact")
    context.metadata["contact_sheet_path"] = str(contact_sheet)
    decomposition = make_decomposition()

    provider = make_provider_double()
    factory = MagicMock(return_value=provider)
    monkeypatch.setattr(
        "photo_to_3d.pipeline.stages.analyzer_stage.ModelGatewayFactory.create",
        factory,
    )

    agent = MagicMock()
    agent.analyze = AsyncMock(return_value=decomposition)
    agent_factory = MagicMock(return_value=agent)
    monkeypatch.setattr(
        "photo_to_3d.pipeline.stages.analyzer_stage.VisionAnalyzerAgent",
        agent_factory,
    )

    updated = asyncio.run(AnalyzerStage().execute(context))

    factory.assert_called_once_with(context.config.models)
    agent_factory.assert_called_once()
    assert agent_factory.call_args.kwargs["granularity"] == DecompositionGranularity.MACRO
    assert updated.decomposition == decomposition
    provider.aclose.assert_awaited_once()


def test_critic_stage_default_construction(tmp_path, monkeypatch):
    context = make_context(tmp_path)
    render = tmp_path / "render_front.png"
    render.write_bytes(b"render")
    context.renders = [
        RenderArtifact(
            view_name=ViewType.FRONT,
            path=render,
            width=512,
            height=512,
        )
    ]
    context.generated_code = "builder = SceneBuilder()"

    provider = make_provider_double()
    factory = MagicMock(return_value=provider)
    monkeypatch.setattr(
        "photo_to_3d.pipeline.stages.critic_stage.ModelGatewayFactory.create",
        factory,
    )

    critic_factory = MagicMock(return_value=MagicMock())
    monkeypatch.setattr(
        "photo_to_3d.pipeline.stages.critic_stage.VisualCriticAgent",
        critic_factory,
    )
    monkeypatch.setattr(
        "photo_to_3d.pipeline.stages.critic_stage.ViewPairer.pair_views",
        MagicMock(return_value=[]),
    )

    asyncio.run(CriticStage().execute(context))

    factory.assert_called_once_with(context.config.models)
    critic_factory.assert_called_once()
    provider.aclose.assert_awaited_once()
