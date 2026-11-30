"""End-to-end Photo-to-3D reconstruction through the function-calling agent.

The vision model is scripted; preprocessing, deterministic compilation, and
Blender execution are real. Skipped when Blender is not installed.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from PIL import Image

from photo_to_3d.agents.analyzer import VisionAnalyzerAgent
from photo_to_3d.agents.gatekeeper import GatekeeperAgent
from photo_to_3d.config import AppConfig, BlenderConfig
from photo_to_3d.gateway.base import BaseModelProvider
from photo_to_3d.gateway.protocol import ModelRequest, ModelResponse
from photo_to_3d.pipeline.stages.analyzer_stage import AnalyzerStage
from photo_to_3d.pipeline.stages.coder_stage import CoderStage
from photo_to_3d.pipeline.stages.gatekeeper_stage import GatekeeperStage
from photo_to_3d.pipeline.stages.preprocessing_stage import PreprocessingStage
from photo_to_3d.pipeline.stages.sandbox_stage import SandboxStage
from shapeforge.cli import find_blender
from shapeforge.orchestrator import ReconstructionAgent
from shapeforge.types import ExecutionContext, PipelineBranch

BLENDER: str | None
try:
    BLENDER = find_blender()
except SystemExit:
    BLENDER = None

pytestmark = [
    pytest.mark.blender,
    pytest.mark.skipif(BLENDER is None, reason="Blender not installed"),
]


class SequenceProvider(BaseModelProvider):
    """Returns scripted vision responses in call order."""

    def __init__(self, responses: list[str]) -> None:
        super().__init__(name="Sequence")
        self.responses = list(responses)
        self.calls = 0

    async def generate(self, request: ModelRequest) -> ModelResponse:
        self.calls += 1
        if not self.responses:
            raise RuntimeError("No scripted response left")
        return ModelResponse(content=self.responses.pop(0), model=request.model)


def test_reconstruction_agent_builds_a_table_end_to_end(tmp_path: Path):
    assert BLENDER is not None
    image_path = tmp_path / "table.png"
    Image.new("RGB", (128, 128), (120, 100, 80)).save(image_path)

    provider = SequenceProvider([
        json.dumps({
            "is_supported": True,
            "detected_category": "furniture/table",
            "is_organic": False,
            "approximation_allowed": True,
            "error_code": None,
            "reason": "rectangular table",
        }),
        json.dumps({
            "angles_sufficient": True,
            "estimated_coverage_degrees": 360,
            "primary_front_index": 0,
            "missing_angles": [],
            "error_codes": [],
            "reason": "good coverage",
        }),
        json.dumps({"family": "table", "confidence": 1.0}),
        json.dumps({"width": 1.2, "depth": 0.7, "height": 0.75}),
    ])

    config = AppConfig(blender=BlenderConfig(executable=Path(BLENDER)))
    agent = ReconstructionAgent(
        config=config,
        preprocessing=PreprocessingStage(),
        gatekeeper=GatekeeperStage(agent=GatekeeperAgent(provider=provider)),
        analyzer=AnalyzerStage(agent=VisionAnalyzerAgent(provider=provider)),
        coder=CoderStage(),
        sandbox=SandboxStage(),
    )
    context = ExecutionContext(
        session_id="reconstruction-e2e",
        user_prompt="wooden table",
        branch=PipelineBranch.RECONSTRUCTION,
        variables={"image_paths": [str(image_path)], "output_dir": str(tmp_path / "out")},
    )

    async def scenario():
        gatekeeper = await agent.execute(
            "gatekeeper_analyze",
            {"image_paths": context.variables["image_paths"]},
            context,
        )
        assert gatekeeper["passed"] is True
        assert Path(gatekeeper["contact_sheet_path"]).is_file()

        analyzer = await agent.execute(
            "analyzer_decompose",
            {"image_paths": gatekeeper["image_paths"], "hint": "table"},
            context,
        )
        assert analyzer["decomposition"]["family"]["type"] == "table"

        modeler = await agent.execute(
            "modeler_build_scene",
            {"decomposition": analyzer["decomposition"]},
            context,
        )
        assert modeler["model_path"] is not None
        assert Path(modeler["model_path"]).is_file()
        assert Path(modeler["blend_path"]).is_file()
        assert modeler["renders"]
        assert all(Path(path).is_file() for path in modeler["renders"])

    asyncio.run(scenario())
    assert provider.calls == 4
