"""End-to-End integration tests for the full PhotoTo3DPipeline (MVP Phase 13)."""

import asyncio
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
import pytest
from PIL import Image

from photo_to_3d.agents.gatekeeper import GatekeeperAgent
from photo_to_3d.agents.gatekeeper_protocol import (
    GatekeeperAssessment,
    GatekeeperErrorCode,
    ObjectSuitabilityResult,
    ViewpointSufficiencyResult,
)
from photo_to_3d.agents.analyzer import VisionAnalyzerAgent
from photo_to_3d.blender.detector import BlenderDetector
from photo_to_3d.blender.protocol import BlenderJobInput, BlenderJobResult
from photo_to_3d.blender.runner import BlenderRunner
from photo_to_3d.config import AppConfig, BlenderConfig, StorageConfig
from photo_to_3d.gateway.factory import MockModelProvider
from photo_to_3d.models.common import PipelineStatus, PrimitiveShape, ViewType
from photo_to_3d.models.decomposition import (
    BoundingBox,
    ColorSpec,
    ComponentSpec,
    ObjectDecomposition,
)
from photo_to_3d.models.input import ImageInput, PipelineInput
from photo_to_3d.models.output import SessionManifest
from photo_to_3d.pipeline.base import PipelineStage, StageContext
from photo_to_3d.pipeline.orchestrator import PhotoTo3DPipeline
from photo_to_3d.pipeline.stages.analyzer_stage import AnalyzerStage
from photo_to_3d.pipeline.stages.coder_stage import CoderStage
from photo_to_3d.pipeline.stages.gatekeeper_stage import GatekeeperStage
from photo_to_3d.pipeline.stages.preprocessing_stage import PreprocessingStage
from photo_to_3d.pipeline.stages.sandbox_stage import SandboxStage
from photo_to_3d.sandbox.execution_sandbox import SelfHealingSandbox
from photo_to_3d.sandbox.repair_agent import RepairAgent


@pytest.fixture
def sample_images(tmp_path):
    """Creates a set of valid temporary input photos for testing."""
    in_dir = tmp_path / "raw_inputs"
    in_dir.mkdir(parents=True, exist_ok=True)

    img1_path = in_dir / "front.png"
    Image.new("RGB", (800, 600), color=(180, 100, 50)).save(img1_path)

    img2_path = in_dir / "side.png"
    Image.new("RGB", (800, 600), color=(150, 90, 40)).save(img2_path)

    return [
        ImageInput(path=img1_path, view_hint=ViewType.FRONT),
        ImageInput(path=img2_path, view_hint=ViewType.RIGHT),
    ]


@pytest.fixture
def sample_decomposition():
    """Returns a realistic furniture decomposition blueprint."""
    return ObjectDecomposition(
        category="furniture/table",
        description="Solid wooden coffee table",
        bounding_box=BoundingBox(width=1.0, depth=0.6, height=0.45),
        components=[
            ComponentSpec(
                name="tabletop",
                shape=PrimitiveShape.BOX,
                dimensions=(1.0, 0.6, 0.04),
                position=(0.0, 0.0, 0.43),
                color=ColorSpec(hex_color="#8B4513", roughness=0.3, metallic=0.0),
            ),
            ComponentSpec(
                name="leg_1",
                shape=PrimitiveShape.CYLINDER,
                dimensions=(0.04, 0.04, 0.41),
                position=(-0.45, -0.25, 0.205),
                color=ColorSpec(hex_color="#1A1A1A", roughness=0.7, metallic=0.2),
            ),
        ],
    )


def test_pipeline_orchestrator_initialization():
    """Verify default pipeline builds standard 5-stage chain in correct sequence."""
    pipeline = PhotoTo3DPipeline.create_default()
    assert len(pipeline.stages) == 5

    stage_classes = [s.__class__.__name__ for s in pipeline.stages]
    assert stage_classes == [
        "PreprocessingStage",
        "GatekeeperStage",
        "AnalyzerStage",
        "CoderStage",
        "SandboxStage",
    ]


def test_full_pipeline_e2e_happy_path(tmp_path, sample_images, sample_decomposition):
    """Verify complete end-to-end execution: photos -> manifest, GLB, renders, and logs."""
    session_dir = tmp_path / "session_happy"
    config = AppConfig(storage=StorageConfig(base_dir=tmp_path))

    pipeline_input = PipelineInput(
        session_id="happy_session_01",
        images=sample_images,
        object_prompt="wooden coffee table",
        output_dir=session_dir,
    )

    # 1. Gatekeeper mock: approve
    mock_gatekeeper = MagicMock(spec=GatekeeperAgent)
    mock_gatekeeper.assess = AsyncMock(
        return_value=GatekeeperAssessment(
            passed=True,
            suitability=ObjectSuitabilityResult(
                is_supported=True,
                detected_category="furniture/table",
            ),
            viewpoints=ViewpointSufficiencyResult(
                angles_sufficient=True,
                estimated_coverage_degrees=180.0,
            ),
            diagnostic_message="Clear multi-view furniture images with sufficient viewpoints.",
        )
    )

    # 2. Analyzer mock: return valid blueprint
    mock_analyzer = MagicMock(spec=VisionAnalyzerAgent)
    mock_analyzer.analyze = AsyncMock(return_value=sample_decomposition)

    # 3. Coder stage: deterministic compiler (no LLM required)
    coder_stage = CoderStage(use_llm=False)

    # 4. Sandbox runner mock: generate artifacts and return success
    mock_runner = MagicMock(spec=BlenderRunner)

    def fake_run(job: BlenderJobInput, timeout=None):
        if job.output_glb_path:
            job.output_glb_path.parent.mkdir(parents=True, exist_ok=True)
            job.output_glb_path.write_bytes(b"MOCK_GLB_BINARY")
        if job.output_blend_path:
            job.output_blend_path.parent.mkdir(parents=True, exist_ok=True)
            job.output_blend_path.write_text("MOCK_BLEND_SCENE")
        if job.render_output_dir:
            job.render_output_dir.mkdir(parents=True, exist_ok=True)
            front_p = job.render_output_dir / "render_front.png"
            Image.new("RGB", (256, 256), color=(200, 200, 200)).save(front_p)
            iso_p = job.render_output_dir / "render_isometric.png"
            Image.new("RGB", (256, 256), color=(180, 180, 180)).save(iso_p)

        return BlenderJobResult(
            success=True,
            exit_code=0,
            model_path=job.output_glb_path,
            blend_path=job.output_blend_path,
            renders=[
                job.render_output_dir / "render_front.png",
                job.render_output_dir / "render_isometric.png",
            ],
            duration_seconds=1.5,
        )

    mock_runner.run.side_effect = fake_run

    pipeline = PhotoTo3DPipeline(
        config=config,
        preprocessing_stage=PreprocessingStage(),
        gatekeeper_stage=GatekeeperStage(agent=mock_gatekeeper),
        analyzer_stage=AnalyzerStage(agent=mock_analyzer),
        coder_stage=coder_stage,
        sandbox_stage=SandboxStage(runner=mock_runner, max_retries=1),
    )

    output = asyncio.run(pipeline.run(pipeline_input))

    # Assert overall pipeline status
    assert output.is_success is True
    assert output.status == PipelineStatus.SUCCESS
    assert output.session_id == "happy_session_01"
    assert output.execution_time_seconds > 0.0

    # Assert artifact paths on disk
    assert output.model_path is not None and output.model_path.is_file()
    assert output.blend_path is not None and output.blend_path.is_file()
    assert output.script_path is not None and output.script_path.is_file()
    assert output.manifest_path is not None and output.manifest_path.is_file()

    # Assert renders captured
    assert len(output.renders) == 2
    view_names = {r.view_name for r in output.renders}
    assert ViewType.FRONT in view_names
    assert ViewType.ISOMETRIC in view_names

    # Assert intermediate contact sheet was created
    contact_sheet_path = Path(output.metadata["contact_sheet_path"])
    assert contact_sheet_path.is_file()

    # Assert decomposition artifact
    decomp_path = session_dir / "artifacts" / "decomposition.json"
    assert decomp_path.is_file()
    assert json.loads(decomp_path.read_text())["category"] == "furniture/table"

    # Assert session log created
    log_path = session_dir / "logs" / "pipeline.log"
    assert log_path.is_file()
    log_content = log_path.read_text()
    assert "PreprocessingStage" in log_content
    assert "GatekeeperStage" in log_content
    assert "AnalyzerStage" in log_content
    assert "CoderStage" in log_content
    assert "SandboxStage" in log_content

    # Validate session manifest JSON structure
    manifest_data = json.loads(output.manifest_path.read_text())
    assert manifest_data["status"] == "success"
    assert manifest_data["session_id"] == "happy_session_01"
    assert len(manifest_data["stages_executed"]) == 5
    assert "PreprocessingStage" in manifest_data["stage_timings"]
    assert "SandboxStage" in manifest_data["stage_timings"]
    assert manifest_data["artifacts"]["model_glb"] == str(output.model_path)


def test_pipeline_e2e_rejection_path(tmp_path, sample_images):
    """Verify Gatekeeper early-exit halts the pipeline and generates rejected manifest."""
    session_dir = tmp_path / "session_rejection"
    config = AppConfig(storage=StorageConfig(base_dir=tmp_path))

    pipeline_input = PipelineInput(
        session_id="reject_session_01",
        images=sample_images,
        output_dir=session_dir,
    )

    mock_gatekeeper = MagicMock(spec=GatekeeperAgent)
    mock_gatekeeper.assess = AsyncMock(
        return_value=GatekeeperAssessment(
            passed=False,
            suitability=ObjectSuitabilityResult(
                is_supported=False,
                detected_category="organic/human",
                is_organic=True,
                error_code=GatekeeperErrorCode.ERR_ORGANIC_SHAPE,
                reason="Detected human face or organic biological form.",
            ),
            primary_error_code=GatekeeperErrorCode.ERR_ORGANIC_SHAPE,
            diagnostic_message="Detected organic biological form (human/animal), which cannot be built via geometric DSL.",
        )
    )

    # Downstream stages should never be called
    mock_analyzer = MagicMock(spec=VisionAnalyzerAgent)
    mock_analyzer.analyze = AsyncMock()

    pipeline = PhotoTo3DPipeline(
        config=config,
        preprocessing_stage=PreprocessingStage(),
        gatekeeper_stage=GatekeeperStage(agent=mock_gatekeeper),
        analyzer_stage=AnalyzerStage(agent=mock_analyzer),
    )

    output = asyncio.run(pipeline.run(pipeline_input))

    assert output.is_success is False
    assert output.status == PipelineStatus.REJECTED
    assert output.model_path is None
    assert "ORGANIC_SHAPE" in (output.error_message or "")
    mock_analyzer.analyze.assert_not_called()

    # Manifest must still be written with status 'rejected'
    assert output.manifest_path is not None and output.manifest_path.is_file()
    manifest_data = json.loads(output.manifest_path.read_text())
    assert manifest_data["status"] == "rejected"
    assert "PreprocessingStage" in manifest_data["stages_executed"]
    assert "GatekeeperStage" in manifest_data["stages_executed"]
    assert "AnalyzerStage" not in manifest_data["stages_executed"]


def test_pipeline_e2e_self_healing_recovery(tmp_path, sample_images, sample_decomposition):
    """Verify sandbox self-healing fixes a failed script and continues pipeline successfully."""
    session_dir = tmp_path / "session_heal"
    config = AppConfig(storage=StorageConfig(base_dir=tmp_path))

    pipeline_input = PipelineInput(
        session_id="heal_session_01",
        images=sample_images,
        output_dir=session_dir,
    )

    mock_gatekeeper = MagicMock(spec=GatekeeperAgent)
    mock_gatekeeper.assess = AsyncMock(
        return_value=GatekeeperAssessment(
            passed=True,
            suitability=ObjectSuitabilityResult(
                is_supported=True,
                detected_category="furniture/chair",
            ),
            viewpoints=ViewpointSufficiencyResult(
                angles_sufficient=True,
            ),
        )
    )

    mock_analyzer = MagicMock(spec=VisionAnalyzerAgent)
    mock_analyzer.analyze = AsyncMock(return_value=sample_decomposition)

    call_count = 0
    mock_runner = MagicMock(spec=BlenderRunner)

    def healing_run(job: BlenderJobInput, timeout=None):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            # First attempt fails with runtime error
            return BlenderJobResult(
                success=False,
                exit_code=1,
                error_message="AttributeError: 'SceneBuilder' has no attribute 'bad_call'",
                error_category="runtime_exception",
                stdout="AttributeError: 'SceneBuilder' has no attribute 'bad_call'",
            )
        else:
            # Second attempt (after repair) succeeds
            if job.output_glb_path:
                job.output_glb_path.parent.mkdir(parents=True, exist_ok=True)
                job.output_glb_path.write_bytes(b"REPAIRED_GLB")
            return BlenderJobResult(
                success=True,
                exit_code=0,
                model_path=job.output_glb_path,
                renders=[],
            )

    mock_runner.run.side_effect = healing_run

    # Repair agent returning fixed code
    mock_repair = MagicMock(spec=RepairAgent)
    mock_repair.repair_code = AsyncMock(
        return_value="from photo_to_3d.dsl import SceneBuilder\nbuilder = SceneBuilder()\nbuilder.add_box('seat', (1, 1, 0.1))\n"
    )

    sandbox_stage = SandboxStage(
        runner=mock_runner,
        repair_agent=mock_repair,
        max_retries=2,
    )

    pipeline = PhotoTo3DPipeline(
        config=config,
        preprocessing_stage=PreprocessingStage(),
        gatekeeper_stage=GatekeeperStage(agent=mock_gatekeeper),
        analyzer_stage=AnalyzerStage(agent=mock_analyzer),
        coder_stage=CoderStage(use_llm=False),
        sandbox_stage=sandbox_stage,
    )

    output = asyncio.run(pipeline.run(pipeline_input))

    assert output.is_success is True
    assert output.status == PipelineStatus.SUCCESS
    assert output.model_path is not None and output.model_path.is_file()
    assert output.metadata["sandbox_attempts"] == 2
    mock_repair.repair_code.assert_called_once()


def test_pipeline_e2e_cancellation(tmp_path, sample_images):
    """Verify pipeline aborts cleanly and logs cancellation when cancelled."""
    session_dir = tmp_path / "session_cancel"
    config = AppConfig(storage=StorageConfig(base_dir=tmp_path))

    pipeline_input = PipelineInput(
        session_id="cancel_session_01",
        images=sample_images,
        output_dir=session_dir,
    )

    class AbortStage(PipelineStage):
        async def execute(self, context: StageContext) -> StageContext:
            raise asyncio.CancelledError()

    pipeline = PhotoTo3DPipeline(
        config=config,
        preprocessing_stage=PreprocessingStage(),
        gatekeeper_stage=AbortStage(name="AbortStage"),
    )

    output = asyncio.run(pipeline.run(pipeline_input))

    assert output.is_success is False
    assert output.status == PipelineStatus.CANCELLED
    assert "cancelled" in (output.error_message or "").lower()

    # Manifest records cancellation
    assert output.manifest_path is not None and output.manifest_path.is_file()
    manifest_data = json.loads(output.manifest_path.read_text())
    assert manifest_data["status"] == "cancelled"


def test_preprocessing_failure_handles_gracefully(tmp_path):
    """Verify corrupt images result in clean pipeline failure rather than unhandled exception."""
    corrupt_file = tmp_path / "bad.jpg"
    corrupt_file.write_text("NOT_VALID_IMAGE_BYTES")

    pipeline_input = PipelineInput(
        session_id="bad_img_session",
        images=[ImageInput(path=corrupt_file)],
        output_dir=tmp_path / "out_bad",
    )

    pipeline = PhotoTo3DPipeline.create_default()
    output = asyncio.run(pipeline.run(pipeline_input))

    assert output.is_success is False
    assert output.status == PipelineStatus.FAILED
    assert "preprocessing failed" in (output.error_message or "").lower()
    assert output.manifest_path is not None and output.manifest_path.is_file()


def test_pipeline_run_sync(tmp_path, sample_images, sample_decomposition):
    """Verify synchronous wrapper run_sync executes pipeline identically to async run."""
    mock_gatekeeper = MagicMock(spec=GatekeeperAgent)
    mock_gatekeeper.assess = AsyncMock(
        return_value=GatekeeperAssessment(
            passed=True,
            suitability=ObjectSuitabilityResult(
                is_supported=True,
                detected_category="furniture/table",
            ),
            viewpoints=ViewpointSufficiencyResult(
                angles_sufficient=True,
            ),
        )
    )
    mock_analyzer = MagicMock(spec=VisionAnalyzerAgent)
    mock_analyzer.analyze = AsyncMock(return_value=sample_decomposition)

    mock_runner = MagicMock(spec=BlenderRunner)

    def fake_run(job: BlenderJobInput, timeout=None):
        if job.output_glb_path:
            job.output_glb_path.parent.mkdir(parents=True, exist_ok=True)
            job.output_glb_path.write_bytes(b"SYNC_GLB")
        return BlenderJobResult(
            success=True,
            exit_code=0,
            model_path=job.output_glb_path,
        )

    mock_runner.run.side_effect = fake_run

    pipeline = PhotoTo3DPipeline(
        gatekeeper_stage=GatekeeperStage(agent=mock_gatekeeper),
        analyzer_stage=AnalyzerStage(agent=mock_analyzer),
        coder_stage=CoderStage(use_llm=False),
        sandbox_stage=SandboxStage(runner=mock_runner),
    )

    input_data = PipelineInput(
        session_id="sync_session",
        images=sample_images,
        output_dir=tmp_path / "sync_out",
    )

    output = pipeline.run_sync(input_data)
    assert output.is_success is True
    assert output.status == PipelineStatus.SUCCESS
    assert output.model_path is not None and output.model_path.is_file()


@pytest.mark.blender
@pytest.mark.skipif(
    os.environ.get("RUN_REAL_BLENDER") != "1",
    reason="Requires host GPU/Metal access outside terminal sandbox",
)
def test_pipeline_e2e_real_blender_execution(tmp_path, sample_images, sample_decomposition):
    """Integration test running real headless Blender to verify GLB export & renders."""
    blender_bin = BlenderDetector.find_executable()
    if not blender_bin or not blender_bin.is_file():
        pytest.skip("Blender executable not available on host system.")

    session_dir = tmp_path / "session_real_blender"
    config = AppConfig(
        blender=BlenderConfig(executable=blender_bin, timeout_seconds=60),
        storage=StorageConfig(base_dir=tmp_path),
    )

    mock_gatekeeper = MagicMock(spec=GatekeeperAgent)
    mock_gatekeeper.assess = AsyncMock(
        return_value=GatekeeperAssessment(
            passed=True,
            suitability=ObjectSuitabilityResult(
                is_supported=True,
                detected_category="furniture/table",
            ),
            viewpoints=ViewpointSufficiencyResult(
                angles_sufficient=True,
            ),
        )
    )

    mock_analyzer = MagicMock(spec=VisionAnalyzerAgent)
    mock_analyzer.analyze = AsyncMock(return_value=sample_decomposition)

    pipeline = PhotoTo3DPipeline(
        config=config,
        preprocessing_stage=PreprocessingStage(),
        gatekeeper_stage=GatekeeperStage(agent=mock_gatekeeper),
        analyzer_stage=AnalyzerStage(agent=mock_analyzer),
        coder_stage=CoderStage(use_llm=False),
        sandbox_stage=SandboxStage(
            runner=BlenderRunner(executable=blender_bin, default_timeout=60),
            max_retries=1,
        ),
    )

    pipeline_input = PipelineInput(
        session_id="real_blender_run",
        images=sample_images,
        output_dir=session_dir,
    )

    output = asyncio.run(pipeline.run(pipeline_input))

    assert output.is_success is True
    assert output.status == PipelineStatus.SUCCESS
    assert output.model_path is not None and output.model_path.is_file()
    assert output.model_path.stat().st_size > 0
    assert output.manifest_path is not None and output.manifest_path.is_file()

