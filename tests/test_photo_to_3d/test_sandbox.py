"""Tests for the deterministic Blender execution sandbox."""

import asyncio
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from photo_to_3d.blender.protocol import BlenderJobInput, BlenderJobResult
from photo_to_3d.blender.runner import BlenderRunner
from photo_to_3d.config import AppConfig, BlenderConfig, SessionPaths
from photo_to_3d.models.common import PipelineStatus, PrimitiveShape, RenderEngine, ViewType
from photo_to_3d.models.decomposition import (
    BoundingBox,
    ColorSpec,
    ComponentSpec,
    ObjectDecomposition,
)
from photo_to_3d.models.input import ImageInput, PipelineInput, RenderSettings
from photo_to_3d.pipeline.base import StageContext
from photo_to_3d.pipeline.stages.sandbox_stage import SandboxStage
from photo_to_3d.sandbox.execution_sandbox import SelfHealingSandbox


@pytest.fixture
def sample_decomposition():
    return ObjectDecomposition(
        category="furniture/chair",
        description="A minimal wooden chair",
        bounding_box=BoundingBox(width=0.5, depth=0.5, height=0.9),
        components=[
            ComponentSpec(
                name="seat",
                shape=PrimitiveShape.BOX,
                dimensions=(0.45, 0.45, 0.05),
                position=(0.0, 0.0, 0.45),
                color=ColorSpec(hex_color="#964B00", roughness=0.4),
            )
        ],
    )


@pytest.fixture
def session_env(tmp_path):
    session_dir = tmp_path / "test_session"
    paths = SessionPaths(
        session_id="test_session_123",
        session_dir=session_dir,
        inputs_dir=session_dir / "inputs",
        artifacts_dir=session_dir / "artifacts",
        renders_dir=session_dir / "renders",
        model_file=session_dir / "model.glb",
        blend_file=session_dir / "scene.blend",
        script_file=session_dir / "artifacts" / "scene.py",
        decomposition_file=session_dir / "artifacts" / "decomposition.json",
    )
    paths.ensure_directories()
    return paths


def test_sandbox_immediate_success(session_env, sample_decomposition):
    mock_runner = MagicMock(spec=BlenderRunner)

    def fake_run(job: BlenderJobInput, timeout=None):
        assert job.render_settings.engine == RenderEngine.CYCLES
        assert job.render_settings.resolution == (800, 600)
        job.output_glb_path.parent.mkdir(parents=True, exist_ok=True)
        job.output_glb_path.write_bytes(b"GLB_BINARY_DATA")
        job.output_blend_path.parent.mkdir(parents=True, exist_ok=True)
        job.output_blend_path.write_text("BLEND_DATA")
        job.render_output_dir.mkdir(parents=True, exist_ok=True)
        render = job.render_output_dir / "render_front.png"
        render.write_bytes(b"PNG_DATA")
        return BlenderJobResult(
            success=True,
            exit_code=0,
            model_path=job.output_glb_path,
            blend_path=job.output_blend_path,
            renders=[render],
            duration_seconds=1.2,
        )

    mock_runner.run.side_effect = fake_run
    sandbox = SelfHealingSandbox(runner=mock_runner, cleanup_on_success=False)
    result = asyncio.run(
        sandbox.execute(
            session_id=session_env.session_id,
            session_dir=session_env.session_dir,
            initial_code="builder = SceneBuilder()",
            decomposition=sample_decomposition,
            final_model_dest=session_env.model_file,
            final_blend_dest=session_env.blend_file,
            final_renders_dest=session_env.renders_dir,
            final_script_dest=session_env.script_file,
            render_settings=RenderSettings(resolution=(800, 600), engine=RenderEngine.CYCLES),
        )
    )

    assert result.success is True
    assert len(result.attempts) == 1
    assert result.final_attempt.strategy == "deterministic"
    assert session_env.model_file.is_file()
    assert session_env.blend_file.is_file()
    assert (session_env.renders_dir / "render_front.png").is_file()


def test_sandbox_does_not_retry_identical_failure(session_env, sample_decomposition):
    mock_runner = MagicMock(spec=BlenderRunner)
    mock_runner.run.return_value = BlenderJobResult(
        success=False,
        exit_code=1,
        error_message="deterministic failure",
    )
    sandbox = SelfHealingSandbox(runner=mock_runner)

    result = asyncio.run(
        sandbox.execute(
            session_id=session_env.session_id,
            session_dir=session_env.session_dir,
            initial_code="broken",
            decomposition=sample_decomposition,
        )
    )

    assert result.success is False
    assert len(result.attempts) == 1
    mock_runner.run.assert_called_once()


def test_sandbox_cleanup_on_success(session_env, sample_decomposition):
    mock_runner = MagicMock(spec=BlenderRunner)

    def fake_run(job: BlenderJobInput, timeout=None):
        job.output_glb_path.parent.mkdir(parents=True, exist_ok=True)
        job.output_glb_path.write_bytes(b"GLB")
        return BlenderJobResult(success=True, exit_code=0, model_path=job.output_glb_path)

    mock_runner.run.side_effect = fake_run
    result = asyncio.run(
        SelfHealingSandbox(runner=mock_runner, cleanup_on_success=True).execute(
            session_id=session_env.session_id,
            session_dir=session_env.session_dir,
            initial_code="scene",
            decomposition=sample_decomposition,
        )
    )
    assert result.success is True
    assert not (session_env.session_dir / "scratch").exists()


def test_sandbox_stage_fails_fast_when_blender_is_unresolved(
    tmp_path, sample_decomposition, monkeypatch
):
    image = tmp_path / "input.png"
    image.touch()
    config = AppConfig(
        blender=BlenderConfig(executable="/definitely/missing/blender"),
    )
    monkeypatch.setattr(BlenderConfig, "resolve_executable", lambda self: None)
    paths = config.create_session_paths("session", tmp_path / "session")
    paths.ensure_directories()
    context = StageContext(
        input=PipelineInput(
            images=[ImageInput(path=image, view_hint=ViewType.FRONT)],
            output_dir=tmp_path / "session",
        ),
        config=config,
        paths=paths,
        decomposition=sample_decomposition,
        generated_code="scene",
    )
    result = asyncio.run(SandboxStage().execute(context))
    assert result.status == PipelineStatus.FAILED
    assert "could not be resolved" in (result.error_message or "").lower()
