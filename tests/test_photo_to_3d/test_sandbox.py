"""Unit and integration tests for Code Execution Sandbox and Self-Healing Runtime."""

import asyncio
from pathlib import Path
from unittest.mock import MagicMock
import pytest

from photo_to_3d.blender.protocol import BlenderJobInput, BlenderJobResult
from photo_to_3d.blender.runner import BlenderRunner
from photo_to_3d.config import AppConfig, BlenderConfig, SessionPaths
from photo_to_3d.gateway.factory import MockModelProvider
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
from photo_to_3d.sandbox.repair_agent import RepairAgent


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


def test_repair_agent_prompt_and_generation():
    """Verify RepairAgent requests LLM fix and validates AST security."""
    fixed_code_snippet = """```python
from photo_to_3d.dsl import SceneBuilder

def build_scene():
    builder = SceneBuilder(scene_name="Repaired")
    builder.add_box("seat", (0.5, 0.5, 0.1))
    return builder
```"""
    provider = MockModelProvider(response_text=fixed_code_snippet)
    agent = RepairAgent(provider=provider, coder_model="qwen2.5-coder:7b")

    async def run_test():
        return await agent.repair_code(
            faulty_code="builder.add_cube('seat', (0.5, 0.5, 0.1))",
            error_traceback="AttributeError: 'SceneBuilder' object has no attribute 'add_cube'",
        )

    fixed = asyncio.run(run_test())

    assert fixed is not None
    assert "add_box" in fixed
    assert "__main__" in fixed


def test_repair_agent_blocks_malicious_code():
    """Verify RepairAgent rejects unsafe code with os/sys calls."""
    unsafe_snippet = """```python
import os
os.system("rm -rf /")
```"""
    provider = MockModelProvider(response_text=unsafe_snippet)
    agent = RepairAgent(provider=provider)

    async def run_test():
        return await agent.repair_code(
            faulty_code="print('broken')",
            error_traceback="NameError",
        )

    fixed = asyncio.run(run_test())
    assert fixed is None


def test_sandbox_immediate_success(session_env, sample_decomposition):
    """Verify immediate success on Attempt 1 publishes artifacts and preserves scratch folder."""
    mock_runner = MagicMock(spec=BlenderRunner)

    def fake_run(job: BlenderJobInput, timeout=None):
        assert job.render_settings.engine == RenderEngine.CYCLES
        assert job.render_settings.resolution == (800, 600)
        if job.output_glb_path:
            job.output_glb_path.parent.mkdir(parents=True, exist_ok=True)
            job.output_glb_path.write_bytes(b"GLB_BINARY_DATA")
        if job.output_blend_path:
            job.output_blend_path.parent.mkdir(parents=True, exist_ok=True)
            job.output_blend_path.write_text("BLEND_DATA")
        if job.render_output_dir:
            job.render_output_dir.mkdir(parents=True, exist_ok=True)
            (job.render_output_dir / "render_front.png").write_bytes(b"PNG_DATA")

        return BlenderJobResult(
            success=True,
            exit_code=0,
            model_path=job.output_glb_path,
            blend_path=job.output_blend_path,
            renders=[job.render_output_dir / "render_front.png"] if job.render_output_dir else [],
            duration_seconds=1.2,
        )

    mock_runner.run.side_effect = fake_run

    sandbox = SelfHealingSandbox(runner=mock_runner, max_retries=2, cleanup_on_success=False)

    async def run_test():
        return await sandbox.execute(
            session_id=session_env.session_id,
            session_dir=session_env.session_dir,
            initial_code="builder = SceneBuilder()",
            decomposition=sample_decomposition,
            final_model_dest=session_env.model_file,
            final_blend_dest=session_env.blend_file,
            final_renders_dest=session_env.renders_dir,
            final_script_dest=session_env.script_file,
            render_settings=RenderSettings(
                resolution=(800, 600),
                engine=RenderEngine.CYCLES,
            ),
        )

    result = asyncio.run(run_test())

    assert result.success is True
    assert len(result.attempts) == 1
    assert result.final_attempt.attempt_number == 1
    assert result.final_attempt.strategy == "initial"

    # Verify artifacts moved to final session destinations
    assert session_env.model_file.is_file()
    assert session_env.blend_file.is_file()
    assert session_env.blend_file.stat().st_size > 0
    assert (session_env.renders_dir / "render_front.png").is_file()
    assert session_env.script_file.is_file()

    # Verify dedicated scratch directory exists
    scratch_1 = session_env.session_dir / "scratch" / "attempt_1"
    assert scratch_1.is_dir()
    assert (scratch_1 / "scene.py").is_file()
    assert (scratch_1 / "execution.log").is_file()


def test_sandbox_tier1_repair_recovery(session_env, sample_decomposition):
    """Verify failure on Attempt 1 triggers RepairAgent, which succeeds on Attempt 2."""
    call_count = 0

    def fake_run(job: BlenderJobInput, timeout=None):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return BlenderJobResult(
                success=False,
                exit_code=1,
                stderr="Traceback (most recent call last):\n  File 'scene.py', line 5\nAttributeError: 'SceneBuilder' object has no attribute 'add_cube'\n",
                error_message="AttributeError: 'SceneBuilder' object has no attribute 'add_cube'",
            )
        else:
            if job.output_glb_path:
                job.output_glb_path.parent.mkdir(parents=True, exist_ok=True)
                job.output_glb_path.write_bytes(b"GLB_SUCCESS")
            return BlenderJobResult(
                success=True,
                exit_code=0,
                model_path=job.output_glb_path,
                duration_seconds=0.8,
            )

    mock_runner = MagicMock(spec=BlenderRunner)
    mock_runner.run.side_effect = fake_run

    repaired_code_snippet = """```python
from photo_to_3d.dsl import SceneBuilder
builder = SceneBuilder()
builder.add_box("repaired_cube", (1, 1, 1))
```"""
    provider = MockModelProvider(response_text=repaired_code_snippet)
    repair_agent = RepairAgent(provider=provider)

    sandbox = SelfHealingSandbox(
        runner=mock_runner,
        repair_agent=repair_agent,
        max_retries=2,
    )

    async def run_test():
        return await sandbox.execute(
            session_id=session_env.session_id,
            session_dir=session_env.session_dir,
            initial_code="builder.add_cube()",
            decomposition=sample_decomposition,
            final_model_dest=session_env.model_file,
        )

    result = asyncio.run(run_test())

    assert result.success is True
    assert len(result.attempts) == 2
    assert result.attempts[0].strategy == "initial"
    assert result.attempts[0].result.success is False
    assert "AttributeError" in (result.attempts[0].stack_trace or "")

    assert result.attempts[1].strategy == "repair"
    assert result.attempts[1].result.success is True
    assert session_env.model_file.is_file()

    # Verify both scratch attempts were preserved
    assert (session_env.session_dir / "scratch" / "attempt_1").is_dir()
    assert (session_env.session_dir / "scratch" / "attempt_2").is_dir()


def test_sandbox_tier2_safety_net_fallback(session_env, sample_decomposition):
    """Verify if RepairAgent fails, safety net compiles guaranteed deterministic code."""
    call_count = 0

    def fake_run(job: BlenderJobInput, timeout=None):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return BlenderJobResult(
                success=False,
                exit_code=1,
                stderr="Traceback (most recent call last):\nRuntimeError: Unknown error",
            )
        else:
            if job.output_glb_path:
                job.output_glb_path.parent.mkdir(parents=True, exist_ok=True)
                job.output_glb_path.write_bytes(b"DETERMINISTIC_GLB")
            return BlenderJobResult(
                success=True,
                exit_code=0,
                model_path=job.output_glb_path,
            )

    mock_runner = MagicMock(spec=BlenderRunner)
    mock_runner.run.side_effect = fake_run

    # Repair agent returning invalid code triggers fallback to safety net
    provider = MockModelProvider(response_text="not valid python code")
    repair_agent = RepairAgent(provider=provider)

    sandbox = SelfHealingSandbox(
        runner=mock_runner,
        repair_agent=repair_agent,
        max_retries=2,
    )

    async def run_test():
        return await sandbox.execute(
            session_id=session_env.session_id,
            session_dir=session_env.session_dir,
            initial_code="broken_code()",
            decomposition=sample_decomposition,
            final_model_dest=session_env.model_file,
        )

    result = asyncio.run(run_test())

    assert result.success is True
    assert len(result.attempts) == 2
    assert result.attempts[1].strategy == "safety_net"
    assert "build_scene" in result.attempts[1].code
    assert session_env.model_file.is_file()


def test_sandbox_all_retries_fail_with_salvage(session_env, sample_decomposition):
    """Verify when all 3 attempts fail, partial assets are salvaged and error reported."""
    def fake_run(job: BlenderJobInput, timeout=None):
        if job.output_glb_path:
            job.output_glb_path.parent.mkdir(parents=True, exist_ok=True)
            job.output_glb_path.write_bytes(b"PARTIAL_GLB")

        return BlenderJobResult(
            success=False,
            exit_code=1,
            salvaged_partial_results=True,
            model_path=job.output_glb_path,
            stderr="Traceback (most recent call last):\nValueError: Crash midway",
        )

    mock_runner = MagicMock(spec=BlenderRunner)
    mock_runner.run.side_effect = fake_run

    repaired_snippet = """```python
from photo_to_3d.dsl import SceneBuilder
builder = SceneBuilder()
```"""
    provider = MockModelProvider(response_text=repaired_snippet)
    repair_agent = RepairAgent(provider=provider)

    sandbox = SelfHealingSandbox(
        runner=mock_runner,
        repair_agent=repair_agent,
        max_retries=2,
    )

    async def run_test():
        return await sandbox.execute(
            session_id=session_env.session_id,
            session_dir=session_env.session_dir,
            initial_code="failing_init()",
            decomposition=sample_decomposition,
            final_model_dest=session_env.model_file,
        )

    result = asyncio.run(run_test())

    assert result.success is False
    assert len(result.attempts) == 3
    assert result.salvaged is True
    assert session_env.model_file.is_file()
    assert (session_env.session_dir / "scratch" / "attempt_1").is_dir()
    assert (session_env.session_dir / "scratch" / "attempt_2").is_dir()
    assert (session_env.session_dir / "scratch" / "attempt_3").is_dir()


def test_sandbox_cleanup_on_success(session_env, sample_decomposition):
    """Verify cleanup_on_success removes scratch directories when execution succeeds."""
    mock_runner = MagicMock(spec=BlenderRunner)

    def fake_run(job: BlenderJobInput, timeout=None):
        if job.output_glb_path:
            job.output_glb_path.parent.mkdir(parents=True, exist_ok=True)
            job.output_glb_path.write_bytes(b"GLB_OK")
        return BlenderJobResult(success=True, exit_code=0, model_path=job.output_glb_path)

    mock_runner.run.side_effect = fake_run

    sandbox = SelfHealingSandbox(runner=mock_runner, cleanup_on_success=True)

    async def run_test():
        return await sandbox.execute(
            session_id=session_env.session_id,
            session_dir=session_env.session_dir,
            initial_code="builder = SceneBuilder()",
            decomposition=sample_decomposition,
            final_model_dest=session_env.model_file,
        )

    result = asyncio.run(run_test())

    assert result.success is True
    assert session_env.model_file.is_file()
    assert not (session_env.session_dir / "scratch").exists()


def test_sandbox_stage_default_runner_reaches_boundary(
    session_env,
    sample_decomposition,
    tmp_path,
    monkeypatch,
):
    """A SandboxStage with no injected runner constructs and invokes the default runner."""
    fake_blender = tmp_path / "blender"
    fake_blender.touch(mode=0o755)

    runner_boundary = MagicMock(spec=BlenderRunner)

    def fake_run(job: BlenderJobInput, timeout=None):
        job.output_glb_path.parent.mkdir(parents=True, exist_ok=True)
        job.output_glb_path.write_bytes(b"DEFAULT_RUNNER_GLB")
        return BlenderJobResult(
            success=True,
            exit_code=0,
            model_path=job.output_glb_path,
            renders=[],
        )

    runner_boundary.run.side_effect = fake_run
    runner_factory = MagicMock(return_value=runner_boundary)
    monkeypatch.setattr(
        "photo_to_3d.pipeline.stages.sandbox_stage.BlenderRunner",
        runner_factory,
    )

    context = StageContext(
        input=PipelineInput(
            images=[ImageInput(path=session_env.inputs_dir / "img1.jpg")]
        ),
        config=AppConfig(blender=BlenderConfig(executable=fake_blender)),
        paths=session_env,
        decomposition=sample_decomposition,
        generated_code="builder = SceneBuilder()",
    )

    updated_ctx = asyncio.run(SandboxStage(max_retries=1).execute(context))

    runner_factory.assert_called_once_with(
        executable=fake_blender,
        default_timeout=120,
    )
    assert runner_boundary.run.call_count == 1
    assert updated_ctx.status == PipelineStatus.PROCESSING


def test_sandbox_stage_fails_fast_when_blender_is_unresolved(
    session_env,
    sample_decomposition,
    monkeypatch,
):
    monkeypatch.setattr(
        BlenderConfig,
        "resolve_executable",
        lambda self: None,
    )

    context = StageContext(
        input=PipelineInput(
            images=[ImageInput(path=session_env.inputs_dir / "img1.jpg")]
        ),
        config=AppConfig(),
        paths=session_env,
        decomposition=sample_decomposition,
        generated_code="builder = SceneBuilder()",
    )

    updated_ctx = asyncio.run(SandboxStage().execute(context))

    assert updated_ctx.status == PipelineStatus.FAILED
    assert "Blender executable could not be resolved" in (updated_ctx.error_message or "")


def test_sandbox_stage_pipeline_integration(session_env, sample_decomposition):
    """Verify SandboxStage updates StageContext properly on execution."""
    mock_runner = MagicMock(spec=BlenderRunner)

    def fake_run(job: BlenderJobInput, timeout=None):
        if job.output_glb_path:
            job.output_glb_path.parent.mkdir(parents=True, exist_ok=True)
            job.output_glb_path.write_bytes(b"STAGE_GLB")
        if job.render_output_dir:
            job.render_output_dir.mkdir(parents=True, exist_ok=True)
            (job.render_output_dir / "render_front.png").write_bytes(b"FRONT_PNG")

        return BlenderJobResult(
            success=True,
            exit_code=0,
            model_path=job.output_glb_path,
            renders=[job.render_output_dir / "render_front.png"],
        )

    mock_runner.run.side_effect = fake_run

    config = AppConfig()
    context = StageContext(
        input=PipelineInput(
            images=[
                ImageInput(
                    path=session_env.inputs_dir / "img1.jpg",
                    view_hint=ViewType.FRONT,
                )
            ]
        ),
        config=config,
        paths=session_env,
        decomposition=sample_decomposition,
        generated_code="builder = SceneBuilder()",
    )

    stage = SandboxStage(runner=mock_runner, max_retries=1)

    async def run_test():
        return await stage.execute(context)

    updated_ctx = asyncio.run(run_test())

    assert updated_ctx.status == PipelineStatus.PROCESSING
    assert updated_ctx.model_path == session_env.model_file
    assert len(updated_ctx.renders) == 1
    assert updated_ctx.renders[0].view_name == ViewType.FRONT
    assert updated_ctx.metadata["sandbox_attempts"] == 1
    assert updated_ctx.metadata["final_strategy"] == "initial"
