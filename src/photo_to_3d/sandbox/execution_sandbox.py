"""Deterministic Blender subprocess execution with per-attempt artifact management."""

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
import shutil
from typing import Optional

from photo_to_3d.blender.log_parser import BlenderLogParser
from photo_to_3d.blender.protocol import BlenderJobInput, BlenderJobResult
from photo_to_3d.blender.runner import BlenderRunner
from photo_to_3d.coding.compiler import DecompositionCompiler
from photo_to_3d.models.decomposition import ObjectDecomposition
from photo_to_3d.models.input import RenderSettings


@dataclass
class ExecutionAttempt:
    """Record of a single script execution attempt."""

    attempt_number: int
    script_path: Path
    code: str
    scratch_dir: Path
    result: Optional[BlenderJobResult] = None
    stack_trace: Optional[str] = None
    strategy: str = "deterministic"
    duration_seconds: float = 0.0


@dataclass
class SandboxResult:
    """Summary result of running script execution with self-healing."""

    success: bool
    attempts: list[ExecutionAttempt] = field(default_factory=list)
    final_attempt: Optional[ExecutionAttempt] = None
    model_path: Optional[Path] = None
    blend_path: Optional[Path] = None
    renders: list[Path] = field(default_factory=list)
    final_code: Optional[str] = None
    error_message: Optional[str] = None
    salvaged: bool = False
class DeterministicBlenderExecutor:
    """Executes trusted compiler output in a temporary attempt directory.

    The directory separates intermediate artifacts and the Blender process is
    time-limited, but this class is not a security or filesystem isolation
    boundary.
    """

    def __init__(
        self,
        runner: Optional[BlenderRunner] = None,
        cleanup_on_success: bool = False,
    ) -> None:
        self.runner = runner or BlenderRunner()
        self.cleanup_on_success = cleanup_on_success

    async def execute(
        self,
        session_id: str,
        session_dir: Path,
        initial_code: Optional[str],
        decomposition: Optional[ObjectDecomposition] = None,
        timeout_seconds: Optional[int] = None,
        final_model_dest: Optional[Path] = None,
        final_blend_dest: Optional[Path] = None,
        final_renders_dest: Optional[Path] = None,
        final_script_dest: Optional[Path] = None,
        render_settings: Optional[RenderSettings] = None,
    ) -> SandboxResult:
        """Executes the script once and publishes any produced artifacts.

        Args:
            session_id: Session identifier.
            session_dir: Root session directory.
            initial_code: Initial Python script to execute.
            decomposition: Structured decomposition specification for compilation fallback.
            timeout_seconds: Max seconds to allow Blender process per attempt.
            final_model_dest: Path to copy successfully generated GLB model.
            final_blend_dest: Path to copy successfully generated .blend file.
            final_renders_dest: Directory to copy rendered preview images.
            final_script_dest: Path to save the successful script.

        Returns:
            SandboxResult: Detailed execution and artifact summary.
        """
        current_code = initial_code
        if not current_code:
            if decomposition:
                current_code = DecompositionCompiler().compile(decomposition)
            else:
                return SandboxResult(
                    success=False,
                    error_message="Neither initial code nor ObjectDecomposition was provided.",
                )

        attempts: list[ExecutionAttempt] = []
        last_error_trace: Optional[str] = None

        scratch_base = session_dir / "scratch"
        scratch_base.mkdir(parents=True, exist_ok=True)

        # Deliberately one deterministic attempt; no retry loop remains.
        for attempt_idx in (1,):
            attempt_dir = scratch_base / f"attempt_{attempt_idx}"
            attempt_dir.mkdir(parents=True, exist_ok=True)

            script_path = attempt_dir / "scene.py"
            script_path.write_text(current_code, encoding="utf-8")

            job = BlenderJobInput(
                session_id=f"{session_id}_attempt_{attempt_idx}",
                script_path=script_path,
                result_json_path=attempt_dir / "result.json",
                output_glb_path=attempt_dir / "model.glb",
                output_blend_path=attempt_dir / "scene.blend",
                render_output_dir=attempt_dir / "renders",
                render_settings=render_settings or RenderSettings(),
            )

            try:
                job_result = await asyncio.to_thread(
                    self.runner.run, job, timeout_seconds
                )
            except Exception as exc:
                job_result = BlenderJobResult(
                    success=False,
                    exit_code=-1,
                    error_message=f"Sandbox execution error: {str(exc)}",
                    error_category="sandbox_error",
                )

            # Persist raw logs in attempt directory
            log_file = attempt_dir / "execution.log"
            log_content = (
                f"=== EXIT CODE: {job_result.exit_code} (Success: {job_result.success}) ===\n"
                f"=== STDOUT ===\n{job_result.stdout}\n"
                f"=== STDERR ===\n{job_result.stderr}\n"
            )
            log_file.write_text(log_content, encoding="utf-8")

            # Extract diagnostic stack trace
            combined_logs = f"{job_result.stdout}\n{job_result.stderr}"
            stack_trace = BlenderLogParser.extract_traceback(combined_logs) or job_result.error_message
            last_error_trace = stack_trace or f"Process failed with exit code {job_result.exit_code}"

            attempt_record = ExecutionAttempt(
                attempt_number=attempt_idx,
                script_path=script_path,
                code=current_code,
                scratch_dir=attempt_dir,
                result=job_result,
                stack_trace=stack_trace,
                strategy="deterministic",
                duration_seconds=job_result.duration_seconds,
            )
            attempts.append(attempt_record)

            if job_result.success:
                # Execution succeeded! Copy artifacts to final destinations
                final_model, final_blend, final_renders = self._publish_artifacts(
                    job_result=job_result,
                    script_path=script_path,
                    final_model_dest=final_model_dest,
                    final_blend_dest=final_blend_dest,
                    final_renders_dest=final_renders_dest,
                    final_script_dest=final_script_dest,
                )

                if self.cleanup_on_success:
                    shutil.rmtree(scratch_base, ignore_errors=True)

                return SandboxResult(
                    success=True,
                    attempts=attempts,
                    final_attempt=attempt_record,
                    model_path=final_model,
                    blend_path=final_blend,
                    renders=final_renders,
                    final_code=current_code,
                )

        # All attempts exhausted
        # Check if partial assets can be salvaged from any attempt
        salvaged_model, salvaged_blend, salvaged_renders, was_salvaged = self._salvage_best_assets(
            attempts=attempts,
            final_model_dest=final_model_dest,
            final_blend_dest=final_blend_dest,
            final_renders_dest=final_renders_dest,
        )

        return SandboxResult(
            success=False,
            attempts=attempts,
            final_attempt=attempts[-1] if attempts else None,
            model_path=salvaged_model,
            blend_path=salvaged_blend,
            renders=salvaged_renders,
            final_code=current_code,
            error_message=last_error_trace,
            salvaged=was_salvaged,
        )

    def _publish_artifacts(
        self,
        job_result: BlenderJobResult,
        script_path: Path,
        final_model_dest: Optional[Path],
        final_blend_dest: Optional[Path],
        final_renders_dest: Optional[Path],
        final_script_dest: Optional[Path],
    ) -> tuple[Optional[Path], Optional[Path], list[Path]]:
        """Copies successful attempt artifacts to the final session directories."""
        final_model = None
        final_blend = None
        final_renders: list[Path] = []

        if job_result.model_path and job_result.model_path.is_file():
            if final_model_dest:
                final_model_dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(job_result.model_path, final_model_dest)
                final_model = final_model_dest
            else:
                final_model = job_result.model_path

        if job_result.blend_path and job_result.blend_path.is_file():
            if final_blend_dest:
                final_blend_dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(job_result.blend_path, final_blend_dest)
                final_blend = final_blend_dest
            else:
                final_blend = job_result.blend_path

        if job_result.renders:
            if final_renders_dest:
                final_renders_dest.mkdir(parents=True, exist_ok=True)
                for render_file in job_result.renders:
                    if render_file.is_file():
                        dest_file = final_renders_dest / render_file.name
                        shutil.copy2(render_file, dest_file)
                        final_renders.append(dest_file)
            else:
                final_renders = [r for r in job_result.renders if r.is_file()]

        if script_path.is_file() and final_script_dest:
            final_script_dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(script_path, final_script_dest)

        return final_model, final_blend, final_renders

    def _salvage_best_assets(
        self,
        attempts: list[ExecutionAttempt],
        final_model_dest: Optional[Path],
        final_blend_dest: Optional[Path],
        final_renders_dest: Optional[Path],
    ) -> tuple[Optional[Path], Optional[Path], list[Path], bool]:
        """Inspects past attempts to recover partially generated assets upon overall failure."""
        for attempt in reversed(attempts):
            res = attempt.result
            if not res:
                continue

            has_assets = bool(
                (res.model_path and res.model_path.is_file())
                or (res.blend_path and res.blend_path.is_file())
                or (res.renders and any(r.is_file() for r in res.renders))
                or res.salvaged_partial_results
            )
            if has_assets:
                model, blend, renders = self._publish_artifacts(
                    job_result=res,
                    script_path=attempt.script_path,
                    final_model_dest=final_model_dest,
                    final_blend_dest=final_blend_dest,
                    final_renders_dest=final_renders_dest,
                    final_script_dest=None,
                )
                return model, blend, renders, True

        return None, None, [], False


# Backward-compatible name for existing integrations.
SelfHealingSandbox = DeterministicBlenderExecutor
