"""Runner for orchestrating headless Blender processes with timeout and partial salvage."""

import logging
import os
import subprocess
import time
from pathlib import Path

from photo_to_3d.blender.log_parser import BlenderLogParser
from photo_to_3d.blender.protocol import BlenderJobInput, BlenderJobResult
from photo_to_3d.config import BlenderConfig

RENDER_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
logger = logging.getLogger(__name__)


class BlenderRunner:
    """Manages execution of background Blender scripts with strict timeout controls."""

    def __init__(
        self,
        executable: Path | None = None,
        default_timeout: int = 120,
        grace_period_seconds: float = 2.0,
    ) -> None:
        self.executable = executable or BlenderConfig().resolve_executable()
        self.default_timeout = default_timeout
        self.grace_period_seconds = grace_period_seconds
        self._active_process: subprocess.Popen | None = None

    def cancel_active(self) -> None:
        """Terminates currently running active Blender process if any."""
        if self._active_process:
            self._terminate_process(self._active_process)

    def _salvage_partial_assets(self, job: BlenderJobInput) -> tuple[Path | None, Path | None, list[Path]]:
        """Inspects disk for any partially generated assets before or upon process termination."""
        model_path = None
        blend_path = None
        renders: list[Path] = []

        if job.output_glb_path and job.output_glb_path.is_file() and job.output_glb_path.stat().st_size > 0:
            model_path = job.output_glb_path

        if job.output_blend_path and job.output_blend_path.is_file() and job.output_blend_path.stat().st_size > 0:
            blend_path = job.output_blend_path

        if job.render_output_dir and job.render_output_dir.is_dir():
            for file in sorted(job.render_output_dir.iterdir()):
                if file.is_file() and file.suffix.lower() in RENDER_EXTENSIONS and file.stat().st_size > 0:
                    renders.append(file)

        return model_path, blend_path, renders

    def _terminate_process(self, process: subprocess.Popen) -> None:
        """Sends SIGTERM, waits briefly, and forces SIGKILL if process refuses to exit."""
        if process.poll() is not None:
            return

        try:
            process.terminate()
            deadline = time.time() + self.grace_period_seconds
            while time.time() < deadline:
                if process.poll() is not None:
                    return
                time.sleep(0.1)

            # Still running -> force kill
            if process.poll() is None:
                process.kill()
                process.wait()
        except OSError:
            pass

    def run(
        self,
        job: BlenderJobInput,
        timeout: int | None = None,
        environment: dict[str, str] | None = None,
    ) -> BlenderJobResult:
        """Executes a headless Blender script under the given job specification."""
        if not self.executable or not self.executable.is_file():
            return BlenderJobResult(
                success=False,
                exit_code=-1,
                error_message=(
                    f"Blender executable not found or invalid: {self.executable}. "
                    "Install Blender, add `blender` to PATH, set PHOTO3D_BLENDER/"
                    "SHAPEFORGE_BLENDER/BLENDER_PATH, or configure blender.executable."
                ),
                error_category="executable_missing",
            )

        active_timeout = timeout or self.default_timeout
        start_time = time.time()

        # Persist the job contract beside the result for Blender to consume.
        input_json_path = job.result_json_path.parent / "job_input.json"
        job.save_to_json(input_json_path)

        cmd = [
            str(self.executable),
            "--background",
            "--factory-startup",
            "--python-use-system-env",
            "--python-exit-code",
            "1",
            "-P",
            str(job.script_path),
            "--",
            "--input-json",
            str(input_json_path),
            "--result-json",
            str(job.result_json_path),
        ]

        allowed_keys = (
            "PATH",
            "HOME",
            "TMPDIR",
            "LANG",
            "LC_ALL",
            "USER",
            "SYSTEMROOT",
            "PYTHONPATH",
        )
        env = {key: os.environ[key] for key in allowed_keys if os.environ.get(key)}
        if environment:
            for key, value in environment.items():
                if key in {"PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "USER", "SYSTEMROOT", "PYTHONPATH"}:
                    env[key] = value

        # Host and Blender can use different Python ABIs; keep Blender's wheels off the host import path.
        repo_src = str(Path(__file__).resolve().parents[2])
        blender_pythonpath = os.environ.get("PHOTO3D_BLENDER_PYTHONPATH")
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (repo_src, blender_pythonpath, env.get("PYTHONPATH"))))

        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            self._active_process = process
        except Exception as exc:
            return BlenderJobResult(
                success=False,
                exit_code=-1,
                error_message=f"Failed to spawn Blender process: {str(exc)}",
                error_category="spawn_error",
                duration_seconds=round(time.time() - start_time, 3),
            )

        try:
            try:
                stdout, stderr = process.communicate(timeout=active_timeout)
                timed_out = False
            except subprocess.TimeoutExpired:
                timed_out = True
                self._terminate_process(process)
                stdout, stderr = process.communicate()
            except BaseException:
                self._terminate_process(process)
                raise
        finally:
            self._active_process = None

        elapsed = round(time.time() - start_time, 3)
        exit_code = process.returncode if process.returncode is not None else -1

        # Salvage any assets written before a timeout or process failure.
        salvaged_model, salvaged_blend, salvaged_renders = self._salvage_partial_assets(job)
        has_salvaged = bool(salvaged_model or salvaged_renders or salvaged_blend)

        if timed_out:
            msg = (
                f"Process timed out after {active_timeout}s, but partial assets were salvaged."
                if has_salvaged
                else f"Process timed out after {active_timeout}s with no assets generated."
            )
            return BlenderJobResult(
                success=False,
                exit_code=exit_code,
                timed_out=True,
                salvaged_partial_results=has_salvaged,
                model_path=salvaged_model,
                blend_path=salvaged_blend,
                renders=salvaged_renders,
                stdout=stdout or "",
                stderr=stderr or "",
                error_message=msg,
                error_category="timeout",
                duration_seconds=elapsed,
            )

        # Prefer the structured result written by the Blender script.
        if job.result_json_path.is_file() and job.result_json_path.stat().st_size > 0:
            try:
                disk_result = BlenderJobResult.load_from_json(job.result_json_path)
                disk_result.stdout = stdout or ""
                disk_result.stderr = stderr or ""
                disk_result.duration_seconds = elapsed
                if not disk_result.model_path and salvaged_model:
                    disk_result.model_path = salvaged_model
                if not disk_result.blend_path and salvaged_blend:
                    disk_result.blend_path = salvaged_blend
                if not disk_result.renders and salvaged_renders:
                    disk_result.renders = salvaged_renders
                return disk_result
            except Exception as exc:
                logger.warning("Failed to parse Blender result.json %s: %s", job.result_json_path, exc)

        # If result.json missing or process failed, parse logs
        category, err_msg = BlenderLogParser.classify_error(stdout, stderr, exit_code, timed_out=False)
        is_success = exit_code == 0 and has_salvaged

        return BlenderJobResult(
            success=is_success,
            exit_code=exit_code,
            salvaged_partial_results=has_salvaged,
            model_path=salvaged_model,
            blend_path=salvaged_blend,
            renders=salvaged_renders,
            stdout=stdout or "",
            stderr=stderr or "",
            error_message=err_msg if not is_success else None,
            error_category=category.value if not is_success else None,
            duration_seconds=elapsed,
        )
