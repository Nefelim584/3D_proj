"""Base abstractions and execution contracts for the Photo-to-3D pipeline."""

import asyncio
import logging
import signal
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from photo_to_3d.config import AppConfig, SessionPaths
from photo_to_3d.models.common import PipelineStatus
from photo_to_3d.models.decomposition import ObjectDecomposition
from photo_to_3d.models.input import PipelineInput
from photo_to_3d.models.output import PipelineOutput, RenderArtifact, SessionManifest
from photo_to_3d.models.scale import ScaleSource

logger = logging.getLogger(__name__)


def _existing_path(path: Path | None) -> str | None:
    """Record a path in the manifest only when it actually points at a file on disk."""
    return str(path) if path and path.exists() else None


class _SignalHandler:
    """Safely intercepts SIGINT/SIGTERM during pipeline execution to trigger clean cancellation."""

    def __init__(self, callback: Any) -> None:
        self.callback = callback
        self._orig_sigint: Any = None
        self._orig_sigterm: Any = None
        self.installed = False

    def __enter__(self) -> "_SignalHandler":
        try:
            if threading.current_thread() is threading.main_thread():
                self._orig_sigint = signal.getsignal(signal.SIGINT)
                self._orig_sigterm = signal.getsignal(signal.SIGTERM)
                signal.signal(signal.SIGINT, self._handler)
                signal.signal(signal.SIGTERM, self._handler)
                self.installed = True
        except (ValueError, AttributeError):
            pass
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self.installed:
            try:
                if self._orig_sigint is not None:
                    signal.signal(signal.SIGINT, self._orig_sigint)
                if self._orig_sigterm is not None:
                    signal.signal(signal.SIGTERM, self._orig_sigterm)
            except (ValueError, AttributeError):
                pass

    def _handler(self, signum: int, frame: Any) -> None:
        self.callback(signum)


class StageContext(BaseModel):
    """Execution state passed sequentially through each pipeline stage."""

    input: PipelineInput
    config: AppConfig
    paths: SessionPaths
    decomposition: ObjectDecomposition | None = None
    generated_code: str | None = None
    renders: list[RenderArtifact] = Field(default_factory=list)
    model_path: Path | None = None
    blend_path: Path | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    status: PipelineStatus = PipelineStatus.PROCESSING
    error_message: str | None = None
    degradations: list[str] = Field(default_factory=list)
    start_time: float = Field(default_factory=time.time)

    model_config = {"arbitrary_types_allowed": True}


class PipelineStage(ABC):
    """Abstract processing unit in the 3D generation lifecycle."""

    def __init__(self, name: str | None = None) -> None:
        self.name = name or self.__class__.__name__

    @abstractmethod
    async def execute(self, context: StageContext) -> StageContext:
        """Executes stage logic and returns the updated context."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}: {self.name}>"


class BasePipeline:
    """Sequential orchestrator executing a series of pipeline stages."""

    def __init__(
        self,
        config: AppConfig | None = None,
        stages: list[PipelineStage] | None = None,
    ) -> None:
        self.config = config or AppConfig()
        self.stages: list[PipelineStage] = stages or []

    def add_stage(self, stage: PipelineStage) -> "BasePipeline":
        """Appends a new processing stage to the pipeline."""
        self.stages.append(stage)
        return self

    def _log_message(self, paths: SessionPaths, message: str) -> None:
        """Appends a timestamped log line to the session log file."""
        target_log = paths.log_file or (paths.session_dir / "logs" / "pipeline.log")
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{timestamp}] {message}\n"
        try:
            target_log.parent.mkdir(parents=True, exist_ok=True)
            with open(target_log, "a", encoding="utf-8") as f:
                f.write(line)
        except OSError as exc:
            raise OSError(f"Cannot write pipeline log '{target_log}': {exc}") from exc

    async def run(self, input_data: PipelineInput) -> PipelineOutput:
        """Asynchronously executes the configured pipeline stages in order."""
        start_time = time.time()
        paths = self.config.create_session_paths(
            session_id=input_data.session_id,
            custom_output_dir=input_data.output_dir,
        )
        paths.ensure_directories()
        self._log_message(paths, f"Session '{input_data.session_id}' initialized.")

        context = StageContext(
            input=input_data,
            config=self.config,
            paths=paths,
            start_time=start_time,
        )

        stage_timings: dict[str, float] = {}
        stages_executed: list[str] = []

        current_task = asyncio.current_task()
        cancelled_by_signal = False
        sig_name = None

        def on_signal(signum: int) -> None:
            nonlocal cancelled_by_signal, sig_name
            cancelled_by_signal = True
            try:
                sig_name = signal.Signals(signum).name
            except Exception:
                sig_name = f"Signal({signum})"
            if current_task and not current_task.done():
                current_task.cancel()

        with _SignalHandler(on_signal):
            try:
                for stage in self.stages:
                    stage_start = time.time()
                    stages_executed.append(stage.name)
                    self._log_message(paths, f"Executing stage '{stage.name}'...")

                    try:
                        context = await stage.execute(context)
                        stage_elapsed = round(time.time() - stage_start, 3)
                        stage_timings[stage.name] = stage_elapsed
                        self._log_message(
                            paths,
                            f"Stage '{stage.name}' completed in {stage_elapsed}s (status: {context.status.value}).",
                        )

                        if context.status in {
                            PipelineStatus.FAILED,
                            PipelineStatus.REJECTED,
                            PipelineStatus.CANCELLED,
                        }:
                            self._log_message(
                                paths,
                                f"Pipeline execution halted at stage '{stage.name}': {context.error_message}",
                            )
                            break
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        stage_elapsed = round(time.time() - stage_start, 3)
                        stage_timings[stage.name] = stage_elapsed
                        context.status = PipelineStatus.FAILED
                        context.error_message = f"Error in stage '{stage.name}': {str(exc)}"
                        self._log_message(paths, f"Exception in stage '{stage.name}': {str(exc)}")
                        logger.exception("Pipeline stage %s failed", stage.name)
                        break

            except (asyncio.CancelledError, KeyboardInterrupt):
                context.status = PipelineStatus.CANCELLED
                reason = sig_name or "user cancellation"
                context.error_message = f"Pipeline execution cancelled by {reason}."
                self._log_message(paths, f"Pipeline cancelled ({reason}).")

        return self._finalize(
            context,
            input_data,
            paths,
            start_time,
            stage_timings,
            stages_executed,
        )

    def _finalize(
        self,
        context: StageContext,
        input_data: PipelineInput,
        paths: SessionPaths,
        start_time: float,
        stage_timings: dict[str, float],
        stages_executed: list[str],
    ) -> PipelineOutput:
        if context.status == PipelineStatus.PROCESSING:
            if context.model_path and context.model_path.is_file():
                context.status = PipelineStatus.SUCCESS
            else:
                context.status = PipelineStatus.FAILED
                context.error_message = (
                    "Pipeline completed without producing a model artifact."
                )
                context.degradations.append("pipeline_completed_without_model")

        elapsed = time.time() - start_time
        context.metadata["stage_timings"] = stage_timings
        context.metadata["stages_executed"] = stages_executed

        # Assemble and write session manifest
        manifest_path = paths.manifest_file or (paths.session_dir / "session_manifest.json")
        try:
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest = SessionManifest(
                session_id=input_data.session_id,
                status=context.status,
                start_time=start_time,
                end_time=time.time(),
                execution_time_seconds=round(elapsed, 3),
                error_message=context.error_message,
                stage_timings=stage_timings,
                stages_executed=stages_executed,
                artifacts={
                    "model_glb": _existing_path(context.model_path),
                    "scene_blend": _existing_path(context.blend_path),
                    "script_py": _existing_path(paths.script_file),
                    "decomposition_json": _existing_path(paths.decomposition_file),
                    "contact_sheet": (
                        str(context.metadata["contact_sheet_path"])
                        if context.metadata.get("contact_sheet_path")
                        else None
                    ),
                    "manifest_json": str(manifest_path),
                    "log_file": _existing_path(paths.log_file),
                },
                models_used={
                    "provider": getattr(self.config.models, "provider", "unknown"),
                    "vision_model": getattr(self.config.models, "vision_model", "unknown"),
                    "coder_model": getattr(self.config.models, "coder_model", "unknown"),
                },
                renders=context.renders,
                degradations=context.degradations,
                scale_source=(
                    context.decomposition.scale.source
                    if context.decomposition
                    else ScaleSource.PROPORTION_ONLY
                ),
                meters_per_unit=(
                    context.decomposition.scale.meters_per_unit
                    if context.decomposition
                    else None
                ),
                scale_evidence=(
                    context.decomposition.scale.evidence
                    if context.decomposition
                    else None
                ),
                silhouette_iou=context.metadata.get("silhouette_iou"),
                silhouette_iou_by_view=context.metadata.get(
                    "silhouette_iou_by_view", {}
                ),
                metadata=context.metadata,
            )
            manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        except Exception as exc:
            self._log_message(paths, f"Warning: Failed to write session manifest: {exc}")

        self._log_message(
            paths,
            f"Session '{input_data.session_id}' finished with status '{context.status.value}' in {round(elapsed, 3)}s.",
        )

        return PipelineOutput(
            session_id=input_data.session_id,
            status=context.status,
            model_path=context.model_path,
            blend_path=context.blend_path,
            script_path=paths.script_file if paths.script_file and paths.script_file.exists() else None,
            manifest_path=manifest_path if manifest_path and manifest_path.exists() else None,
            decomposition=context.decomposition,
            renders=context.renders,
            error_message=context.error_message,
            execution_time_seconds=round(elapsed, 3),
            degradations=context.degradations,
            scale_source=(
                context.decomposition.scale.source
                if context.decomposition
                else ScaleSource.PROPORTION_ONLY
            ),
            meters_per_unit=(
                context.decomposition.scale.meters_per_unit
                if context.decomposition
                else None
            ),
            silhouette_iou=context.metadata.get("silhouette_iou"),
            silhouette_iou_by_view=context.metadata.get(
                "silhouette_iou_by_view", {}
            ),
            metadata=context.metadata,
        )

    def run_sync(self, input_data: PipelineInput) -> PipelineOutput:
        """Synchronously executes the pipeline via an event loop."""
        return asyncio.run(self.run(input_data))
