"""Single-slot async job runner for the optional ShapeForge browser UI.

Each generation job runs in its own isolated directory under ``output_root``.
In the default ``local_llm`` mode, the runner launches an on-demand ``llm``
server for the single job, executes ``shapeforge assembly-compose`` in a child
process group, streams sanitized logs/progress events, and guarantees process-
group teardown for both the CLI subprocess (and its headless Blender worker)
and the local LLM server on success, failure, cancellation, or shutdown.
"""

from __future__ import annotations

import asyncio
import atexit
import json
import logging
import os
import re
import secrets
import signal
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from ..assembly_limits import check_prompt_budget
from ..cli_control import ExitCode, extract_four_verdicts
from ..local_llm import (
    RUNTIME_ENV,
    WAIT_READY_TIMEOUT_SECONDS,
    LocalLLMCancelledError,
    LocalLLMError,
    LocalLLMLease,
    async_terminate_process_group,
    process_group_id,
    runtime_payload,
    start_local_llm_async,
    terminate_process_group,
    validate_think_budget,
)
from ..wire_json import read_json_object

logger = logging.getLogger(__name__)

_REPORT_MAX_BYTES = 16 * 1024 * 1024
_MAX_STORED_EVENTS = 500
_SEED_MAX = 2**31 - 1
_VALID_QUALITIES = frozenset({"preview", "standard", "high"})
_VALID_EXTERNAL_PROVIDERS = frozenset({"local", "ollama", "openai", "llamacpp", "gemini"})
_PROGRESS_LINE_RE = re.compile(
    r"^\[pass=(?P<pass>[^\]]+)\]\s+part=(?P<part>\S+)\s+"
    r"branches=(?P<done>\d+)/(?P<total>\d+)\s+"
    r"retries=(?P<retries>\d+)/(?P<retry_limit>\d+)\s+"
    r"cost=(?P<calls>\d+)\s+calls,\s+(?P<seconds>[0-9.]+)s,\s+(?P<tris>\d+)\s+tris"
    r"(?:\s+\|\s+first_failure=(?P<failure>.+))?$"
)
_STAGE_HINTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bA1\b|\bplan\b", re.IGNORECASE), "A1 Plan"),
    (re.compile(r"\bA2\b|\bgeometry\b", re.IGNORECASE), "A2 Geometry"),
    (re.compile(r"\bA3\b|\bmaterial", re.IGNORECASE), "A3 Materials"),
    (re.compile(r"\bA4\b|\bcompos|\bexport|\bblender", re.IGNORECASE), "A4 Compose & Export"),
)


class JobStatus(StrEnum):
    STARTING_LLM = "starting_llm"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def is_terminal(self) -> bool:
        return self in {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}


class JobSlotBusyError(RuntimeError):
    """Raised when a job is submitted while the single execution slot is occupied."""

    def __init__(self, active_job_id: str) -> None:
        self.active_job_id = active_job_id
        super().__init__(f"Another job is already running: {active_job_id}")


class JobNotFoundError(KeyError):
    """Raised when a requested job ID does not exist."""


@dataclass(frozen=True, slots=True)
class JobSpec:
    """Validated user request for a single ``assembly-compose`` run."""

    prompt: str
    quality: Literal["preview", "standard", "high"] = "preview"
    seed: int | None = None

    def __post_init__(self) -> None:
        cleaned = self.prompt.strip()
        if not cleaned:
            raise ValueError("Prompt must not be empty")
        check_prompt_budget(cleaned)
        object.__setattr__(self, "prompt", cleaned)
        if self.quality not in _VALID_QUALITIES:
            raise ValueError(f"Unsupported quality profile: {self.quality!r}")
        if self.seed is not None:
            if type(self.seed) is not int or not 0 <= self.seed <= _SEED_MAX:
                raise ValueError(f"seed must be an integer between 0 and {_SEED_MAX}")


@dataclass(frozen=True, slots=True)
class RunnerConfig:
    """Configuration for ``UIJobManager``."""

    output_root: Path = Path("out/ui")
    mode: Literal["local_llm", "external"] = "local_llm"
    llm_executable: str = "llm"
    think_budget: str | None = None
    llm_ready_timeout: float = WAIT_READY_TIMEOUT_SECONDS
    visual_review: bool = False
    provider: str = "llamacpp"
    base_url: str | None = None
    model: str | None = None
    api_key: str | None = None
    python_executable: str = sys.executable
    cli_module: str = "shapeforge.cli"
    cancel_grace_seconds: float = 5.0
    shutdown_grace_seconds: float = 5.0
    no_blender: bool = False
    emit_progress_jsonl: bool = True

    def __post_init__(self) -> None:
        if self.mode == "local_llm":
            validate_think_budget(self.think_budget)
        elif self.mode == "external":
            if self.provider not in _VALID_EXTERNAL_PROVIDERS:
                raise ValueError(f"Unsupported external provider: {self.provider!r}")
        else:
            raise ValueError(f"Unsupported runner mode: {self.mode!r}")


@dataclass(frozen=True, slots=True)
class JobEvent:
    """Structured event emitted during a job lifecycle (consumed by SSE in U1)."""

    seq: int
    event: str
    timestamp: float
    data: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "event": self.event,
            "timestamp": round(self.timestamp, 3),
            "data": dict(self.data),
        }


@dataclass
class JobRecord:
    """Mutable state snapshot for one UI generation job."""

    job_id: str
    prompt: str
    quality: str
    seed: int | None
    output_dir: Path
    status: JobStatus = JobStatus.STARTING_LLM
    stage: str = "starting_llm"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    exit_code: int | None = None
    error: str | None = None
    model: str | None = None
    report_path: Path | None = None
    publication_status: str | None = None
    verdicts: dict[str, str] | None = None
    warnings: list[str] = field(default_factory=list)
    artifacts: dict[str, str] = field(default_factory=dict)
    progress: dict[str, Any] = field(default_factory=dict)
    events: list[JobEvent] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        elapsed: float | None = None
        if self.started_at is not None:
            end = self.finished_at if self.finished_at is not None else time.time()
            elapsed = round(max(0.0, end - self.started_at), 3)
        return {
            "job_id": self.job_id,
            "prompt": self.prompt,
            "quality": self.quality,
            "seed": self.seed,
            "status": str(self.status),
            "stage": self.stage,
            "created_at": round(self.created_at, 3),
            "started_at": round(self.started_at, 3) if self.started_at is not None else None,
            "finished_at": round(self.finished_at, 3) if self.finished_at is not None else None,
            "elapsed_seconds": elapsed,
            "exit_code": self.exit_code,
            "error": self.error,
            "model": self.model,
            "publication_status": self.publication_status,
            "verdicts": dict(self.verdicts) if self.verdicts is not None else None,
            "warnings": list(self.warnings),
            "artifacts": dict(self.artifacts),
            "progress": dict(self.progress),
        }


LLMStarter = Callable[[Path, asyncio.Event], Awaitable[LocalLLMLease]]
CLISpawner = Callable[[list[str], dict[str, str]], Awaitable[Any]]


def _find_job_report(output_dir: Path) -> Path | None:
    """Locate the published or root ``assembly_report.json`` strictly inside ``output_dir``."""
    reports = sorted(
        path
        for bucket in ("accepted", "diagnostics")
        for path in (output_dir / bucket).glob("*/assembly_report.json")
    )
    if len(reports) == 1:
        return reports[0]
    if len(reports) > 1:
        # Pick the newest report deterministically if multiple exist inside one job dir.
        return max(reports, key=lambda item: item.stat().st_mtime)
    root_report = output_dir / "assembly_report.json"
    return root_report if root_report.is_file() else None


def _relative_safe_path(base_dir: Path, raw_path: object) -> str | None:
    """Return a POSIX relative path if ``raw_path`` resolves inside ``base_dir``."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    try:
        base_resolved = base_dir.resolve()
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = base_resolved / candidate
        resolved = candidate.resolve(strict=True)
        if not resolved.is_relative_to(base_resolved) or not resolved.is_file():
            return None
        return resolved.relative_to(base_resolved).as_posix()
    except (OSError, RuntimeError, ValueError):
        return None


def _redact_line(line: str, secrets_to_hide: tuple[str, ...]) -> str:
    cleaned = line
    for secret in secrets_to_hide:
        if secret:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


class UIJobManager:
    """Coordinates at most one active ``assembly-compose`` job and its on-demand LLM."""

    def __init__(
        self,
        config: RunnerConfig | None = None,
        *,
        llm_starter: LLMStarter | None = None,
        cli_spawner: CLISpawner | None = None,
        register_atexit: bool = True,
    ) -> None:
        self.config = config or RunnerConfig()
        self._llm_starter = llm_starter
        self._cli_spawner = cli_spawner
        self._lock = asyncio.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._order: list[str] = []
        self._active_job_id: str | None = None
        self._active_task: asyncio.Task[None] | None = None
        self._active_cancel_event: asyncio.Event | None = None
        self._active_llm_lease: LocalLLMLease | None = None
        self._active_cli_proc: Any = None
        self._active_cli_pgid: int | None = None
        self._subscribers: dict[str, set[asyncio.Queue[JobEvent | None]]] = {}
        self._seq_by_job: dict[str, int] = {}
        self._shutting_down = False
        if register_atexit:
            atexit.register(self.terminate_active_sync)

    @property
    def active_job_id(self) -> str | None:
        return self._active_job_id

    def list_jobs(self) -> list[JobRecord]:
        return [self._jobs[job_id] for job_id in reversed(self._order)]

    def get_job(self, job_id: str) -> JobRecord:
        job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFoundError(job_id)
        return job

    def _emit(self, job: JobRecord, event: str, data: dict[str, Any]) -> JobEvent:
        seq = self._seq_by_job.get(job.job_id, 0) + 1
        self._seq_by_job[job.job_id] = seq
        record = JobEvent(seq=seq, event=event, timestamp=time.time(), data=data)
        job.events.append(record)
        if len(job.events) > _MAX_STORED_EVENTS:
            del job.events[: len(job.events) - _MAX_STORED_EVENTS]
        for queue in list(self._subscribers.get(job.job_id, ())):
            try:
                queue.put_nowait(record)
            except asyncio.QueueFull:
                pass
        return record

    def _close_subscribers(self, job_id: str) -> None:
        for queue in list(self._subscribers.get(job_id, ())):
            try:
                queue.put_nowait(None)
            except asyncio.QueueFull:
                pass

    async def subscribe(self, job_id: str, *, after_seq: int = 0) -> AsyncIterator[JobEvent]:
        """Yield historical events after ``after_seq`` and then live events until job completion."""
        async for item in self.subscribe_with_keepalive(job_id, after_seq=after_seq, keepalive_seconds=None):
            if item is not None:
                yield item

    async def subscribe_with_keepalive(
        self,
        job_id: str,
        *,
        after_seq: int = 0,
        keepalive_seconds: float | None = 15.0,
    ) -> AsyncIterator[JobEvent | None]:
        """Yield historical and live events, emitting ``None`` on idle keepalive intervals."""
        job = self.get_job(job_id)
        queue: asyncio.Queue[JobEvent | None] = asyncio.Queue(maxsize=256)
        subscribers = self._subscribers.setdefault(job_id, set())
        subscribers.add(queue)
        last_sent = after_seq
        try:
            for existing in list(job.events):
                if existing.seq > last_sent:
                    last_sent = existing.seq
                    yield existing
            if job.status.is_terminal:
                return
            while True:
                if keepalive_seconds is None:
                    item = await queue.get()
                else:
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=keepalive_seconds)
                    except TimeoutError:
                        yield None
                        continue
                if item is None:
                    return
                if item.seq > last_sent:
                    last_sent = item.seq
                    yield item
        finally:
            subscribers.discard(queue)
            if not subscribers:
                self._subscribers.pop(job_id, None)

    async def submit(self, spec: JobSpec) -> JobRecord:
        """Start a new ``assembly-compose`` job if the single execution slot is free."""
        async with self._lock:
            if self._shutting_down:
                raise RuntimeError("UIJobManager is shutting down")
            if self._active_job_id is not None:
                raise JobSlotBusyError(self._active_job_id)
            job_id = f"job-{secrets.token_hex(6)}"
            output_dir = (self.config.output_root / job_id).resolve()
            initial_status = (
                JobStatus.STARTING_LLM if self.config.mode == "local_llm" else JobStatus.RUNNING
            )
            job = JobRecord(
                job_id=job_id,
                prompt=spec.prompt,
                quality=spec.quality,
                seed=spec.seed,
                output_dir=output_dir,
                status=initial_status,
                stage=str(initial_status),
                started_at=time.time(),
            )
            self._jobs[job_id] = job
            self._order.append(job_id)
            cancel_event = asyncio.Event()
            self._active_job_id = job_id
            self._active_cancel_event = cancel_event
            self._emit(job, "state", {"status": str(job.status), "stage": job.stage})
            self._active_task = asyncio.create_task(
                self._run_job(job, cancel_event),
                name=f"shapeforge-ui-{job_id}",
            )
            return job

    async def wait_for_job(self, job_id: str, *, timeout: float | None = None) -> JobRecord:
        """Await completion of ``job_id`` (primarily for tests and synchronous callers)."""
        job = self.get_job(job_id)
        task = self._active_task if self._active_job_id == job_id else None
        if task is not None:
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        return job

    async def cancel(self, job_id: str) -> JobRecord:
        """Idempotently request cancellation of ``job_id``."""
        job = self.get_job(job_id)
        if job.status.is_terminal:
            return job
        if self._active_job_id == job_id and self._active_cancel_event is not None:
            self._active_cancel_event.set()
            job.stage = "cancelling"
            self._emit(job, "state", {"status": str(job.status), "stage": job.stage})
        return job

    async def shutdown(self) -> None:
        """Cancel any active job and guarantee both CLI and LLM process groups have exited."""
        self._shutting_down = True
        task = self._active_task
        if self._active_cancel_event is not None:
            self._active_cancel_event.set()
        if task is not None:
            try:
                await asyncio.wait_for(
                    task,
                    timeout=self.config.shutdown_grace_seconds + 5.0,
                )
            except TimeoutError:
                logger.warning("UI job task did not finish during shutdown; forcing process-group kill")
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
            except Exception:
                pass
        # Belt-and-suspenders check: make sure no process handle survived.
        await self._force_cleanup_active_async()

    def terminate_active_sync(self) -> None:
        """Synchronous emergency cleanup for ``atexit`` / signal shutdown."""
        cli_proc = self._active_cli_proc
        cli_pgid = self._active_cli_pgid
        lease = self._active_llm_lease
        if cli_proc is not None or cli_pgid is not None:
            try:
                terminate_process_group(
                    cli_proc,
                    pgid=cli_pgid,
                    timeout=2.0,
                    graceful_signal=signal.SIGTERM,
                )
            except Exception:
                pass
        if lease is not None:
            try:
                lease.close(timeout=2.0)
            except Exception:
                pass

    async def _force_cleanup_active_async(self) -> None:
        cli_proc = self._active_cli_proc
        cli_pgid = self._active_cli_pgid
        lease = self._active_llm_lease
        if cli_proc is not None or cli_pgid is not None:
            await async_terminate_process_group(
                cli_proc,
                pgid=cli_pgid,
                timeout=2.0,
                graceful_signal=signal.SIGTERM,
            )
            self._active_cli_proc = None
            self._active_cli_pgid = None
        if lease is not None:
            await lease.aclose(timeout=2.0)
            self._active_llm_lease = None

    def _build_cli_command(
        self,
        job: JobRecord,
        *,
        provider: str,
        base_url: str | None,
        model: str | None,
    ) -> list[str]:
        command = [
            self.config.python_executable,
            "-m",
            self.config.cli_module,
            "assembly-compose",
            "--provider",
            provider,
            "--quality",
            job.quality,
            "--output",
            str(job.output_dir),
        ]
        if base_url:
            command += ["--base-url", base_url]
        if model:
            command += ["--model", model]
        if job.seed is not None:
            command += ["--seed", str(job.seed)]
        if self.config.visual_review:
            command.append("--visual-review")
        if self.config.no_blender:
            command.append("--no-blender")
        if self.config.emit_progress_jsonl:
            command += ["--progress-jsonl", str(job.output_dir / "progress.jsonl")]
        command += ["--", job.prompt]
        return command

    def _build_cli_env(
        self,
        *,
        api_key: str | None,
        runtime: dict[str, str] | None,
    ) -> dict[str, str]:
        env = dict(os.environ)
        env.pop("LLAMA_API_KEY", None)
        if api_key is not None:
            env["SHAPEFORGE_LLAMA_API_KEY"] = api_key
        if runtime and (payload := runtime_payload(runtime)):
            env[RUNTIME_ENV] = payload
        return env

    async def _start_llm(self, output_dir: Path, cancel_event: asyncio.Event) -> LocalLLMLease:
        if self._llm_starter is not None:
            return await self._llm_starter(output_dir, cancel_event)
        return await start_local_llm_async(
            output_dir,
            executable=self.config.llm_executable,
            visual_review=self.config.visual_review,
            think_budget=self.config.think_budget,
            ready_timeout=self.config.llm_ready_timeout,
            cancel_event=cancel_event,
        )

    async def _spawn_cli(self, command: list[str], env: dict[str, str]) -> Any:
        if self._cli_spawner is not None:
            return await self._cli_spawner(command, env)
        return await asyncio.create_subprocess_exec(
            *command,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
            env=env,
        )

    def _handle_output_line(
        self,
        job: JobRecord,
        stream_name: str,
        raw_line: str,
        secrets_to_hide: tuple[str, ...],
    ) -> None:
        line = _redact_line(raw_line.rstrip("\r\n"), secrets_to_hide)
        if not line:
            return
        match = _PROGRESS_LINE_RE.match(line)
        if match is not None:
            progress = {
                "current_pass": match.group("pass"),
                "part_name": None if match.group("part") == "-" else match.group("part"),
                "completed_branches": int(match.group("done")),
                "total_branches": int(match.group("total")),
                "retries_used": int(match.group("retries")),
                "retry_limit": int(match.group("retry_limit")),
                "model_calls": int(match.group("calls")),
                "elapsed_seconds": float(match.group("seconds")),
                "triangles_used": int(match.group("tris")),
                "first_failure_reason": match.group("failure"),
            }
            job.progress.update(progress)
            if job.stage not in {"cancelling", "stopping_llm"}:
                job.stage = str(progress["current_pass"])
            self._emit(job, "progress", dict(job.progress))
            return
        if job.stage not in {"cancelling", "stopping_llm"} and not line.lower().startswith("[assembly round "):
            for pattern, label in _STAGE_HINTS:
                if pattern.search(line):
                    if job.stage != label:
                        job.stage = label
                        self._emit(job, "state", {"status": str(job.status), "stage": job.stage})
                    break
        self._emit(job, "log", {"stream": stream_name, "line": line[:1000]})

    async def _drain_stream(
        self,
        stream: Any,
        stream_name: str,
        job: JobRecord,
        log_path: Path,
        secrets_to_hide: tuple[str, ...],
    ) -> None:
        if stream is None:
            return
        while True:
            raw = await stream.readline()
            if not raw:
                break
            text = raw.decode("utf-8", "replace")
            redacted = _redact_line(text, secrets_to_hide)
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(redacted)
            self._handle_output_line(job, stream_name, redacted, secrets_to_hide)

    async def _tail_progress_jsonl(
        self,
        progress_path: Path,
        job: JobRecord,
        stop_event: asyncio.Event,
        secrets_to_hide: tuple[str, ...],
    ) -> None:
        """Tail structured JSONL progress events emitted by ``assembly-compose``."""
        offset = 0

        def _drain_new_lines() -> None:
            nonlocal offset
            if not progress_path.is_file():
                return
            try:
                with progress_path.open("rb") as handle:
                    handle.seek(offset)
                    chunk = handle.read()
                    offset = handle.tell()
            except OSError:
                return
            if not chunk:
                return
            for raw_line in chunk.decode("utf-8", "replace").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(payload, dict):
                    continue
                stage = payload.get("stage")
                step = payload.get("step")
                message = payload.get("message")
                cleaned: dict[str, Any] = {}
                if isinstance(stage, str) and stage.strip():
                    normalized_stage = _redact_line(stage.strip(), secrets_to_hide)
                    if normalized_stage != "Running" or job.stage in {"starting_llm", "running"}:
                        cleaned["stage"] = normalized_stage
                        if job.stage not in {"cancelling", "stopping_llm"}:
                            job.stage = normalized_stage
                if isinstance(step, str) and step.strip():
                    cleaned["step"] = _redact_line(step.strip(), secrets_to_hide)
                if isinstance(message, str) and message.strip():
                    cleaned["message"] = _redact_line(message.strip()[:500], secrets_to_hide)
                if cleaned:
                    job.progress.update(cleaned)
                    self._emit(job, "progress", cleaned)

        while not stop_event.is_set():
            _drain_new_lines()
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=0.15)
            except TimeoutError:
                pass
        _drain_new_lines()

    def _collect_artifacts(self, job: JobRecord) -> None:
        output_dir = job.output_dir
        if (rel := _relative_safe_path(output_dir, "llm.log")) is not None:
            job.artifacts["llm_log"] = rel
        if (rel := _relative_safe_path(output_dir, "cli.log")) is not None:
            job.artifacts["cli_log"] = rel

        report_path = _find_job_report(output_dir)
        if report_path is None:
            return
        job.report_path = report_path
        if (rel := _relative_safe_path(output_dir, str(report_path))) is not None:
            job.artifacts["report"] = rel
        try:
            report = read_json_object(report_path, max_bytes=_REPORT_MAX_BYTES)
        except (OSError, ValueError) as exc:
            job.warnings.append(f"Не удалось прочитать assembly_report.json: {exc}")
            return

        publication = report.get("publication")
        if isinstance(publication, dict):
            pub_status = publication.get("status")
            if isinstance(pub_status, str):
                job.publication_status = pub_status
        job.verdicts = extract_four_verdicts(report)

        outputs = report.get("outputs")
        if isinstance(outputs, dict):
            for key in ("glb", "blend", "render", "user_report", "scene", "plan", "geometry", "materials"):
                if (rel := _relative_safe_path(output_dir, outputs.get(key))) is not None:
                    job.artifacts[key] = rel

        report_error = report.get("error")
        if isinstance(report_error, str) and report_error.strip() and job.error is None:
            job.error = report_error.strip()

        materials = report.get("materials")
        if isinstance(materials, dict):
            for part_id, trace in materials.items():
                if isinstance(trace, dict):
                    for warning in trace.get("warnings") or ():
                        if isinstance(warning, str) and warning.strip():
                            job.warnings.append(f"{part_id}: {warning.strip()}")

    async def _run_job(self, job: JobRecord, cancel_event: asyncio.Event) -> None:
        job.output_dir.mkdir(parents=True, exist_ok=True)
        cli_log = job.output_dir / "cli.log"
        lease: LocalLLMLease | None = None
        cli_proc: Any = None
        cli_pgid: int | None = None
        secrets_to_hide: tuple[str, ...] = ()
        terminal_outcome: tuple[JobStatus, str, str] | None = None

        try:
            if self.config.mode == "local_llm":
                lease = await self._start_llm(job.output_dir, cancel_event)
                self._active_llm_lease = lease
                job.model = lease.model
                provider = "llamacpp"
                base_url: str | None = lease.base_url
                model: str | None = lease.model
                api_key: str | None = lease.api_key
                runtime: dict[str, str] | None = lease.runtime
                secrets_to_hide = (lease.api_key,)
            else:
                provider = self.config.provider
                base_url = self.config.base_url
                model = self.config.model
                api_key = self.config.api_key
                runtime = None
                job.model = model
                secrets_to_hide = (api_key,) if api_key else ()

            if cancel_event.is_set():
                terminal_outcome = (JobStatus.CANCELLED, "cancelled", "cancelled")
                return

            job.status = JobStatus.RUNNING
            job.stage = "running"
            self._emit(job, "state", {"status": str(job.status), "stage": job.stage, "model": job.model})

            command = self._build_cli_command(job, provider=provider, base_url=base_url, model=model)
            env = self._build_cli_env(api_key=api_key, runtime=runtime)
            cli_proc = await self._spawn_cli(command, env)
            cli_pgid = process_group_id(cli_proc)
            self._active_cli_proc = cli_proc
            self._active_cli_pgid = cli_pgid

            progress_stop = asyncio.Event()
            progress_task = asyncio.create_task(
                self._tail_progress_jsonl(
                    job.output_dir / "progress.jsonl",
                    job,
                    progress_stop,
                    secrets_to_hide,
                )
            )
            stdout_task = asyncio.create_task(
                self._drain_stream(getattr(cli_proc, "stdout", None), "stdout", job, cli_log, secrets_to_hide)
            )
            stderr_task = asyncio.create_task(
                self._drain_stream(getattr(cli_proc, "stderr", None), "stderr", job, cli_log, secrets_to_hide)
            )
            wait_task = asyncio.create_task(cli_proc.wait())
            cancel_task = asyncio.create_task(cancel_event.wait())

            try:
                done, pending = await asyncio.wait(
                    {wait_task, cancel_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                if cancel_task in done and cancel_event.is_set() and wait_task not in done:
                    job.stage = "cancelling"
                    self._emit(job, "state", {"status": str(job.status), "stage": job.stage})
                    await async_terminate_process_group(
                        cli_proc,
                        pgid=cli_pgid,
                        timeout=self.config.cancel_grace_seconds,
                        graceful_signal=signal.SIGINT,
                        escalate_signal=signal.SIGTERM,
                        escalate_timeout=3.0,
                    )
                    try:
                        await asyncio.wait_for(wait_task, timeout=2.0)
                    except (TimeoutError, asyncio.CancelledError):
                        pass
                else:
                    await wait_task
            finally:
                progress_stop.set()
                for stream_task in (stdout_task, stderr_task, progress_task):
                    try:
                        await asyncio.wait_for(stream_task, timeout=2.0)
                    except (TimeoutError, asyncio.CancelledError):
                        stream_task.cancel()

            job.exit_code = getattr(cli_proc, "returncode", None)
            self._collect_artifacts(job)

            if cancel_event.is_set() or job.exit_code == int(ExitCode.INTERRUPTED):
                terminal_outcome = (JobStatus.CANCELLED, "cancelled", "cancelled")
            elif job.exit_code in (int(ExitCode.OK), int(ExitCode.STOPPED_AT_PASS)):
                terminal_outcome = (JobStatus.COMPLETED, "completed", "done")
            else:
                if job.error is None:
                    job.error = f"assembly-compose завершился с кодом {job.exit_code}"
                terminal_outcome = (JobStatus.FAILED, "failed", "error")
        except LocalLLMCancelledError:
            self._collect_artifacts(job)
            terminal_outcome = (JobStatus.CANCELLED, "cancelled", "cancelled")
        except (LocalLLMError, OSError, ValueError, RuntimeError) as exc:
            job.error = _redact_line(str(exc), secrets_to_hide)
            self._collect_artifacts(job)
            terminal_outcome = (JobStatus.FAILED, "failed", "error")
        except asyncio.CancelledError:
            terminal_outcome = (JobStatus.CANCELLED, "cancelled", "cancelled")
        finally:
            # Always kill any surviving CLI / Blender process group first,
            # then unconditionally terminate the on-demand LLM server group and
            # release the single-slot lock BEFORE publishing the terminal event.
            # This guarantees that the moment a client observes completed/failed/
            # cancelled, no subprocesses remain and a follow-up submit succeeds.
            if cli_proc is not None or cli_pgid is not None:
                try:
                    await async_terminate_process_group(
                        cli_proc,
                        pgid=cli_pgid,
                        timeout=3.0,
                        graceful_signal=signal.SIGTERM,
                    )
                except Exception:
                    logger.exception("Failed while terminating CLI process group for %s", job.job_id)
            if lease is not None:
                job.stage = "stopping_llm"
                self._emit(job, "state", {"status": str(job.status), "stage": job.stage})
                try:
                    await lease.aclose(timeout=5.0)
                except Exception:
                    logger.exception("Failed while stopping local LLM server for %s", job.job_id)
            self._active_cli_proc = None
            self._active_cli_pgid = None
            self._active_llm_lease = None
            self._active_cancel_event = None
            if self._active_job_id == job.job_id:
                self._active_job_id = None
                self._active_task = None

            final_status, final_stage, final_event = terminal_outcome or (
                JobStatus.FAILED,
                "failed",
                "error",
            )
            job.status = final_status
            job.stage = final_stage
            job.finished_at = time.time()
            self._emit(job, final_event, job.to_dict())
            self._close_subscribers(job.job_id)
