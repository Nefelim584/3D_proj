"""Async JSON-RPC client for the persistent Blender daemon.

The daemon speaks newline-delimited JSON-RPC over stdin/stdout. This client owns
the subprocess, queues outgoing requests, matches responses to ids, supervises
the process, and restarts it after a crash.

Besides transport, the client is the first half of the Blender trust boundary:
every request is validated against the versioned RPC contract before it is
serialized, and an optional *assembly profile* narrows that contract to the
operations, paths, budgets and render settings a Text → 3D attempt needs. The
daemon repeats the same checks for direct RPC, so a caller cannot bypass them
by talking to Blender itself.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import time
from collections import deque
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .confinement import (
    IsolationUnavailable,
    LaunchPlan,
    ResourceLimits,
    plan_launch,
)
from .profile import (
    MAX_RESPONSE_BYTES,
    AssemblyProfile,
    ProfileError,
    frame_limit,
    validate_request,
)

logger = logging.getLogger("shapeforge.blender.client")

# Opt-in environment switch for unattended runs: when set to 1/true/yes, an
# assembly profile refuses to start without working OS confinement. The value
# is recorded in ``isolation_status`` either way.
REQUIRE_ISOLATION_ENV = "SHAPEFORGE_REQUIRE_BLENDER_ISOLATION"
# Passed to the daemon so it can arm the same profile for direct RPC.
ASSEMBLY_ENV_WORKSPACE = "SHAPEFORGE_ASSEMBLY_WORKSPACE"
ASSEMBLY_ENV_STRICT = "SHAPEFORGE_ASSEMBLY_STRICT"
ASSEMBLY_ENV_CONFINEMENT = "SHAPEFORGE_ASSEMBLY_CONFINEMENT"


def _env_flag(name: str, *, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _blender_daemon_command(executable: str) -> list[str]:
    """Default worker argv: factory startup, disabled Python autoexec."""
    return [
        executable,
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--python",
        str(Path(__file__).resolve().with_name("daemon.py")),
    ]


def _hardened_blender_command(command: list[str]) -> list[str]:
    """Add safety flags an external Blender ``command=`` may omit.

    Only an actual Blender executable is touched: a caller passing a wrapper or
    a test double keeps its argv intact, and an unrelated program never
    receives Blender flags. Existing flags are never duplicated.
    """
    if not command:
        return list(command)
    name = Path(command[0]).name.lower()
    if not name.startswith("blender"):
        return list(command)
    hardened = list(command)
    if "--factory-startup" not in hardened:
        hardened.insert(1, "--factory-startup")
    if "--disable-autoexec" not in hardened:
        hardened.insert(1, "--disable-autoexec")
    return hardened

DEFAULT_CALL_TIMEOUT = 60.0
DEFAULT_METHOD_TIMEOUTS: dict[str, float] = {
    "health_check": 10.0,
    "get_mesh": 30.0,
    "render": 1800.0,
    "export": 120.0,
    "export_part_materials_glb": 600.0,
}

# Production RPCs that change Blender scene data. Retrying any of these can
# duplicate a mutation, so ``call`` rejects opt-in retries for them.
MUTATING_METHODS = frozenset({
    "add_primitive",
    "add_family",
    "import_asset",
    "add_custom_mesh",
    "add_sdf_mesh",
    "add_geometry_nodes",
    "reload_geometry_nodes",
    "add_code_mesh",
    "boolean",
    "bevel",
    "transform",
    "add_procedural_material",
    "set_material",
    "set_camera",
    "set_lighting",
    "export_part_materials_glb",
    "clear_scene",
})

# RPCs whose result depends on the scene built by earlier calls. After the
# daemon is replaced these fail explicitly until ``clear_scene`` succeeds.
SCENE_DEPENDENT_METHODS = frozenset({
    "add_primitive",
    "add_family",
    "import_asset",
    "add_custom_mesh",
    "get_mesh",
    "add_sdf_mesh",
    "add_geometry_nodes",
    "reload_geometry_nodes",
    "add_code_mesh",
    "boolean",
    "bevel",
    "transform",
    "add_procedural_material",
    "set_material",
    "set_camera",
    "set_lighting",
    "render",
    "export",
    "export_part_materials_glb",
})


class BlenderDaemonError(RuntimeError):
    """A JSON-RPC error, a broken connection, or an unavailable daemon."""

    def __init__(self, message: str, *, code: int | None = None, data: Any = None):
        self.code = code
        self.data = data
        super().__init__(message)


class BlenderDaemonTimeout(TimeoutError):
    """The daemon did not answer within the requested deadline."""


class BlenderSceneLost(BlenderDaemonError):
    """The daemon was replaced and the previously built scene is gone."""

    def __init__(self, message: str, *, generation: int):
        super().__init__(message)
        self.generation = generation


class BlenderIsolationError(BlenderDaemonError):
    """Strict isolation was requested but no supported mechanism is usable."""


class BlenderDaemonClient:
    """Client for the Blender JSON-RPC daemon with a bounded request queue."""

    def __init__(
        self,
        *,
        auto_restart: bool = True,
        max_restarts: int = 3,
        restart_backoff: float = 0.5,
        max_inflight: int = 32,
        queue_size: int = 64,
        watchdog_interval: float = 5.0,
        health_timeout: float = 10.0,
        default_timeout: float = DEFAULT_CALL_TIMEOUT,
        method_timeouts: Mapping[str, float] | None = None,
        restart_window: float = 60.0,
        resource_limits: ResourceLimits | None = None,
    ) -> None:
        self.process: asyncio.subprocess.Process | None = None
        self._request_id = 0
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._ready = asyncio.Event()
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._writer_task: asyncio.Task[None] | None = None
        self._watchdog_task: asyncio.Task[None] | None = None
        self._write_queue: asyncio.Queue[tuple[int, bytes] | None] = asyncio.Queue(
            maxsize=queue_size
        )
        self._inflight = asyncio.Semaphore(max_inflight)
        self._inflight_count = 0
        self._startup_error: Exception | None = None
        self._stderr_tail: deque[str] = deque(maxlen=40)
        self._command: list[str] | None = None
        self._startup_timeout = 30.0
        self._auto_restart = auto_restart
        self._max_restarts = max_restarts
        self._restarts = 0
        self._restart_times: deque[float] = deque()
        self._restart_window = restart_window
        self._restart_backoff = restart_backoff
        self._watchdog_interval = watchdog_interval
        self._health_timeout = health_timeout
        self._default_timeout = default_timeout
        self._method_timeouts = {**DEFAULT_METHOD_TIMEOUTS, **(method_timeouts or {})}
        self._stopping = False
        self._starting = False
        self._stopped = False
        self._lifecycle_lock = asyncio.Lock()
        self.scene_lost = False
        self.scene_generation = 0
        self._state_unconfirmed: str | None = None
        self._unconfirmed_replacements = 0
        self._resource_limits = resource_limits or ResourceLimits()
        self._assembly_profile: AssemblyProfile | None = None
        self._assembly_root: Path | None = None
        self._launch_plan: LaunchPlan | None = None
        self._isolation_status: dict[str, object] = {
            "mode": "default",
            "confinement": "disabled",
            "enforced": False,
            "partial": False,
            "strict": False,
            "detail": "no assembly workspace; requests use the full validated RPC contract",
            "root": None,
            "limits": self._resource_limits.to_dict(),
        }

    @property
    def is_assembly(self) -> bool:
        """Whether the restricted assembly profile is active."""
        return self._assembly_profile is not None

    @property
    def assembly_root(self) -> Path | None:
        """The private writable root when the assembly profile is active."""
        return self._assembly_root

    @property
    def isolation_status(self) -> dict[str, object]:
        """Last known confinement status; retained after ``stop_daemon``."""
        return dict(self._isolation_status)

    @property
    def worker_pid(self) -> int | None:
        """PID of the live Blender daemon process, or None when stopped."""
        proc = self.process
        return proc.pid if (proc is not None and proc.returncode is None) else None

    @property
    def state_unconfirmed(self) -> str | None:
        """Reason the worker state is unconfirmed and requires process replacement."""
        return self._state_unconfirmed

    def mark_state_unconfirmed(self, reason: str) -> None:
        """Mark the worker as unconfirmed so the next use replaces its OS process."""
        self._state_unconfirmed = str(reason or "unconfirmed worker state")

    def worker_state(self) -> dict[str, Any]:
        """Diagnostic snapshot for resilience checks and memory attribution."""
        return {
            "pid": self.worker_pid,
            "is_running": self.is_running,
            "scene_generation": self.scene_generation,
            "scene_lost": self.scene_lost,
            "state_unconfirmed": self._state_unconfirmed,
            "unconfirmed_replacements": self._unconfirmed_replacements,
            "restarts_total": self._restarts,
            "inflight_count": self._inflight_count,
        }

    def enter_assembly_profile(
        self,
        workspace: str | Path,
        *,
        require_isolation: bool | None = None,
    ) -> dict[str, object]:
        """Activate the restricted assembly profile before the daemon starts.

        ``workspace`` is the private per-attempt root. It is created with mode
        ``0700`` when missing; a symlinked root is rejected so artifact paths
        cannot be redirected after validation. Restart is disabled because a
        validated scene cannot be restored mid-export. ``require_isolation``
        defaults to :data:`REQUIRE_ISOLATION_ENV`.
        """
        if self.is_running:
            raise BlenderDaemonError("cannot change the assembly profile while the daemon is running")
        root = Path(workspace)
        try:
            resolved = root.resolve(strict=False)
        except OSError as exc:
            raise ProfileError(f"assembly workspace is not usable: {exc}") from None
        if root.is_symlink():
            # Only the final component matters: validation, confinement and the
            # OS must agree on one root. Ancestor symlinks such as ``/tmp`` are
            # normalized by ``resolve`` and are not a redirection of the root.
            raise ProfileError("assembly workspace must not be a symlink")
        resolved.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not resolved.is_dir():
            raise ProfileError(f"assembly workspace is not a directory: {resolved}")
        (resolved / "home").mkdir(mode=0o700, exist_ok=True)
        (resolved / "tmp").mkdir(mode=0o700, exist_ok=True)
        if require_isolation is None:
            require_isolation = _env_flag(REQUIRE_ISOLATION_ENV, default=False)
        self._assembly_root = resolved
        self._assembly_profile = AssemblyProfile(root=resolved, strict=bool(require_isolation))
        self._auto_restart = False
        self._isolation_status = {
            "mode": "assembly",
            "confinement": "pending",
            "enforced": False,
            "partial": False,
            "strict": bool(require_isolation),
            "detail": "assembly profile armed; the worker has not started yet",
            "root": str(resolved),
            "limits": self._resource_limits.to_dict(),
        }
        return dict(self._isolation_status)

    def _build_launch_plan(self, command: list[str]) -> LaunchPlan:
        """Derive the confined launch plan, recording the honest status."""
        if not self.is_assembly:
            plan = LaunchPlan(
                command=list(command), env={}, limits=self._resource_limits,
                mode="default", confinement="disabled", confined=False, partial=False,
                detail=str(self._isolation_status["detail"]),
            )
            self._launch_plan = plan
            return plan
        profile = self._assembly_profile
        assert profile is not None
        try:
            plan = plan_launch(
                command,
                root=profile.root,
                require_isolation=profile.strict,
                limits=self._resource_limits,
            )
        except IsolationUnavailable as exc:
            self._isolation_status = {
                **self._isolation_status,
                "confinement": "unavailable",
                "enforced": False,
                "detail": str(exc),
            }
            raise BlenderIsolationError(f"strict Blender isolation is unavailable: {exc}") from None
        plan.env[ASSEMBLY_ENV_WORKSPACE] = str(profile.root)
        plan.env[ASSEMBLY_ENV_CONFINEMENT] = plan.confinement
        if profile.strict:
            plan.env[ASSEMBLY_ENV_STRICT] = "1"
        self._launch_plan = plan
        self._isolation_status = plan.status(strict=profile.strict)
        if not plan.confined:
            logger.warning(
                "Blender worker is NOT isolated (%s): %s", plan.confinement, plan.detail
            )
        return plan

    @property
    def restarts_in_window(self) -> int:
        """Number of real restart attempts inside the current window."""
        self._prune_restart_times()
        return len(self._restart_times)

    def _prune_restart_times(self, now: float | None = None) -> None:
        current = time.monotonic() if now is None else now
        while self._restart_times and current - self._restart_times[0] > self._restart_window:
            self._restart_times.popleft()

    def _resolve_timeout(self, method: str, timeout: float | None) -> float:
        if timeout is not None:
            return float(timeout)
        return float(self._method_timeouts.get(method, self._default_timeout))

    @property
    def is_running(self) -> bool:
        return self.process is not None and self.process.returncode is None

    async def start_daemon(
        self,
        blender_executable: str = "blender",
        *,
        command: list[str] | None = None,
        startup_timeout: float = 30.0,
        auto_restart: bool | None = None,
        assembly_workspace: str | Path | None = None,
        require_isolation: bool | None = None,
    ) -> None:
        """Start Blender with the daemon script and wait for its ready message.

        Start, restart, and stop are serialized through one lifecycle lock,
        so a direct start cannot race a watchdog restart into a second
        process. An explicit start also clears the stopped latch armed by
        ``stop_daemon``; it is the only way to run a stopped daemon again.

        ``assembly_workspace`` activates the restricted assembly profile before
        spawning (see :meth:`enter_assembly_profile`). ``require_isolation``
        overrides :data:`REQUIRE_ISOLATION_ENV`; when isolation is required and
        unavailable, or an assembly workspace is given with ``auto_restart``
        explicitly enabled, the start fails.
        """
        async with self._lifecycle_lock:
            if assembly_workspace is not None:
                self.enter_assembly_profile(
                    assembly_workspace, require_isolation=require_isolation
                )
            self._stopped = False
            await self._start_locked(
                blender_executable,
                command=command,
                startup_timeout=startup_timeout,
                auto_restart=auto_restart,
            )

    async def _start_locked(
        self,
        blender_executable: str = "blender",
        *,
        command: list[str] | None = None,
        startup_timeout: float = 30.0,
        auto_restart: bool | None = None,
    ) -> None:
        """Spawn the daemon and wait for its ready message (lock held)."""
        if auto_restart is not None:
            if self.is_assembly and auto_restart:
                raise BlenderDaemonError(
                    "the assembly profile requires auto_restart=False: a replaced daemon "
                    "cannot restore the validated scene mid-export"
                )
            self._auto_restart = auto_restart
        if self.is_running:
            return
        if self.process is not None:
            await self._terminate_process()

        if command is None:
            executable = shutil.which(blender_executable) or blender_executable
            command = _blender_daemon_command(executable)
        elif self.is_assembly:
            command = _hardened_blender_command(command)

        plan = self._build_launch_plan(command)
        self._command = list(command)
        self._startup_timeout = startup_timeout
        self._stopping = False
        self._starting = True

        spawn_kwargs: dict[str, Any] = {
            "stdin": asyncio.subprocess.PIPE,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
        }
        if self.is_assembly:
            # Limits travel as env values and are applied by the worker before
            # it reads any request; ``preexec_fn`` is unsafe in a threaded host.
            spawn_kwargs["env"] = {**plan.env, **plan.limits.to_env()}
            # Bound a single response line so a runaway readback cannot grow
            # the reader buffer without limit.
            spawn_kwargs["limit"] = MAX_RESPONSE_BYTES
        try:
            self.process = await asyncio.create_subprocess_exec(*plan.command, **spawn_kwargs)
        except (OSError, ValueError) as exc:
            self._starting = False
            self.process = None
            raise BlenderDaemonError(f"Failed to start Blender daemon: {exc}") from exc
        except BaseException:
            self._starting = False
            raise

        self._fail_pending(
            BlenderDaemonError("Blender daemon is restarting; the request was interrupted")
        )
        self._ready.clear()
        self._startup_error = None
        self._stderr_tail.clear()
        self._drop_queued_writes()
        self._reader_task = asyncio.create_task(self._read_loop(), name="blender-daemon-reader")
        self._stderr_task = asyncio.create_task(self._drain_stderr(), name="blender-daemon-stderr")
        if self._writer_task is None or self._writer_task.done():
            self._writer_task = asyncio.create_task(self._writer_loop(), name="blender-daemon-writer")
        if self._auto_restart and (self._watchdog_task is None or self._watchdog_task.done()):
            self._watchdog_task = asyncio.create_task(
                self._watchdog_loop(), name="blender-daemon-watchdog"
            )

        try:
            await asyncio.wait_for(self._ready.wait(), timeout=startup_timeout)
        except TimeoutError:
            self._starting = False
            await self._stop_locked()
            raise BlenderDaemonTimeout(
                f"Blender daemon did not become ready within {startup_timeout:g}s"
            ) from None
        except BaseException:
            self._starting = False
            await self._stop_locked()
            raise

        if self._startup_error is not None:
            self._starting = False
            error = self._startup_error
            await self._stop_locked()
            raise BlenderDaemonError(f"Blender daemon failed to start: {error}") from error

        self._starting = False
        self.scene_generation += 1

    async def call(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
        retries: int = 0,
        retry_on_timeout: bool = False,
        retry_delay: float = 0.05,
    ) -> Any:
        """Queue one RPC method and return its result.

        Multiple callers may use ``call`` concurrently. The daemon executes
        requests serially; this client bounds in-flight requests and serializes
        writes through a queue. Every call has a finite deadline (``timeout`` or
        a method default) that covers waiting for an in-flight slot, enqueueing,
        restarting, and waiting for the response.

        ``retries`` retries transport failures (closed pipe, restart, daemon
        unavailable) but never JSON-RPC application errors or scene-loss
        errors. Retrying a scene-mutating method is rejected: the daemon may
        still execute the abandoned or delivered request. ``retry_on_timeout``
        is likewise opt-in for idempotent reads only.

        In the assembly profile every request is validated against the
        versioned contract before it is serialized, and the daemon validates
        every request again before dispatch. A disallowed method, path,
        argument or budget raises
        :class:`~shapeforge.blender.profile.ProfileError` (a ``ValueError``)
        and nothing is sent to Blender.
        """
        if method in MUTATING_METHODS and (retries > 0 or retry_on_timeout):
            raise ValueError(
                f"Blender RPC {method!r} mutates the scene; retries are not allowed"
            )
        profile = self._assembly_profile
        # The assembly profile is the narrowed, strict contract: reject before
        # serialization. The default contract is enforced by the daemon, which
        # validates every request (including direct ones) before dispatch.
        triangles = (
            validate_request(method, {} if params is None else params, assembly=profile)
            if profile is not None
            else 0
        )
        effective_timeout = self._resolve_timeout(method, timeout)
        attempts = max(0, int(retries)) + 1
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                result = await self._call_once(method, params, effective_timeout)
                if profile is not None:
                    profile.record(method, triangles)
                return result
            except BlenderSceneLost:
                raise
            except BlenderDaemonError as exc:
                if exc.code is not None or attempt + 1 >= attempts:
                    raise
                last_error = exc
            except BlenderDaemonTimeout:
                if not retry_on_timeout or attempt + 1 >= attempts:
                    raise
                last_error = BlenderDaemonError(
                    f"Blender daemon call {method!r} timed out; retrying"
                )
            if retry_delay > 0:
                await asyncio.sleep(retry_delay * (2 ** attempt))
        assert last_error is not None
        raise last_error

    def _guard_scene(self, method: str) -> None:
        if self.scene_lost and method in SCENE_DEPENDENT_METHODS:
            raise BlenderSceneLost(
                f"Blender daemon scene generation {self.scene_generation} was lost; "
                f"{method!r} needs the scene rebuilt from its specification. "
                "Call clear_scene() before scene-dependent RPCs.",
                generation=self.scene_generation,
            )

    async def _call_once(
        self,
        method: str,
        params: dict[str, Any] | None,
        timeout: float,
    ) -> Any:
        try:
            async with asyncio.timeout(timeout):
                self._guard_scene(method)
                await self._ensure_available()
                self._guard_scene(method)
                async with self._inflight:
                    self._inflight_count += 1
                    request_id = 0
                    try:
                        process = self.process
                        if process is None or process.returncode is not None:
                            raise BlenderDaemonError("Blender daemon is not running")
                        if not self._ready.is_set():
                            raise BlenderDaemonError("Blender daemon is not ready")
                        self._guard_scene(method)

                        self._request_id += 1
                        request_id = self._request_id
                        request = {
                            "jsonrpc": "2.0",
                            "id": request_id,
                            "method": method,
                            "params": params or {},
                        }
                        loop = asyncio.get_running_loop()
                        future: asyncio.Future[Any] = loop.create_future()
                        self._pending[request_id] = future
                        payload = (json.dumps(request, allow_nan=False) + "\n").encode("utf-8")
                        frame_cap = frame_limit(self._assembly_profile is not None)
                        if len(payload) > frame_cap:
                            raise ProfileError(
                                f"RPC {method!r} serializes to {len(payload)} bytes; "
                                f"limit is {frame_cap}"
                            )
                        await self._write_queue.put((request_id, payload))
                        result = await future
                        if method == "clear_scene" and self.process is process:
                            self.scene_lost = False
                        return result
                    finally:
                        if request_id:
                            self._pending.pop(request_id, None)
                        self._inflight_count -= 1
        except asyncio.CancelledError:
            # External cancellation of an in-flight RPC leaves Blender in an unconfirmed
            # state: the next operation MUST replace the worker OS process.
            if self.is_running:
                self._state_unconfirmed = f"cancelled mid-flight during {method!r}"
            raise
        except BlenderDaemonTimeout:
            if method in MUTATING_METHODS:
                self._state_unconfirmed = f"timed out during mutating RPC {method!r}"
            raise
        except TimeoutError:
            if method in MUTATING_METHODS:
                self._state_unconfirmed = f"timed out during mutating RPC {method!r}"
            raise BlenderDaemonTimeout(
                f"Blender daemon call {method!r} timed out after {timeout:g}s"
            ) from None

    async def health_check(self, *, timeout: float | None = None) -> dict[str, Any]:
        """Call the daemon's health endpoint."""
        return await self.call("health_check", {}, timeout=timeout)

    async def verify_clean_or_replace(self, *, timeout: float | None = None) -> dict[str, Any]:
        """Confirm the worker is healthy and clean, replacing its process if unconfirmed."""
        if self._state_unconfirmed is not None:
            reason = self._state_unconfirmed
            await self._replace_unconfirmed(reason)
            return {
                "replaced": True,
                "reason": reason,
                "pid": self.worker_pid,
                "scene_lost": self.scene_lost,
            }
        try:
            health = await self.health_check(timeout=timeout or self._health_timeout)
        except Exception as exc:
            reason = f"health verification failed ({type(exc).__name__}: {exc})"
            await self._replace_unconfirmed(reason)
            return {
                "replaced": True,
                "reason": reason,
                "pid": self.worker_pid,
                "scene_lost": self.scene_lost,
            }
        if not isinstance(health, dict) or health.get("status") != "healthy":
            reason = f"unhealthy status: {health!r}"
            await self._replace_unconfirmed(reason)
            return {
                "replaced": True,
                "reason": reason,
                "pid": self.worker_pid,
                "scene_lost": self.scene_lost,
            }
        return {"replaced": False, "pid": self.worker_pid, "health": health, "scene_lost": self.scene_lost}

    async def _replace_unconfirmed(self, reason: str) -> None:
        logger.warning("Replacing Blender worker in unconfirmed state: %s", reason)
        if not self._auto_restart:
            await self._terminate_process()
            self._state_unconfirmed = None
            if self.scene_generation > 0:
                self.scene_lost = True
            raise BlenderDaemonError(
                f"Blender worker state unconfirmed ({reason}) and auto-restart is disabled; process killed"
            )
        await self._restart(force=True)
        self._state_unconfirmed = None
        self._unconfirmed_replacements += 1

    async def stop_daemon(self, timeout: float = 5.0) -> None:
        """Stop the daemon and cancel all queue/supervision tasks.

        Stop is terminal: the stopped latch is armed before any waiting, an
        in-flight watchdog restart aborts at its next checkpoint (or is
        waited out under the lifecycle lock if it already spawned, bounded
        by the startup timeout), and later calls fail instead of
        resurrecting the daemon. Only an explicit ``start_daemon()`` clears
        the latch.
        """
        self._stopped = True
        watchdog = self._watchdog_task
        if watchdog is not None and not watchdog.done() and watchdog is not asyncio.current_task():
            watchdog.cancel()
            await asyncio.gather(watchdog, return_exceptions=True)
        async with self._lifecycle_lock:
            await self._stop_locked(timeout=timeout)

    async def _stop_locked(self, timeout: float = 5.0) -> None:
        """Kill the process and reap supervision tasks (lock held).

        Does not arm the stopped latch: startup failures inside a restart
        must leave auto-restart armed for the next attempt. When the watchdog
        itself is stopping a failed spawn, it is excluded from cancellation
        so it survives to supervise the next retry.
        """
        self._stopping = True
        self._starting = False
        process = self.process
        if process is None:
            self._stopping = False
            return

        for future in self._pending.values():
            if not future.done():
                future.set_exception(BlenderDaemonError("Blender daemon stopped"))
        self._pending.clear()

        if process.stdin is not None and not process.stdin.is_closing():
            process.stdin.close()

        if process.returncode is None:
            try:
                await asyncio.wait_for(process.wait(), timeout)
            except TimeoutError:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 2.0)
                except TimeoutError:
                    process.kill()
                    await process.wait()

        current = asyncio.current_task()
        tasks = [
            task
            for task in (self._reader_task, self._stderr_task, self._writer_task)
            if task is not None
        ]
        if self._watchdog_task is not None and self._watchdog_task is not current:
            tasks.append(self._watchdog_task)
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        self.process = None
        self._reader_task = None
        self._stderr_task = None
        self._writer_task = None
        if self._watchdog_task is not current:
            self._watchdog_task = None
        self._ready.clear()
        self._drop_queued_writes()
        self._stopping = False

    async def __aenter__(self) -> BlenderDaemonClient:
        await self.start_daemon()
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.stop_daemon()

    # ─── supervision ───────────────────────────────────────────────────

    def _fail_pending(self, error: Exception) -> None:
        for future in self._pending.values():
            if not future.done():
                future.set_exception(error)
        self._pending.clear()

    def _drop_queued_writes(self) -> None:
        while True:
            try:
                self._write_queue.get_nowait()
            except asyncio.QueueEmpty:
                return

    async def _cancel_generation_tasks(self) -> None:
        tasks = [
            task
            for task in (self._reader_task, self._stderr_task)
            if task is not None
        ]
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._reader_task = None
        self._stderr_task = None

    async def _terminate_process(self) -> None:
        """Fail pending calls, kill a live process, and reap old tasks."""
        self._fail_pending(
            BlenderDaemonError("Blender daemon was replaced; the request was interrupted")
        )
        self._drop_queued_writes()

        process = self.process
        if process is not None:
            if process.stdin is not None and not process.stdin.is_closing():
                process.stdin.close()
            if process.returncode is None:
                try:
                    await asyncio.wait_for(process.wait(), 0.5)
                except TimeoutError:
                    process.terminate()
                    try:
                        await asyncio.wait_for(process.wait(), 2.0)
                    except TimeoutError:
                        process.kill()
                        await process.wait()

        await self._cancel_generation_tasks()
        self.process = None
        self._ready.clear()

    def _stopped_error(self) -> BlenderDaemonError:
        return BlenderDaemonError(
            "Blender daemon was stopped; call start_daemon() to start it again"
        )

    async def _ensure_available(self) -> None:
        if self._stopped:
            raise self._stopped_error()
        if self._state_unconfirmed is not None:
            await self._replace_unconfirmed(self._state_unconfirmed)
            return
        if self.is_running and self._ready.is_set():
            return
        if self._stopping:
            raise BlenderDaemonError("Blender daemon is stopping")
        if self.process is None and self._command is None:
            raise BlenderDaemonError(
                "Blender daemon is not running; call start_daemon() first"
            )
        if not self._auto_restart:
            raise BlenderDaemonError("Blender daemon is not running and auto-restart is disabled")
        await self._restart()

    async def _restart(
        self,
        *,
        force: bool = False,
        expected_process: asyncio.subprocess.Process | None = None,
    ) -> None:
        """Replace the daemon process; serialized by the lifecycle lock."""
        async with self._lifecycle_lock:
            if force and expected_process is not None:
                if self.process is not expected_process or self._inflight_count > 0:
                    return
            if not force and self.is_running and self._ready.is_set():
                return
            if self._command is None:
                raise BlenderDaemonError("No daemon command was recorded for auto-restart")
            if self._stopped:
                raise self._stopped_error()
            if self.scene_generation > 0:
                self.scene_lost = True

            now = time.monotonic()
            self._prune_restart_times(now)
            if len(self._restart_times) >= self._max_restarts:
                raise BlenderDaemonError(
                    f"Blender daemon restart limit reached "
                    f"({self._max_restarts} in {self._restart_window:g}s)"
                )

            if self.process is not None:
                await self._terminate_process()

            attempt = len(self._restart_times) + 1
            delay = self._restart_backoff * (2 ** (attempt - 1))
            if delay > 0:
                await asyncio.sleep(delay)
            if self._stopped:
                # stop_daemon() ran while this restart waited in backoff:
                # abort instead of spawning a replacement generation.
                raise self._stopped_error()
            self._restart_times.append(time.monotonic())
            self._restarts += 1
            logger.warning(
                "Restarting Blender daemon (attempt %s within %gs)",
                attempt,
                self._restart_window,
            )
            await self._start_locked(
                command=self._command,
                startup_timeout=self._startup_timeout,
            )

    async def _watchdog_loop(self) -> None:
        while not self._stopping:
            try:
                await asyncio.sleep(self._watchdog_interval)
                if self._stopping:
                    return
                if self._starting:
                    continue
                if not self.is_running:
                    logger.warning("Blender daemon exited; restarting")
                    try:
                        await self._restart()
                    except Exception as exc:
                        logger.error("Blender daemon restart failed: %s", exc)
                    continue
                if not self._ready.is_set():
                    logger.warning("Blender daemon is not ready; replacing")
                    try:
                        await self._restart(force=True)
                    except Exception as exc:
                        logger.error("Blender daemon restart failed: %s", exc)
                    continue
                if self._inflight_count == 0:
                    probe_process = self.process
                    probe_generation = self.scene_generation
                    try:
                        await self.health_check(timeout=self._health_timeout)
                    except Exception as exc:
                        logger.warning("Blender daemon health check failed: %s", exc)
                        # A new call may have started while the probe was in
                        # flight; only replace the same idle generation.
                        if (
                            not self._stopping
                            and self.is_running
                            and self._ready.is_set()
                            and self._inflight_count == 0
                            and self.process is probe_process
                            and self.scene_generation == probe_generation
                        ):
                            try:
                                await self._restart(
                                    force=True, expected_process=probe_process
                                )
                            except Exception as restart_exc:
                                logger.error("Blender daemon restart failed: %s", restart_exc)
            except asyncio.CancelledError:
                return
            except Exception:
                logger.exception("Unexpected error in Blender daemon watchdog")

    # ─── transport ─────────────────────────────────────────────────────

    async def _writer_loop(self) -> None:
        while True:
            item = await self._write_queue.get()
            if item is None:
                return
            request_id, payload = item
            process = self.process
            if process is None or process.returncode is not None or process.stdin is None:
                future = self._pending.pop(request_id, None)
                if future is not None and not future.done():
                    future.set_exception(BlenderDaemonError("Blender daemon is not running"))
                continue
            try:
                process.stdin.write(payload)
                await process.stdin.drain()
            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                future = self._pending.pop(request_id, None)
                if future is not None and not future.done():
                    future.set_exception(BlenderDaemonError(f"Blender daemon write failed: {exc}"))

    async def _read_loop(self) -> None:
        process = self.process
        if process is None or process.stdout is None:
            return

        while True:
            try:
                line = await process.stdout.readline()
            except ValueError:
                logger.error("Blender daemon response exceeded the %s-byte limit", MAX_RESPONSE_BYTES)
                break
            if not line:
                break
            text = line.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            try:
                message = json.loads(text)
            except json.JSONDecodeError:
                logger.warning("Ignoring non-JSON line from Blender daemon: %s", text[:500])
                continue

            message_id = message.get("id")
            if message_id == 0:
                result = message.get("result") or {}
                if result.get("status") == "ready":
                    self._ready.set()
                else:
                    self._startup_error = BlenderDaemonError(f"Unexpected ready message: {message}")
                    self._ready.set()
                continue

            if not isinstance(message_id, int):
                logger.warning("Ignoring daemon message without an integer id: %s", text[:500])
                continue

            future = self._pending.pop(message_id, None)
            if future is None or future.done():
                logger.debug("Discarding late response for request %s", message_id)
                continue

            error = message.get("error")
            if error:
                future.set_exception(
                    BlenderDaemonError(
                        str(error.get("message", "Blender daemon error")),
                        code=error.get("code"),
                        data=error.get("data"),
                    )
                )
            else:
                future.set_result(message.get("result"))

        stderr_tail = "\n".join(self._stderr_tail)
        message = "Blender daemon closed stdout"
        if stderr_tail:
            message = f"{message}\n{stderr_tail}"
        error = BlenderDaemonError(message)
        self._startup_error = self._startup_error or error
        if self._ready.is_set():
            self._ready.clear()
        else:
            self._ready.set()
        for future in self._pending.values():
            if not future.done():
                future.set_exception(error)
        self._pending.clear()

    async def _drain_stderr(self) -> None:
        process = self.process
        if process is None or process.stderr is None:
            return
        while True:
            line = await process.stderr.readline()
            if not line:
                return
            text = line.decode("utf-8", errors="replace").rstrip()
            if text:
                self._stderr_tail.append(text)
                logger.debug("blender daemon: %s", text)
