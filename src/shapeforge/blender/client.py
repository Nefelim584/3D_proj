"""Async JSON-RPC client for the persistent Blender daemon.

The daemon speaks newline-delimited JSON-RPC over stdin/stdout. This client owns
the subprocess, queues outgoing requests, matches responses to ids, supervises
the process, and restarts it after a crash.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import time
from collections import deque
from collections.abc import Mapping
from pathlib import Path
from typing import Any

logger = logging.getLogger("shapeforge.blender.client")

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
    ) -> None:
        """Start Blender with the daemon script and wait for its ready message.

        Start, restart, and stop are serialized through one lifecycle lock,
        so a direct start cannot race a watchdog restart into a second
        process. An explicit start also clears the stopped latch armed by
        ``stop_daemon``; it is the only way to run a stopped daemon again.
        """
        async with self._lifecycle_lock:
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
            self._auto_restart = auto_restart
        if self.is_running:
            return
        if self.process is not None:
            await self._terminate_process()

        if command is None:
            executable = shutil.which(blender_executable) or blender_executable
            daemon_script = Path(__file__).resolve().with_name("daemon.py")
            command = [
                executable,
                "--background",
                "--factory-startup",
                "--python",
                str(daemon_script),
            ]
        self._command = list(command)
        self._startup_timeout = startup_timeout
        self._stopping = False
        self._starting = True

        try:
            self.process = await asyncio.create_subprocess_exec(
                *command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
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
        """
        if method in MUTATING_METHODS and (retries > 0 or retry_on_timeout):
            raise ValueError(
                f"Blender RPC {method!r} mutates the scene; retries are not allowed"
            )
        effective_timeout = self._resolve_timeout(method, timeout)
        attempts = max(0, int(retries)) + 1
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                return await self._call_once(method, params, effective_timeout)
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
                        await self._write_queue.put(
                            (request_id, (json.dumps(request) + "\n").encode("utf-8"))
                        )
                        result = await future
                        if method == "clear_scene" and self.process is process:
                            self.scene_lost = False
                        return result
                    finally:
                        if request_id:
                            self._pending.pop(request_id, None)
                        self._inflight_count -= 1
        except BlenderDaemonTimeout:
            raise
        except TimeoutError:
            raise BlenderDaemonTimeout(
                f"Blender daemon call {method!r} timed out after {timeout:g}s"
            ) from None

    async def health_check(self, *, timeout: float | None = None) -> dict[str, Any]:
        """Call the daemon's health endpoint."""
        return await self.call("health_check", {}, timeout=timeout)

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
            line = await process.stdout.readline()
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
