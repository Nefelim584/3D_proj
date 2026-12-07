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
from collections import deque
from pathlib import Path
from typing import Any

logger = logging.getLogger("shapeforge.blender.client")


class BlenderDaemonError(RuntimeError):
    """A JSON-RPC error, a broken connection, or an unavailable daemon."""

    def __init__(self, message: str, *, code: int | None = None, data: Any = None):
        self.code = code
        self.data = data
        super().__init__(message)


class BlenderDaemonTimeout(TimeoutError):
    """The daemon did not answer within the requested deadline."""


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
        self._restart_backoff = restart_backoff
        self._watchdog_interval = watchdog_interval
        self._health_timeout = health_timeout
        self._stopping = False
        self._restart_lock = asyncio.Lock()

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
        """Start Blender with the daemon script and wait for its ready message."""
        if auto_restart is not None:
            self._auto_restart = auto_restart
        if self.is_running:
            return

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

        try:
            self.process = await asyncio.create_subprocess_exec(
                *command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except (OSError, ValueError) as exc:
            self.process = None
            raise BlenderDaemonError(f"Failed to start Blender daemon: {exc}") from exc

        self._pending.clear()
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
            await self.stop_daemon()
            raise BlenderDaemonTimeout(
                f"Blender daemon did not become ready within {startup_timeout:g}s"
            ) from None
        except BaseException:
            await self.stop_daemon()
            raise

        if self._startup_error is not None:
            error = self._startup_error
            await self.stop_daemon()
            raise BlenderDaemonError(f"Blender daemon failed to start: {error}") from error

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
        writes through a queue. A timeout abandons only that caller's future.

        ``retries`` retries transport failures (closed pipe, restart, daemon
        unavailable) but never JSON-RPC application errors. Retrying a timed-out
        call is unsafe for non-idempotent methods because the daemon may still
        execute the abandoned request; opt in with ``retry_on_timeout`` only for
        idempotent RPCs.
        """
        attempts = max(0, int(retries)) + 1
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                return await self._call_once(method, params, timeout)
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
            await self._ensure_available()
        assert last_error is not None
        raise last_error

    async def _call_once(
        self,
        method: str,
        params: dict[str, Any] | None,
        timeout: float | None,
    ) -> Any:
        await self._ensure_available()
        async with self._inflight:
            self._inflight_count += 1
            request_id = 0
            try:
                process = self.process
                if process is None or process.returncode is not None:
                    raise BlenderDaemonError("Blender daemon is not running")
                if not self._ready.is_set():
                    raise BlenderDaemonError("Blender daemon is not ready")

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

                if timeout is None:
                    return await future
                try:
                    return await asyncio.wait_for(future, timeout)
                except TimeoutError:
                    raise BlenderDaemonTimeout(
                        f"Blender daemon call {method!r} timed out after {timeout:g}s"
                    ) from None
            finally:
                if request_id:
                    self._pending.pop(request_id, None)
                self._inflight_count -= 1

    async def health_check(self, *, timeout: float | None = None) -> dict[str, Any]:
        """Call the daemon's health endpoint."""
        return await self.call("health_check", {}, timeout=timeout)

    async def stop_daemon(self, timeout: float = 5.0) -> None:
        """Stop the daemon and cancel all queue/supervision tasks."""
        self._stopping = True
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

        tasks = [
            task
            for task in (
                self._reader_task,
                self._stderr_task,
                self._writer_task,
                self._watchdog_task,
            )
            if task is not None
        ]
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        self.process = None
        self._reader_task = None
        self._stderr_task = None
        self._writer_task = None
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

    def _drop_queued_writes(self) -> None:
        while True:
            try:
                self._write_queue.get_nowait()
            except asyncio.QueueEmpty:
                return

    async def _ensure_available(self) -> None:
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

    async def _restart(self) -> None:
        async with self._restart_lock:
            if self.is_running and self._ready.is_set():
                return
            if self._command is None:
                raise BlenderDaemonError("No daemon command was recorded for auto-restart")
            if self._restarts >= self._max_restarts:
                raise BlenderDaemonError(
                    f"Blender daemon restart limit reached ({self._max_restarts})"
                )
            self._restarts += 1
            delay = self._restart_backoff * (2 ** (self._restarts - 1))
            logger.warning("Restarting Blender daemon (attempt %s)", self._restarts)
            if delay > 0:
                await asyncio.sleep(delay)
            await self.start_daemon(
                command=self._command,
                startup_timeout=self._startup_timeout,
            )

    async def _watchdog_loop(self) -> None:
        while not self._stopping:
            try:
                await asyncio.sleep(self._watchdog_interval)
                if self._stopping:
                    return
                if not self.is_running:
                    logger.warning("Blender daemon exited; restarting")
                    try:
                        await self._restart()
                    except Exception as exc:
                        logger.error("Blender daemon restart failed: %s", exc)
                    continue
                if self._inflight_count == 0:
                    try:
                        await self.health_check(timeout=self._health_timeout)
                    except Exception as exc:
                        logger.warning("Blender daemon health check failed: %s", exc)
                        try:
                            await self._restart()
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
