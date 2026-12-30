"""Shared on-demand local llama.cpp launcher, runtime discovery, and process-group cleanup.

Used by both ``scripts/t3d.py`` and the optional browser UI runner so a local
``llm`` / ``llama-server`` process lives strictly for one job and is guaranteed
to terminate (along with its entire process group) on completion, failure,
cancellation, or shutdown.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import signal
import socket
import stat
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from .llm_clients import (
    LOCAL_LLAMA_CONTEXT_TOKENS,
    LOCAL_LLAMA_REPLY_TOKENS,
    LOCAL_LLAMA_THINK_BUDGET_TOKENS,
)
from .wire_json import decode_json_object

logger = logging.getLogger(__name__)

RUNTIME_ENV = "SHAPEFORGE_ASSEMBLY_RUNTIME"
RUNTIME_MAX_BYTES = 4096
PROPS_MAX_BYTES = 65_536
PROPS_TIMEOUT_SECONDS = 5.0
MODELS_MAX_BYTES = 65_536
WAIT_READY_TIMEOUT_SECONDS = 90.0
HASH_CHUNK_BYTES = 4 * 1024 * 1024
VERSION_TIMEOUT_SECONDS = 5
MODEL_SUFFIX = ".gguf"
MODEL_PATH_MAX_BYTES = 4096

_DIGEST = re.compile(r"^[0-9a-f]{64}$")

# The version probe runs a local binary; it needs its own directory on PATH and
# nothing that could identify a user or a provider account.
PROBE_ENV = frozenset({"PATH", "HOME", "LANG", "LC_ALL", "TMPDIR"})

# The model process needs launcher settings, not tracing or provider credentials.
LAUNCHER_ENV_ALLOWLIST = frozenset(
    {
        "PATH",
        "HOME",
        "LANG",
        "LC_ALL",
        "TMPDIR",
        "LLAMA_SERVER",
        "LLAMA_CLI",
        "THREADS",
        "THREADS_BATCH",
        "NGL",
        "QWEN35_4B_UC_PATH",
    }
)


class LocalLLMError(RuntimeError):
    """Raised when starting or querying the local on-demand LLM server fails."""


class LocalLLMCancelledError(LocalLLMError):
    """Raised when starting the local on-demand LLM server is cancelled."""


def validate_think_budget(raw: str | None) -> str:
    """Validate ``LLAMA_ARG_THINK_BUDGET`` and return its normalized string value."""
    if raw is None or not raw.strip():
        return str(LOCAL_LLAMA_THINK_BUDGET_TOKENS)
    try:
        value = int(raw.strip())
    except ValueError:
        raise ValueError(
            f"LLAMA_ARG_THINK_BUDGET должен быть целым числом (-1 или 0..{LOCAL_LLAMA_REPLY_TOKENS})."
        ) from None
    if value < -1 or value > LOCAL_LLAMA_REPLY_TOKENS:
        raise ValueError(
            f"LLAMA_ARG_THINK_BUDGET вне диапазона (-1 или 0..{LOCAL_LLAMA_REPLY_TOKENS}): {value}."
        )
    return str(value)


def pick_free_loopback_port() -> int:
    """Reserve an ephemeral TCP port on ``127.0.0.1`` and return its number."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def local_llm_command(
    port: int,
    *,
    context_tokens: int = LOCAL_LLAMA_CONTEXT_TOKENS,
    executable: str = "llm",
) -> list[str]:
    """Return the default argv for launching the local ``llm`` wrapper in server mode."""
    return [executable, "-s", "-Q4u", "-c", str(context_tokens), "-p", str(port)]


def build_launcher_env(
    slots_dir: Path,
    *,
    assembly: bool = True,
    visual_review: bool = False,
    think_budget: str | None = None,
    api_key: str | None = None,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Construct a minimal, secret-free environment for the local ``llm`` server."""
    source = os.environ if base_env is None else base_env
    allowed = set(LAUNCHER_ENV_ALLOWLIST)
    if visual_review:
        allowed.add("LLAMA_ARG_MMPROJ")
    env = {key: value for key, value in source.items() if key in allowed}
    env.update(
        LLAMA_ARG_N_PARALLEL="1",
        LLAMA_ARG_SLOT_SAVE_PATH=str(slots_dir),
    )
    if assembly:
        if api_key is not None:
            env["LLAMA_API_KEY"] = api_key
        env["LLAMA_ARG_CACHE_RAM"] = "0"
        env["LLAMA_ARG_THINK_BUDGET"] = validate_think_budget(think_budget)
    return env


def _is_process_running(process: Any) -> bool:
    """Return True if a sync ``Popen`` or async ``Process`` has not exited yet."""
    poll = getattr(process, "poll", None)
    if callable(poll):
        return poll() is None
    return getattr(process, "returncode", None) is None


def process_group_id(process: Any) -> int | None:
    """Return the POSIX process group ID of ``process`` if it differs from ours.

    Only returns a PGID when ``process`` runs in its own process group (e.g.
    spawned with ``start_new_session=True``) so callers can never accidentally
    signal the parent ShapeForge/UI process group.
    """
    if os.name != "posix":
        return None
    pid = getattr(process, "pid", None)
    if not isinstance(pid, int) or pid <= 0:
        return None
    try:
        pgid = os.getpgid(pid)
        own_pgid = os.getpgrp()
    except OSError:
        return None
    return pgid if pgid != own_pgid else None


def _process_group_alive(pgid: int) -> bool:
    """Return True if at least one process in POSIX process group ``pgid`` exists."""
    if os.name != "posix":
        return False
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _resolve_safe_pgid(process: Any, pgid: int | None) -> int | None:
    if os.name != "posix":
        return None
    if isinstance(pgid, int) and pgid > 0:
        try:
            if pgid != os.getpgrp():
                return pgid
        except OSError:
            return None
        return None
    return process_group_id(process)


def _signal_target(process: Any, resolved_pgid: int | None, sig: int) -> None:
    if resolved_pgid is not None:
        try:
            os.killpg(resolved_pgid, sig)
        except (ProcessLookupError, PermissionError):
            pass
        return
    if sig == signal.SIGKILL:
        kill = getattr(process, "kill", None)
        if callable(kill):
            try:
                kill()
            except ProcessLookupError:
                pass
        return
    if sig != signal.SIGTERM:
        send_signal = getattr(process, "send_signal", None)
        if callable(send_signal):
            try:
                send_signal(sig)
                return
            except (ProcessLookupError, OSError):
                return
    terminate = getattr(process, "terminate", None)
    if callable(terminate):
        try:
            terminate()
        except ProcessLookupError:
            pass


def terminate_process_group(
    process: Any,
    *,
    pgid: int | None = None,
    timeout: float = 5.0,
    graceful_signal: int = signal.SIGTERM,
    escalate_signal: int | None = None,
    escalate_timeout: float = 3.0,
) -> None:
    """Synchronously stop a process and every survivor in its POSIX process group.

    Works with real ``subprocess.Popen`` instances (especially those started
    with ``start_new_session=True``) as well as lightweight test doubles that
    only expose ``poll()``, ``terminate()``, and ``wait()``.
    """
    resolved_pgid = _resolve_safe_pgid(process, pgid)
    if not _is_process_running(process) and not (resolved_pgid is not None and _process_group_alive(resolved_pgid)):
        return

    def _wait_gone(budget: float) -> bool:
        deadline = time.monotonic() + max(0.0, budget)
        if _is_process_running(process):
            wait = getattr(process, "wait", None)
            if callable(wait):
                try:
                    wait(timeout=max(0.01, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    return False
        if resolved_pgid is not None:
            while _process_group_alive(resolved_pgid):
                if time.monotonic() >= deadline:
                    return False
                time.sleep(0.05)
            return True
        return not _is_process_running(process)

    _signal_target(process, resolved_pgid, graceful_signal)
    if _wait_gone(timeout):
        return

    if escalate_signal is not None and escalate_signal != graceful_signal:
        _signal_target(process, resolved_pgid, escalate_signal)
        if _wait_gone(escalate_timeout):
            return

    _signal_target(process, resolved_pgid, signal.SIGKILL)
    _wait_gone(2.0)


async def async_terminate_process_group(
    process: Any,
    *,
    pgid: int | None = None,
    timeout: float = 5.0,
    graceful_signal: int = signal.SIGTERM,
    escalate_signal: int | None = None,
    escalate_timeout: float = 3.0,
) -> None:
    """Asynchronously stop a sync ``Popen`` or ``asyncio.subprocess.Process`` and its process group."""
    if callable(getattr(process, "poll", None)):
        await asyncio.to_thread(
            terminate_process_group,
            process,
            pgid=pgid,
            timeout=timeout,
            graceful_signal=graceful_signal,
            escalate_signal=escalate_signal,
            escalate_timeout=escalate_timeout,
        )
        return

    resolved_pgid = _resolve_safe_pgid(process, pgid)
    if not _is_process_running(process) and not (resolved_pgid is not None and _process_group_alive(resolved_pgid)):
        return

    async def _wait_gone(budget: float) -> bool:
        deadline = time.monotonic() + max(0.0, budget)
        if _is_process_running(process):
            try:
                await asyncio.wait_for(process.wait(), timeout=max(0.01, deadline - time.monotonic()))
            except TimeoutError:
                return False
        if resolved_pgid is not None:
            while _process_group_alive(resolved_pgid):
                if time.monotonic() >= deadline:
                    return False
                await asyncio.sleep(0.05)
            return True
        return not _is_process_running(process)

    _signal_target(process, resolved_pgid, graceful_signal)
    if await _wait_gone(timeout):
        return

    if escalate_signal is not None and escalate_signal != graceful_signal:
        _signal_target(process, resolved_pgid, escalate_signal)
        if await _wait_gone(escalate_timeout):
            return

    _signal_target(process, resolved_pgid, signal.SIGKILL)
    await _wait_gone(2.0)


def file_sha256(path: Path) -> str | None:
    """Hash one regular file; never block on a FIFO or read a device node."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    digest = hashlib.sha256()
    try:
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                return None
            while chunk := stream.read(HASH_CHUNK_BYTES):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def resolve_model_file(raw: object) -> Path | None:
    """Resolve a served ``.gguf`` path; never open a device, FIFO or symlink route."""
    if not isinstance(raw, str) or not raw or "\x00" in raw or len(raw) > MODEL_PATH_MAX_BYTES:
        return None
    path = Path(raw)
    if not path.is_absolute() or path.suffix.lower() != MODEL_SUFFIX:
        return None
    try:
        resolved = path.resolve(strict=True)
        if not stat.S_ISREG(resolved.stat().st_mode):
            return None
    except (OSError, RuntimeError):
        return None
    return resolved


def probe_server_version(*, run: Callable[..., Any] | None = None) -> str | None:
    """Read ``llama-server --version`` without loading a model or leaking credentials."""
    binary = os.environ.get("LLAMA_SERVER") or shutil.which("llama-server")
    if not binary:
        return None
    env = {key: value for key, value in os.environ.items() if key in PROBE_ENV}
    runner = subprocess.run if run is None else run
    try:
        completed = runner(
            [binary, "--version"],
            capture_output=True,
            timeout=VERSION_TIMEOUT_SECONDS,
            stdin=subprocess.DEVNULL,
            check=False,
            env=env,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    for stream in (completed.stdout, completed.stderr):
        for raw in stream.splitlines()[:4]:
            line = raw.decode("utf-8", "replace").strip()
            if line:
                return line[:200]
    return None


def discover_runtime(
    base_url: str,
    *,
    api_key: str | None = None,
    client: Any = None,
    version_probe: Callable[[], str | None] | None = None,
    hasher: Callable[[Path], str | None] | None = None,
) -> dict[str, str]:
    """Read the served model identity from llama.cpp's bounded ``/props`` reply."""
    root = base_url[:-3] if base_url.endswith("/v1") else base_url
    runtime: dict[str, str] = {}
    owned = client is None
    if client is None:
        headers = {"Accept-Encoding": "identity"}
        if api_key is not None:
            headers["Authorization"] = f"Bearer {api_key}"
        client = httpx.Client(timeout=5, trust_env=False, headers=headers)
    deadline = time.monotonic() + PROPS_TIMEOUT_SECONDS
    try:
        with client.stream("GET", f"{root}/props") as response:
            if response.status_code >= 400:
                raise ValueError(f"props request failed with HTTP {response.status_code}")
            body = bytearray()
            for chunk in response.iter_raw():
                if time.monotonic() >= deadline:
                    raise ValueError("server properties exceeded their deadline")
                if len(body) + len(chunk) > PROPS_MAX_BYTES:
                    raise ValueError("server properties exceed their byte budget")
                body.extend(chunk)
        props = decode_json_object(bytes(body), max_bytes=PROPS_MAX_BYTES)
    except (httpx.HTTPError, ValueError):
        props = {}
    finally:
        if owned:
            client.close()
    model_path = resolve_model_file(props.get("model_path"))
    hash_fn = file_sha256 if hasher is None else hasher
    digest = hash_fn(model_path) if model_path is not None else None
    if digest is not None:
        runtime["model_sha256"] = digest
    raw_version = props.get("build_info")
    version = raw_version.strip()[:200] if isinstance(raw_version, str) and raw_version.strip() else None
    probe_fn = probe_server_version if version_probe is None else version_probe
    version = version or probe_fn()
    if version is not None:
        runtime["llama_server_version"] = version
    if model_path is not None and digest is None:
        runtime["model_path"] = str(model_path)
    return runtime


def runtime_payload(runtime: dict[str, str] | None) -> str | None:
    """Serialize whitelisted runtime fields into one bounded environment value."""
    if not runtime:
        return None
    version = runtime.get("llama_server_version")
    model_path = runtime.get("model_path")
    cleaned: dict[str, str] = {}
    for key in ("model_sha256", "projector_sha256"):
        digest = runtime.get(key)
        if isinstance(digest, str) and _DIGEST.fullmatch(digest):
            cleaned[key] = digest
    if isinstance(version, str) and version.strip():
        cleaned["llama_server_version"] = version.strip()[:200]
    if isinstance(model_path, str) and model_path and "\x00" not in model_path:
        cleaned["model_path"] = model_path[:4096]
    while cleaned:
        payload = json.dumps(cleaned, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if len(payload.encode("utf-8")) <= RUNTIME_MAX_BYTES:
            return payload
        cleaned.pop("model_path" if "model_path" in cleaned else "llama_server_version", None)
    return None


def wait_for_model(
    server: Any,
    base_url: str,
    log: Path,
    *,
    api_key: str | None = None,
    timeout: float = WAIT_READY_TIMEOUT_SECONDS,
    poll_interval: float = 0.25,
) -> str:
    """Synchronously wait until local llama-server answers ``GET /v1/models``."""
    deadline = time.monotonic() + timeout
    headers = {"Accept-Encoding": "identity"}
    if api_key is not None:
        headers["Authorization"] = f"Bearer {api_key}"
    with httpx.Client(timeout=1, trust_env=False, headers=headers) as client:
        while time.monotonic() < deadline:
            if not _is_process_running(server):
                code = server.poll() if callable(getattr(server, "poll", None)) else getattr(server, "returncode", None)
                raise LocalLLMError(f"llm завершился с кодом {code}. Лог: {log}")
            try:
                with client.stream("GET", f"{base_url}/models") as response:
                    if response.status_code >= 400:
                        raise ValueError(f"model list failed with HTTP {response.status_code}")
                    body = bytearray()
                    for chunk in response.iter_raw():
                        if time.monotonic() >= deadline:
                            raise LocalLLMError(f"llm не готов за {int(timeout)} с. Лог: {log}")
                        if len(body) + len(chunk) > MODELS_MAX_BYTES:
                            raise ValueError("model list exceeds its byte budget")
                        body.extend(chunk)
                    models = decode_json_object(bytes(body), max_bytes=MODELS_MAX_BYTES).get("data")
                    if isinstance(models, list) and models and isinstance(models[0], dict):
                        model = models[0].get("id")
                        if isinstance(model, str) and model and _is_process_running(server):
                            return model
            except (httpx.HTTPError, ValueError):
                pass
            time.sleep(poll_interval)
    raise LocalLLMError(f"llm не готов за {int(timeout)} с. Лог: {log}")


async def wait_for_model_async(
    server: Any,
    base_url: str,
    log: Path,
    *,
    api_key: str | None = None,
    timeout: float = WAIT_READY_TIMEOUT_SECONDS,
    poll_interval: float = 0.2,
    cancel_event: asyncio.Event | None = None,
) -> str:
    """Asynchronously wait until local llama-server answers ``GET /v1/models``."""
    deadline = time.monotonic() + timeout
    headers = {"Accept-Encoding": "identity"}
    if api_key is not None:
        headers["Authorization"] = f"Bearer {api_key}"
    async with httpx.AsyncClient(timeout=1.0, trust_env=False, headers=headers) as client:
        while time.monotonic() < deadline:
            if cancel_event is not None and cancel_event.is_set():
                raise LocalLLMCancelledError("Запуск локальной модели отменён.")
            if not _is_process_running(server):
                code = server.poll() if callable(getattr(server, "poll", None)) else getattr(server, "returncode", None)
                raise LocalLLMError(f"llm завершился с кодом {code}. Лог: {log}")
            try:
                async with client.stream("GET", f"{base_url}/models") as response:
                    if response.status_code >= 400:
                        raise ValueError(f"model list failed with HTTP {response.status_code}")
                    body = bytearray()
                    async for chunk in response.aiter_raw():
                        if cancel_event is not None and cancel_event.is_set():
                            raise LocalLLMCancelledError("Запуск локальной модели отменён.")
                        if time.monotonic() >= deadline:
                            raise LocalLLMError(f"llm не готов за {int(timeout)} с. Лог: {log}")
                        if len(body) + len(chunk) > MODELS_MAX_BYTES:
                            raise ValueError("model list exceeds its byte budget")
                        body.extend(chunk)
                    models = decode_json_object(bytes(body), max_bytes=MODELS_MAX_BYTES).get("data")
                    if isinstance(models, list) and models and isinstance(models[0], dict):
                        model = models[0].get("id")
                        if isinstance(model, str) and model and _is_process_running(server):
                            return model
            except (httpx.HTTPError, ValueError):
                pass
            if cancel_event is not None:
                try:
                    await asyncio.wait_for(cancel_event.wait(), timeout=poll_interval)
                    raise LocalLLMCancelledError("Запуск локальной модели отменён.")
                except TimeoutError:
                    pass
            else:
                await asyncio.sleep(poll_interval)
    raise LocalLLMError(f"llm не готов за {int(timeout)} с. Лог: {log}")


@dataclass
class LocalLLMLease:
    """Running on-demand local ``llm`` server lease bound to one job."""

    process: Any
    pgid: int | None
    base_url: str
    port: int
    model: str
    api_key: str
    log_path: Path
    slots_dir: Path
    runtime: dict[str, str] = field(default_factory=dict)
    _closed: bool = field(default=False, init=False, repr=False)

    def close(self, *, timeout: float = 5.0) -> None:
        """Synchronously terminate the leased server and its process group."""
        if self._closed and not _is_process_running(self.process):
            if self.pgid is None or not _process_group_alive(self.pgid):
                return
        self._closed = True
        terminate_process_group(self.process, pgid=self.pgid, timeout=timeout)

    async def aclose(self, *, timeout: float = 5.0) -> None:
        """Asynchronously terminate the leased server and its process group."""
        if self._closed and not _is_process_running(self.process):
            if self.pgid is None or not _process_group_alive(self.pgid):
                return
        self._closed = True
        await async_terminate_process_group(self.process, pgid=self.pgid, timeout=timeout)


async def start_local_llm_async(
    output_dir: Path,
    *,
    executable: str = "llm",
    context_tokens: int = LOCAL_LLAMA_CONTEXT_TOKENS,
    visual_review: bool = False,
    think_budget: str | None = None,
    ready_timeout: float = WAIT_READY_TIMEOUT_SECONDS,
    cancel_event: asyncio.Event | None = None,
    base_env: Mapping[str, str] | None = None,
    popen: Callable[..., Any] | None = None,
    wait_ready: Callable[..., Any] | None = None,
    discover: Callable[..., dict[str, str]] | None = None,
) -> LocalLLMLease:
    """Spawn a local on-demand ``llm`` server, wait until ready, and return a lease.

    If startup fails, times out, or is cancelled before returning, the spawned
    server and its process group are guaranteed to be terminated before the
    exception propagates.
    """
    if cancel_event is not None and cancel_event.is_set():
        raise LocalLLMCancelledError("Запуск локальной модели отменён.")

    validated_budget = validate_think_budget(think_budget)
    output_dir.mkdir(parents=True, exist_ok=True)
    slots_dir = output_dir / "slots"
    slots_dir.mkdir(exist_ok=True)
    log_path = output_dir / "llm.log"
    port = pick_free_loopback_port()
    base_url = f"http://127.0.0.1:{port}/v1"
    api_key = secrets.token_urlsafe(32)
    env = build_launcher_env(
        slots_dir,
        assembly=True,
        visual_review=visual_review,
        think_budget=validated_budget,
        api_key=api_key,
        base_env=base_env,
    )
    command = local_llm_command(port, context_tokens=context_tokens, executable=executable)
    spawn = subprocess.Popen if popen is None else popen
    with log_path.open("wb") as stream:
        try:
            server = spawn(
                command,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=env,
            )
        except FileNotFoundError:
            raise LocalLLMError(f"Скрипт {executable} не найден в PATH.") from None

    pgid = process_group_id(server)
    try:
        wait_fn = wait_for_model_async if wait_ready is None else wait_ready
        model = await wait_fn(
            server,
            base_url,
            log_path,
            api_key=api_key,
            timeout=ready_timeout,
            cancel_event=cancel_event,
        )
        discover_fn = discover_runtime if discover is None else discover
        runtime = await asyncio.to_thread(discover_fn, base_url, api_key=api_key)
        if visual_review and (projector := env.get("LLAMA_ARG_MMPROJ")):
            path = resolve_model_file(str(Path(projector).absolute()))
            if path is not None and (digest := file_sha256(path)):
                runtime["projector_sha256"] = digest
        return LocalLLMLease(
            process=server,
            pgid=pgid,
            base_url=base_url,
            port=port,
            model=model,
            api_key=api_key,
            log_path=log_path,
            slots_dir=slots_dir,
            runtime=runtime,
        )
    except BaseException:
        await async_terminate_process_group(server, pgid=pgid, timeout=5.0)
        raise
