"""Bounded replay transcripts and comparable measurements for A4."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import platform
import re
import sys
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from .assembly_export import SCENE_SCHEMA_VERSION
from .llm_clients import LLMClient, LLMError
from .quality_profile import BudgetExceeded, RunBudget
from .tracing import redact_content
from .wire_json import decode_json_object, read_json_object

REPLAY_NAME = "assembly_replay.json"
REPLAY_VERSION = 1
MAX_REPLAY_BYTES = 16 * 1024 * 1024
_MAX_REPLAY_CALLS = 4096
_SHA256 = re.compile(r"[0-9a-f]{64}")
_ROOT = Path(__file__).parent


def _encoded(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def request_fingerprint(
    messages: list[dict[str, Any]], functions: list[dict[str, Any]], function_call: str | dict[str, Any] | None,
    response_format: dict[str, Any] | None,
) -> str:
    return hashlib.sha256(_encoded([messages, functions, function_call, response_format])).hexdigest()


class ReplayAssemblyClient(LLMClient):
    """Consume recorded replies in exact request order; never call a provider."""

    def __init__(self, path: Path) -> None:
        data = read_json_object(path, max_bytes=MAX_REPLAY_BYTES)
        self.model = data.get("model")
        self.supports_json_schema = data.get("json_schema")
        calls = data.get("calls")
        if (
            type(data.get("schema_version")) is not int or data["schema_version"] != REPLAY_VERSION
            or not isinstance(self.model, str) or type(self.supports_json_schema) is not bool
            or not isinstance(calls, list) or not 1 <= len(calls) <= _MAX_REPLAY_CALLS
        ):
            raise ValueError("invalid or empty assembly replay")
        self.calls = calls
        for entry in self.calls:
            if (
                not isinstance(entry, dict) or not isinstance(entry.get("request_sha256"), str)
                or not _SHA256.fullmatch(entry["request_sha256"])
                or not (isinstance(entry.get("reply"), dict) ^ isinstance(entry.get("error"), str))
            ):
                raise ValueError("invalid assembly replay call")
        self.replay_sha256 = hashlib.sha256(_encoded(data)).hexdigest()
        self.cursor = 0

    async def chat_with_functions(
        self, messages: list[dict[str, Any]], functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto", *, response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.cursor >= len(self.calls):
            raise LLMError("assembly replay exhausted before the pipeline finished")
        entry = self.calls[self.cursor]
        if request_fingerprint(messages, functions, function_call, response_format) != entry["request_sha256"]:
            raise LLMError(f"assembly replay request mismatch at call {self.cursor + 1}")
        self.cursor += 1
        if "error" in entry:
            raise LLMError(entry["error"])
        return entry["reply"]

    def require_complete(self) -> None:
        if self.cursor != len(self.calls):
            raise LLMError(f"assembly replay has {len(self.calls) - self.cursor} unused call(s)")


class MeasuredAssemblyClient(LLMClient):
    """Count actual calls and reported tokens; optionally keep a private bounded transcript."""

    def __init__(
        self, client: LLMClient, *, capture: bool = False, secrets: tuple[str, ...] = (),
        budget: RunBudget | None = None, token_reservation: int = 16_384,
    ) -> None:
        self.client = client
        self.budget = budget
        self.token_reservation = token_reservation
        self.model = getattr(client, "model", "unknown")
        self.supports_json_schema = bool(getattr(client, "supports_json_schema", False))
        self.capture = capture
        self.secrets = secrets
        self.started = time.perf_counter()
        self.model_calls = 0
        self.model_seconds = 0.0
        self.token_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self._transcript: list[dict[str, Any]] = []
        self._bytes = 1024  # framing and metadata budget
        self._incomplete = False
        self._steps: list[dict[str, Any]] = []
        self._current: dict[str, Any] = {}
        self._retry = False
        self._reply_bytes = token_reservation

    @contextmanager
    def decision(self, max_bytes: int, *, retry: bool) -> Iterator[None]:
        """One sequential provider call in the exclusive assembly slot."""
        self._retry = retry
        self._reply_bytes = max_bytes
        try:
            yield
        finally:
            self._retry = False
            self._reply_bytes = self.token_reservation

    @contextmanager
    def measure_step(self, stage: str, *, key: str | None = None) -> Iterator[dict[str, Any]]:
        """Attribute sequential A4 calls, including failed attempts and cached steps."""
        started = time.perf_counter()
        calls, reported = self.model_calls, self.token_calls
        sent, received = self.prompt_tokens, self.completion_tokens
        step: dict[str, Any] = {"stage": stage, "key": key, "retries": 0}
        self._current = step
        try:
            yield step
        finally:
            total = self.model_calls - calls
            with_usage = self.token_calls - reported
            step.update(
                elapsed_s=round(time.perf_counter() - started, 6), model_calls=total,
                calls_with_token_usage=with_usage,
                prompt_tokens=self.prompt_tokens - sent if with_usage == total else None,
                completion_tokens=self.completion_tokens - received if with_usage == total else None,
                rss_high_water_at_end=_peak_rss(),
            )
            self._steps.append(step)
            self._current = {}

    async def chat_with_functions(
        self, messages: list[dict[str, Any]], functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto", *, response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        if self.budget is None:
            return await self._call(messages, functions, function_call, response_format, started)
        budget = self.budget
        # Use a byte ceiling for short text tasks. Large/vision calls retain the
        # provider reservation (encoded PNG bytes are not vision token counts).
        prompt = min(self.token_reservation, len(_encoded(messages)))
        reserve = min(self.token_reservation, prompt + self._reply_bytes)
        available = budget.remaining("tokens")
        with budget.reserve(model_calls=1, tokens=reserve, retries=int(self._retry)) as settlement:
            timeout = asyncio.timeout(budget.remaining("seconds"))
            try:
                async with timeout:
                    reply = await self._call(messages, functions, function_call, response_format, started)
            except TimeoutError:
                if not timeout.expired():
                    raise
                raise BudgetExceeded("seconds", budget.elapsed(), 0, budget.caps.seconds,
                                     ("resume from a checkpoint",)) from None
            usage = reply.get("usage")
            sent = usage.get("prompt_tokens") if isinstance(usage, dict) else None
            received = usage.get("completion_tokens") if isinstance(usage, dict) else None
            if type(sent) is int and type(received) is int and sent >= 0 and received >= 0:
                used = sent + received
            else:
                used = prompt + len(_encoded(reply))
            settlement["tokens"] = used
            budget.check_time()
            if used > available:
                raise BudgetExceeded("tokens", used, available, budget.caps.tokens, ("reduce the request size",))
            return reply

    async def _call(
        self, messages: list[dict[str, Any]], functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None, response_format: dict[str, Any] | None, started: float,
    ) -> dict[str, Any]:
        self.model_calls += 1
        if self._current and self._retry:
            self._current["retries"] += 1
        capture = {}
        if self.capture:
            capture = {
                "request_sha256": request_fingerprint(messages, functions, function_call, response_format),
                "stage": self._current.get("stage"), "key": self._current.get("key"), "retry": self._retry,
                "messages": messages, "functions": functions, "function_call": function_call,
                "response_format": response_format,
            }
        try:
            reply = await self.client.chat_with_functions(
                messages, functions, function_call, **({"response_format": response_format} if response_format else {}),
            )
        except LLMError as error:
            if capture:
                self._record(**capture, error=str(error))
            raise
        finally:
            self.model_seconds += time.perf_counter() - started
        usage = reply.get("usage")
        if isinstance(usage, dict):
            sent, received = usage.get("prompt_tokens"), usage.get("completion_tokens")
            if type(sent) is int and type(received) is int and sent >= 0 and received >= 0:
                self.token_calls += 1
                self.prompt_tokens += sent
                self.completion_tokens += received
        if capture:
            self._record(**capture, reply=reply)
        return reply

    def _record(self, **fields: Any) -> None:
        entry = redact_content(fields, secrets=self.secrets)
        self._bytes += len(_encoded(entry)) + 1
        if self._bytes > MAX_REPLAY_BYTES or len(self._transcript) == _MAX_REPLAY_CALLS:
            self._incomplete = True
            raise LLMError("assembly replay recording exceeds its budget")
        self._transcript.append(entry)

    def save_replay(self, path: Path) -> None:
        if not self._transcript or self._incomplete or len(self._transcript) != self.model_calls:
            raise ValueError("assembly replay recording is incomplete")
        payload = _encoded({"schema_version": REPLAY_VERSION, "model": redact_content(self.model, secrets=self.secrets),
                            "json_schema": self.supports_json_schema, "calls": self._transcript})
        if len(payload) > MAX_REPLAY_BYTES:
            raise ValueError("assembly replay recording exceeds its budget")
        with path.open("xb") as stream:
            stream.write(payload)

    def metrics(self) -> dict[str, Any]:
        return {
            "elapsed_s": round(time.perf_counter() - self.started, 6),
            "model_s": round(self.model_seconds, 6),
            "steps": self._steps,
            "model_calls": self.model_calls,
            "calls_with_token_usage": self.token_calls,
            "prompt_tokens": self.prompt_tokens if self.token_calls == self.model_calls else None,
            "completion_tokens": self.completion_tokens if self.token_calls == self.model_calls else None,
            **_peak_rss(),
        }

    async def aclose(self) -> None:
        await self.client.aclose()


def _peak_rss() -> dict[str, int | None]:
    keys = ("cli_peak_rss_bytes", "largest_reaped_child_peak_rss_bytes")
    if sys.platform != "darwin" and not sys.platform.startswith("linux"):
        return dict.fromkeys(keys)
    import resource

    multiplier = 1 if sys.platform == "darwin" else 1024
    return {key: int(resource.getrusage(scope).ru_maxrss) * multiplier or None
            for key, scope in zip(keys, (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN), strict=True)}


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@cache
def code_identity() -> dict[str, Any]:
    """Hashes of the code, schemas and prompts that can change an artifact.

    Public because the cache needs the same identity: a result written by an
    older builder must not be reused as though the executor were unchanged.
    """
    return _code_identity()


def _code_identity() -> dict[str, Any]:
    sources = {
        str(path.relative_to(_ROOT)): _file_sha256(path)
        for path in sorted(_ROOT.rglob("*.py")) if path.is_file()
    }
    try:
        package = version("shapeforge")
    except PackageNotFoundError:
        package = "source"
    return {
        "package_version": package,
        "code_sha256": hashlib.sha256(_encoded(sources)).hexdigest(),
        "prompt_source_sha256": hashlib.sha256(_encoded([
            _file_sha256(_ROOT / name) for name in ("assembly_agent.py", "assembly_planning.py")
        ])).hexdigest(),
        "schemas": {
            "scene_version": SCENE_SCHEMA_VERSION, "requirements_version": 1, "replay_version": REPLAY_VERSION,
            "model_schema_sha256": hashlib.sha256(_encoded([
                _file_sha256(_ROOT / name)
                for name in ("assembly.py", "assembly_schema.py", "geometry_recipe.py", "profile2d.py",
                             "recipe_types.py", "path3d.py", "section_mesh.py", "deformations.py", "boolean_ops.py",
                             "part_materials.py", "assembly_agent.py", "assembly_planning.py")
            ])).hexdigest(),
        },
    }


def _launcher_metadata() -> dict[str, Any]:
    try:
        data = decode_json_object(os.environ.get("SHAPEFORGE_ASSEMBLY_RUNTIME", "{}"), max_bytes=4096)
    except ValueError:
        return {}
    result: dict[str, Any] = {}
    for key in ("model_sha256", "projector_sha256"):
        if isinstance(digest := data.get(key), str) and _SHA256.fullmatch(digest):
            result[key] = digest
    if isinstance(label := data.get("llama_server_version"), str) and len(label) <= 256:
        result["llama_server_version"] = label
    return result


def assembly_configuration(
    provider: str, model: str, decoding: Mapping[str, Any] | None, *,
    visual_review: bool, replay_sha256: str | None = None,
) -> dict[str, Any]:
    return {
        **_code_identity(),
        "provider": provider,
        "model": model,
        "decoding": dict(decoding) if decoding is not None else None,
        "visual_review": visual_review,
        "mode": "replay" if replay_sha256 else "live",
        "replay_sha256": replay_sha256,
        "model_sha256": None,
        "projector_sha256": None,
        "machine": {
            "system": platform.system(), "release": platform.release(), "architecture": platform.machine(),
            "logical_cpus": os.cpu_count(), "python": platform.python_version(),
            "ram_bytes": os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            if hasattr(os, "sysconf_names") and "SC_PHYS_PAGES" in os.sysconf_names else None,
        },
        "llama_server_version": None,
        **(_launcher_metadata() if not replay_sha256 else {}),
    }
