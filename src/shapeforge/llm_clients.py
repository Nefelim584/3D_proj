"""Function-calling LLM clients for OpenAI-compatible and Gemini APIs."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import httpx

from .wire_json import decode_json_object

logger = logging.getLogger(__name__)

# The local llama.cpp launcher reserves this window for one slot. A pipeline
# call spends roughly half of it on the request and half on the reply.
LOCAL_LLAMA_CONTEXT_TOKENS = 30_000
LOCAL_LLAMA_REPLY_TOKENS = 15_000
LOCAL_LLAMA_THINK_BUDGET_TOKENS = 1024

# Completion envelopes stay far below this ceiling. Refuse anything larger while
# it is still on the wire instead of buffering and parsing it.
_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
_MAX_ERASE_BYTES = 4096
_SLOT_ERASE_TIMEOUT_SECONDS = 5.0
# Ask for an unencoded body so a compressed payload cannot expand past the cap.
_IDENTITY_ENCODING = {"accept-encoding": "identity"}
_SEED_MODULUS = 2**31 - 1
_SEED_OFFSET: ContextVar[int] = ContextVar("_llm_seed_offset", default=0)
_THINKING: ContextVar[bool | None] = ContextVar("_llm_thinking", default=None)
_MAX_TOKENS: ContextVar[int | None] = ContextVar("_llm_max_tokens", default=None)


@contextmanager
def llm_seed_offset(offset: int) -> Iterator[None]:
    """Deterministically shift the completion seed for retries within this async task."""
    if offset <= 0:
        yield
        return
    token = _SEED_OFFSET.set(_SEED_OFFSET.get() + offset)
    try:
        yield
    finally:
        _SEED_OFFSET.reset(token)


@contextmanager
def llm_thinking(enabled: bool | None) -> Iterator[None]:
    """Override ``chat_template_kwargs.enable_thinking`` for this async task when configured."""
    if enabled is None:
        yield
        return
    token = _THINKING.set(enabled)
    try:
        yield
    finally:
        _THINKING.reset(token)


@contextmanager
def llm_max_tokens(limit: int | None) -> Iterator[None]:
    """Narrow ``max_tokens`` per role (planner/operation/material/critic) without raising the cap."""
    if limit is None:
        yield
        return
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("llm_max_tokens limit must be a positive integer")
    current = _MAX_TOKENS.get()
    effective = min(current, limit) if current is not None else limit
    token = _MAX_TOKENS.set(effective)
    try:
        yield
    finally:
        _MAX_TOKENS.reset(token)


class LLMError(RuntimeError):
    """The provider rejected a chat completion or returned malformed data."""


class LLMSlotPoisonedError(LLMError):
    """A managed llama.cpp slot is in an unknown state and must not be reused."""


def _safe_location(base_url: str) -> str:
    """Describe an endpoint without userinfo, paths or query secrets."""
    url = httpx.URL(base_url)
    return f"{url.host}:{url.port}" if url.port else url.host


def _require_finite_timeout(timeout: float) -> None:
    try:
        usable = math.isfinite(float(timeout)) and float(timeout) > 0
    except (TypeError, ValueError):
        usable = False
    if not usable:
        raise ValueError("LLM clients require a finite positive completion timeout")


async def _read_bounded(
    response: httpx.Response, *, label: str, max_bytes: int = _MAX_RESPONSE_BYTES,
) -> bytes:
    """Read a body under a byte cap without trusting the remote content encoding."""
    encoding = response.headers.get("content-encoding", "identity").strip().lower()
    if encoding not in {"", "identity"}:
        raise LLMError(f"Response from {label} used an unsupported content encoding")
    body = bytearray()
    async for chunk in response.aiter_bytes():
        if len(body) + len(chunk) > max_bytes:
            raise LLMError(f"Response from {label} exceeded {max_bytes} bytes")
        body.extend(chunk)
    return bytes(body)


class LLMClient(ABC):
    """Abstract client for chat completions with tool/function calling."""

    @abstractmethod
    async def chat_with_functions(
        self,
        messages: list[dict[str, Any]],
        functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto",
        *,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return an OpenAI-shaped response containing ``choices[0].message``."""

    async def aclose(self) -> None:
        """Release network resources."""
        return None


class OpenAICompatibleClient(LLMClient):
    """Client for OpenAI, Ollama, llama.cpp, LM Studio and compatible gateways."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "local",
        model: str = "qwen2.5-coder:7b",
        timeout: float = 120.0,
        *,
        completion_options: dict[str, Any] | None = None,
        reset_context: bool = False,
        supports_json_schema: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self._completion_options = dict(completion_options or {})
        # Control endpoints sit at the server root, outside the /v1 API prefix.
        self._root_url = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        # llama.cpp keeps the request in its slot after replying. Erase it so
        # the next call starts from an empty context instead of reusing space.
        self._reset_context = reset_context
        # Only llama.cpp constrains decoding with a supplied JSON Schema.
        self.supports_json_schema = supports_json_schema
        # One managed slot, one caller: the lock spans request and confirmed erase.
        self._slot = asyncio.Lock()
        self._poisoned: str | None = None
        self._active_calls = 0
        self._max_concurrent_observed = 0
        self._completions = 0
        self._confirmed_erases = 0
        self._last_erase_s = 0.0
        self._total_erase_s = 0.0
        self._last_completion_s = 0.0
        self._last_timings: dict[str, Any] | None = None
        _require_finite_timeout(timeout)
        self._deadline = float(timeout)
        client_options: dict[str, Any] = {
            "base_url": self.base_url,
            "headers": {"Authorization": f"Bearer {api_key}"},
            "timeout": timeout,
        }
        if reset_context:
            # The managed launcher owns a loopback server; proxy environment
            # variables must never reroute it.
            client_options["trust_env"] = False
        self._client = httpx.AsyncClient(**client_options)

    async def chat_with_functions(
        self,
        messages: list[dict[str, Any]],
        functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto",
        *,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        from .export_contract import assert_snapshot_allows

        assert_snapshot_allows("llm")
        payload: dict[str, Any] = {
            **self._completion_options,
            "model": self.model,
            "messages": messages,
        }
        seed_offset = _SEED_OFFSET.get()
        base_seed = payload.get("seed")
        if seed_offset > 0 and type(base_seed) is int and base_seed >= 0:
            payload["seed"] = (base_seed + seed_offset) % _SEED_MODULUS
        thinking = _THINKING.get()
        template_kwargs = payload.get("chat_template_kwargs")
        if thinking is not None and isinstance(template_kwargs, dict) and "enable_thinking" in template_kwargs:
            payload["chat_template_kwargs"] = {**template_kwargs, "enable_thinking": thinking}
        max_tokens_cap = _MAX_TOKENS.get()
        if max_tokens_cap is not None:
            existing = payload.get("max_tokens")
            if type(existing) is int and existing > 0:
                payload["max_tokens"] = min(existing, max_tokens_cap)
            else:
                payload["max_tokens"] = max_tokens_cap
        if response_format is not None:
            # Per-call grammar; other calls keep the configured JSON mode.
            payload["response_format"] = response_format
        if functions:
            payload["tools"] = [
                {"type": "function", "function": function} for function in functions
            ]
            if function_call is not None:
                payload["tool_choice"] = function_call
        if self._reset_context:
            return await self._managed_completion(payload)
        try:
            async with asyncio.timeout(self._deadline):
                return await self._completion(payload)
        except TimeoutError:
            raise LLMError(f"Timed out calling model {self.model!r}") from None

    async def _completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        """POST one completion and decode a bounded JSON object."""
        label = f"model {self.model!r}"
        location = _safe_location(self.base_url)
        try:
            async with self._client.stream(
                "POST", "/chat/completions", json=payload, headers=_IDENTITY_ENCODING,
            ) as response:
                if response.status_code >= 400:
                    # Never echo the remote body: it may contain prompts or secrets.
                    raise LLMError(f"HTTP {response.status_code} from {label}")
                raw = await _read_bounded(response, label=label)
        except httpx.TimeoutException as exc:
            raise LLMError(f"Timed out calling {label}") from exc
        except httpx.RequestError as exc:
            raise LLMError(
                f"Request to {label} at {location} failed: {type(exc).__name__}"
            ) from exc
        try:
            data = decode_json_object(raw, max_bytes=_MAX_RESPONSE_BYTES)
        except ValueError as exc:
            raise LLMError(f"Response from {label} was not a usable JSON object: {exc}") from exc
        if not data.get("choices"):
            raise LLMError(f"Provider returned no choices for {label}")
        return data

    async def _managed_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Serialise request and erase on the single managed slot, failing closed."""
        self._raise_if_poisoned()
        async with self._slot:
            self._raise_if_poisoned()
            self._active_calls += 1
            if self._active_calls > self._max_concurrent_observed:
                self._max_concurrent_observed = self._active_calls
            t0 = time.perf_counter()
            try:
                async with asyncio.timeout(self._deadline):
                    data = await self._completion(payload)
                    self._last_completion_s = time.perf_counter() - t0
                    timings = data.get("timings")
                    if isinstance(timings, dict):
                        self._last_timings = dict(timings)
                    await self._erase_slot()
                    self._completions += 1
            except asyncio.CancelledError:
                self._poison("the completion call was cancelled")
                raise
            except TimeoutError as exc:
                self._poison("the completion deadline expired")
                raise LLMError(f"Timed out calling model {self.model!r}") from exc
            except Exception as exc:
                self._poison(f"a completion call failed ({type(exc).__name__})")
                raise
            finally:
                self._active_calls = max(0, self._active_calls - 1)
            return data

    async def _erase_slot(self) -> None:
        label = "managed llama.cpp slot"
        t0 = time.perf_counter()
        try:
            async with asyncio.timeout(_SLOT_ERASE_TIMEOUT_SECONDS), self._client.stream(
                "POST",
                f"{self._root_url}/slots/0",
                params={"action": "erase"},
                content=b"",
                headers=_IDENTITY_ENCODING,
                timeout=_SLOT_ERASE_TIMEOUT_SECONDS,
            ) as response:
                if response.status_code != 200:
                    raise LLMError(f"Failed to erase {label} after a reply: HTTP {response.status_code}")
                raw = await _read_bounded(response, label=label, max_bytes=_MAX_ERASE_BYTES)
                confirmation = decode_json_object(raw, max_bytes=_MAX_ERASE_BYTES)
        except asyncio.CancelledError:
            raise
        except (httpx.HTTPError, TimeoutError, ValueError) as exc:
            raise LLMError(f"Failed to erase {label} after a reply: {type(exc).__name__}") from exc
        slot = confirmation.get("id_slot")
        erased = confirmation.get("n_erased")
        if type(slot) is not int or slot != 0 or type(erased) is not int or erased < 0:
            raise LLMError(f"Failed to erase {label} after a reply: invalid confirmation")
        elapsed = max(0.0, time.perf_counter() - t0)
        self._last_erase_s = elapsed
        self._total_erase_s += elapsed
        self._confirmed_erases += 1

    @property
    def is_poisoned(self) -> bool:
        return self._poisoned is not None

    async def evict_slot(self) -> bool:
        """Explicitly flush slot 0 KV cache under the exclusive lock (for memory pressure)."""
        if not self._reset_context or self._poisoned is not None:
            return False
        async with self._slot:
            if self._poisoned is not None:
                return False
            try:
                await self._erase_slot()
                return True
            except LLMError:
                return False

    def slot_stats(self) -> dict[str, Any]:
        """Observability snapshot for the single exclusive llama.cpp slot."""
        return {
            "exclusive_slot": self._reset_context,
            "max_concurrent_observed": self._max_concurrent_observed,
            "completions": self._completions,
            "confirmed_erases": self._confirmed_erases,
            "last_completion_s": round(self._last_completion_s, 6),
            "last_erase_s": round(self._last_erase_s, 6),
            "total_erase_s": round(self._total_erase_s, 6),
            "last_timings": dict(self._last_timings) if self._last_timings is not None else None,
            "poisoned": self._poisoned,
        }

    def _raise_if_poisoned(self) -> None:
        if self._poisoned is None:
            return
        raise LLMSlotPoisonedError(
            f"Managed llama.cpp slot at {_safe_location(self.base_url)} is poisoned after "
            f"{self._poisoned}; restart the model server before another request"
        )

    def _poison(self, reason: str) -> None:
        if self._poisoned is None:
            self._poisoned = reason
            logger.error("Managed llama.cpp slot is poisoned: %s", reason)

    async def aclose(self) -> None:
        await self._client.aclose()


class GeminiClient(LLMClient):
    """Minimal Gemini ``generateContent`` adapter normalized to OpenAI's shape."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.0-flash",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout: float = 120.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        _require_finite_timeout(timeout)
        self._deadline = float(timeout)
        self._client = httpx.AsyncClient(timeout=timeout)

    async def chat_with_functions(
        self,
        messages: list[dict[str, Any]],
        functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto",
        *,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        from .export_contract import assert_snapshot_allows

        assert_snapshot_allows("llm")
        payload = self.build_payload(messages, functions, function_call)
        if response_format is not None:
            # Gemini has no strict grammar; keep JSON mode and note the schema.
            logger.warning("Gemini ignores the per-call JSON Schema; the reply is validated locally")
        label = f"Gemini model {self.model!r}"
        location = _safe_location(self.base_url)
        try:
            async with asyncio.timeout(self._deadline), self._client.stream(
                "POST",
                f"{self.base_url}/models/{self.model}:generateContent",
                json=payload,
                headers={**_IDENTITY_ENCODING, "x-goog-api-key": self.api_key},
            ) as response:
                if response.status_code >= 400:
                    raise LLMError(f"HTTP {response.status_code} from {label}")
                raw = await _read_bounded(response, label=label)
        except (httpx.TimeoutException, TimeoutError) as exc:
            raise LLMError(f"Timed out calling {label}") from exc
        except httpx.RequestError as exc:
            raise LLMError(
                f"Request to {label} at {location} failed: {type(exc).__name__}"
            ) from exc
        try:
            data = decode_json_object(raw, max_bytes=_MAX_RESPONSE_BYTES)
        except ValueError as exc:
            raise LLMError(f"Response from {label} was not a usable JSON object: {exc}") from exc
        return self.normalize_response(data)

    @classmethod
    def build_payload(
        cls,
        messages: list[dict[str, Any]],
        functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto",
    ) -> dict[str, Any]:
        """Convert OpenAI-style messages/tools into Gemini's request shape."""
        system_parts: list[dict[str, Any]] = []
        contents: list[dict[str, Any]] = []
        tool_names: dict[str, str] = {}

        for message in messages:
            role = message.get("role")
            content = message.get("content") or ""
            if role == "system":
                system_parts.append({"text": str(content)})
            elif role == "assistant" and message.get("tool_calls"):
                parts: list[dict[str, Any]] = []
                if content:
                    parts.append({"text": str(content)})
                for call in message["tool_calls"]:
                    function = call.get("function", {})
                    name = function.get("name", "")
                    tool_names[str(call.get("id", ""))] = name
                    arguments = function.get("arguments", "{}")
                    try:
                        args = json.loads(arguments) if isinstance(arguments, str) else arguments
                    except json.JSONDecodeError:
                        args = {}
                    parts.append({"functionCall": {"name": name, "args": args}})
                contents.append({"role": "model", "parts": parts})
            elif role == "tool":
                name = message.get("name") or tool_names.get(str(message.get("tool_call_id", "")), "tool")
                try:
                    result = json.loads(content) if isinstance(content, str) else content
                except json.JSONDecodeError:
                    result = {"result": content}
                contents.append({
                    "role": "user",
                    "parts": [{"functionResponse": {"name": name, "response": result}}],
                })
            elif role in {"user", "assistant"}:
                contents.append({
                    "role": "model" if role == "assistant" else "user",
                    "parts": [{"text": str(content)}],
                })

        payload: dict[str, Any] = {"contents": contents}
        if functions:
            payload["tools"] = [{"functionDeclarations": functions}]
            if function_call is not None:
                payload["toolConfig"] = {"functionCallingConfig": {"mode": "AUTO"}}
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}
        return payload

    @classmethod
    def normalize_response(cls, data: dict[str, Any]) -> dict[str, Any]:
        """Convert Gemini candidates into an OpenAI-shaped assistant message."""
        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMError("Gemini returned no candidates")
        parts = candidates[0].get("content", {}).get("parts", [])
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for index, part in enumerate(parts):
            if "text" in part:
                text_parts.append(str(part["text"]))
            if "functionCall" in part:
                call = part["functionCall"]
                tool_calls.append({
                    "id": f"gemini_call_{index}",
                    "type": "function",
                    "function": {
                        "name": call.get("name", ""),
                        "arguments": json.dumps(call.get("args", {})),
                    },
                })
        message: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(text_parts),
        }
        if tool_calls:
            message["tool_calls"] = tool_calls
        return {"choices": [{"message": message}]}

    async def aclose(self) -> None:
        await self._client.aclose()


def create_llm_client(
    provider: str = "local",
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str = "qwen2.5-coder:7b",
) -> LLMClient:
    """Create a function-calling client for the configured provider."""
    provider_type = provider.lower().strip()
    if provider_type in {"openai", "ollama", "local", "llamacpp", "llama.cpp"}:
        if provider_type == "openai":
            if not api_key:
                raise LLMError("OpenAI provider requires an API key")
            resolved_url = base_url or "https://api.openai.com/v1"
        elif provider_type in {"llamacpp", "llama.cpp"}:
            resolved_url = base_url or "http://localhost:8080/v1"
        else:
            resolved_url = base_url or "http://localhost:11434/v1"
        return OpenAICompatibleClient(
            base_url=resolved_url,
            api_key=api_key or "local",
            model=model,
        )
    if provider_type == "gemini":
        if not api_key:
            raise LLMError("Gemini provider requires an API key")
        return GeminiClient(api_key=api_key, model=model)
    raise LLMError(f"Unsupported LLM provider: {provider}")
