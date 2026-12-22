"""Local Langfuse tracing with full loopback content by default and mandatory redaction."""

from __future__ import annotations

import logging
import math
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from importlib.metadata import PackageNotFoundError, version
from pathlib import PurePath
from typing import Any
from urllib.parse import urlsplit
from urllib.request import getproxies, proxy_bypass

from .llm_clients import LLMClient

logger = logging.getLogger(__name__)
_client: ContextVar[Any] = ContextVar("langfuse_client", default=None)
_raw: ContextVar[bool] = ContextVar("trace_content", default=False)
_secrets: ContextVar[tuple[str, ...]] = ContextVar("trace_secrets", default=())
_REDACTED = "[REDACTED]"
_PRIVATE_KEYS = frozenset({
    "authorization", "proxyauthorization", "apikey", "xapikey", "xgoogapikey", "secretkey",
    "clientsecret", "password", "accesstoken", "refreshtoken", "cookie", "setcookie",
})
_SECRET_ENV = (
    "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY",
    "GOOGLE_API_KEY", "OPENROUTER_API_KEY", "SHAPEFORGE_LLAMA_API_KEY", "HF_TOKEN",
)
_ASSIGNED_SECRET = re.compile(
    r"""(?ix)(\b(?:authorization|x[-_]?(?:goog[-_]?)?api[-_]?key|api[-_ ]key|secret[-_]key|"""
    r"""password|access[-_]token|refresh[-_]token|cookie)\b["']?\s*[:=]\s*)"""
    r"""(?:"[^"]*"|'[^']*'|(?:bearer|basic)\s+[^,\s;&"'<>]+|[^,\s;&"'<>]+)""",
)
_AUTH_SCHEME = re.compile(r"(?i)\bBearer\s+[a-z0-9._~+/\-=]{8,}")
_URL_USERINFO = re.compile(r"(?i)(https?://)[^/\s@]+@")


def redact_content(value: Any, *, secrets: tuple[str, ...] = ()) -> Any:
    """Redact recognized credentials in free text, URLs, and structured payloads."""
    known = tuple(sorted({
        secret for secret in (*_secrets.get(), *secrets, *(os.getenv(key) for key in _SECRET_ENV)) if secret
    }, key=len, reverse=True))

    def text(data: str) -> str:
        data = _ASSIGNED_SECRET.sub(lambda match: match[1] + _REDACTED, data)
        data = _AUTH_SCHEME.sub(_REDACTED, data)
        data = _URL_USERINFO.sub(r"\1[REDACTED]@", data)
        for secret in known:
            data = data.replace(secret, _REDACTED)
        return data

    def walk(data: Any) -> Any:
        if isinstance(data, dict):
            return {
                text(str(key)): _REDACTED if re.sub(r"[^a-z]", "", str(key).lower()) in _PRIVATE_KEYS
                else walk(item)
                for key, item in data.items()
            }
        if isinstance(data, (tuple, list)):
            return [walk(item) for item in data]
        if data is None or isinstance(data, (int, float)):
            return data
        return text(str(data))

    return walk(value)


_METRICS = frozenset({
    "schema_version", "attempts", "round", "next_round", "instances", "model_calls", "retry_calls",
    "replans", "max_replans", "used", "remaining", "limit", "triangles", "vertices", "warnings",
})
_ENUMS = {
    "status": {"ok", "failed", "error", "skipped", "unverified", "rejected", "designed"},
    "assembly": {"ok", "failed"}, "export": {"ok", "failed", "skipped"},
    "conformance": {"ok", "failed", "skipped", "unverified"},
    "method": {"mesh", "procedural", "recipe"}, "pattern": {"uniform", "noise", "bands", "weave"},
    "verdict": {"revise", "approve"}, "visual_verdict": {"revise", "approve"},
    "action": {"complete", "failed", "replan", "budget_exhausted", "no_progress"},
    "target": {"children", "connections", "dimensions/contact", "geometry"},
    "source": {"visual_review", "composition", "geometry", "axes"},
    "confinement": {"macos-sandbox-exec", "bwrap", "unshare-net", "unconfined", "unavailable"},
}
_ARTIFACTS = {
    "plan": {"assembly_plan.json"}, "report": {"assembly_report.json", "generative_report.json"},
    "geometry": {"assembly_geometry.json"}, "materials": {"assembly_materials.json"},
    "scene": {"assembly_scene.json"}, "render": {"assembly_render.png"},
    "blend": {"assembly.blend", "parts.blend"}, "glb": {"assembly.glb", "parts.glb"},
}
_FIXED_LABELS = frozenset({
    "Text → 3D", "Assembly Planning", "Assembly Round", "Assembly Return to Planner", "Assembly Composition",
    "Assembly Visual Layout Review", "Assembly composition export", "Assembly geometry export",
    "Assembly materials export", "Geometry Detail", "A4 Layout Intent",
    "A1 intent", "A1 construction", "A1 children", "A1 envelope", "A1 dimensions", "A1 connections",
    "A1 contact", "A1 binding", "A1 details", "A1 detail_method", "A1 soft", "A1 inventory",
    "A1 proportions", "A1 interface", "A1 relations", "A1 shape_class", "A1 shape_method",
    "A1 check_intent", "A1 check_construction", "A1 check_children",
    "A4 Visual Layout Review", "A4 Composition",
})
_DYNAMIC_PREFIXES = (
    "Part Geometry: ", "Part Material: ", "Part Design: ", "A1 Part ", "A2 Geometry ", "A3 Material ",
    "Planning attempt ", "Materials attempt ",
)
_ATTEMPT_ID = re.compile(r"(?:[a-f0-9]{32}|[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12})")


def _metadata(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    safe: dict[str, Any] = {}
    for key, item in value.items():
        if key in {"trace", "route", "replan_budget", "isolation"}:
            safe[key] = _metadata(item)
        elif key in _METRICS and type(item) in (int, float) and math.isfinite(item):
            safe[key] = item
        elif key in ("validation_errors", "warnings") and isinstance(item, list):
            safe[f"{key}_count"] = len(item)
        elif key in ("enforced", "strict", "partial", "geometry_only") and type(item) is bool:
            safe[key] = item
        elif isinstance(item, str):
            if item in _ENUMS.get(key, ()) or (key == "session_id" and _ATTEMPT_ID.fullmatch(item)):
                safe[key] = item
            elif key in _ARTIFACTS and (name := PurePath(item).name) in _ARTIFACTS[key]:
                safe[key] = name
    return safe


def _label(name: str) -> str:
    label = name.split(":", 1)[0] if name.startswith("A1 ") else name
    if label in _FIXED_LABELS:
        return label
    for prefix in _DYNAMIC_PREFIXES:
        if name.startswith(prefix):
            return prefix.rstrip(": ")
    return "Pipeline step"


class Observation:
    """Narrow SDK facade; no call site can bypass the active privacy policy."""

    def __init__(self, backend: Any, *, raw: bool) -> None:
        self._backend = backend
        self.include_content = raw

    @property
    def trace_id(self) -> str:
        return self._backend.trace_id

    def update(self, **fields: Any) -> None:
        safe: dict[str, Any] = {}
        for key in ("input", "output", "metadata"):
            if key in fields:
                data = fields[key] if self.include_content else _metadata(fields[key])
                safe[key] = redact_content(data)
        if fields.get("level") in {"DEBUG", "DEFAULT", "WARNING", "ERROR"}:
            safe["level"] = fields["level"]
        if fields.get("status_message"):
            safe["status_message"] = (
                redact_content(fields["status_message"]) if self.include_content else "pipeline_step_failed"
            )
        if isinstance(usage := fields.get("usage_details"), dict):
            safe["usage_details"] = {
                key: value for key, value in usage.items()
                if key in {"input", "output", "total", "prompt_tokens", "completion_tokens", "total_tokens"}
                and type(value) is int and value >= 0
            }
        if safe:
            self._backend.update(**safe)


_TRUTHY_FLAGS = frozenset({"1", "true", "yes", "on"})
_FALSY_FLAGS = frozenset({"0", "false", "no", "off"})


def _content_enabled() -> bool:
    """Enable redacted input/output content by default on loopback Langfuse.

    Set ``SHAPEFORGE_TRACE_CONTENT=0`` to restrict traces to allowlisted metadata.
    If ``SHAPEFORGE_TRACE_RETENTION_DAYS`` is explicitly supplied, keep enforcing 1–7 days.
    """
    raw = os.getenv("SHAPEFORGE_TRACE_CONTENT")
    if raw is not None and (flag := raw.strip().lower()):
        if flag in _FALSY_FLAGS:
            return False
        if flag not in _TRUTHY_FLAGS:
            logger.warning("Raw traces disabled: SHAPEFORGE_TRACE_CONTENT must be 1 or 0 (got %r)", raw)
            return False
    days = os.getenv("SHAPEFORGE_TRACE_RETENTION_DAYS", "").strip()
    if days and days not in {"1", "2", "3", "4", "5", "6", "7"}:
        logger.warning("Raw traces disabled: SHAPEFORGE_TRACE_RETENTION_DAYS must be 1–7")
        return False
    return True


def _pipeline_version() -> str:
    try:
        return version("shapeforge")
    except PackageNotFoundError:
        return "source"


@contextmanager
def trace_pipeline(prompt: str, *, secrets: tuple[str, ...] = ()) -> Iterator[Observation | None]:
    url = os.environ.get("LANGFUSE_BASE_URL")
    public = os.environ.get("LANGFUSE_PUBLIC_KEY")
    secret = os.environ.get("LANGFUSE_SECRET_KEY")
    if not (url and public and secret):
        yield None
        return
    endpoint = urlsplit(url)
    if (
        endpoint.scheme not in {"http", "https"} or endpoint.hostname not in {"localhost", "127.0.0.1", "::1"}
        or endpoint.username is not None or endpoint.query or endpoint.fragment
        or (getproxies().get(endpoint.scheme) and not proxy_bypass(endpoint.hostname))
    ):
        logger.warning("Text → 3D tracing requires a loopback Langfuse endpoint")
        yield None
        return
    try:
        from langfuse import Langfuse
    except ImportError:
        logger.warning("Install the 'tracing' extra to send Text → 3D traces to Langfuse")
        yield None
        return

    client = Langfuse(
        base_url=url, public_key=public, secret_key=secret, timeout=2,
        mask=lambda data, **_: redact_content(data, secrets=(*secrets, public, secret)),
    )
    token = _client.set(client)
    secret_token = _secrets.set(secrets)
    content_token = _raw.set(_content_enabled())
    try:
        with observation("Text → 3D", {"prompt": prompt}) as span:
            yield span
    finally:
        _raw.reset(content_token)
        _secrets.reset(secret_token)
        _client.reset(token)
        client.flush()


@contextmanager
def observation(
    name: str, inputs: Any, *, model: str | None = None, generation: bool = False,
) -> Iterator[Observation | None]:
    client = _client.get()
    if client is None:
        yield None
        return
    raw = _raw.get()
    params: dict[str, Any] = {"as_type": "generation" if generation else "span"}
    if generation and raw and model is not None:
        params["model"] = redact_content(model)
    safe_name = redact_content(name) if raw else _label(name)
    safe_input = redact_content(inputs if raw else _metadata(inputs))
    error = None
    with client.start_as_current_observation(name=safe_name, input=safe_input, **params) as backend:
        span = Observation(backend, raw=raw)
        if safe_name == "Text → 3D":
            backend.update(metadata={"shapeforge_version": _pipeline_version(), "trace_schema_version": 1})
        try:
            yield span
        except BaseException as exc:
            # Do not let the SDK auto-record the exception text and traceback.
            span.update(level="ERROR", status_message=type(exc).__name__ if raw else "exception")
            error = exc
    if error is not None:
        raise error


async def trace_completion(
    client: LLMClient, name: str, messages: list[dict[str, Any]],
    *, response_format: dict[str, Any] | None = None,
) -> dict[str, Any]:
    with observation(name, messages, model=getattr(client, "model", None), generation=True) as span:
        if span is not None and span.include_content and response_format is not None:
            span.update(metadata={"response_format": response_format})
        if response_format is None:
            response = await client.chat_with_functions(messages, [], None)
        else:
            response = await client.chat_with_functions(
                messages, [], None, response_format=response_format,
            )
        if span is not None:
            usage = response.get("usage", {}) if isinstance(response, dict) else {}
            counts = (
                {key: value for key, value in usage.items() if type(value) is int and value >= 0}
                if isinstance(usage, dict) else {}
            )
            span.update(output=response, usage_details=counts or None)
        return response
