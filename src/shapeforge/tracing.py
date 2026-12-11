"""Opt-in local Langfuse tracing for Text → 3D."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any
from urllib.parse import urlsplit

from .llm_clients import LLMClient

logger = logging.getLogger(__name__)
_client: ContextVar[Any] = ContextVar("langfuse_client", default=None)


_PRIVATE_KEYS = frozenset({"authorization", "api_key", "secret_key", "password", "access_token", "refresh_token"})


def _mask(data: Any, **_: Any) -> Any:
    if isinstance(data, dict):
        return {key: "[REDACTED]" if str(key).lower() in _PRIVATE_KEYS else _mask(value) for key, value in data.items()}
    if isinstance(data, list):
        return [_mask(value) for value in data]
    return data


@contextmanager
def trace_pipeline(prompt: str) -> Iterator[Any]:
    url = os.environ.get("LANGFUSE_BASE_URL")
    public = os.environ.get("LANGFUSE_PUBLIC_KEY")
    secret = os.environ.get("LANGFUSE_SECRET_KEY")
    if not (url and public and secret):
        yield None
        return
    endpoint = urlsplit(url)
    if endpoint.scheme not in {"http", "https"} or endpoint.hostname not in {"localhost", "127.0.0.1", "::1"}:
        logger.warning("Text → 3D tracing requires a loopback Langfuse endpoint")
        yield None
        return
    try:
        from langfuse import Langfuse
    except ImportError:
        logger.warning("Install the 'tracing' extra to send Text → 3D traces to Langfuse")
        yield None
        return

    client = Langfuse(base_url=url, public_key=public, secret_key=secret, timeout=2, mask=_mask)
    token = _client.set(client)
    try:
        with observation("Text → 3D", {"prompt": prompt}) as span:
            yield span
    finally:
        _client.reset(token)
        client.flush()


@contextmanager
def observation(name: str, inputs: Any, *, model: str | None = None, generation: bool = False) -> Iterator[Any]:
    client = _client.get()
    if client is None:
        yield None
        return
    params = {"as_type": "generation", "model": model} if generation else {"as_type": "span"}
    with client.start_as_current_observation(name=name, input=inputs, **params) as span:
        try:
            yield span
        except Exception as exc:
            span.update(level="ERROR", status_message=str(exc))
            raise


async def trace_completion(client: LLMClient, name: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
    with observation(name, messages, model=getattr(client, "model", None), generation=True) as span:
        response = await client.chat_with_functions(messages, [], None)
        if span is not None:
            usage = response.get("usage", {}) if isinstance(response, dict) else {}
            counts = (
                {key: value for key, value in usage.items() if isinstance(value, int)}
                if isinstance(usage, dict) else {}
            )
            span.update(output=response, usage_details=counts or None)
        return response
