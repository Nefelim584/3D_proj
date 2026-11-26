"""Base classes for model providers."""

from __future__ import annotations

import httpx
from abc import ABC, abstractmethod
from typing import Any

from .protocol import ModelRequest, ModelResponse


class ProviderAPIError(Exception):
    """Raised when provider API returns an error response."""

    def __init__(self, status_code: int, message: str):
        self.status_code = status_code
        self.message = message
        super().__init__(f"Provider API error {status_code}: {message}")


class BaseModelProvider(ABC):
    """Abstract base class for model providers."""

    def __init__(self, name: str = "BaseProvider") -> None:
        self.name = name

    @abstractmethod
    async def generate(self, request: ModelRequest) -> ModelResponse:
        """Generate a response from the model."""
        raise NotImplementedError


async def post_with_retries(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: int,
    max_retries: int = 3,
) -> httpx.Response:
    """POST with exponential backoff retries."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            return await client.post(url, headers=headers, json=payload, timeout=timeout)
        except (httpx.TimeoutException, httpx.ConnectError, httpx.HTTPError) as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                import asyncio
                await asyncio.sleep(2 ** attempt)
    raise last_exc