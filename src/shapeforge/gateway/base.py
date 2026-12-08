"""Base classes for model providers."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Any

import httpx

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
    if max_retries < 1:
        raise ValueError(f"max_retries must be at least 1, got {max_retries}")
    attempt = 0
    while True:
        try:
            return await client.post(url, headers=headers, json=payload, timeout=timeout)
        except httpx.HTTPError:
            if attempt >= max_retries - 1:
                raise
            await asyncio.sleep(2 ** attempt)
            attempt += 1