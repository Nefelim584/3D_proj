"""Base abstract provider interface and standard gateway exceptions."""

import asyncio
from abc import ABC, abstractmethod
from typing import Any

import httpx

from photo_to_3d.gateway.protocol import ModelRequest, ModelResponse

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
RETRY_BACKOFF_SECONDS = 0.25


class ModelGatewayError(Exception):
    """Base exception for AI model gateway failures."""
    pass


class ProviderConnectionError(ModelGatewayError):
    """Raised when the target model server is unreachable."""
    pass


class ProviderTimeoutError(ModelGatewayError):
    """Raised when the model provider fails to respond before timeout deadline."""
    pass


class ProviderAPIError(ModelGatewayError):
    """Raised when the provider returns a non-200 HTTP status code."""

    def __init__(self, status_code: int, message: str) -> None:
        truncated = message[:500]
        super().__init__(f"Provider API returned HTTP {status_code}: {truncated}")
        self.status_code = status_code
        self.message = message


async def post_with_retries(
    client: httpx.AsyncClient,
    url: str,
    *,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_seconds: float,
    connection_message: str,
    timeout_message: str,
    attempts: int = 3,
) -> httpx.Response:
    """POST with bounded retries for transient status codes and transient network faults.

    Connection resets and read timeouts are at least as common as 5xx responses when
    talking to a local model server that is still loading a model, so they are retried
    on the same schedule instead of failing the first attempt.
    """
    for attempt in range(attempts):
        is_last = attempt == attempts - 1
        try:
            response = await client.post(
                url, json=payload, headers=headers, timeout=timeout_seconds
            )
        except httpx.TimeoutException as exc:
            if is_last:
                raise ProviderTimeoutError(timeout_message) from exc
        except httpx.ConnectError as exc:
            if is_last:
                raise ProviderConnectionError(connection_message) from exc
        except httpx.HTTPError as exc:
            raise ProviderConnectionError(f"Unexpected network error: {exc}") from exc
        else:
            if not (response.status_code in RETRYABLE_STATUS_CODES and not is_last):
                return response

        await asyncio.sleep(RETRY_BACKOFF_SECONDS * (2**attempt))

    raise ProviderConnectionError(connection_message)


class BaseModelProvider(ABC):
    """Abstract contract implemented by all local and cloud AI providers."""

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    async def generate(self, request: ModelRequest) -> ModelResponse:
        """Asynchronously dispatches request and returns normalized response."""
        raise NotImplementedError

    def generate_sync(self, request: ModelRequest) -> ModelResponse:
        """Synchronous wrapper for executing model requests."""
        return asyncio.run(self.generate(request))

    async def aclose(self) -> None:
        """Release any network resources held by the provider."""
        return None

    async def __aenter__(self) -> "BaseModelProvider":
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.aclose()


class HttpModelProvider(BaseModelProvider):
    """Provider backed by a lazily created, explicitly closable httpx client."""

    def __init__(self, name: str) -> None:
        super().__init__(name=name)
        self._client: httpx.AsyncClient | None = None

    def _ensure_client(self, timeout_seconds: float) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=timeout_seconds)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
