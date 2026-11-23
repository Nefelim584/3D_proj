"""Base abstract provider interface and standard gateway exceptions."""

import asyncio
from abc import ABC, abstractmethod

from photo_to_3d.gateway.protocol import ModelRequest, ModelResponse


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
