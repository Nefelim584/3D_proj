"""AI Model Gateway and provider adapters."""

from photo_to_3d.gateway.base import (
    BaseModelProvider,
    ModelGatewayError,
    ProviderAPIError,
    ProviderConnectionError,
    ProviderTimeoutError,
)
from photo_to_3d.gateway.factory import MockModelProvider, ModelGatewayFactory
from photo_to_3d.gateway.gemini_adapter import GeminiProvider
from photo_to_3d.gateway.json_extractor import JSONExtractionError, JSONExtractor
from photo_to_3d.gateway.openai_compat import OpenAICompatibleProvider
from photo_to_3d.gateway.protocol import (
    ChatMessage,
    ModelRequest,
    ModelResponse,
    encode_image_to_base64_uri,
    raw_bytes_to_base64_uri,
)

__all__ = [
    "BaseModelProvider",
    "ModelGatewayError",
    "ProviderConnectionError",
    "ProviderTimeoutError",
    "ProviderAPIError",
    "OpenAICompatibleProvider",
    "GeminiProvider",
    "MockModelProvider",
    "ModelGatewayFactory",
    "JSONExtractor",
    "JSONExtractionError",
    "ChatMessage",
    "ModelRequest",
    "ModelResponse",
    "encode_image_to_base64_uri",
    "raw_bytes_to_base64_uri",
]
