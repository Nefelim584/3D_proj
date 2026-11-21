"""Universal OpenAI-compatible REST adapter for Ollama, llama.cpp, and OpenAI."""

from pathlib import Path
from typing import Any, Optional

import httpx

from photo_to_3d.gateway.base import (
    BaseModelProvider,
    ProviderAPIError,
    ProviderConnectionError,
    ProviderTimeoutError,
)
from photo_to_3d.gateway.protocol import (
    ChatMessage,
    ModelRequest,
    ModelResponse,
    encode_image_to_base64_uri,
    raw_bytes_to_base64_uri,
)


class OpenAICompatibleProvider(BaseModelProvider):
    """Adapter executing requests against any OpenAI-compatible /v1/chat/completions endpoint."""

    def __init__(
        self,
        name: str = "OpenAICompatible",
        base_url: str = "http://localhost:11434/v1",
        api_key: Optional[str] = None,
        custom_headers: Optional[dict[str, str]] = None,
    ) -> None:
        super().__init__(name=name)
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.custom_headers = custom_headers or {}

    def _format_message(self, msg: ChatMessage) -> dict[str, Any]:
        """Formats a ChatMessage into OpenAI multimodal schema."""
        if not msg.images:
            return {"role": msg.role, "content": msg.content}

        content_parts: list[dict[str, Any]] = [{"type": "text", "text": msg.content}]
        for img in msg.images:
            if isinstance(img, Path):
                data_uri = encode_image_to_base64_uri(img)
            elif isinstance(img, bytes):
                data_uri = raw_bytes_to_base64_uri(img)
            else:
                continue

            content_parts.append(
                {"type": "image_url", "image_url": {"url": data_uri}}
            )

        return {"role": msg.role, "content": content_parts}

    async def generate(self, request: ModelRequest) -> ModelResponse:
        endpoint = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            **self.custom_headers,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [self._format_message(m) for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.json_mode:
            payload["response_format"] = {"type": "json_object"}

        try:
            async with httpx.AsyncClient(timeout=request.timeout_seconds) as client:
                res = await client.post(endpoint, json=payload, headers=headers)
        except httpx.ConnectError as exc:
            raise ProviderConnectionError(
                f"Cannot connect to model provider at '{self.base_url}'. "
                f"Please ensure the server (Ollama / llama.cpp / API gateway) is running."
            ) from exc
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"Request to '{self.base_url}' timed out after {request.timeout_seconds} seconds."
            ) from exc
        except Exception as exc:
            raise ProviderConnectionError(f"Unexpected network error: {str(exc)}") from exc

        if res.status_code != 200:
            raise ProviderAPIError(status_code=res.status_code, message=res.text)

        data = res.json()
        choice = data.get("choices", [{}])[0]
        content = choice.get("message", {}).get("content", "")
        usage = data.get("usage", {})

        return ModelResponse(
            content=content,
            model=data.get("model", request.model),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            raw_response=data,
        )
