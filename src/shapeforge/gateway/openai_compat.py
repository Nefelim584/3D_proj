"""OpenAI-compatible provider for Ollama, llama.cpp, OpenAI, etc."""

from __future__ import annotations

from typing import Any

import httpx

from .base import BaseModelProvider, ProviderAPIError, ModelRequest, ModelResponse, post_with_retries
from .protocol import ChatMessage


class OpenAICompatibleProvider(BaseModelProvider):
    """Adapter for any OpenAI-compatible /v1/chat/completions endpoint."""

    def __init__(
        self,
        name: str = "OpenAICompatible",
        base_url: str = "http://localhost:8080/v1",
        api_key: str | None = None,
        custom_headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(name=name)
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.custom_headers = custom_headers or {}

    def _format_message(self, msg: ChatMessage) -> dict[str, Any]:
        if not msg.images:
            return {"role": msg.role, "content": msg.content}
        content_parts: list[dict[str, Any]] = [{"type": "text", "text": msg.content}]
        for img in msg.images:
            import base64
            with open(img, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            content_parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}"}
            })
        return {"role": msg.role, "content": content_parts}

    async def generate(self, request: ModelRequest) -> ModelResponse:
        endpoint = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        headers.update(self.custom_headers)

        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [self._format_message(m) for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.json_mode:
            payload["response_format"] = {"type": "json_object"}

        async with httpx.AsyncClient() as client:
            res = await post_with_retries(
                client, endpoint, headers, payload, request.timeout_seconds
            )

        if res.status_code != 200:
            raise ProviderAPIError(status_code=res.status_code, message=res.text)

        data = res.json()
        choice = data.get("choices", [{}])[0]
        content = choice.get("message", {}).get("content", "")
        usage = data.get("usage", {})

        return ModelResponse(
            content=content,
            model=request.model,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )