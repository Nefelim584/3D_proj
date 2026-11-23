"""Google Gemini REST API adapter supporting Vision and text generation."""

import base64
import asyncio
import mimetypes
from pathlib import Path
from typing import Any, Optional

import httpx

from photo_to_3d.gateway.base import (
    BaseModelProvider,
    ProviderAPIError,
    ProviderConnectionError,
    ProviderTimeoutError,
)
from photo_to_3d.gateway.protocol import ChatMessage, ModelRequest, ModelResponse


class GeminiProvider(BaseModelProvider):
    """Adapter executing requests against the Google Gemini REST API."""

    def __init__(
        self,
        api_key: str,
        name: str = "GoogleGemini",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
    ) -> None:
        super().__init__(name=name)
        if not api_key:
            raise ValueError("GeminiProvider requires a valid api_key.")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self._client: httpx.AsyncClient | None = None

    def _format_parts(self, msg: ChatMessage) -> list[dict[str, Any]]:
        parts: list[dict[str, Any]] = [{"text": msg.content}]
        for img in msg.images:
            if isinstance(img, Path):
                mime, _ = mimetypes.guess_type(str(img))
                mime = mime or "image/png"
                b64_data = base64.b64encode(img.read_bytes()).decode("utf-8")
            elif isinstance(img, bytes):
                mime = "image/png"
                b64_data = base64.b64encode(img).decode("utf-8")
            else:
                continue

            parts.append(
                {"inline_data": {"mime_type": mime, "data": b64_data}}
            )
        return parts

    async def generate(self, request: ModelRequest) -> ModelResponse:
        endpoint = f"{self.base_url}/models/{request.model}:generateContent?key={self.api_key}"
        headers = {"Content-Type": "application/json"}

        contents = []
        for msg in request.messages:
            role = "user" if msg.role in ("user", "system") else "model"
            contents.append({"role": role, "parts": self._format_parts(msg)})

        generation_config: dict[str, Any] = {
            "temperature": request.temperature,
            "maxOutputTokens": request.max_tokens,
        }
        if request.json_mode:
            generation_config["responseMimeType"] = "application/json"

        payload = {
            "contents": contents,
            "generationConfig": generation_config,
        }

        try:
            if self._client is None:
                self._client = httpx.AsyncClient(timeout=60)
            for attempt in range(3):
                res = await self._client.post(
                    endpoint,
                    json=payload,
                    headers=headers,
                    timeout=request.timeout_seconds,
                )
                if res.status_code in {429, 500, 502, 503, 504} and attempt < 2:
                    await asyncio.sleep(0.25 * (2 ** attempt))
                    continue
                break
        except httpx.ConnectError as exc:
            raise ProviderConnectionError(
                f"Failed to connect to Google Gemini API at '{self.base_url}'."
            ) from exc
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"Request to Google Gemini timed out after {request.timeout_seconds}s."
            ) from exc

        if res.status_code != 200:
            raise ProviderAPIError(status_code=res.status_code, message=res.text)

        data = res.json()
        candidates = data.get("candidates", [])
        if not candidates:
            return ModelResponse(content="", model=request.model, raw_response=data)

        parts = candidates[0].get("content", {}).get("parts", [])
        text_content = "".join(part.get("text", "") for part in parts)
        usage = data.get("usageMetadata", {})

        return ModelResponse(
            content=text_content,
            model=request.model,
            prompt_tokens=usage.get("promptTokenCount"),
            completion_tokens=usage.get("candidatesTokenCount"),
            raw_response=data,
        )
