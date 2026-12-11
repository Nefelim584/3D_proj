"""Function-calling LLM clients for OpenAI-compatible and Gemini APIs."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any

import httpx


class LLMError(RuntimeError):
    """The provider rejected a chat completion or returned malformed data."""


class LLMClient(ABC):
    """Abstract client for chat completions with tool/function calling."""

    @abstractmethod
    async def chat_with_functions(
        self,
        messages: list[dict[str, Any]],
        functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto",
    ) -> dict[str, Any]:
        """Return an OpenAI-shaped response containing ``choices[0].message``."""

    async def aclose(self) -> None:
        """Release network resources."""
        return None


class OpenAICompatibleClient(LLMClient):
    """Client for OpenAI, Ollama, llama.cpp, LM Studio and compatible gateways."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "local",
        model: str = "qwen2.5-coder:7b",
        timeout: float = 120.0,
        *,
        completion_options: dict[str, Any] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self._completion_options = dict(completion_options or {})
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )

    async def chat_with_functions(
        self,
        messages: list[dict[str, Any]],
        functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            **self._completion_options,
            "model": self.model,
            "messages": messages,
        }
        if functions:
            payload["tools"] = [
                {"type": "function", "function": function} for function in functions
            ]
            if function_call is not None:
                payload["tool_choice"] = function_call

        try:
            response = await self._client.post("/chat/completions", json=payload)
        except httpx.TimeoutException as exc:
            raise LLMError(f"Timed out calling model {self.model!r}") from exc
        except httpx.RequestError as exc:
            host = self._client.base_url.host
            port = self._client.base_url.port
            location = f"{host}:{port}" if port else host
            raise LLMError(f"Request to model {self.model!r} at {location} failed: {type(exc).__name__}") from exc
        if response.status_code >= 400:
            raise LLMError(f"HTTP {response.status_code}: {response.text[:1000]}")
        try:
            data = response.json()
        except json.JSONDecodeError as exc:
            raise LLMError(f"Provider returned non-JSON response: {response.text[:500]}") from exc
        if not isinstance(data, dict) or not data.get("choices"):
            raise LLMError(f"Provider returned no choices: {data!r}")
        return data

    async def aclose(self) -> None:
        await self._client.aclose()


class GeminiClient(LLMClient):
    """Minimal Gemini ``generateContent`` adapter normalized to OpenAI's shape."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.0-flash",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout: float = 120.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(timeout=timeout)

    async def chat_with_functions(
        self,
        messages: list[dict[str, Any]],
        functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto",
    ) -> dict[str, Any]:
        payload = self.build_payload(messages, functions, function_call)
        response = await self._client.post(
            f"{self.base_url}/models/{self.model}:generateContent",
            params={"key": self.api_key},
            json=payload,
        )
        if response.status_code >= 400:
            raise LLMError(f"Gemini HTTP {response.status_code}: {response.text[:1000]}")
        try:
            data = response.json()
        except json.JSONDecodeError as exc:
            raise LLMError(f"Gemini returned non-JSON response: {response.text[:500]}") from exc
        return self.normalize_response(data)

    @classmethod
    def build_payload(
        cls,
        messages: list[dict[str, Any]],
        functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto",
    ) -> dict[str, Any]:
        """Convert OpenAI-style messages/tools into Gemini's request shape."""
        system_parts: list[dict[str, Any]] = []
        contents: list[dict[str, Any]] = []
        tool_names: dict[str, str] = {}

        for message in messages:
            role = message.get("role")
            content = message.get("content") or ""
            if role == "system":
                system_parts.append({"text": str(content)})
            elif role == "assistant" and message.get("tool_calls"):
                parts: list[dict[str, Any]] = []
                if content:
                    parts.append({"text": str(content)})
                for call in message["tool_calls"]:
                    function = call.get("function", {})
                    name = function.get("name", "")
                    tool_names[str(call.get("id", ""))] = name
                    arguments = function.get("arguments", "{}")
                    try:
                        args = json.loads(arguments) if isinstance(arguments, str) else arguments
                    except json.JSONDecodeError:
                        args = {}
                    parts.append({"functionCall": {"name": name, "args": args}})
                contents.append({"role": "model", "parts": parts})
            elif role == "tool":
                name = message.get("name") or tool_names.get(str(message.get("tool_call_id", "")), "tool")
                try:
                    result = json.loads(content) if isinstance(content, str) else content
                except json.JSONDecodeError:
                    result = {"result": content}
                contents.append({
                    "role": "user",
                    "parts": [{"functionResponse": {"name": name, "response": result}}],
                })
            elif role in {"user", "assistant"}:
                contents.append({
                    "role": "model" if role == "assistant" else "user",
                    "parts": [{"text": str(content)}],
                })

        payload: dict[str, Any] = {"contents": contents}
        if functions:
            payload["tools"] = [{"functionDeclarations": functions}]
            if function_call is not None:
                payload["toolConfig"] = {"functionCallingConfig": {"mode": "AUTO"}}
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}
        return payload

    @classmethod
    def normalize_response(cls, data: dict[str, Any]) -> dict[str, Any]:
        """Convert Gemini candidates into an OpenAI-shaped assistant message."""
        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMError(f"Gemini returned no candidates: {data!r}")
        parts = candidates[0].get("content", {}).get("parts", [])
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for index, part in enumerate(parts):
            if "text" in part:
                text_parts.append(str(part["text"]))
            if "functionCall" in part:
                call = part["functionCall"]
                tool_calls.append({
                    "id": f"gemini_call_{index}",
                    "type": "function",
                    "function": {
                        "name": call.get("name", ""),
                        "arguments": json.dumps(call.get("args", {})),
                    },
                })
        message: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(text_parts),
        }
        if tool_calls:
            message["tool_calls"] = tool_calls
        return {"choices": [{"message": message}]}

    async def aclose(self) -> None:
        await self._client.aclose()


def create_llm_client(
    provider: str = "local",
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str = "qwen2.5-coder:7b",
) -> LLMClient:
    """Create a function-calling client for the configured provider."""
    provider_type = provider.lower().strip()
    if provider_type in {"openai", "ollama", "local", "llamacpp", "llama.cpp"}:
        if provider_type == "openai":
            if not api_key:
                raise LLMError("OpenAI provider requires an API key")
            resolved_url = base_url or "https://api.openai.com/v1"
        elif provider_type in {"llamacpp", "llama.cpp"}:
            resolved_url = base_url or "http://localhost:8080/v1"
        else:
            resolved_url = base_url or "http://localhost:11434/v1"
        return OpenAICompatibleClient(
            base_url=resolved_url,
            api_key=api_key or "local",
            model=model,
        )
    if provider_type == "gemini":
        if not api_key:
            raise LLMError("Gemini provider requires an API key")
        return GeminiClient(api_key=api_key, model=model)
    raise LLMError(f"Unsupported LLM provider: {provider}")
