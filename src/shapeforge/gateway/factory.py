"""Factory for instantiating model providers."""

from __future__ import annotations

from .base import BaseModelProvider
from .openai_compat import OpenAICompatibleProvider
from .protocol import ModelRequest, ModelResponse


class MockModelProvider(BaseModelProvider):
    """Stub provider returning preconfigured responses for testing."""

    def __init__(self, response_text: str = '{"valid": true}', name: str = "MockProvider") -> None:
        super().__init__(name=name)
        self.response_text = response_text
        self.recorded_requests: list[ModelRequest] = []

    async def generate(self, request: ModelRequest) -> ModelResponse:
        self.recorded_requests.append(request)
        return ModelResponse(
            content=self.response_text,
            model=request.model,
            prompt_tokens=10,
            completion_tokens=20,
        )


class ModelGatewayFactory:
    """Instantiates configured model provider implementations."""

    @classmethod
    def create(
        cls,
        provider: str = "local",
        base_url: str | None = None,
        api_key: str | None = None,
        model: str = "qwen3.5-4b",
    ) -> BaseModelProvider:
        provider_type = provider.lower().strip()

        if provider_type in ("ollama", "local", "llamacpp", "llama.cpp"):
            url = base_url or "http://localhost:8080/v1"
            return OpenAICompatibleProvider(
                name="OllamaLocal",
                base_url=url,
                api_key=api_key or "ollama",
            )

        if provider_type == "openai":
            if not api_key:
                raise ValueError("OpenAI provider requires api_key")
            return OpenAICompatibleProvider(
                name="OpenAI",
                base_url=base_url or "https://api.openai.com/v1",
                api_key=api_key,
            )

        if provider_type == "mock":
            return MockModelProvider()

        raise ValueError(
            f"Unsupported provider '{provider}'. Choose: local, ollama, llamacpp, openai, mock"
        )