"""Factory for instantiating model providers according to application configuration."""


from photo_to_3d.config import ModelGatewayConfig
from photo_to_3d.gateway.base import BaseModelProvider
from photo_to_3d.gateway.gemini_adapter import GeminiProvider
from photo_to_3d.gateway.openai_compat import OpenAICompatibleProvider
from photo_to_3d.gateway.protocol import ModelRequest, ModelResponse


class MockModelProvider(BaseModelProvider):
    """Stub provider returning preconfigured responses for unit and integration testing."""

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
    def create(cls, config: ModelGatewayConfig) -> BaseModelProvider:
        provider_type = config.provider.lower().strip()

        if provider_type in ("ollama", "local"):
            base_url = config.base_url or "http://localhost:11434/v1"
            return OpenAICompatibleProvider(
                name="OllamaLocal",
                base_url=base_url,
                api_key=config.api_key or "ollama",
            )

        elif provider_type in ("llamacpp", "llama.cpp"):
            base_url = config.base_url or "http://localhost:8080/v1"
            return OpenAICompatibleProvider(
                name="LlamaCpp",
                base_url=base_url,
                api_key=config.api_key,
            )

        elif provider_type == "openai":
            if not config.api_key:
                raise ValueError(
                    "Model provider 'openai' requires OPENAI_API_KEY or PHOTO3D_API_KEY."
                )
            config.resolve_vision_model()
            base_url = config.base_url or "https://api.openai.com/v1"
            return OpenAICompatibleProvider(
                name="OpenAI",
                base_url=base_url,
                api_key=config.api_key,
            )

        elif provider_type == "gemini":
            if not config.api_key:
                raise ValueError("Model provider 'gemini' requires an api_key in configuration.")
            config.resolve_vision_model()
            return GeminiProvider(api_key=config.api_key)

        elif provider_type == "mock":
            return MockModelProvider()

        else:
            raise ValueError(
                f"Unsupported model provider '{config.provider}'. "
                "Choose local, ollama, llamacpp, openai, gemini, or mock."
            )
