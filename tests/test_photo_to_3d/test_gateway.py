"""Unit tests for the AI Model Gateway, adapters, and JSON extraction."""

import asyncio
from pathlib import Path
import pytest
import httpx

from photo_to_3d.config import ModelGatewayConfig
from photo_to_3d.gateway.base import (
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
    encode_image_to_base64_uri,
)


class TestJSONExtractor:
    def test_extract_clean_json(self):
        raw = '{"name": "table", "width": 1.2}'
        data = JSONExtractor.extract(raw)
        assert data["name"] == "table"
        assert data["width"] == 1.2

    def test_extract_markdown_codeblock(self):
        raw = """
        Here is the geometric structure you requested:
        ```json
        {
            "category": "furniture/chair",
            "legs": 4
        }
        ```
        Let me know if you want modifications.
        """
        data = JSONExtractor.extract(raw)
        assert data["category"] == "furniture/chair"
        assert data["legs"] == 4

    def test_extract_embedded_in_conversational_text(self):
        raw = "Analysis complete: {\"components\": [\"top\", \"leg\"]} End of transmission."
        data = JSONExtractor.extract(raw)
        assert data["components"] == ["top", "leg"]

    def test_extract_empty_or_invalid_raises(self):
        with pytest.raises(JSONExtractionError):
            JSONExtractor.extract("")

        with pytest.raises(JSONExtractionError):
            JSONExtractor.extract("Just text without any braces or json at all.")


class TestOpenAICompatibleProvider:
    def test_encode_image_to_base64_uri(self, tmp_path):
        img_path = tmp_path / "sample.png"
        img_path.write_bytes(b"\x89PNG\r\n\x1a\nFAKE_PNG_BYTES")

        uri = encode_image_to_base64_uri(img_path)
        assert uri.startswith("data:image/png;base64,")
        assert len(uri) > 30

    def test_mock_transport_success(self, tmp_path):
        # Mock httpx response handler
        def mock_handler(request: httpx.Request):
            assert request.url.path == "/v1/chat/completions"
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5-coder:7b",
                    "choices": [{"message": {"content": "```json\n{\"status\": \"ok\"}\n```"}}],
                    "usage": {"prompt_tokens": 15, "completion_tokens": 25},
                },
            )

        provider = OpenAICompatibleProvider(base_url="http://mock-server/v1")
        req = ModelRequest(
            messages=[ChatMessage(role="user", content="Hello")],
            model="qwen2.5-coder:7b",
        )

        # Monkeypatch transport in httpx.AsyncClient
        orig_async_client = httpx.AsyncClient

        def patched_client(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(mock_handler)
            return orig_async_client(*args, **kwargs)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(httpx, "AsyncClient", patched_client)
            res = asyncio.run(provider.generate(req))

            assert res.content == "```json\n{\"status\": \"ok\"}\n```"
            assert res.model == "qwen2.5-coder:7b"
            assert res.prompt_tokens == 15
            assert res.completion_tokens == 25

    def test_connection_error_raises_strict(self):
        # Unreachable local port -> raises ProviderConnectionError
        provider = OpenAICompatibleProvider(base_url="http://127.0.0.1:54321/v1")
        req = ModelRequest(
            messages=[ChatMessage(role="user", content="test")],
            model="qwen2-vl",
            timeout_seconds=0.5,
        )

        with pytest.raises(ProviderConnectionError) as exc:
            asyncio.run(provider.generate(req))
        assert "Cannot connect to model provider" in str(exc.value)

    def test_api_error_status_code(self):
        def error_handler(request: httpx.Request):
            return httpx.Response(500, text="Internal Model Runner Failure")

        provider = OpenAICompatibleProvider(base_url="http://mock-server/v1")
        req = ModelRequest(messages=[ChatMessage(role="user", content="test")], model="m")

        orig_client = httpx.AsyncClient
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                httpx,
                "AsyncClient",
                lambda *args, **kwargs: orig_client(transport=httpx.MockTransport(error_handler)),
            )
            with pytest.raises(ProviderAPIError) as exc:
                asyncio.run(provider.generate(req))
            assert exc.value.status_code == 500


class TestGeminiProvider:
    def test_gemini_success_response(self):
        def gemini_handler(request: httpx.Request):
            assert "generateContent" in str(request.url)
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {"content": {"parts": [{"text": "{\"object\": \"vase\"}"}]}}
                    ],
                    "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 20},
                },
            )

        provider = GeminiProvider(api_key="fake-gemini-key")
        req = ModelRequest(
            messages=[ChatMessage(role="user", content="Analyze this photo")],
            model="gemini-1.5-flash",
        )

        orig_client = httpx.AsyncClient
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                httpx,
                "AsyncClient",
                lambda *args, **kwargs: orig_client(transport=httpx.MockTransport(gemini_handler)),
            )
            res = asyncio.run(provider.generate(req))
            assert res.content == "{\"object\": \"vase\"}"
            assert res.prompt_tokens == 50


class TestModelGatewayFactory:
    def test_factory_creates_ollama(self):
        config = ModelGatewayConfig(provider="ollama", base_url="http://localhost:11434/v1")
        provider = ModelGatewayFactory.create(config)
        assert isinstance(provider, OpenAICompatibleProvider)
        assert provider.base_url == "http://localhost:11434/v1"

    def test_factory_creates_mock(self):
        config = ModelGatewayConfig(provider="mock")
        provider = ModelGatewayFactory.create(config)
        assert isinstance(provider, MockModelProvider)

        req = ModelRequest(messages=[ChatMessage(role="user", content="test")], model="mock")
        res = provider.generate_sync(req)
        assert res.content == '{"valid": true}'

    def test_factory_rejects_openai_without_credentials(self):
        with pytest.raises(ValueError, match="requires OPENAI_API_KEY"):
            ModelGatewayFactory.create(ModelGatewayConfig(provider="openai"))

    def test_factory_rejects_unknown_provider(self):
        with pytest.raises(ValueError, match="Unsupported model provider"):
            ModelGatewayFactory.create(ModelGatewayConfig(provider="unknown"))
