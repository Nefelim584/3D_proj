"""Unit tests for the AI Model Gateway, adapters, and JSON extraction."""

import asyncio

import httpx
import pytest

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

    @pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
    def test_extract_rejects_non_finite_literals(self, literal):
        """json accepts these literals, but they compile into undefined names downstream."""
        with pytest.raises(JSONExtractionError):
            JSONExtractor.extract(f'{{"dimensions": [{literal}, 1.0, 1.0]}}')

    @pytest.mark.parametrize("literal", ["NaN", "Infinity"])
    def test_extract_rejects_non_finite_literals_in_markdown(self, literal):
        raw = f'```json\n{{"height": {literal}}}\n```'
        with pytest.raises(JSONExtractionError):
            JSONExtractor.extract(raw)


class TestProviderLifecycle:
    @staticmethod
    def _patched_async_client(monkeypatch_ctx, handler):
        orig = httpx.AsyncClient
        monkeypatch_ctx.setattr(
            httpx,
            "AsyncClient",
            lambda *a, **kw: orig(transport=httpx.MockTransport(handler), **kw),
        )

    def test_http_client_is_closed_by_aclose(self):
        def handler(request: httpx.Request):
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

        provider = OpenAICompatibleProvider(base_url="http://mock-server/v1")
        req = ModelRequest(messages=[ChatMessage(role="user", content="hi")], model="m")

        async def scenario():
            await provider.generate(req)
            assert provider._client is not None
            opened = provider._client
            await provider.aclose()
            return opened

        with pytest.MonkeyPatch.context() as mp:
            self._patched_async_client(mp, handler)
            opened = asyncio.run(scenario())

        assert opened.is_closed
        assert provider._client is None

    def test_async_context_manager_closes_the_client(self):
        def handler(request: httpx.Request):
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

        req = ModelRequest(messages=[ChatMessage(role="user", content="hi")], model="m")

        async def scenario():
            async with OpenAICompatibleProvider(base_url="http://mock-server/v1") as provider:
                await provider.generate(req)
                opened = provider._client
            assert provider._client is None
            return opened

        with pytest.MonkeyPatch.context() as mp:
            self._patched_async_client(mp, handler)
            opened = asyncio.run(scenario())

        assert opened.is_closed

    def test_aclose_is_safe_before_any_request(self):
        provider = OpenAICompatibleProvider(base_url="http://mock-server/v1")
        asyncio.run(provider.aclose())
        assert provider._client is None

    def test_transient_connect_error_is_retried(self):
        attempts = {"count": 0}

        def flaky_handler(request: httpx.Request):
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise httpx.ConnectError("connection refused", request=request)
            return httpx.Response(200, json={"choices": [{"message": {"content": "recovered"}}]})

        provider = OpenAICompatibleProvider(base_url="http://mock-server/v1")
        req = ModelRequest(messages=[ChatMessage(role="user", content="hi")], model="m")

        with pytest.MonkeyPatch.context() as mp:
            self._patched_async_client(mp, flaky_handler)
            res = asyncio.run(provider.generate(req))

        assert res.content == "recovered"
        assert attempts["count"] == 3

    def test_transient_read_timeout_is_retried(self):
        attempts = {"count": 0}

        def flaky_handler(request: httpx.Request):
            attempts["count"] += 1
            if attempts["count"] < 2:
                raise httpx.ReadTimeout("too slow", request=request)
            return httpx.Response(200, json={"choices": [{"message": {"content": "recovered"}}]})

        provider = OpenAICompatibleProvider(base_url="http://mock-server/v1")
        req = ModelRequest(messages=[ChatMessage(role="user", content="hi")], model="m")

        with pytest.MonkeyPatch.context() as mp:
            self._patched_async_client(mp, flaky_handler)
            res = asyncio.run(provider.generate(req))

        assert res.content == "recovered"
        assert attempts["count"] == 2

    def test_persistent_connect_error_still_raises_after_retries(self):
        attempts = {"count": 0}

        def failing_handler(request: httpx.Request):
            attempts["count"] += 1
            raise httpx.ConnectError("connection refused", request=request)

        provider = OpenAICompatibleProvider(base_url="http://mock-server/v1")
        req = ModelRequest(messages=[ChatMessage(role="user", content="hi")], model="m")

        with pytest.MonkeyPatch.context() as mp:
            self._patched_async_client(mp, failing_handler)
            with pytest.raises(ProviderConnectionError):
                asyncio.run(provider.generate(req))

        assert attempts["count"] == 3

    def test_persistent_timeout_raises_timeout_error(self):
        def failing_handler(request: httpx.Request):
            raise httpx.ReadTimeout("too slow", request=request)

        provider = OpenAICompatibleProvider(base_url="http://mock-server/v1")
        req = ModelRequest(messages=[ChatMessage(role="user", content="hi")], model="m")

        with pytest.MonkeyPatch.context() as mp:
            self._patched_async_client(mp, failing_handler)
            with pytest.raises(ProviderTimeoutError):
                asyncio.run(provider.generate(req))

    def test_gemini_client_is_closable(self):
        def handler(request: httpx.Request):
            return httpx.Response(200, json={"candidates": []})

        provider = GeminiProvider(api_key="fake")
        req = ModelRequest(messages=[ChatMessage(role="user", content="hi")], model="m")

        async def scenario():
            await provider.generate(req)
            opened = provider._client
            await provider.aclose()
            return opened

        with pytest.MonkeyPatch.context() as mp:
            self._patched_async_client(mp, handler)
            opened = asyncio.run(scenario())

        assert opened.is_closed
        assert provider._client is None


class TestFactoryModelSelection:
    @pytest.mark.parametrize("provider", ["openai", "gemini"])
    def test_cloud_provider_without_explicit_model_is_rejected(self, provider):
        config = ModelGatewayConfig(provider=provider, api_key="secret")
        with pytest.raises(ValueError, match="has no default vision model"):
            ModelGatewayFactory.create(config)

    @pytest.mark.parametrize("provider", ["openai", "gemini"])
    def test_cloud_provider_with_explicit_model_is_accepted(self, provider):
        config = ModelGatewayConfig(
            provider=provider, api_key="secret", vision_model="vision-model-1"
        )
        assert ModelGatewayFactory.create(config) is not None

    def test_local_provider_needs_no_explicit_model(self):
        assert ModelGatewayFactory.create(ModelGatewayConfig(provider="ollama")) is not None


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
