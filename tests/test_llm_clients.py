"""Unit tests for provider adapters and Gemini payload conversion."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from shapeforge.llm_clients import (
    GeminiClient,
    LLMError,
    OpenAICompatibleClient,
    create_llm_client,
)


def test_create_openai_compatible_clients():
    local = create_llm_client("local", base_url="http://127.0.0.1:1234/v1", model="m")
    assert isinstance(local, OpenAICompatibleClient)
    asyncio.run(local.aclose())

    gemini = create_llm_client("gemini", api_key="key", model="gemini-2.0-flash")
    assert isinstance(gemini, GeminiClient)
    asyncio.run(gemini.aclose())

    with pytest.raises(LLMError, match="API key"):
        create_llm_client("openai", model="gpt-4o")


def test_openai_compatible_sends_fixed_sampling_options(monkeypatch: pytest.MonkeyPatch) -> None:
    payload: dict[str, Any] = {}

    async def post(_client: httpx.AsyncClient, path: str, *, json: dict[str, Any]) -> httpx.Response:
        assert path == "/chat/completions"
        payload.update(json)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(httpx.AsyncClient, "post", post)

    async def request() -> None:
        options = {"temperature": 0.0, "seed": 42, "max_tokens": 1200,
                   "chat_template_kwargs": {"enable_thinking": False}}
        client = OpenAICompatibleClient("http://127.0.0.1:8080/v1", model="m", completion_options=options)
        try:
            await client.chat_with_functions([{"role": "user", "content": "draw a profile"}], [])
        finally:
            await client.aclose()
        assert payload == {**options, "model": "m", "messages": [{"role": "user", "content": "draw a profile"}]}

    asyncio.run(request())


def test_openai_compatible_connection_error_identifies_model_without_credentials(monkeypatch):
    async def request():
        client = create_llm_client("local", base_url="http://user:token@127.0.0.1:1234/v1", model="local-model")
        try:
            async def fail(*args, **kwargs):
                raise httpx.ConnectError("refused")

            monkeypatch.setattr(httpx.AsyncClient, "post", fail)
            return await client.chat_with_functions([], [])
        finally:
            await client.aclose()

    with pytest.raises(LLMError, match="local-model.*127.0.0.1:1234.*ConnectError") as error:
        asyncio.run(request())
    assert "token" not in str(error.value)


def test_gemini_payload_conversion():
    functions = [{
        "name": "echo",
        "description": "Echo a value",
        "parameters": {"type": "object", "properties": {"value": {"type": "integer"}}},
    }]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "do it"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call1",
                "type": "function",
                "function": {"name": "echo", "arguments": '{"value": 3}'},
            }],
        },
        {
            "role": "tool",
            "tool_call_id": "call1",
            "content": json.dumps({"ok": True, "result": 6}),
        },
    ]

    payload = GeminiClient.build_payload(messages, functions, "auto")

    assert payload["systemInstruction"]["parts"] == [{"text": "system"}]
    assert payload["tools"][0]["functionDeclarations"] == functions
    assert payload["contents"][0] == {"role": "user", "parts": [{"text": "do it"}]}
    assert payload["contents"][1]["role"] == "model"
    assert payload["contents"][1]["parts"][0]["functionCall"] == {
        "name": "echo",
        "args": {"value": 3},
    }
    assert payload["contents"][2]["parts"][0]["functionResponse"]["name"] == "echo"


def test_gemini_response_normalization():
    data = {
        "candidates": [{
            "content": {
                "parts": [
                    {"text": "calling"},
                    {"functionCall": {"name": "echo", "args": {"value": 4}}},
                ]
            }
        }]
    }

    response = GeminiClient.normalize_response(data)
    message = response["choices"][0]["message"]

    assert message["content"] == "calling"
    assert message["tool_calls"][0]["function"]["name"] == "echo"
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {"value": 4}


def test_gemini_normalization_rejects_empty_candidates():
    with pytest.raises(LLMError, match="no candidates"):
        GeminiClient.normalize_response({"candidates": []})
