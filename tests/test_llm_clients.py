"""Unit tests for provider adapters, managed llama.cpp slots and Gemini payloads."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest

from shapeforge import llm_clients
from shapeforge.llm_clients import (
    GeminiClient,
    LLMError,
    LLMSlotPoisonedError,
    OpenAICompatibleClient,
    create_llm_client,
)

Handler = Callable[[httpx.Request], httpx.Response | Any]
REPLY = {"choices": [{"message": {"content": "ok"}}]}


def _install_transport(monkeypatch: pytest.MonkeyPatch, handler: Handler) -> dict[str, Any]:
    """Route the client's real AsyncClient through a mock transport."""
    captured: dict[str, Any] = {}
    original = httpx.AsyncClient

    def factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return original(*args, transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", factory)
    return captured


def _managed_client(**kwargs: Any) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(
        "http://127.0.0.1:8080/v1", model="m", reset_context=True, **kwargs,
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

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["accept-encoding"] == "identity"
        payload.update(json.loads(request.content))
        return httpx.Response(200, json=REPLY)

    _install_transport(monkeypatch, handler)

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


def test_openai_compatible_connection_error_identifies_model_without_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    _install_transport(monkeypatch, handler)

    async def request():
        client = create_llm_client("local", base_url="http://user:token@127.0.0.1:1234/v1", model="local-model")
        try:
            return await client.chat_with_functions([], [])
        finally:
            await client.aclose()

    with pytest.raises(LLMError, match="local-model.*127.0.0.1:1234.*ConnectError") as error:
        asyncio.run(request())
    assert "token" not in str(error.value)


def test_generic_client_does_not_erase_or_poison(monkeypatch: pytest.MonkeyPatch) -> None:
    paths: list[str] = []
    replies = [httpx.Response(500, text="remote failure: secret-body"), httpx.Response(200, json=REPLY)]

    async def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        return replies.pop(0)

    captured = _install_transport(monkeypatch, handler)

    async def request() -> None:
        client = OpenAICompatibleClient("http://127.0.0.1:8080/v1", model="m")
        try:
            with pytest.raises(LLMError, match="HTTP 500") as error:
                await client.chat_with_functions([], [])
            assert "secret-body" not in str(error.value)
            assert (await client.chat_with_functions([], []))["choices"]
        finally:
            await client.aclose()

    asyncio.run(request())
    assert paths == ["/v1/chat/completions", "/v1/chat/completions"]
    assert "trust_env" not in captured["kwargs"]


# ─── managed llama.cpp slot guard ───────────────────────────────────────


def test_managed_client_erases_slot_after_each_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, str]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.url.path, request.url.params.get("action", ""), request.headers["accept-encoding"]))
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(200, json=REPLY)
        return httpx.Response(200, json={"id_slot": 0, "n_erased": 42})

    captured = _install_transport(monkeypatch, handler)

    async def request() -> None:
        client = _managed_client(timeout=5.0)
        try:
            for _ in range(2):
                await client.chat_with_functions([{"role": "user", "content": "hi"}], [])
        finally:
            await client.aclose()

    asyncio.run(request())
    assert calls == [
        ("/v1/chat/completions", "", "identity"), ("/slots/0", "erase", "identity"),
        ("/v1/chat/completions", "", "identity"), ("/slots/0", "erase", "identity"),
    ]
    assert captured["kwargs"]["trust_env"] is False
    assert captured["kwargs"]["timeout"] == 5.0


def test_managed_client_is_exclusive_across_request_and_erase(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    in_flight = 0
    peak = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        try:
            if request.url.path.endswith("/chat/completions"):
                events.append("request")
                await asyncio.sleep(0.01)
                return httpx.Response(200, json=REPLY)
            events.append("erase")
            await asyncio.sleep(0.01)
            return httpx.Response(200, json={"id_slot": 0, "n_erased": 42})
        finally:
            in_flight -= 1

    _install_transport(monkeypatch, handler)

    async def request() -> None:
        client = _managed_client()
        try:
            await asyncio.gather(
                client.chat_with_functions([], []),
                client.chat_with_functions([], []),
            )
        finally:
            await client.aclose()

    asyncio.run(request())
    assert events == ["request", "erase", "request", "erase"]
    assert peak == 1


def test_managed_client_poisons_slot_after_completion_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    paths: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        await asyncio.sleep(5)
        return httpx.Response(200, json=REPLY)

    _install_transport(monkeypatch, handler)

    async def request() -> None:
        client = _managed_client(timeout=0.05)
        try:
            with pytest.raises(LLMError, match="Timed out") as error:
                await client.chat_with_functions([], [])
            assert not isinstance(error.value, LLMSlotPoisonedError)
            with pytest.raises(LLMSlotPoisonedError, match="poisoned"):
                await client.chat_with_functions([], [])
        finally:
            await client.aclose()

    asyncio.run(request())
    # The first call is not retried, and the poisoned slot sees no further traffic.
    assert paths == ["/v1/chat/completions"]


def test_managed_client_poisons_slot_after_transport_error(monkeypatch: pytest.MonkeyPatch) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    _install_transport(monkeypatch, handler)

    async def request() -> None:
        client = _managed_client()
        try:
            with pytest.raises(LLMError, match="ConnectError"):
                await client.chat_with_functions([], [])
            with pytest.raises(LLMSlotPoisonedError):
                await client.chat_with_functions([], [])
        finally:
            await client.aclose()

    asyncio.run(request())


def test_managed_client_poisons_slot_when_completion_is_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = asyncio.Event()
    paths: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        started.set()
        await asyncio.sleep(10)
        return httpx.Response(200, json=REPLY)

    _install_transport(monkeypatch, handler)

    async def request() -> None:
        client = _managed_client(timeout=30.0)
        try:
            task = asyncio.create_task(client.chat_with_functions([], []))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            with pytest.raises(LLMSlotPoisonedError, match="cancelled"):
                await client.chat_with_functions([], [])
        finally:
            await client.aclose()

    asyncio.run(request())
    assert paths == ["/v1/chat/completions"]


def test_managed_client_poisons_slot_when_erase_is_cancelled(monkeypatch: pytest.MonkeyPatch) -> None:
    erasing = asyncio.Event()
    paths: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(200, json=REPLY)
        erasing.set()
        await asyncio.sleep(10)
        return httpx.Response(200, json={"id_slot": 0})

    _install_transport(monkeypatch, handler)

    async def request() -> None:
        client = _managed_client(timeout=30.0)
        try:
            task = asyncio.create_task(client.chat_with_functions([], []))
            await erasing.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            with pytest.raises(LLMSlotPoisonedError, match="cancelled"):
                await client.chat_with_functions([], [])
        finally:
            await client.aclose()

    asyncio.run(request())
    assert paths == ["/v1/chat/completions", "/slots/0"]


@pytest.mark.parametrize(("status", "payload"), [
    (501, {"error": {"message": "no slot action"}}),
    (200, {"id_slot": 1, "n_erased": 42}),
    (200, {"id_slot": 0, "n_erased": True}),
    (200, {}),
])
def test_managed_client_poisons_slot_when_erase_fails(monkeypatch, status, payload) -> None:
    calls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(200, json=REPLY)
        return httpx.Response(status, json=payload)

    _install_transport(monkeypatch, handler)

    async def request() -> None:
        client = _managed_client()
        try:
            with pytest.raises(LLMError, match="Failed to erase"):
                await client.chat_with_functions([], [])
            with pytest.raises(LLMSlotPoisonedError, match="failed"):
                await client.chat_with_functions([], [])
        finally:
            await client.aclose()

    asyncio.run(request())
    # Erasure is never silently disabled: the next call is refused, not sent.
    assert calls == ["/v1/chat/completions", "/slots/0"]


def test_managed_client_poisons_slot_when_erase_transport_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(200, json=REPLY)
        raise httpx.ConnectTimeout("erase timed out")

    _install_transport(monkeypatch, handler)

    async def request() -> None:
        client = _managed_client()
        try:
            with pytest.raises(LLMError, match="Failed to erase"):
                await client.chat_with_functions([], [])
            with pytest.raises(LLMSlotPoisonedError):
                await client.chat_with_functions([], [])
        finally:
            await client.aclose()

    asyncio.run(request())


def test_managed_client_poisons_slot_on_http_error_without_echoing_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="secret prompt and token")

    _install_transport(monkeypatch, handler)

    async def request() -> None:
        client = _managed_client()
        try:
            with pytest.raises(LLMError, match="HTTP 500") as error:
                await client.chat_with_functions([], [])
            assert "secret" not in str(error.value)
            with pytest.raises(LLMSlotPoisonedError):
                await client.chat_with_functions([], [])
        finally:
            await client.aclose()

    asyncio.run(request())


def test_managed_client_poisons_slot_on_malformed_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not json, secret prompt")

    _install_transport(monkeypatch, handler)

    async def request() -> None:
        client = _managed_client()
        try:
            with pytest.raises(LLMError, match="not a usable JSON object") as error:
                await client.chat_with_functions([], [])
            assert "secret prompt" not in str(error.value)
            with pytest.raises(LLMSlotPoisonedError):
                await client.chat_with_functions([], [])
        finally:
            await client.aclose()

    asyncio.run(request())


@pytest.mark.parametrize("timeout", [float("inf"), float("nan"), 0.0, -1.0])
def test_managed_client_requires_a_finite_positive_deadline(timeout: float) -> None:
    with pytest.raises(ValueError, match="finite positive"):
        _managed_client(timeout=timeout)


# ─── bounded response bodies ───────────────────────────────────────────


def test_completion_body_over_limit_is_rejected_before_parsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [b"x" * 65536 for _ in range(40)]  # 2.5 MiB, above the 2 MiB cap
    yielded = 0

    async def content() -> AsyncIterator[bytes]:
        nonlocal yielded
        for chunk in chunks:
            yielded += 1
            yield chunk

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=content())

    _install_transport(monkeypatch, handler)

    async def request() -> None:
        client = OpenAICompatibleClient("http://127.0.0.1:8080/v1", model="m")
        try:
            with pytest.raises(LLMError, match="exceeded") as error:
                await client.chat_with_functions([], [])
            assert "xxxx" not in str(error.value)
        finally:
            await client.aclose()

    asyncio.run(request())
    assert yielded < len(chunks)


def test_error_response_body_is_never_read(monkeypatch: pytest.MonkeyPatch) -> None:
    read = False

    async def content() -> AsyncIterator[bytes]:
        nonlocal read
        read = True
        yield b"x" * 65536

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(413, content=content(), headers={"content-encoding": "identity"})

    _install_transport(monkeypatch, handler)

    async def request() -> None:
        client = OpenAICompatibleClient("http://127.0.0.1:8080/v1", model="m")
        try:
            with pytest.raises(LLMError, match="HTTP 413"):
                await client.chat_with_functions([], [])
        finally:
            await client.aclose()

    asyncio.run(request())
    assert read is False


def test_compressed_response_is_rejected_before_decompression(monkeypatch: pytest.MonkeyPatch) -> None:
    read = False

    async def content() -> AsyncIterator[bytes]:
        nonlocal read
        read = True
        yield b"compressed"

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=content(), headers={"content-encoding": "gzip"})

    _install_transport(monkeypatch, handler)

    async def request() -> None:
        client = OpenAICompatibleClient("http://127.0.0.1:8080/v1", model="m")
        try:
            with pytest.raises(LLMError, match="content encoding"):
                await client.chat_with_functions([], [])
        finally:
            await client.aclose()

    asyncio.run(request())
    assert not read


def test_client_rejects_json_with_duplicate_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text='{"choices": [], "choices": []}')

    _install_transport(monkeypatch, handler)

    async def request() -> None:
        client = OpenAICompatibleClient("http://127.0.0.1:8080/v1", model="m")
        try:
            with pytest.raises(LLMError, match="duplicate keys"):
                await client.chat_with_functions([], [])
        finally:
            await client.aclose()

    asyncio.run(request())


def test_gemini_over_limit_body_does_not_expose_the_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"] == "top-secret-key"
        assert "top-secret-key" not in str(request.url)
        return httpx.Response(200, content=b'{"candidates": []}' + b"x" * llm_clients._MAX_RESPONSE_BYTES)

    _install_transport(monkeypatch, handler)

    async def request() -> None:
        client = GeminiClient(api_key="top-secret-key", model="gemini-test")
        try:
            with pytest.raises(LLMError, match="exceeded") as error:
                await client.chat_with_functions([], [])
            assert "top-secret-key" not in str(error.value)
        finally:
            await client.aclose()

    asyncio.run(request())


@pytest.mark.parametrize("provider", ["openai", "gemini"])
def test_external_provider_deadline_covers_response_body(monkeypatch, provider) -> None:
    async def content() -> AsyncIterator[bytes]:
        yield b"{"
        await asyncio.sleep(10)

    _install_transport(monkeypatch, lambda request: httpx.Response(200, content=content()))

    async def request() -> None:
        client = (
            OpenAICompatibleClient("http://127.0.0.1:8080/v1", timeout=0.01)
            if provider == "openai"
            else GeminiClient(api_key="secret", timeout=0.01)
        )
        try:
            with pytest.raises(LLMError, match="Timed out"):
                await client.chat_with_functions([], [])
        finally:
            await client.aclose()

    asyncio.run(request())


def test_gemini_http_error_does_not_echo_remote_body(monkeypatch: pytest.MonkeyPatch) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="quota key=top-secret-key")

    _install_transport(monkeypatch, handler)

    async def request() -> None:
        client = GeminiClient(api_key="top-secret-key", model="gemini-test")
        try:
            with pytest.raises(LLMError, match="HTTP 500.*Gemini") as error:
                await client.chat_with_functions([], [])
            message = str(error.value)
            assert "top-secret-key" not in message
            assert "quota" not in message
        finally:
            await client.aclose()

    asyncio.run(request())


def test_gemini_success_is_normalized_through_bounded_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    data = {"candidates": [{"content": {"parts": [{"text": "hello"}]}}]}

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=data)

    _install_transport(monkeypatch, handler)

    async def request() -> None:
        client = GeminiClient(api_key="key", model="gemini-test")
        try:
            response = await client.chat_with_functions([], [])
        finally:
            await client.aclose()
        assert response["choices"][0]["message"]["content"] == "hello"

    asyncio.run(request())


# ─── Gemini payload conversion ─────────────────────────────────────────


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


def test_openai_compatible_llm_seed_offset_shifts_seed_deterministically(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_payloads: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content))
        return httpx.Response(200, json=REPLY)

    _install_transport(monkeypatch, handler)

    async def run() -> None:
        seeded = OpenAICompatibleClient(
            "http://127.0.0.1:8080/v1", model="m", completion_options={"seed": 42, "temperature": 0.6},
        )
        unseeded = OpenAICompatibleClient(
            "http://127.0.0.1:8080/v1", model="m", completion_options={"temperature": 0.6},
        )
        try:
            await seeded.chat_with_functions([{"role": "user", "content": "first"}], [])
            with llm_clients.llm_seed_offset(1):
                await seeded.chat_with_functions([{"role": "user", "content": "retry1"}], [])
            with llm_clients.llm_seed_offset(2):
                await seeded.chat_with_functions([{"role": "user", "content": "retry2"}], [])
                await unseeded.chat_with_functions([{"role": "user", "content": "unseeded"}], [])
            # Context exits cleanly back to the base seed.
            await seeded.chat_with_functions([{"role": "user", "content": "after"}], [])
        finally:
            await seeded.aclose()
            await unseeded.aclose()

    asyncio.run(run())

    assert [p.get("seed") for p in seen_payloads] == [42, 43, 44, None, 42]


def test_openai_compatible_llm_thinking_overrides_only_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_payloads: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content))
        return httpx.Response(200, json=REPLY)

    _install_transport(monkeypatch, handler)

    async def run() -> None:
        llama = OpenAICompatibleClient(
            "http://127.0.0.1:8080/v1",
            model="m",
            completion_options={"chat_template_kwargs": {"enable_thinking": True}},
        )
        plain = OpenAICompatibleClient(
            "http://127.0.0.1:8080/v1",
            model="m",
            completion_options={"temperature": 0.2},
        )
        try:
            await llama.chat_with_functions([{"role": "user", "content": "default"}], [])
            with llm_clients.llm_thinking(False):
                await llama.chat_with_functions([{"role": "user", "content": "fast"}], [])
                await plain.chat_with_functions([{"role": "user", "content": "plain"}], [])
            # Context exits cleanly back to the configured default without mutating completion_options.
            await llama.chat_with_functions([{"role": "user", "content": "restored"}], [])
        finally:
            await llama.aclose()
            await plain.aclose()

    asyncio.run(run())

    assert [p.get("chat_template_kwargs") for p in seen_payloads] == [
        {"enable_thinking": True},
        {"enable_thinking": False},
        None,
        {"enable_thinking": True},
    ]
