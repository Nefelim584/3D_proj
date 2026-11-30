"""Unit tests for the LLM function-calling router and agent validation."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from shapeforge.llm_clients import LLMClient
from shapeforge.orchestrator import Orchestrator, ToolAgent
from shapeforge.tool_validation import ToolValidationError
from shapeforge.types import ExecutionContext, PipelineBranch


class EchoAgent(ToolAgent):
    def __init__(self) -> None:
        super().__init__("echo", "Echo test agent")
        self.register_function("echo", self._echo)
        self.schema = {
            "name": "echo",
            "description": "Double an integer",
            "parameters": {
                "type": "object",
                "properties": {"value": {"type": "integer"}},
                "required": ["value"],
                "additionalProperties": False,
            },
        }

    async def _echo(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
        return {"value": params["value"] * 2}

    def get_system_prompt(self) -> str:
        return "echo agent"

    def get_function_schemas(self) -> list[dict[str, Any]]:
        return [self.schema]


class FakeLLM(LLMClient):
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.calls: list[list[dict[str, Any]]] = []

    async def chat_with_functions(
        self,
        messages: list[dict[str, Any]],
        functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto",
    ) -> dict[str, Any]:
        self.calls.append(list(messages))
        if not self.responses:
            raise RuntimeError("no scripted LLM response left")
        return self.responses.pop(0)


def tool_response(name: str, arguments: dict[str, Any], call_id: str = "call_1") -> dict[str, Any]:
    return {
        "choices": [{
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }],
            }
        }]
    }


def final_response(content: str) -> dict[str, Any]:
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


def make_orchestrator(responses: list[dict[str, Any]]) -> tuple[Orchestrator, FakeLLM]:
    llm = FakeLLM(responses)
    orchestrator = Orchestrator(llm_client=llm)
    orchestrator.agents = {"echo": EchoAgent()}
    return orchestrator, llm


def test_router_executes_tool_and_returns_final_answer(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    orchestrator, llm = make_orchestrator([
        tool_response("echo", {"value": 21}),
        final_response("done"),
    ])

    context = asyncio.run(orchestrator.run_with_llm("double 21"))

    assert context.artifacts["tool_0_0_echo"] == {"ok": True, "result": {"value": 42}}
    assert context.metadata["assistant_response"] == "done"
    assert len(llm.calls) == 2
    assert llm.calls[0][-1]["role"] == "user"


def test_router_reports_validation_errors_to_the_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    orchestrator, _ = make_orchestrator([
        tool_response("echo", {"value": "bad"}),
        final_response("corrected"),
    ])

    context = asyncio.run(orchestrator.run_with_llm("double bad"))

    assert context.artifacts["tool_0_0_echo"]["ok"] is False
    assert "expected integer" in context.metadata["tool_errors"][0]["error"]
    assert context.metadata["assistant_response"] == "corrected"


def test_router_stops_after_tool_error_budget(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    orchestrator, _ = make_orchestrator([
        tool_response("echo", {"value": "bad"}, call_id="a"),
        tool_response("echo", {"value": "bad"}, call_id="b"),
        final_response("never reached"),
    ])

    context = asyncio.run(
        orchestrator.run_with_llm("double bad", max_steps=5, max_tool_errors=1)
    )

    assert context.metadata["tool_retry_limit_reached"] is True
    assert len(context.metadata["tool_errors"]) == 2


def test_router_rejects_unknown_tools(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    orchestrator, _ = make_orchestrator([
        tool_response("missing_tool", {}),
        final_response("done"),
    ])

    context = asyncio.run(orchestrator.run_with_llm("call a missing tool"))

    assert context.artifacts["tool_0_0_missing_tool"]["ok"] is False
    assert "Unknown tool" in context.metadata["tool_errors"][0]["error"]


def test_router_supports_legacy_function_call(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    orchestrator, _ = make_orchestrator([
        {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "function_call": {"name": "echo", "arguments": '{"value": 5}'},
                }
            }]
        },
        final_response("done"),
    ])

    context = asyncio.run(orchestrator.run_with_llm("legacy call"))

    assert context.artifacts["tool_0_0_echo"]["result"] == {"value": 10}


def test_run_uses_llm_when_configured(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    orchestrator, llm = make_orchestrator([final_response("hello")])

    context = asyncio.run(orchestrator.run("hello"))

    assert context.metadata["assistant_response"] == "hello"
    assert len(llm.calls) == 1


def test_tool_agent_validates_before_execution():
    agent = EchoAgent()
    context = ExecutionContext(
        session_id="validation",
        user_prompt="test",
        branch=PipelineBranch.GENERATIVE,
    )

    with pytest.raises(ToolValidationError, match="expected integer"):
        asyncio.run(agent.execute("echo", {"value": "bad"}, context))
