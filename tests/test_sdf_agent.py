"""Unit tests for the SDF agent and its daemon integration."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from shapeforge.orchestrator import ArbitraryGeometryAgent
from shapeforge.sdf_agent import SDFAgent, SDFCodeGenerator
from shapeforge.sdf_safety import validate_sdf_code
from shapeforge.types import ExecutionContext, PipelineBranch


class FakeDaemon:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, method: str, params: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        params = dict(params or {})
        self.calls.append((method, params))
        if method == "add_sdf_mesh":
            return {
                "object_id": params["name"],
                "vertex_count": 120,
                "face_count": 240,
            }
        return {"success": True}


class FakeLLM:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls = 0

    async def chat_with_functions(
        self,
        messages: list[dict[str, Any]],
        functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto",
    ) -> dict[str, Any]:
        self.calls += 1
        if not self.responses:
            raise RuntimeError("no scripted LLM response left")
        return {"choices": [{"message": {"role": "assistant", "content": self.responses.pop(0)}}]}


def context() -> ExecutionContext:
    return ExecutionContext(
        session_id="sdf-test",
        user_prompt="screw thread",
        branch=PipelineBranch.SDF,
    )


def test_template_generation_builds_mesh() -> None:
    daemon = FakeDaemon()
    agent = SDFAgent(daemon_client=daemon)

    result = asyncio.run(agent.generate("screw thread", resolution=32, name="screw"))

    assert result["success"] is True
    assert result["attempts"] == 1
    assert result["object_id"] == "screw"
    assert result["vertex_count"] == 120
    assert "screw_thread" in result["sdf_code"]
    assert validate_sdf_code(result["sdf_code"]).valid is True
    method, params = daemon.calls[0]
    assert method == "add_sdf_mesh"
    assert params["resolution"] == 32
    assert params["bounds"] == {"min": [-2.0, -2.0, -3.0], "max": [2.0, 2.0, 3.0]}


def test_llm_repair_replaces_unsafe_source() -> None:
    unsafe = "import os\ndef sdf(x, y, z):\n    return 0.0\n"
    safe = "def sdf(x, y, z):\n    return sqrt(x * x + y * y + z * z) - 1.0\n"
    llm = FakeLLM([unsafe, safe])
    daemon = FakeDaemon()
    agent = SDFAgent(llm_client=llm, daemon_client=daemon)

    result = asyncio.run(agent.generate("a sphere"))

    assert llm.calls == 2
    assert result["success"] is True
    assert result["attempts"] == 2
    assert result["object_id"] == "sdf_object"
    assert len(daemon.calls) == 1
    assert "import os" not in result["sdf_code"]


def test_llm_gives_up_after_attempt_budget() -> None:
    llm = FakeLLM(["def sdf(x, y, z):\n    return x ** 1000\n"] * 3)
    daemon = FakeDaemon()
    agent = SDFAgent(llm_client=llm, daemon_client=daemon)

    result = asyncio.run(agent.generate("bad"))

    assert result["success"] is False
    assert result["attempts"] == 3
    assert daemon.calls == []
    assert "failed after 3 attempts" in result["error"]


def test_tool_functions_validate_and_compile() -> None:
    agent = SDFAgent()
    ctx = context()
    code = "sdf = sphere(1.0)"

    validated = asyncio.run(agent.execute("validate_sdf", {"sdf_code": code}, ctx))
    assert validated["valid"] is True

    compiled = asyncio.run(agent.execute("compile_sdf", {"sdf_code": code}, ctx))
    assert compiled["success"] is True
    assert compiled["compiled"] is True
    assert compiled["test_results"]["(0.0, 0.0, 0.0)"] == pytest.approx(-1.0)

    rejected = asyncio.run(agent.execute(
        "validate_sdf",
        {"sdf_code": "import os\nsdf = sphere(1.0)"},
        ctx,
    ))
    assert rejected["valid"] is False
    assert "import" in rejected["error"].lower()


def test_arbitrary_geometry_agent_uses_sdf_templates() -> None:
    daemon = FakeDaemon()
    agent = ArbitraryGeometryAgent(daemon)

    result = asyncio.run(agent.execute(
        "sdf_agent_generate",
        {"description": "cubic lattice", "resolution": 16, "name": "lattice_obj"},
        context(),
    ))

    assert result["success"] is True
    assert result["object_id"] == "lattice_obj"
    assert "lattice(" in result["sdf_code"]
    assert daemon.calls[0][0] == "add_sdf_mesh"


def test_explicit_sdf_code_skips_generation() -> None:
    agent = SDFAgent()
    code = "sdf = box((0.5, 0.5, 0.5))"
    result = asyncio.run(agent.generate("ignored", sdf_code=code))

    assert result["success"] is True
    assert result["sdf_code"] == code
    assert result["object_id"] is None
    assert result["evaluated_points"] == 4


def test_code_generator_produces_valid_source() -> None:
    code = SDFCodeGenerator().generate_from_spec({"name": "sphere", "radius": 2.0})
    assert validate_sdf_code(code).valid is True
    assert "sphere(radius=2.0)" in code
