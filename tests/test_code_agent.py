"""Tests for the LLM code-generation/repair loop."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from shapeforge.blender.client import BlenderDaemonClient
from shapeforge.cli import find_blender
from shapeforge.code_agent import CodeAgent, CodeGenerationError
from shapeforge.code_sandbox import CodeSandbox, CodeSandboxResult
from shapeforge.llm_clients import LLMClient
from shapeforge.orchestrator import ArbitraryGeometryAgent
from shapeforge.types import ExecutionContext, PipelineBranch

BLENDER: str | None
try:
    BLENDER = find_blender()
except SystemExit:
    BLENDER = None

needs_blender = pytest.mark.skipif(BLENDER is None, reason="Blender not installed")


class FakeLLM(LLMClient):
    def __init__(self, contents: list[str]) -> None:
        self.contents = list(contents)
        self.calls: list[list[dict[str, Any]]] = []

    async def chat_with_functions(
        self,
        messages: list[dict[str, Any]],
        functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto",
    ) -> dict[str, Any]:
        self.calls.append(list(messages))
        if not self.contents:
            raise RuntimeError("no scripted content left")
        return {"choices": [{"message": {"role": "assistant", "content": self.contents.pop(0)}}]}


class FakeSandbox:
    def __init__(self, succeed: bool = True) -> None:
        self.succeed = succeed
        self.calls: list[str] = []

    def run(
        self,
        code: str,
        output_dir: str | Path,
        *,
        name: str = "mesh",
        timeout_seconds: float | None = None,
    ) -> CodeSandboxResult:
        self.calls.append(code)
        return CodeSandboxResult(
            success=self.succeed,
            code=code,
            object_id=name if self.succeed else None,
            vertex_count=8 if self.succeed else 0,
            face_count=6 if self.succeed else 0,
            error=None if self.succeed else "boom",
        )


def test_code_agent_generates_and_runs_code(tmp_path: Path):
    llm = FakeLLM(["```python\nmesh = create_primitive('cube')\n```"])
    sandbox = FakeSandbox()
    agent = CodeAgent(llm_client=llm, sandbox=sandbox)

    result = asyncio.run(agent.generate("a cube", tmp_path / "out"))

    assert result.success is True
    assert result.vertex_count == 8
    assert len(llm.calls) == 1
    assert sandbox.calls[0].startswith("mesh = create_primitive")


def test_code_agent_repairs_rejected_code(tmp_path: Path):
    llm = FakeLLM([
        "import os\nmesh = None\n",
        "mesh = create_primitive('cube')\n",
    ])
    sandbox = FakeSandbox()
    agent = CodeAgent(llm_client=llm, sandbox=sandbox)

    result = asyncio.run(agent.generate("a cube", tmp_path / "out"))

    assert result.success is True
    assert result.attempts == 2
    assert len(llm.calls) == 2
    assert "The code failed" in llm.calls[1][-1]["content"]
    assert len(sandbox.calls) == 1


def test_code_agent_accepts_direct_python_code_without_llm(tmp_path: Path):
    sandbox = FakeSandbox()
    agent = CodeAgent(sandbox=sandbox)

    result = asyncio.run(
        agent.generate("ignored", tmp_path / "out", python_code="mesh = create_primitive('cube')")
    )

    assert result.success is True
    assert len(sandbox.calls) == 1


def test_code_agent_requires_llm_or_code(tmp_path: Path):
    agent = CodeAgent()

    with pytest.raises(CodeGenerationError, match="python_code is required"):
        asyncio.run(agent.generate("a cube", tmp_path / "out"))


class FakeCodeAgent:
    async def generate(self, description: str, output_dir: Path, **kwargs) -> CodeSandboxResult:
        return CodeSandboxResult(
            success=True,
            code="mesh = create_primitive('cube')",
            object_id="agent_cube",
            glb_path=Path(output_dir) / "model.glb",
            blend_path=Path(output_dir) / "scene.blend",
            vertex_count=8,
            face_count=6,
            attempts=1,
        )


def test_arbitrary_geometry_agent_delegates_to_code_agent(tmp_path: Path):
    agent = ArbitraryGeometryAgent(
        BlenderDaemonClient(auto_restart=False),
        code_agent=FakeCodeAgent(),
    )
    context = ExecutionContext(
        session_id="code",
        user_prompt="cube",
        branch=PipelineBranch.CODE_SANDBOX,
    )

    result = asyncio.run(
        agent.execute(
            "code_agent_generate",
            {"description": "a cube", "output_dir": str(tmp_path / "out")},
            context,
        )
    )

    assert result["success"] is True
    assert result["object_id"] == "agent_cube"
    assert result["vertex_count"] == 8


@pytest.mark.blender
@needs_blender
def test_arbitrary_geometry_agent_executes_direct_code(tmp_path: Path):
    assert BLENDER is not None
    agent = ArbitraryGeometryAgent(
        BlenderDaemonClient(auto_restart=False),
        code_agent=CodeAgent(sandbox=CodeSandbox(blender_executable=BLENDER, timeout_seconds=60)),
    )
    context = ExecutionContext(
        session_id="code-real",
        user_prompt="cube",
        branch=PipelineBranch.CODE_SANDBOX,
    )

    result = asyncio.run(
        agent.execute(
            "code_agent_generate",
            {
                "python_code": "mesh = create_primitive('cube', size=1.0)\n",
                "output_dir": str(tmp_path / "code"),
            },
            context,
        )
    )

    assert result["success"] is True, result["error"]
    assert Path(result["glb_path"]).is_file()
    assert Path(result["blend_path"]).is_file()
