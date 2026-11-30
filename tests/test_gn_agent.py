"""Tests for the Geometry Nodes LLM agent and daemon integration."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from shapeforge.blender.client import BlenderDaemonClient
from shapeforge.cli import find_blender
from shapeforge.gn_agent import GNAgent
from shapeforge.gn_library import get_tree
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
        return {"choices": [{"message": {"role": "assistant", "content": self.contents.pop(0)}}]}


class FakeDaemon:
    def __init__(self, fail_first: bool = False) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.fail_first = fail_first

    async def call(self, method: str, params: dict[str, Any], **kwargs) -> dict[str, Any]:
        self.calls.append((method, params))
        if self.fail_first:
            self.fail_first = False
            raise RuntimeError("node type failed in Blender")
        if method == "add_procedural_material":
            return {
                "material": "SF_ProceduralWood",
                "kind": "wood",
                "node_count": 8,
                "node_types": ["ShaderNodeBsdfPrincipled"],
                "assigned": True,
                "object_id": params.get("object_name"),
            }
        return {
            "object_id": params.get("name", "gn_object"),
            "node_group": f"{params.get('name', 'gn_object')}_GN_v{params.get('version', 1)}",
            "version": params.get("version", 1),
        }


def test_gn_agent_accepts_direct_tree():
    daemon = FakeDaemon()
    agent = GNAgent(daemon_client=daemon)

    result = asyncio.run(
        agent.generate("cube", node_tree=get_tree("cube").to_dict(), name="direct_cube")
    )

    assert result["success"] is True
    assert result["object_id"] == "direct_cube"
    assert daemon.calls[0][0] == "add_geometry_nodes"


def test_gn_agent_generates_json_and_repairs_validation_error():
    llm = FakeLLM([
        json.dumps({"name": "bad", "version": 1, "nodes": [], "links": []}),
        json.dumps(get_tree("scatter").to_dict()),
    ])
    daemon = FakeDaemon()
    agent = GNAgent(llm_client=llm, daemon_client=daemon)

    result = asyncio.run(agent.generate("scatter on the input", name="scatter_obj"))

    assert result["success"] is True
    assert result["attempts"] == 2
    assert len(llm.calls) == 2
    assert "failed validation" in llm.calls[1][-1]["content"]


def test_gn_agent_reports_compile_failure():
    llm = FakeLLM([json.dumps(get_tree("cube").to_dict())])
    daemon = FakeDaemon(fail_first=True)
    agent = GNAgent(llm_client=llm, daemon_client=daemon, max_attempts=1)

    result = asyncio.run(agent.generate("cube", name="broken"))

    assert result["success"] is False
    assert "node type failed" in result["error"]


class FakeGNAgent:
    async def generate(self, description: str, **kwargs) -> dict[str, Any]:
        return {
            "success": True,
            "object_id": kwargs.get("name", "gn"),
            "node_group": "gn_group",
            "version": kwargs.get("version", 1),
        }


def test_arbitrary_geometry_agent_delegates_to_gn_agent():
    agent = ArbitraryGeometryAgent(
        BlenderDaemonClient(auto_restart=False),
        gn_agent=FakeGNAgent(),
    )
    context = ExecutionContext(
        session_id="gn",
        user_prompt="scatter",
        branch=PipelineBranch.GEOMETRY_NODES,
    )

    result = asyncio.run(
        agent.execute(
            "gn_agent_generate",
            {"description": "scatter cubes", "name": "gn1", "version": 2},
            context,
        )
    )

    assert result["success"] is True
    assert result["object_id"] == "gn1"
    assert result["version"] == 2


@pytest.mark.blender
@needs_blender
def test_daemon_compiles_and_reloads_gn_tree(tmp_path):
    assert BLENDER is not None

    async def scenario():
        from shapeforge.blender.client import BlenderDaemonClient

        client = BlenderDaemonClient(auto_restart=False)
        await client.start_daemon(blender_executable=BLENDER, startup_timeout=90)
        try:
            await client.call("clear_scene", {}, timeout=30)
            tree = get_tree("cube")
            added = await client.call(
                "add_geometry_nodes",
                {"name": "gn_cube", "node_tree": tree.to_dict(), "version": 1},
                timeout=60,
            )
            assert added["version"] == 1
            assert added["node_group"] == "gn_cube_GN_v1"

            reloaded = await client.call(
                "reload_geometry_nodes",
                {"name": "gn_cube", "node_tree": tree.to_dict(), "version": 2},
                timeout=60,
            )
            assert reloaded["version"] == 2
            assert reloaded["node_group"] == "gn_cube_GN_v2"
        finally:
            await client.stop_daemon()

    asyncio.run(scenario())


def test_gn_agent_applies_procedural_material():
    daemon = FakeDaemon()
    agent = GNAgent(daemon_client=daemon)

    result = asyncio.run(agent.generate(
        "cube",
        node_tree=get_tree("cube").to_dict(),
        name="wood_cube",
        material="wood",
    ))

    assert result["success"] is True
    assert result["material"]["assigned"] is True
    assert result["material_spec"]["kind"] == "wood"
    assert daemon.calls[1][0] == "add_procedural_material"
    assert daemon.calls[1][1]["object_name"] == "wood_cube"


def test_gn_agent_rejects_invalid_material():
    agent = GNAgent(daemon_client=FakeDaemon())
    result = asyncio.run(agent.generate(
        "cube",
        node_tree=get_tree("cube").to_dict(),
        material="unobtainium",
    ))
    assert result["success"] is False
    assert "unobtainium" in result["error"]
