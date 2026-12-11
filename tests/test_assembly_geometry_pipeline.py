"""Per-design geometry fan-out uses the model's method and isolates repairs."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from shapeforge.llm_clients import LLMClient
from shapeforge.orchestrator import Orchestrator
from shapeforge.types import PipelineBranch


def _part(part_id: str, dimensions: list[float]) -> dict[str, Any]:
    return {"id": part_id, "purpose": f"Build {part_id}", "size_m": dimensions, "up": "+z", "front": "-y"}


def _endpoint(instance: str, z: int) -> dict[str, Any]:
    return {"instance": instance, "position": [0.5, 0.5, z], "normal": "+z" if z else "-z"}


_PLAN = {
    "name": "supported bench", "size_m": [1.4, 0.6, 0.8], "root": "base",
    "parts": [_part("base", [1.4, 0.6, 0.1]), _part("upright", [0.2, 0.2, 0.7])],
    "instances": [{"id": "base", "part": "base"}, {"id": "left", "part": "upright"},
                  {"id": "right", "part": "upright"}],
    "joints": [{"a": _endpoint("base", 1), "b": _endpoint(name, 0)} for name in ("left", "right")],
}
_BOX = {
    "part": "base", "method": "mesh",
    "vertices": [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    "faces": [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
              [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]],
}


class GeometryModel(LLMClient):
    def __init__(self, *, permanently_invalid: bool = False) -> None:
        self.permanently_invalid = permanently_invalid
        self.calls: list[tuple[str, list[dict[str, Any]]]] = []

    async def chat_with_functions(
        self, messages: list[dict[str, Any]], functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto",
    ) -> dict[str, Any]:
        request = json.loads(messages[1]["content"])
        part_id = request["part"]["id"] if "part" in request else "planner"
        self.calls.append((part_id, messages))
        payload: dict[str, Any]
        if part_id == "planner":
            payload = _PLAN
        elif part_id == "base":
            payload = {**_BOX, "faces": _BOX["faces"][:-1]} if self.permanently_invalid or len(messages) == 2 else _BOX
        else:
            payload = {"part": "upright", "method": "procedural", "operations": [
                {"op": "extrude", "axis": "z", "outline": [[0, 0], [1, 0], [1, 1], [0, 1]]},
                {"op": "bevel", "amount": 0.02},
            ]}
        return {"choices": [{"message": {"content": json.dumps(payload)}}]}


def test_repairs_only_the_bad_part_and_keeps_model_selected_geometry(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    model = GeometryModel()
    orch = Orchestrator(llm_client=model)
    execution = asyncio.run(orch.run("Bench", branch=PipelineBranch.ASSEMBLY, context={"assembly_stage": "geometry"}))
    assert "error" not in execution.metadata
    assert [part for part, _ in model.calls] == ["planner", "base", "base", "upright"]
    assert "not closed" in model.calls[2][1][-1]["content"]
    result = {x["part_id"]: x["geometry"] for x in execution.artifacts.values() if "geometry" in x}
    assert result["base"]["method"] == "mesh"
    assert [max(axis) for axis in zip(*result["base"]["vertices_m"])] == [1.4, 0.6, 0.1]
    assert result["upright"]["method"] == "procedural"
    assert [max(axis) for axis in zip(*result["upright"]["vertices_m"])] == [0.2, 0.2, 0.7]
    assert len(result["upright"]["vertices_m"]) > len(result["base"]["vertices_m"])
    assert execution.metadata["geometry"]["base"]["attempts"] == 2
    assert execution.metadata["geometry"]["upright"]["attempts"] == 1


def test_exhausted_geometry_does_not_replace_part_or_cancel_independent_sibling(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    model = GeometryModel(permanently_invalid=True)
    orch = Orchestrator(llm_client=model)
    execution = asyncio.run(orch.run("Bench", branch=PipelineBranch.ASSEMBLY, context={"assembly_stage": "geometry"}))
    assert execution.metadata["failed_step"] == "Part Geometry: base"
    assert "after 3 attempts" in execution.metadata["error"]
    assert {x["part_id"] for x in execution.artifacts.values() if "geometry" in x} == {"upright"}
    assert [part for part, _ in model.calls] == ["planner", "base", "base", "base", "upright"]
