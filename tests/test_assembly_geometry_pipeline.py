"""Per-design geometry fan-out uses the model's method and isolates repairs."""

from __future__ import annotations

import asyncio
import json
from copy import deepcopy
from typing import Any

from shapeforge.assembly_agent import geometry_still_fits
from shapeforge.llm_clients import LLMClient
from shapeforge.orchestrator import Orchestrator
from shapeforge.part_operations import build_part_operations
from shapeforge.types import ExecutionContext, PipelineBranch
from tests.planning_replies import planning_reply


def _part(part_id: str, dimensions: list[float]) -> dict[str, Any]:
    return {"id": part_id, "purpose": f"Build {part_id}", "size_m": dimensions, "up": "+z", "front": "-y"}


def _endpoint(instance: str, z: int, x: float = 0.5) -> dict[str, Any]:
    return {"instance": instance, "uv": [x, 0.5], "normal": "+z" if z else "-z"}


_PLAN = {
    "name": "supported bench", "size_m": [1.4, 0.6, 0.8], "root": "base",
    "parts": [_part("base", [1.4, 0.6, 0.1]), _part("upright", [0.2, 0.2, 0.7])],
    "instances": [{"id": "base", "part": "base"}, {"id": "left", "part": "upright"},
                  {"id": "right", "part": "upright"}],
    # Each upright meets the bench at its own contact point.
    "joints": [
        {"a": _endpoint("base", 1, 0.25), "b": _endpoint("left", 0)},
        {"a": _endpoint("base", 1, 0.75), "b": _endpoint("right", 0)},
    ],
}
_BOX: dict[str, Any] = {
    "part": "base", "method": "mesh",
    "vertices": [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    "faces": [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
              [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]],
}


class GeometryModel(LLMClient):
    def __init__(self, *, permanently_invalid: bool = False, off_frame: bool = False) -> None:
        self.permanently_invalid = permanently_invalid
        self.off_frame = off_frame
        self.calls: list[tuple[str, list[dict[str, Any]]]] = []

    async def chat_with_functions(
        self, messages: list[dict[str, Any]], functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto",
    ) -> dict[str, Any]:
        request = json.loads(messages[1]["content"])
        if messages[0]["content"].startswith("A1 "):
            return {"choices": [{"message": {"content": json.dumps(planning_reply(_PLAN, messages))}}]}
        part_id = request["part"]["id"]
        self.calls.append((part_id, messages))
        payload: dict[str, Any]
        if part_id == "base":
            if self.off_frame:
                payload = {**_BOX, "vertices": [
                    [x * 1.4 + 0.1, y * 0.6 + 0.2, z * 0.1 + 0.05] for x, y, z in _BOX["vertices"]
                ]}
            elif self.permanently_invalid or len(messages) == 2:
                payload = {**_BOX, "faces": _BOX["faces"][:-1]}
            else:
                payload = _BOX
        else:
            # Non-square meter-scale outline: proportions must survive the fit.
            outline = [[30.0, 20.0], [220.0, 20.0], [220.0, 180.0], [30.0, 180.0]] if self.off_frame else [
                [0, 0], [1, 0], [1, 1], [0, 1],
            ]
            payload = {"part": "upright", "method": "procedural",
                       "base": {"op": "extrude", "axis": "z", "outline": outline},
                       "edge": {"op": "bevel", "amount": 0.02}}
        return {"choices": [{"message": {"content": json.dumps(payload)}}]}


def test_wrong_revolution_axis_is_repaired_before_the_circle_is_stretched(monkeypatch, tmp_path):
    class RoundModel(GeometryModel):
        async def chat_with_functions(self, messages, functions, function_call="auto"):
            if json.loads(messages[1]["content"]).get("part", {}).get("id") != "upright":
                return await super().chat_with_functions(messages, functions, function_call)
            axis = "x" if len(messages) == 2 else "z"
            payload = {"part": "upright", "method": "procedural",
                       "base": {"op": "revolve", "axis": axis, "segments": 16, "profile": [[1, 0], [1, 1]]}}
            return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    monkeypatch.chdir(tmp_path)
    result = asyncio.run(Orchestrator(llm_client=RoundModel()).run(
        "A bench with two cylindrical uprights", branch=PipelineBranch.ASSEMBLY, context={"assembly_stage": "geometry"},
    ))
    assert "error" not in result.metadata
    upright = next(item["geometry"] for item in result.artifacts.values() if item.get("part_id") == "upright")
    assert upright["operations"][0]["axis"] == "z"
    assert "distorts_section" not in upright["fit"]
    assert "ellipse" in result.metadata["geometry"]["upright"]["validation_errors"][0]


def test_repairs_only_the_bad_part_and_keeps_model_selected_geometry(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    model = GeometryModel()
    orch = Orchestrator(llm_client=model)
    execution = asyncio.run(orch.run("Bench", branch=PipelineBranch.ASSEMBLY, context={"assembly_stage": "geometry"}))
    assert "error" not in execution.metadata
    assert [part for part, _ in model.calls] == ["base", "base", "upright"]
    assert "not closed" in model.calls[1][1][-1]["content"]
    result = {x["part_id"]: x["geometry"] for x in execution.artifacts.values() if "geometry" in x}
    assert result["base"]["method"] == "mesh"
    assert [max(axis) for axis in zip(*result["base"]["vertices_m"])] == [1.4, 0.6, 0.1]
    assert result["upright"]["method"] == "procedural"
    assert [max(axis) for axis in zip(*result["upright"]["vertices_m"])] == [0.2, 0.2, 0.7]
    assert len(result["upright"]["vertices_m"]) > len(result["base"]["vertices_m"])
    assert execution.metadata["geometry"]["base"]["attempts"] == 2
    assert execution.metadata["geometry"]["upright"]["attempts"] == 1


def test_part_geometry_in_a_local_frame_is_fitted_to_the_declared_box(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    model = GeometryModel(off_frame=True)
    execution = asyncio.run(Orchestrator(llm_client=model).run(
        "Bench", branch=PipelineBranch.ASSEMBLY, context={"assembly_stage": "geometry"},
    ))
    assert "error" not in execution.metadata
    assert [part for part, _ in model.calls] == ["base", "upright"]
    result = {x["part_id"]: x["geometry"] for x in execution.artifacts.values() if "geometry" in x}
    assert [max(axis) for axis in zip(*result["base"]["vertices_m"])] == [1.4, 0.6, 0.1]
    assert [min(axis) for axis in zip(*result["base"]["vertices_m"])] == [0.0, 0.0, 0.0]
    # A meter-scale (190x160 mm) outline is accepted and scaled to the declared box.
    assert [max(axis) for axis in zip(*result["upright"]["vertices_m"])] == [0.2, 0.2, 0.7]
    assert [min(axis) for axis in zip(*result["upright"]["vertices_m"])] == [0.0, 0.0, 0.0]
    assert execution.metadata["geometry"]["base"]["attempts"] == 1
    assert execution.metadata["geometry"]["upright"]["attempts"] == 1


def test_nested_round_correction_preserves_the_shape_instead_of_dropping_the_modifier(monkeypatch, tmp_path) -> None:
    class NestedRound(GeometryModel):
        async def chat_with_functions(self, messages, functions, function_call="auto"):
            request = json.loads(messages[1]["content"])
            if request.get("part", {}).get("id") != "upright":
                return await super().chat_with_functions(messages, functions, function_call)
            base = {"op": "extrude", "axis": "z", "outline": [[0, 0], [1, 0], [1, 1], [0, 1]]}
            edge = {"op": "round", "amount": .12, "steps": 4}
            payload = {"part": "upright", "method": "procedural", "base": base}
            if len(messages) == 2:
                base["edge"] = edge
            elif "base.edge belongs at the top level" in messages[-1]["content"]:
                payload["edge"] = edge
            return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    monkeypatch.chdir(tmp_path)
    execution = asyncio.run(Orchestrator(llm_client=NestedRound()).run(
        "Bench with a rounded upright", branch=PipelineBranch.ASSEMBLY, context={"assembly_stage": "geometry"},
    ))
    assert "error" not in execution.metadata
    upright = next(a["geometry"] for a in execution.artifacts.values() if a.get("part_id") == "upright")
    assert len({z for _, _, z in upright["vertices_m"]}) == 10
    assert max(z for _, _, z in upright["vertices_m"]) == .7


def test_exhausted_geometry_does_not_replace_part_or_cancel_independent_sibling(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    model = GeometryModel(permanently_invalid=True)
    orch = Orchestrator(llm_client=model)
    execution = asyncio.run(orch.run("Bench", branch=PipelineBranch.ASSEMBLY, context={"assembly_stage": "geometry"}))
    assert execution.metadata["failed_step"] == "Part Geometry: base"
    # Identical rejected replies stop early instead of burning a third call.
    assert "repeated the same rejected geometry without changing its structure" in execution.metadata["error"]
    assert {x["part_id"] for x in execution.artifacts.values() if "geometry" in x} == {"upright"}
    assert [part for part, _ in model.calls] == ["base", "base", "upright"]


_MATERIAL_PROMPT = "Bench with a red top and upright made of oiled oak, grain running vertically"
_RED: dict[str, Any] = {"base_color": "#9d1727", "metallic": 0.0, "roughness": 0.7}
_OAK = {"base_color": "#a7703b", "metallic": 0.0, "roughness": 0.37, "texture": {
    "pattern": {"op": "bands", "axis": "z", "spacing_m": 0.003, "distortion": 0.25},
    "color": "#71411f", "roughness": 0.48, "relief_m": 0.0002,
}}


class SurfaceModel(GeometryModel):
    def __init__(self, *, geometry_fails: bool = False, material_fails: bool = False) -> None:
        super().__init__(permanently_invalid=geometry_fails)
        self.material_fails = material_fails
        self.materials: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []

    async def chat_with_functions(
        self, messages: list[dict[str, Any]], functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto",
    ) -> dict[str, Any]:
        if messages[0]["content"].startswith("A1 intent:"):
            intent = {"object": _PLAN["name"], "requirements": [
                {"id": "r1", "target": "base", "color": "red"},
                {"id": "r2", "target": "upright", "material": "oiled oak", "pattern": "vertical grain"},
            ]}
            return {"choices": [{"message": {"content": json.dumps(intent)}}]}
        if not messages[0]["content"].startswith("Design the surface"):
            return await super().chat_with_functions(messages, functions, function_call)
        request = json.loads(messages[1]["content"])
        self.materials.append((request, messages))
        part = request["part"]["id"]
        material = _RED if part == "base" else _OAK
        if part == "base" and (len(messages) == 2 or self.material_fails):
            material = {**material, "base_color": "red"}
        return {"choices": [{"message": {"content": json.dumps({"part": part, "material": material})}}]}


def _surfaces(model: SurfaceModel) -> ExecutionContext:
    return asyncio.run(Orchestrator(llm_client=model).run(
        _MATERIAL_PROMPT, branch=PipelineBranch.ASSEMBLY, context={"assembly_stage": "materials"},
    ))


def test_surfaces_use_original_color_and_only_retry_the_failed_material(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    model = SurfaceModel()
    result = _surfaces(model)
    assert "error" not in result.metadata
    assert [request["part"]["id"] for request, _ in model.materials] == ["base", "base", "upright"]
    assert result.metadata["materials"]["base"]["attempts"] == 2
    assert "base_color" in model.materials[1][1][-1]["content"]
    requests = [request for request, _ in model.materials]
    assert [request["prompt"] for request in requests] == ["red", "red", "oiled oak, vertical grain"]
    assert requests[0]["geometry"] == {"method": "mesh", "operations": []}
    assert requests[-1]["geometry"] == {
        "method": "procedural", "operations": [{"op": "extrude", "axis": "z"}, {"op": "bevel", "amount": 0.02}],
    }
    surfaces = {a["part_id"]: a["material"] for a in result.artifacts.values() if "material" in a}
    assert surfaces == {"base": _RED, "upright": _OAK}
    assert len([part for part, _ in model.calls if part == "upright"]) == 1


def test_failed_geometry_skips_only_its_material(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    model = SurfaceModel(geometry_fails=True)
    result = _surfaces(model)
    assert result.metadata["failed_step"] == "Part Geometry: base"
    assert [request["part"]["id"] for request, _ in model.materials] == ["upright"]
    assert next(s for s in result.metadata["steps"] if s["name"] == "Part Material: base")["status"] == "skipped"
    assert result.metadata["materials"]["upright"]["pattern"] == "bands"


def test_failed_surface_is_not_replaced_and_does_not_cancel_its_sibling(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    model = SurfaceModel(material_fails=True)
    result = _surfaces(model)
    assert result.metadata["failed_step"] == "Part Material: base"
    assert [request["part"]["id"] for request, _ in model.materials] == ["base", "base", "upright"]
    assert {a["part_id"] for a in result.artifacts.values() if "material" in a} == {"upright"}
    assert {a["part_id"] for a in result.artifacts.values() if "geometry" in a} == {"base", "upright"}


def test_pattern_warning_is_scoped_and_geometry_receives_only_local_purpose(monkeypatch, tmp_path) -> None:
    class ScopedSurfaces(SurfaceModel):
        async def chat_with_functions(self, messages, functions, function_call="auto"):
            system = messages[0]["content"]
            if system.startswith("A1 intent:"):
                draft = deepcopy(_PLAN)
                draft["parts"][0]["surface"] = {"description": "red coating", "visible_pattern": False}
                draft["parts"][1]["surface"] = {"description": "visible vertical wood grain", "visible_pattern": True}
                return {"choices": [{"message": {"content": json.dumps(planning_reply(draft, messages))}}]}
            request = json.loads(messages[1]["content"])
            if system.startswith("Design the surface") and request["part"]["id"] == "upright":
                self.materials.append((request, messages))
                recipe = {key: value for key, value in _OAK.items() if key != "texture"}
                return {"choices": [{"message": {"content": json.dumps({"part": "upright", "material": recipe})}}]}
            return await super().chat_with_functions(messages, functions, function_call)

    monkeypatch.chdir(tmp_path)
    model = ScopedSurfaces()
    result = _surfaces(model)
    assert "error" not in result.metadata
    traces = result.metadata["materials"]
    assert traces["upright"]["warnings"] == ["requested visible surface pattern was not generated"]
    assert "warnings" not in traces["base"]
    scopes = {request["part"]["id"]: request["part"]["surface"] for request, _ in model.materials}
    assert scopes["base"]["description"] == "red coating"
    assert scopes["upright"]["description"] == "visible vertical wood grain"
    assert all("red" not in request["prompt"] for request, _ in model.materials if request["part"]["id"] == "upright")
    geometry = next(messages for part, messages in model.calls if part == "upright")
    assert json.loads(geometry[1]["content"])["prompt"] == "Build upright"
    assert _MATERIAL_PROMPT not in geometry[1]["content"]


def test_reuse_rejects_moving_an_anchor_into_a_mesh_notch() -> None:
    vertices, faces = build_part_operations([{
        "op": "extrude", "axis": "z", "outline": [[0, 0], [1, 0], [1, .3], [.3, .3], [.3, 1], [0, 1]],
    }])
    mesh = {"vertices_m": vertices, "faces": faces}
    previous = {"purpose": "bracket", "size_m": [1, 1, 1], "up": "+z", "front": "-y",
                "anchors": [{"id": "a0", "position": [.1, .7, 1], "normal": "+z"}]}
    relocated = {**previous, "anchors": [{"id": "a1", "position": [.8, .7, 1], "normal": "+z"}]}
    assert not geometry_still_fits(relocated, previous, mesh)
