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


def test_fix30_a2_fast_first_thinking_degenerate_1d_and_transverse_skew_retry() -> None:
    """FIX-30: A2 starts with thinking=False, rejects 1D outline and skewed extrude(y), escalates on retry."""
    from shapeforge.assembly_agent import generate_assembly_part
    from shapeforge.llm_clients import _THINKING

    observed_thinking: list[bool | None] = []
    sent_schemas: list[dict[str, Any] | None] = []

    class HammerHeadSpy(LLMClient):
        supports_json_schema = True

        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            observed_thinking.append(_THINKING.get())
            sent_schemas.append(response_format)
            attempt = len(observed_thinking)
            if attempt == 1:
                # Exact run-gek4txha/a2 attempt 1 degenerate 1D line (all v=0).
                payload = {
                    "part": "head_body", "method": "procedural",
                    "base": {
                        "op": "extrude", "axis": "y",
                        "outline": [[0, 0], [0.125, 0], [0.3, 0], [0.48, 0], [0, 0]],
                    },
                }
            elif attempt == 2:
                # Exact run-gek4txha/a2 attempt 2 skewed X-Z wedge under extrude(axis="y").
                payload = {
                    "part": "head_body", "method": "procedural",
                    "base": {"op": "extrude", "axis": "y", "outline": [[0, 0], [0.125, 0], [0.375, 0.25], [0, 0.25]]},
                }
            else:
                # Corrected Y-Z side profile along axis="x".
                payload = {
                    "part": "head_body", "method": "procedural",
                    "base": {"op": "extrude", "axis": "x", "outline": [[0, 0], [1, 0], [1, 0.5], [0, 1]]},
                }
            return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    plan = {
        "name": "hammer",
        "size_m": [0.06, 0.24, 0.64],
        "root": "head_body",
        "parts": [{
            "id": "head_body",
            "purpose": "solid upper body",
            "size_m": [0.06, 0.24, 0.16],
            "up": "+z",
            "front": "-y",
            "shape_method": "extrude",
            "anchors": [{"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"}],
        }],
        "instances": [{"id": "head_body", "part": "head_body"}],
        "joints": [],
    }
    trace: dict[str, Any] = {}
    geom = asyncio.run(generate_assembly_part(HammerHeadSpy(), plan, "head_body", trace, prompt="hammer"))
    assert geom["operations"][0]["axis"] == "x"
    # Attempt 1 ran fast (thinking=False); attempts 2 and 3 escalated to thinking=True via correction.
    assert observed_thinking == [False, True, True]
    assert "degenerate (zero span along u or v)" in trace["validation_errors"][0]
    assert "unintended left-right X asymmetry" in trace["validation_errors"][1]
    # Narrowed schema omits refusal and non-extrude variants.
    schema = sent_schemas[0]["json_schema"]["schema"]
    assert not any("refusal" in v.get("properties", {}) for v in schema["anyOf"])


def test_fix30_revolve_axes_tolerance_oval_fallback_and_a1_harmonization() -> None:
    """FIX-30: near-circular extents expose revolve_axes, oval revolve falls back to loft, A1 harmonizes revolved."""
    from shapeforge.assembly_agent import _revolve_axes_for, generate_assembly_part
    from shapeforge.assembly_planning import _harmonize_revolved_size
    from shapeforge.types import ExecutionContext

    # 2% rounding drift from proportions shares still permits revolve about z without distortion flag.
    assert _revolve_axes_for([0.025, 0.0255, 0.30]) == ["z"]
    # True 2:1 ellipse stays forbidden.
    assert _revolve_axes_for([0.06, 0.03, 0.50]) == []

    # A1 harmonizes an unstated revolved handle [0.0225, 0.09, 0.48] to equal [0.045, 0.045, 0.48].
    ctx = ExecutionContext(session_id="s1", user_prompt="hammer", branch=PipelineBranch.ASSEMBLY)
    ctx.set_artifact("s1_a1_intent_root", {"object": "hammer", "requirements": []})
    ctx.set_artifact("s1_a1_envelope_root", {"size_m": [0.15, 0.30, 0.80]})
    ctx.set_artifact("s1_a1_interface_handle", {
        "interfaces": [{"node": "head", "kind": "fastening", "normal": "+z", "area_m2": 0.001}],
    })
    harmonized = _harmonize_revolved_size(ctx, "handle", [0.0225, 0.09, 0.48])
    assert harmonized == [0.045, 0.045, 0.48]
    assert _revolve_axes_for(harmonized) == ["z"]

    # Saved oval part with shape_method="revolve" and >5% unequal cross-section falls back to loft instead of deadlock.
    seen_rules: list[str] = []

    class OvalLoftModel(LLMClient):
        supports_json_schema = True

        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            req = json.loads(messages[1]["content"])
            seen_rules.append(req.get("decided_method", ""))
            payload = {
                "part": "handle",
                "method": "procedural",
                "base": {"op": "loft", "axis": "z", "segments": 16, "sections": [[0, 1, 1], [1, 1, 1]], "power": 2},
            }
            return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    oval_plan = {
        "name": "hammer",
        "size_m": [0.06, 0.12, 0.48],
        "root": "handle",
        "parts": [{
            "id": "handle",
            "purpose": "oval grip",
            "size_m": [0.0225, 0.09, 0.48],
            "up": "+z",
            "front": "-y",
            "shape_method": "revolve",
            "anchors": [{"id": "a0", "position": [0.5, 0.5, 1.0], "normal": "+z"}],
        }],
        "instances": [{"id": "handle", "part": "handle"}],
        "joints": [],
    }
    geom = asyncio.run(generate_assembly_part(OvalLoftModel(), oval_plan, "handle", {}, prompt="hammer"))
    assert seen_rules == ["loft"]
    assert geom["operations"][0]["op"] == "loft"


def test_fix31_a3_fast_first_no_refusal_natural_wood_pattern_and_part_context() -> None:
    """FIX-31: A3 uses thinking=False on attempt 1 (escalates on retry), no refusal, wood texture, and part_context."""
    from shapeforge.assembly_agent import generate_assembly_material
    from shapeforge.assembly_planning import _part
    from shapeforge.llm_clients import _THINKING
    from shapeforge.part_materials import has_explicit_material, has_natural_surface_pattern
    from shapeforge.types import ExecutionContext

    # Natural textured substrate detection (wood/stone/fabric) vs plain paint/color.
    assert has_natural_surface_pattern("red, wood") is True
    assert has_natural_surface_pattern("дубовая ручка") is True
    assert has_natural_surface_pattern("red coating") is False
    assert has_explicit_material("blue") is False
    assert has_explicit_material("red, wood") is True

    # A1 _part() sets visible_pattern=True automatically for natural wood even without explicit "pattern" field.
    ctx = ExecutionContext(session_id="s1", user_prompt="red wooden handle hammer", branch=PipelineBranch.ASSEMBLY)
    ctx.set_artifact("s1_a1_intent_root", {
        "object": "hammer",
        "requirements": [
            {"id": "r1", "target": "vertical_handle", "color": "red", "material": "wood"},
            {"id": "r2", "target": "head_body", "color": "blue"},
        ],
    })
    ctx.set_artifact("s1_a1_inventory_root", {
        "designs": [
            {"id": "vertical_handle", "role": "long vertical grip"},
            {"id": "head_body", "role": "solid upper body"},
        ],
        "instances": [],
        "groups": [],
    })
    ctx.set_artifact("s1_a1_dimensions_vertical_handle", {"size_m": [0.03, 0.03, 0.30]})
    ctx.set_artifact("s1_a1_dimensions_head_body", {"size_m": [0.04, 0.12, 0.05]})
    handle_part = _part(ctx, {"id": "vertical_handle", "role": "long vertical grip"})
    head_part = _part(ctx, {"id": "head_body", "role": "solid upper body"})
    assert handle_part["surface"] == {"description": "red, wood", "visible_pattern": True}
    assert head_part["surface"] == {"description": "blue", "visible_pattern": False}

    # A3 call on saved hammer plan (even where visible_pattern was False in old plan):
    # - attempt 1 runs with thinking=False, schema has no refusal branch;
    # - attempt 2 (after invalid color) escalates to thinking=True;
    # - handle gets texture_hint and warns if uniform; head gets part_context with request_context & substrate_hint.
    observed: list[tuple[str, bool | None, dict[str, Any], dict[str, Any]]] = []
    head_attempts = 0

    class MaterialSpy(LLMClient):
        supports_json_schema = True

        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            nonlocal head_attempts
            req = json.loads(messages[1]["content"])
            pid = req["part"]["id"]
            assert response_format is not None
            schema = response_format["json_schema"]["schema"]
            observed.append((pid, _THINKING.get(), req, schema))
            if pid == "vertical_handle":
                mat = {"base_color": "#d32f2f", "roughness": 0.6, "metallic": 0.0}
            else:
                head_attempts += 1
                if head_attempts == 1:
                    mat = {"base_color": "blue", "roughness": 0.3, "metallic": 0.8}
                else:
                    mat = {"base_color": "#1f5fb3", "roughness": 0.3, "metallic": 0.8}
            return {"choices": [{"message": {"content": json.dumps({"part": pid, "material": mat})}}]}

    saved_plan = {
        "name": "hammer",
        "parts": [
            {"id": "vertical_handle", "purpose": "long vertical grip", "size_m": [0.03, 0.03, 0.30],
             "surface": {"description": "red, wood", "visible_pattern": False}},
            {"id": "head_body", "purpose": "solid upper body", "size_m": [0.04, 0.12, 0.05],
             "surface": {"description": "blue", "visible_pattern": False}},
        ],
    }
    geom = {"method": "procedural", "operations": [{"op": "extrude", "axis": "z"}]}
    spy = MaterialSpy()
    handle_trace: dict[str, Any] = {}
    asyncio.run(generate_assembly_material(
        spy, "Hammer with red wooden handle and blue head", saved_plan, "vertical_handle", geom, handle_trace,
    ))
    head_trace: dict[str, Any] = {}
    asyncio.run(generate_assembly_material(
        spy, "Hammer with red wooden handle and blue head", saved_plan, "head_body", geom, head_trace,
    ))

    # Thinking flags: handle attempt 1 -> False; head attempt 1 -> False, attempt 2 (correction) -> True.
    assert [(pid, think) for pid, think, _, _ in observed] == [
        ("vertical_handle", False),
        ("head_body", False),
        ("head_body", True),
    ]
    # No refusal branch in any A3 schema.
    assert all("anyOf" not in schema and "refusal" not in schema.get("properties", {})
               for _, _, _, schema in observed)
    # Handle gets texture_hint and emits missing-pattern warning when returned uniform.
    handle_req = observed[0][2]
    assert "texture_hint" in handle_req
    assert handle_trace["warnings"] == ["requested visible surface pattern was not generated"]
    # Head preserves scoped prompt="blue", carries full context & substrate_hint in part_context.
    head_req = observed[1][2]
    assert head_req["prompt"] == "blue"
    assert head_req["part_context"]["request_context"] == "Hammer with red wooden handle and blue head"
    assert head_req["part_context"]["purpose"] == "solid upper body"
    assert "substrate_hint" in head_req["part_context"]
    assert "warnings" not in head_trace
