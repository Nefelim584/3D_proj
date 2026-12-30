"""F13: measured openings, native failures and editable CSG at the recipe boundary."""

import asyncio
import json
import math
from copy import deepcopy
from dataclasses import replace

import pytest

from shapeforge import assembly_collision, boolean_ops
from shapeforge.assembly_agent import generate_assembly_part
from shapeforge.assembly_export import AssemblySceneError, parse_scene_document
from shapeforge.assembly_schema import fragment_schema
from shapeforge.geometry_recipe import Feature, build_recipe, compile_recipe
from shapeforge.quality_profile import MeshCaps, resolve_profile, use_profile
from tests.test_assembly_collision import _patch_worker
from tests.test_assembly_compose import _document
from tests.test_assembly_local_regressions import Replies
from tests.test_geometry_recipe import PART, node, plate, recipe
from tests.test_recipe_profiles import _flat_area, _triangles


def holes(mode="through", side="+z"):
    bore = {"mode": mode, "surface": side, "centers_m": [[.1, .2], [.3, .1], [.5, .2]],
            "diameter_m": .06, "margin_m": .005, "segments": 16}
    if mode == "blind":
        bore.update(depth_m=.03, centers_m=[[.1, .2]])
    return recipe(plate(), node("drill", "difference", {"feature": "mount", "bore": bore, "min_wall_m": .008},
                                body="core"))


def box(name, x, y, z):
    return node(name, "extrude", {"axis": "z", "depth_m": z, "outline": [[0, 0], [x, 0], [x, y], [0, y]]})


def linked(op, offset, *, size=(.1, .2, .07), **params):
    cut = node("join", op, {"feature": "window", "offset_m": list(offset), **params}, body="core")
    cut["inputs"]["tool"] = "die"
    return recipe(plate(), box("die", *size), cut)


def window():
    return linked("difference", [.05, .1, -.01], size=(.15, .2, .07))


def again(graph, part=PART):
    copy = deepcopy(graph)
    body = build_recipe(graph, part)
    assert graph == copy
    assert build_recipe(json.loads(json.dumps(body["recipe"])), part) == body
    return body


def test_drill_series_crosses_both_caps_and_diameter_edits_rebuild_offline():
    scene = deepcopy(_document())
    graph = holes()
    scene["parts"][0]["geometry"] = {"method": "recipe", "recipe": graph}
    first = parse_scene_document(scene).parts["base"].geometry
    details = first["costs"]["drill"]["boolean"]
    assert details["components"] == 1 and len(details["bores"]) == 3
    for i, record in enumerate(details["bores"]):
        assert record["tool_span_m"] == pytest.approx([-.005, .055])
        wall = f"feature:mount:{i}"
        assert first["surfaces"][wall]["material_from"] == "core"
        assert first["surfaces"][wall]["created_by"] == "drill"
        levels = [v[2] for triangle in _triangles(first, wall) for v in triangle]
        assert (min(levels), max(levels)) == pytest.approx((0, .05))
    removed = 3 * 8 * .03**2 * math.sin(math.pi/8)
    for cap in ("cap:start", "cap:end"):
        assert _flat_area(first, cap) == pytest.approx(.24 - removed)
    assert details["volume_m3"] == pytest.approx((.24 - removed)*.05)
    graph["operations"][1]["params"]["bore"]["diameter_m"] = .08
    changed = parse_scene_document(scene).parts["base"].geometry
    assert _flat_area(changed, "cap:end") == pytest.approx(.24 - removed*16/9)
    scene["parts"][0]["geometry"] = {**first, "recipe": graph}
    with pytest.raises(AssemblySceneError, match="stale"):
        parse_scene_document(scene)


@pytest.mark.parametrize(("side", "floor"), [("+z", .02), ("-z", .03)])
def test_blind_depth_and_remaining_wall_measured_on_triangles(side, floor):
    graph = holes("blind", side)
    body = again(graph)
    levels = [triangle[0][2] for triangle in _triangles(body, "feature:mount:0")
              if max(v[2] for v in triangle) - min(v[2] for v in triangle) < 1e-10]
    assert levels and all(z == pytest.approx(floor) for z in levels)
    report = body["costs"]["drill"]["boolean"]["bores"][0]
    assert report["depth_m"] == pytest.approx(.03) and report["residual_m"] == pytest.approx(.02)
    graph["operations"][1]["params"]["bore"]["depth_m"] = .045
    with pytest.raises(ValueError, match="min_wall_m"):
        build_recipe(graph, PART)


@pytest.mark.parametrize("op", ["difference", "intersection", "union"])
def test_general_bodies_shared_frame_volume_budget_and_rebuild(op):
    graph = linked(op, [.5, 0, 0], size=(.2, .4, .05), material_from="tool")
    graph["transform"] = "translate_to_origin"
    width = {"union": .7, "intersection": .1, "difference": .5}[op]
    part = {"size_m": [width, .4, .05], "anchors": []}
    result = again(graph, part)
    info = result["costs"]["join"]
    assert info["estimated"] == {"vertices": 512, "triangles": 1020}
    assert info["boolean"]["volume_m3"] == pytest.approx(width*.4*.05)
    assert info["boolean"]["overlap_m3"] == pytest.approx([.1*.4*.05])
    assert result["surfaces"]["feature:window:0"]["material_from"] == "die"
    graph["operations"][2]["inputs"]["tool"] = "core"
    with pytest.raises(ValueError, match="distinct body"):
        compile_recipe(graph, part)


@pytest.mark.parametrize("op", ["difference", "intersection", "union"])
def test_worker_respects_lowered_result_slot_even_if_both_inputs_fit(op):
    graph = linked(op, [.1, .05, -.01], size=(.3, .25, .05))
    profile = resolve_profile("preview")
    caps = replace(profile.effective.recipe, procedural=MeshCaps(8, 12))
    with use_profile(replace(profile, effective=replace(profile.effective, recipe=caps))):
        with pytest.raises(ValueError, match="output exceeds mesh budget"):
            build_recipe(graph, PART)


def test_flush_contact_can_join_but_does_not_cut():
    graph = linked("union", [.6, 0, 0], size=(.1, .4, .05))
    result = build_recipe(graph, {"size_m": [.7, .4, .05], "anchors": []})
    assert result["costs"]["join"]["boolean"]["contact"] == "coplanar"
    graph["operations"][2]["op"] = "difference"
    with pytest.raises(ValueError, match="coplanar.*no volume removed"):
        build_recipe(graph, PART)
    with pytest.raises(ValueError, match="touch.*no volume removed"):
        build_recipe(linked("difference", [.6, .4, 0]), PART)


def test_spatial_rejection_and_explicit_empty_query_never_export_an_empty_part(monkeypatch):
    monkeypatch.setattr(boolean_ops, "run_native_worker", lambda *a, **k: pytest.fail("disjoint pair sent to kernel"))
    part = {**PART, "anchors": []}
    graph = linked("intersection", [1, 0, 0])
    with pytest.raises(ValueError, match="allow_empty"):
        build_recipe(graph, part)
    graph["operations"][2]["params"]["allow_empty"] = True
    result = build_recipe(graph, part)
    assert result["faces"] == [] and result["costs"]["join"]["boolean"]["volume_m3"] == 0
    with pytest.raises(ValueError, match="cannot supply"):
        build_recipe(graph, part, require_solid=True)
    with pytest.raises(ValueError, match="separate"):
        build_recipe(linked("union", [1, 0, 0]), PART)


def test_cavity_side_clearance_and_component_policy():
    with pytest.raises(ValueError, match="inaccessible"):
        build_recipe(linked("difference", [.1, .1, .01], size=(.1, .2, .02)), PART)
    with pytest.raises(ValueError, match="wall thinner"):
        build_recipe(linked("difference", [.003, .1, -.01], min_wall_m=.006), PART)
    graph = linked("difference", [.4, -.01, -.01], size=(.05, .42, .07))
    with pytest.raises(ValueError, match="2 components"):
        build_recipe(graph, PART)
    graph["operations"][2]["params"]["components"] = "largest"
    result = build_recipe(graph, {"size_m": [.4, .4, .05], "anchors": []})
    assert result["costs"]["join"]["boolean"]["discarded_m3"] == pytest.approx([.15*.4*.05])


def test_selectors_follow_surviving_patches_only():
    graph = window()
    mark = node("paint", "tag", {"tag": "inside"}, body="join", selector="feature:window:0")
    result = build_recipe(recipe(*graph["operations"], mark), PART)
    assert result["surfaces"]["feature:window:0"]["tags"] == ["window", "inside"]
    assert result["surfaces"]["cap:start"]["created_by"] == "core"
    cut = linked("difference", [-.01, -.01, .04], size=(.62, .42, .1))
    mark["selector"] = "cap:end"
    with pytest.raises(ValueError, match="disappeared"):
        build_recipe(recipe(*cut["operations"], mark), PART)
    slit = linked("difference", [.2, -.01, .04], size=(.1, .42, .1))
    with pytest.raises(ValueError, match="ambiguous"):
        build_recipe(recipe(*slit["operations"], mark), PART)
    mark["selector"] = "cap:start"
    assert build_recipe(recipe(*slit["operations"], mark), PART)["surfaces"]["cap:start"]["tags"] == ["inside"]


def test_limits_before_native_and_invalid_tool_orientation(monkeypatch):
    monkeypatch.setattr(boolean_ops, "run_native_worker", lambda *a, **k: pytest.fail("unsafe input reached kernel"))
    graph = holes()
    bore = graph["operations"][1]["params"]["bore"]
    bore.update(segments=64, centers_m=[[.1*i, .2] for i in range(1, 5)])
    assert compile_recipe(graph, PART)[1][-1].shape.vertices == 512
    bore["centers_m"].append([.5, .2])
    with pytest.raises(ValueError, match="tool budget"):
        compile_recipe(graph, PART)
    graph = window()
    tool = node("die", "mesh")
    graph["operations"][1] = tool
    tool["params"]["faces"][0].reverse()
    with pytest.raises(ValueError, match="orientation"):
        build_recipe(graph, PART)
    tool["params"]["faces"][0][0] = 100
    with pytest.raises(ValueError, match="index|vertex"):
        build_recipe(graph, PART)


@pytest.mark.parametrize(("script", "error"), [
    ("import sys; print('{}'); sys.exit(7)", "exited with code 7"),
    ("print('x'*200000)", "oversized"), ("print('{}')", "validation errors"),
    ("import time; time.sleep(10)", "did not finish"),
])
def test_failed_worker_never_publishes_partial_geometry(monkeypatch, script, error):
    _patch_worker(monkeypatch, script)
    monkeypatch.setattr(assembly_collision, "_WORKER_DEADLINE_SECONDS", .5)
    graph = window()
    original = deepcopy(graph)
    with pytest.raises(ValueError, match=error):
        build_recipe(graph, PART)
    assert original == graph


def test_feature_generation_allows_shorter_tools_and_disjoint_bore_grammars():
    ops = window()["operations"]
    features = [{k: v for k, v in op.items() if k != "params"} for op in ops]
    linked_params = fragment_schema(Feature.model_validate(features[2]), [])["anyOf"][0]["properties"]["params"]
    assert "bore" not in linked_params["properties"]
    unlinked = Feature(id="drill", op="difference", inputs={"body": "core"}, result="body")
    schema = fragment_schema(unlinked, [])
    assert "bore" in schema["anyOf"][0]["properties"]["params"]["required"]
    part = {**PART, "purpose": "plate with a rectangular window"}
    plan = {"name": "tray", "size_m": part["size_m"], "parts": [part],
            "instances": [{"id": "a", "part": "plate"}], "joints": []}
    model = Replies({"part": "plate", "method": "features", "output": "join", "operations": features},
                    *({"params": op["params"]} for op in ops))
    result = asyncio.run(generate_assembly_part(model, plan, "plate", {}, prompt="cut a window"))
    assert _flat_area(result, "cap:end") == pytest.approx(.24 - .15*.2)
