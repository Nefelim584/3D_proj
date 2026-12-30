"""F11 acceptance at the recipe, generated feature and scene boundaries."""

import asyncio
import json
import math
from copy import deepcopy

import pytest

from shapeforge import part_operations
from shapeforge.assembly_agent import generate_assembly_part
from shapeforge.assembly_budget import RING_SEGMENTS
from shapeforge.assembly_export import parse_scene_document
from shapeforge.assembly_scene_file import pack_scene, unpack_scene
from shapeforge.geometry_recipe import build_recipe, compile_recipe
from tests.test_assembly_compose import _document
from tests.test_assembly_local_regressions import Replies
from tests.test_geometry_recipe import node, recipe


def ring(*points):
    return {"start": points[0], "segments": [{"kind": "line", "end": p} for p in (*points[1:], points[0])]}


def panel_recipe():
    outer = ring([0, 0], [.6, 0], [.6, .4], [0, .4])
    outer["segments"][0]["contacts"] = [.25]
    # Deliberately CCW hole: preserve coordinates and record winding normalization.
    hole = ring([.05, .1], [.2, .1], [.2, .3], [.05, .3])
    sketch = {"plane": "xy", "units": "m", "origin_m": [0, 0, .02], "outer": outer, "holes": [hole]}
    return recipe(node("panel", "extrude", {"axis": "z", "depth_m": {"parameter": "front"},
                                            "reverse_m": .02}, profile="pattern"),
                  node("finish", "tag", {"tag": "inside"}, body="panel", selector="hole:0"),
                  parameters={"front": .03}, inputs={"pattern": {"profile2d": sketch}})


def _triangles(geometry, label):
    for first, last in geometry["surfaces"][label]["face_ranges"]:
        for face in geometry["faces"][first:last]:
            yield [geometry["vertices_m"][i] for i in face]


def _flat_area(geometry, label):
    return math.fsum(abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) / 2
                     for a, b, c in _triangles(geometry, label))


def test_two_sided_panel_preserves_opening_and_contact_through_scene_round_trip():
    scene = deepcopy(_document())
    scene["parts"][0]["geometry"] = {"method": "recipe", "recipe": panel_recipe()}
    rebuilt = parse_scene_document(scene)
    panel = rebuilt.parts["base"].geometry
    assert {round(v[2], 8) for v in panel["vertices_m"]} == {0, .05}
    assert [.15, 0, 0] in panel["vertices_m"]
    assert panel["costs"]["panel"]["changes"]
    for side in ("start", "end"):
        assert _flat_area(panel, f"cap:{side}") == pytest.approx(.6 * .4 - .15 * .2)
        hole = panel["surfaces"]["hole:0"]
        assert hole["tags"] == ["inside"]
        curve = hole["curves"][f"hole:0:{side}"]
        assert curve["vertices"][0] == curve["vertices"][-1]
        assert curve["length_m"] == pytest.approx(.7)
        assert curve["u"][0] == 0 and curve["u"][-1] == 1
    assert len(list(_triangles(panel, "hole:0"))) == 8
    assert panel["costs"]["panel"]["actual"] == {"vertices": 18, "triangles": 36}
    cached = rebuilt.to_document()
    assert parse_scene_document(cached).parts["base"].geometry == panel
    restored = unpack_scene(pack_scene(cached)[0])
    assert parse_scene_document(restored, dense=True).parts["base"].geometry == panel
    # An anchor in the old full rectangle would have been accepted; the cut must be real.
    with pytest.raises(ValueError, match="contact"):
        build_recipe(panel_recipe(), {"size_m": [.6, .4, .05], "anchors": [
            {"id": "contact", "position": [.2, .5, 1], "normal": "+z"},
        ]})


def test_asymmetric_control_point_survives_fragment_generation_and_rebuild():
    outer = ring([0, 0], [.6, 0], [.6, .4], [0, .4])
    outer["segments"][2] = {"kind": "quadratic", "end": [0, .4], "control": [.2, .2], "contacts": [.5]}
    sketch = {"plane": "xy", "units": "m", "outer": outer}
    ops = [node("shape", "profile", {"profile2d": sketch}),
           node("panel", "extrude", {"axis": "z", "depth_m": .05}, profile="shape")]
    headers = [{k: v for k, v in op.items() if k != "params"} for op in ops]
    client = Replies({"method": "features", "part": "base", "operations": headers, "output": "panel"},
                     *({"params": op["params"]} for op in ops))
    client.supports_json_schema = True
    plan = _document()["plan"]
    solid = asyncio.run(generate_assembly_part(client, plan, "base", {}, prompt="Concave asymmetric top"))
    assert any(v == pytest.approx([.25, .3, .05]) for v in solid["vertices_m"])
    assert _flat_area(solid, "cap:end") == pytest.approx(.2, abs=.001)
    assert build_recipe(json.loads(json.dumps(solid["recipe"])), plan["parts"][0]) == solid


@pytest.mark.parametrize(("plane", "axis", "size"), [
    ("xy", "z", [.6, .4, .05]), ("yz", "x", [.05, .6, .4]), ("zx", "y", [.4, .05, .6]),
])
def test_origin_and_plane_are_explicit_even_with_a_reversed_normal_mirror(plane, axis, size):
    graph = panel_recipe()
    sketch = graph["inputs"]["pattern"]["profile2d"]
    sketch["plane"] = plane
    sketch["origin_m"] = [.02 if a == axis else 0 for a in "xyz"]
    graph["operations"][0]["params"]["axis"] = axis
    graph["operations"].append(node("flip", "mirror", {"axis": axis}, body="finish"))
    graph["output"] = "flip"
    built = build_recipe(graph, {"size_m": size, "anchors": []})
    assert built["surfaces"]["hole:0"]["tags"] == ["inside"]
    assert all(v["xyz".index(axis)] == pytest.approx(.05)
               for face in _triangles(built, "cap:end") for v in face)
    assert [max(x) for x in zip(*built["vertices_m"])] == pytest.approx(size)
    sketch["plane"] = "xy" if plane != "xy" else "yz"
    with pytest.raises(ValueError, match="axis"):
        compile_recipe(graph, {"size_m": size, "anchors": []})


def test_curved_holes_keep_both_walls_and_constrained_cap_area():
    def circle(x):
        return {"start": [x + .05, .2], "segments": [
            {"kind": "arc", "via": [x, .25], "end": [x - .05, .2]},
            {"kind": "arc", "via": [x, .15], "end": [x + .05, .2]},
        ]}

    graph = panel_recipe()
    sketch = graph["inputs"]["pattern"]["profile2d"]
    sketch["holes"] = [circle(.15), circle(.45)]
    built = build_recipe(graph, {"size_m": [.6, .4, .05], "anchors": []})
    assert _flat_area(built, "cap:end") == pytest.approx(.24 - 2 * math.pi * .05**2, abs=.0003)
    assert all(list(_triangles(built, name)) for name in ("hole:0", "hole:1"))


def test_invalid_profile_and_late_errors_never_reach_native_triangulation(monkeypatch):
    monkeypatch.setattr(part_operations, "metric_extrude_rings", lambda *a: pytest.fail("entered native cap path"))
    graph = panel_recipe()
    hole = graph["inputs"]["pattern"]["profile2d"]["holes"]
    hole[0] = ring([0, .1], [.1, .1], [.1, .3], [0, .3])
    with pytest.raises(ValueError, match="inputs.pattern"):
        build_recipe(graph, {"size_m": [.6, .4, .05], "anchors": []})
    graph = panel_recipe()
    graph["operations"][-1]["selector"] = "hole:1"
    with pytest.raises(ValueError, match="finish.selector"):
        build_recipe(graph, {"size_m": [.6, .4, .05], "anchors": []})


def test_hollow_vase_neck_is_an_annulus_not_a_lid():
    params = {"axis": "z", "segments": 24, "center_m": [.08, .08],
              "profile": [[.06, 0], [.08, .09], [.025, .17], [.025, .2]],
              "inner_profile": [[.055, .01], [.073, .09], [.018, .17], [.018, .2]]}
    part = {"size_m": [.16, .16, .2], "anchors": []}
    graph = recipe(node("vase", "revolve", params),
                   node("glaze", "tag", {"tag": "wet"}, body="vase", selector="wall:inner"))
    vase = build_recipe(graph, part)
    assert vase["surfaces"]["wall:inner"]["tags"] == ["wet"]
    assert _flat_area(vase, "cap:end") == pytest.approx(12 * math.sin(math.tau / 24) * (.025**2 - .018**2))
    assert all(math.hypot(x - .08, y - .08) >= .018 - 1e-10
               for tri in _triangles(vase, "cap:end") for x, y, z in tri)
    assert build_recipe(vase["recipe"], part) == vase
    assert vase["costs"]["vase"]["actual"] == vase["costs"]["vase"]["estimated"]
    assert any("curves" in surface for surface in vase["surfaces"].values())


@pytest.mark.parametrize("segments", RING_SEGMENTS)
def test_solid_cylinder_keeps_full_diameter_at_all_levels(segments):
    graph = recipe(node("pin", "revolve", {"axis": "z", "segments": segments, "radii": [.03, .03, .03]}))
    solid = build_recipe(graph, {"size_m": [.06, .06, .45], "anchors": []})
    for height in (0, .225, .45):
        ring_points = [(x, y) for x, y, z in solid["vertices_m"] if z == height and (x, y) != (.03, .03)]
        assert len(ring_points) == segments
        assert [max(a) - min(a) for a in zip(*ring_points)] == pytest.approx([.06, .06])
        assert all(math.hypot(x - .03, y - .03) == pytest.approx(.03) for x, y in ring_points)


@pytest.mark.parametrize("segments", RING_SEGMENTS)
def test_parameterized_tube_diameter_is_independent_of_tessellation(segments):
    radius = {"parameter": "radius"}
    params = {"axis": "x", "segments": segments, "radii": [radius, radius, radius],
              "thickness_m": {"parameter": "wall"}, "depth_m": {"parameter": "length"}}
    graph = recipe(node("tube", "revolve", params), parameters={
        "radius": {"fraction": .5, "of": "y"}, "wall": .004, "length": .35,
    })
    part = {"size_m": [.35, .08, .08], "anchors": []}
    tube = build_recipe(graph, part)
    assert "profile" not in tube["recipe"]["operations"][0]["params"]
    assert {x for x, _, _ in tube["vertices_m"]} == {0, .175, .35}
    for wall, radius_m in (("outer", .04), ("inner", .036)):
        assert all(math.hypot(y - .04, z - .04) == pytest.approx(radius_m)
                   for tri in _triangles(tube, f"wall:{wall}") for _, y, z in tri)
    assert [max(x) - min(x) for x in zip(*tube["vertices_m"])] == pytest.approx(part["size_m"])
    assert build_recipe(tube["recipe"], part) == tube
    with pytest.raises(ValueError, match="no implicit fit"):
        build_recipe(graph, {**part, "size_m": [.35, .08, .07]})


def test_generated_non_square_turn_can_use_only_a_partial_angle():
    part = {"id": "shell", "purpose": "half cylinder", "size_m": [.1, .05, .2], "anchors": []}
    plan = {"name": "half", "size_m": part["size_m"], "parts": [part],
            "instances": [{"id": "s", "part": "shell"}], "joints": []}
    header = {"part": "shell", "method": "features", "output": "half",
              "operations": [{"op": "revolve", "id": "half", "inputs": {}, "result": "body"}]}
    params = {"axis": "z", "segments": 12, "radii": [.05, .05], "center_m": [.05, 0]}
    model = Replies(header, {"params": params}, {"params": {**params, "angle_deg": 180}})
    trace = {}
    built = asyncio.run(generate_assembly_part(model, plan, "shell", trace, prompt="Half cylinder"))
    assert trace["features"]["half"]["attempts"] == 2
    assert "cut:end" in built["surfaces"]
    assert [max(a) for a in zip(*built["vertices_m"])] == pytest.approx(part["size_m"])


@pytest.mark.parametrize("angle", [127, 360])
def test_shared_poles_and_uneven_partial_cut(angle):
    params = {"axis": "z", "segments": 16, "angle_deg": angle, "center_m": [.1, .1],
              "profile": [[0, 0], [.1, .08], [0, .2]]}
    graph = recipe(node("cone", "revolve", params), transform="translate_to_origin")
    size = [.2, .2, .2] if angle == 360 else [.1 * (1 - math.cos(math.radians(angle))), .1, .2]
    built = build_recipe(graph, {"size_m": size, "anchors": []})
    assert sum(z == 0 for x, y, z in built["vertices_m"]) == 1
    assert sum(z == .2 for x, y, z in built["vertices_m"]) == 1
    assert not ({"cap:start", "cap:end"} & built["surfaces"].keys())
    assert ("cut:end" in built["surfaces"]) == (angle != 360)
    assert built["costs"]["cone"]["actual"] == built["costs"]["cone"]["estimated"]


def test_half_turn_has_both_radial_cuts_and_mirrored_step_history():
    params = {"axis": "z", "segments": 16, "angle_deg": 180, "center_m": [.1, 0],
              "profile": [[.1, 0], [.1, .05], [.06, .05], [.06, .2]]}
    graph = recipe(node("blank", "revolve", params), node("flip", "mirror", {"axis": "z"}, body="blank"))
    part = {"size_m": [.2, .1, .2], "anchors": []}
    half = build_recipe(graph, part)
    assert all(list(_triangles(half, cut)) for cut in ("cut:start", "cut:end"))
    assert all(abs(y) < 1e-10 for cut in ("cut:start", "cut:end") for tri in _triangles(half, cut) for x, y, z in tri)
    shoulder = list(_triangles(half, "step:0"))
    assert shoulder and all(z == pytest.approx(.15) for tri in shoulder for x, y, z in tri)
    assert build_recipe(half["recipe"], part) == half


@pytest.mark.parametrize("changes", [
    {"profile": [[.03, .04], [.03, .04]]},
    {"profile": [[.03, 0], [.03, .04], [0, .04]]},  # an added walk over the generated top disk
    {"profile": [[0, 0], [.03, 0], [.03, .04]]},
    {"radii": [.03, .03], "profile": [[.03, 0], [.03, .04]]},
    {"radii": [.03, .03], "thickness_m": .03},
    {"radii": [.03, .03], "inner_profile": [[.02, .01], [.04, .04]]},
    {"profile": [[.03, 0], [.03, .02], [.02, .02], [.025, .02], [.025, .04]]},
    {"profile": [[.03, 0], [.03, .02], [.015, .02], [.03, .04]], "inner_profile": [[.02, .01], [.02, .04]]},
    {"radii": [.03, .03], "angle_deg": 0},
    {"radii": [.03, .03], "depth_m": 0},
    {"radii": [.03, .03], "thickness_m": {"parameter": "missing"}},
    {"radii": [.03] * 9, "segments": 64, "thickness_m": .005},
])
def test_invalid_turns_rejected_at_compile_time(changes):
    graph = recipe(node("cup", "revolve", {"axis": "z", "segments": 16, **changes}))
    with pytest.raises(ValueError, match="cup"):
        compile_recipe(graph, {"size_m": [.06, .06, .04], "anchors": []})
