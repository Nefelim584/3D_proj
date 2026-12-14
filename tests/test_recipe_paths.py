"""F12: physical stations, section correspondence and constrained deformations."""

import asyncio
import json
import math
from copy import deepcopy

import pytest

from shapeforge.assembly import AssemblyDraft
from shapeforge.assembly_agent import generate_assembly_part
from shapeforge.assembly_schema import fragment_schema
from shapeforge.composition import JointPlacement, compose
from shapeforge.geometry_recipe import Feature, build_recipe, compile_recipe
from shapeforge.path3d import Path3D, dot, sample_path
from tests.test_assembly_export_blender import DRAFT, _box
from tests.test_assembly_local_regressions import Replies
from tests.test_geometry_recipe import node, recipe


def profile(points):
    return {"plane": "xy", "units": "m", "outer": {"start": points[0], "segments": [
        {"kind": "line", "end": p} for p in [*points[1:], points[0]]
    ]}}


def rectangle(x, y):
    return profile([[-x, -y], [x, -y], [x, y], [-x, y]])


def straight():
    return {"nodes": [{"point_m": [0, 0, 0]}, {"point_m": [0, 0, 1]}], "normal": [1, 0, 0]}


def handle():
    draft = deepcopy(DRAFT)
    draft["parts"][1]["size_m"] = [.5, .02, .1]
    draft["joints"] = [{"a": {"instance": "base", "uv": [.5 + x/.6, .5], "normal": "+z"},
                        "b": {"instance": "panel", "uv": [.5 + x/.5, .5], "normal": "-z"}} for x in (-.23, .23)]
    path = {"nodes": [{"point_m": [.02, .01, 0], "tangent_m": [0, 0, .32]},
                      {"point_m": [.48, .01, 0], "tangent_m": [0, 0, -.32]}], "normal": [0, 1, 0]}
    return draft, recipe(node("handle", "sweep", {"path": path, "profile2d": rectangle(.01, .02)}))


def rebuild(graph, size, anchors=None):
    part = {"size_m": size, "anchors": anchors or []}
    result = build_recipe(graph, part)
    assert build_recipe(json.loads(json.dumps(result["recipe"])), part) == result
    return result


def test_curved_handle_composes_on_two_separate_cap_contacts():
    draft, graph = handle()
    plan = AssemblyDraft.model_validate(draft).to_plan()
    part = plan.parts[1].model_dump(mode="json")
    body = rebuild(graph, part["size_m"], part["anchors"])
    for cap in ("cap:start", "cap:end"):
        assert all(n == pytest.approx([0, 0, -1]) for n in body["surfaces"][cap]["normals"])
    composition = compose(plan, (JointPlacement("panel", 0),), {"panel": body, "base": _box(plan.parts[0].size_m)})
    assert len(plan.joints) == 2 and composition.to_dict()["size_m"] == pytest.approx([.6, .4, .15])
    wall = body["surfaces"]["wall:outer"]["parameterization"]
    assert wall["s_m"][-1] > .46 and wall["v"][1] != pytest.approx(1/(len(wall["v"])-1))
    assert wall["rings"][0]["u"] == pytest.approx([0, 1/6, .5, 2/3, 1])


def test_feature_generation_links_profile_without_repeating_inline_geometry():
    draft, graph = handle()
    part = AssemblyDraft.model_validate(draft).to_plan().parts[1].model_dump(mode="json")
    plan = {"name": "pull", "size_m": part["size_m"], "parts": [part],
            "instances": [{"id": "a", "part": "panel"}], "joints": []}
    params = graph["operations"][0]["params"]
    ops = [node("loop", "profile", {"profile2d": params["profile2d"]}),
           node("handle", "sweep", {"path": params["path"]}, profile="loop")]
    features = [{k: v for k, v in op.items() if k != "params"} for op in ops]
    schema = fragment_schema(Feature.model_validate(features[1]), [])
    assert "profile2d" not in schema["anyOf"][0]["properties"]["params"]["properties"]
    model = Replies({"part": "panel", "method": "features", "output": "handle", "operations": features},
                    *({"params": op["params"]} for op in ops))
    result = asyncio.run(generate_assembly_part(model, plan, "panel", {}, prompt="curved handle"))
    assert result["vertices_m"] == build_recipe(graph, part)["vertices_m"]


def test_closed_nonplanar_path_distributes_residual_rotation_and_welds_once():
    path = {"nodes": [{"point_m": p} for p in ([.2, 0, 0], [0, .2, .08], [-.2, 0, 0], [0, -.2, -.02])],
            "closed": True, "normal": [0, 0, 1]}
    frames = sample_path(Path3D.model_validate(path)).frames
    assert frames[0].u == frames[-1].u and frames[0].point == frames[-1].point
    assert all(dot(a.u, b.u) > .95 for a, b in zip(frames, frames[1:]))
    for item in path["nodes"]:
        item["point_m"][2] = 0
    graph = recipe(node("loop", "sweep", {"path": path, "profile2d": rectangle(.01, .01)}),
                   transform="translate_to_origin")
    result = rebuild(graph, [.42, .42, .02])
    assert set(result["surfaces"]) == {"wall:outer"}
    chart = result["surfaces"]["wall:outer"]["parameterization"]
    assert chart["closed"] and len(chart["rings"]) + 1 == len(chart["v"])
    assert len(result["faces"]) == 2*len(result["vertices_m"])
    graph["operations"][0]["params"]["twist_deg"] = 45
    with pytest.raises(ValueError, match="seam"):
        compile_recipe(graph, {})


def test_reverse_range_near_straight_and_nonuniform_scale_roll_keys():
    path = straight()
    path["nodes"].insert(1, {"point_m": [1e-12, 0, .3]})
    path.update(direction="reverse", range_m=[.1, .9])
    track = sample_path(Path3D.model_validate(path))
    assert track.length == pytest.approx(.8)
    assert track.at(.2).point == pytest.approx([0, 0, .7])
    assert track.at(.2).u == pytest.approx([1, 0, 0])
    params = {"path": straight(), "profile2d": rectangle(.02, .01), "twist_deg": 40,
              "sections": [{"at": 0, "transition": "smooth"}, {"at": .25, "scale": [2, .5], "roll_deg": 80},
                           {"at": 1, "roll_deg": 50}]}
    params["path"]["nodes"].insert(1, {"point_m": [0, 0, .1]})
    graph = recipe(node("pipe", "sweep", params))
    _, instructions = compile_recipe(graph, {})
    plan = instructions[-1].shape.sections
    i = plan.grid.distances.index(.25)
    assert plan.frames[i].u == pytest.approx([0, 1, 0])
    assert plan.profiles[i][0][0] == pytest.approx([-.04, -.005])
    assert i > 5
    params["path"]["max_twist_deg_per_m"] = 100
    with pytest.raises(ValueError, match="max_twist_deg_per_m"):
        compile_recipe(graph, {})


def test_tight_bend_reversal_and_distant_crossing_have_physical_addresses():
    _, graph = handle()
    graph["operations"][0]["params"]["profile2d"] = rectangle(.01, .08)
    with pytest.raises(ValueError, match=r"handle.*s=\[.*\] m.*bend radius"):
        compile_recipe(graph, {})
    path = straight()
    path["nodes"].append({"point_m": [0, 0, .5]})
    with pytest.raises(ValueError, match="nodes.*m.*reversal"):
        sample_path(Path3D.model_validate(path))
    path = {"nodes": [{"point_m": p, "join": "corner"} for p in
                      ([0, 0, 0], [1, 1, 0], [0, 1, 0], [1, 0, 0])], "normal": [0, 0, 1]}
    graph = recipe(node("cross", "sweep", {"path": path, "profile2d": rectangle(.01, .01)}),
                   transform="translate_to_origin")
    with pytest.raises(ValueError, match="self-intersection.*path s=.* m"):
        build_recipe(graph, {"size_m": [1, 1, .02], "anchors": []})


def loft(*profiles):
    return recipe(node("neck", "advanced_loft", {"axis": "z", "sections": [
        {"height_m": i, "profile2d": p} for i, p in enumerate(profiles)
    ]}), transform="translate_to_origin")


def polygon(n):
    return profile([[.2*math.cos(2*math.pi*i/n), .1*math.sin(2*math.pi*i/n)] for i in range(n)])


def test_oval_to_rounded_rectangle_reversed_winding_and_shifted_start():
    rounded = {"plane": "xy", "units": "m", "outer": {"start": [-.16, .1], "segments": [
        {"kind": "line", "end": [.16, .1]}, {"kind": "quadratic", "control": [.2, .1], "end": [.2, .06]},
        {"kind": "line", "end": [.2, -.06]}, {"kind": "quadratic", "control": [.2, -.1], "end": [.16, -.1]},
        {"kind": "line", "end": [-.16, -.1]}, {"kind": "quadratic", "control": [-.2, -.1], "end": [-.2, -.06]},
        {"kind": "line", "end": [-.2, .06]}, {"kind": "quadratic", "control": [-.2, .1], "end": [-.16, .1]},
    ]}}
    result = rebuild(loft(polygon(16), rounded), [.4, .2, 1])
    vertices = result["vertices_m"]
    n = len(vertices)//2
    for (x, y, _), (u, v, _) in zip(vertices[:n], vertices[n:], strict=True):
        assert (x-.2)*(u-.2) + (y-.1)*(v-.1) > 0
    for segment in rounded["outer"]["segments"]:
        x, y = segment["end"]
        assert any(p == pytest.approx([x+.2, y+.1, 1]) for p in vertices[n:])


def test_paired_landmarks_keep_corners_and_do_not_fill_disappearing_holes():
    lower, upper = rectangle(.2, .1), rectangle(.1, .1)
    graph = loft(lower, upper)
    a, b = graph["operations"][0]["params"]["sections"]
    a["landmarks"] = [[[.2, -.1], [.2, .1], [-.2, .1], [-.2, -.1]]]
    b["landmarks"] = [[[.1, -.1], [.1, .1], [-.1, .1], [-.1, -.1]]]
    result = rebuild(graph, [.4, .2, 1])
    assert result["vertices_m"][4] == pytest.approx([.3, 0, 1])
    b["landmarks"][0].reverse()
    with pytest.raises(ValueError, match="winding"):
        compile_recipe(graph, {})
    upper["holes"] = [rectangle(.02, .02)["outer"]]
    with pytest.raises(ValueError, match=r"sections\[1\].*hole count"):
        compile_recipe(loft(lower, upper), {})
    lower["holes"] = upper["holes"]
    hollow = rebuild(loft(lower, upper), [.4, .2, 1])
    assert "hole:0" in hollow["surfaces"]
    first, last = hollow["surfaces"]["wall:outer"]["parameterization"]["rings"]
    for a, b in zip(first["vertices"], last["vertices"], strict=True):
        x, y, _ = hollow["vertices_m"][a]
        assert hollow["vertices_m"][b] == pytest.approx([.1 + .5*x, y, 1])


MODIFIERS = {
    "taper": ({"scale": [.5, .6]}, [.1, .1, 1]),
    "twist": ({"angle_deg": 45}, [math.sqrt(.02), math.sqrt(.02), 1]),
    "bend": ({"angle_deg": 20}, [.1 + .5*math.tan(math.radians(5)), .1, 1]),
    "curve_deform": ({"path": {"nodes": [{"point_m": [.07, .05, 0]}, {"point_m": [.07, .05, 1]}],
                               "normal": [1, 0, 0]}}, [.12, .1, 1]),
}


def bar():
    return node("bar", "extrude", {"axis": "z", "depth_m": 1, "outline": [[0, 0], [.1, 0], [.1, .1], [0, .1]]})


@pytest.mark.parametrize("name", MODIFIERS)
def test_fixed_ends_labels_normals_and_material_markers(name):
    options, size = MODIFIERS[name]
    graph = recipe(bar(), node("mark", "tag", {"tag": "grip"}, body="bar", selector="wall:outer"),
                   node("warp", name, {"axis": "z", **options}, body="mark"), transform="translate_to_origin",
                   free_anchors_m={"middle": [.1, .05, .5], "base": [.1, .05, 0]})
    result = rebuild(graph, size)
    markers = result["costs"]["warp"]["free_anchors_m"]
    assert markers["middle"][:2] != pytest.approx(markers["base"][:2])
    assert result["vertices_m"][0][:2] == pytest.approx(result["vertices_m"][-4][:2])
    wall = result["surfaces"]["wall:outer"]
    assert wall["tags"] == ["grip"]
    assert all(math.hypot(*n) == pytest.approx(1) for n in wall["normals"])
    assert any(abs(n[2]) > .01 for n in wall["normals"])
    graph["operations"][-1]["params"]["range_m"] = [.6, .3]
    with pytest.raises(ValueError, match="range_m"):
        compile_recipe(graph, {"anchors": []})


def test_influence_is_local_and_cannot_move_a_locked_assembly_anchor():
    graph = recipe(bar(), node("pinch", "taper", {"axis": "z", "scale": [.5, .5], "range_m": [.2, .4]}, body="bar"),
                   free_anchors_m={"outside": [.1, .05, .5], "inside": [.1, .05, .3]})
    part = {"size_m": [.1, .1, 1], "anchors": [{"id": "mount", "position": [.5, .5, 1], "normal": "+z"}]}
    markers = build_recipe(graph, part)["costs"]["pinch"]["free_anchors_m"]
    assert markers["outside"] == [.1, .05, .5]
    assert markers["inside"] == pytest.approx([.075, .05, .3])
    graph["free_anchors_m"]["mount"] = [0, 0, 0]
    with pytest.raises(ValueError, match="locked assembly"):
        compile_recipe(graph, part)


@pytest.mark.parametrize("name", ["sweep", "advanced_loft", *MODIFIERS])
def test_exact_ceiling_and_overflow_before_meshing(name):
    def make(n):
        section = polygon(n)
        if name == "advanced_loft":
            return loft(*([section]*16))
        if name == "sweep":
            path = straight()
            path["nodes"] = [{"point_m": [0, 0, i/15]} for i in range(16)]
            return recipe(node("rod", name, {"path": path, "profile2d": section}))
        base = node("rod", "extrude", {"axis": "z", "depth_m": 1, "profile2d": section})
        return recipe(base, node("warp", name, {"axis": "z", **MODIFIERS[name][0], "steps": 15}, body="rod"))
    _, instructions = compile_recipe(make(32), {})
    assert (instructions[-1].shape.vertices, instructions[-1].shape.triangles) == (512, 1020)
    with pytest.raises(ValueError, match="budget"):
        compile_recipe(make(33), {})
