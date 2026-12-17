"""The primary graph must be safe to compile before building a single mesh."""

import asyncio
import json
from copy import deepcopy

import pytest

from shapeforge import part_operations as kernels
from shapeforge.assembly_agent import generate_assembly_part, material_inputs
from shapeforge.assembly_schema import fragment_schema, geometry_schema
from shapeforge.geometry_recipe import (
    REGISTRY,
    Feature,
    GeometryRecipe,
    Mesh,
    Operation,
    RecipeBuild,
    available_operations,
    build_recipe,
    compile_recipe,
    interface_status,
    validate_fragment,
)
from tests.test_assembly_local_regressions import Replies

PART = {"id": "plate", "size_m": [0.6, 0.4, 0.05], "anchors": [
    {"id": "mount", "position": [0.5, 0.5, 1], "normal": "+z"},
]}
OUTLINE = [[0, 0], [0.6, 0], [0.6, 0.4], [0, 0.4]]


def node(name, op, params=None, *, body=None, mask=None, selector=None, profile=None):
    inputs = {k: v for k, v in {"body": body, "mask": mask, "profile": profile}.items() if v}
    result = {"id": name, "op": op, "inputs": inputs, "result": REGISTRY[op].result,
              "params": params if params is not None else deepcopy(REGISTRY[op].example)}
    if selector is not None:
        result["selector"] = selector
    return result


def recipe(*ops, **extra):
    return {"version": 2, "basis": "xyz", "transform": "identity", "operations": list(ops),
            "output": ops[-1]["id"], **extra}


def plate():
    return node("core", "extrude", {"axis": "z", "depth_m": 0.05, "outline": deepcopy(OUTLINE)})


def branched():
    return recipe(
        node("core", "extrude", {"axis": "z", "depth_m": {"parameter": "depth"}}, profile="perimeter"),
        node("top", "select", body="core", selector={"region": "joint"}),
        node("lip", "round", {"steps": 3, "amount_m": {"fraction": 0.2, "of": "z"}}, body="core", mask="top"),
        node("foot", "bevel", {"amount_m": 0.005}, body="lip", selector="cap:start"),
        node("accent", "tag", {"tag": "paint"}, body="foot", selector={"created_by": "lip"}),
        parameters={"depth": 0.05}, inputs={"perimeter": {"outline": OUTLINE}},
        regions={"joint": {"near_anchor": "mount"}},
    )


def test_branch_consumes_mask_and_preserves_independent_rims_and_surface_history():
    built = build_recipe(branched(), PART)
    assert built == build_recipe(json.loads(json.dumps(built["recipe"])), PART)
    assert len(built["vertices_m"]) == 24 and len(built["faces"]) == 44
    assert sorted({round(v[2], 6) for v in built["vertices_m"]}) == [0, .005, .04, .045, .04866, .05]
    surfaces = built["surfaces"]
    assert surfaces["rim:end"]["created_by"] == "lip" and surfaces["rim:end"]["tags"] == ["paint"]
    assert surfaces["rim:start"]["created_by"] == "foot"
    assert surfaces["wall:outer"]["created_by"] == "core"
    assert sorted(i for s in surfaces.values() for a, b in s["face_ranges"] for i in range(a, b)) == list(range(44))
    assert built["costs"]["lip"]["actual"] == {"vertices": 20, "triangles": 36}
    for cost in built["costs"].values():
        assert cost["estimated"]["triangles"] >= cost["actual"]["triangles"]
    assert material_inputs(PART, built)["geometry"]["operations"][-1] == {"op": "tag", "tag": "paint"}


def test_profile_node_supplies_a_metric_outline_and_mirror_changes_the_silhouette():
    graph = recipe(node("border", "profile", {"outline": [[0, 0], [.6, 0], [0, .4]]}),
                   node("core", "extrude", {"axis": "z", "depth_m": .05}, profile="border"),
                   node("flip", "mirror", body="core"))
    part = {**PART, "anchors": []}
    built = build_recipe(graph, part)
    assert [.6, .4, .05] in built["vertices_m"]
    assert [0, .4, .05] not in built["vertices_m"]
    assert built == build_recipe(built["recipe"], part)


def test_axial_range_and_tag_follow_a_reflected_cap():
    built = build_recipe(recipe(
        plate(), node("mark", "tag", body="core", selector={"axis": "z", "range_m": [0.049, 0.05]}),
        node("flip", "mirror", {"axis": "z"}, body="mark"),
        node("label", "tag", {"tag": "inner"}, body="flip", selector={"tag": "top"}),
    ), PART)
    assert built["surfaces"]["cap:start"]["tags"] == ["top", "inner"]
    assert built["surfaces"]["cap:end"]["tags"] == []


@pytest.mark.parametrize("op", ["mesh", "extrude", "curve_extrude", "loft", "revolve", "mirror", "bevel", "round"])
def test_metric_operations_rebuild_without_changing_extents(op):
    part = {"id": "part", "size_m": [1, 0.75 if op == "curve_extrude" else 1, 1], "anchors": []}
    if op in ("mirror", "bevel", "round"):
        modifier = node("end", op, body="base", selector=None if op == "mirror" else "rim")
        graph = recipe(node("base", "extrude"), modifier)
    else:
        graph = recipe(node("base", op))
    if op == "curve_extrude":
        graph["transform"] = "translate_to_origin"
    built = build_recipe(graph, part)
    assert [max(x) for x in zip(*built["vertices_m"])] == pytest.approx(part["size_m"])
    assert build_recipe(built["recipe"], part) == built
    assert built["costs"][graph["output"]]["actual"]["triangles"] == len(built["faces"])


def test_no_implicit_axis_scaling_and_explicit_change_of_basis():
    rotated = recipe(plate(), basis="yzx")
    with pytest.raises(ValueError, match="core.size_m.x"):
        build_recipe(rotated, PART)
    built = build_recipe(rotated, {"size_m": [.05, .6, .4], "anchors": []})
    assert [max(x) for x in zip(*built["vertices_m"])] == pytest.approx([.05, .6, .4])
    with pytest.raises(ValueError, match="no implicit fit"):
        build_recipe(recipe(node("turn", "revolve")), {"size_m": [1, .9, 1], "anchors": []})


@pytest.mark.parametrize("graph, error", [
    (recipe(node("bend", "mirror", body="core"), plate()), "forward"),
    (recipe(node("a", "mirror", body="b"), node("b", "mirror", body="a")), "cyclic"),
    (recipe(node("line", "profile"), node("a", "mirror", body="line")), "incompatible"),
    (recipe(plate(), node("core", "mirror", body="core")), "duplicate"),
    (recipe(plate(), node("a", "bevel", body="core", selector={"created_by": "core"})), "ambiguous"),
    (recipe(plate(), node("a", "select", body="core", selector={"tag": "missing"}),
            node("b", "round", body="core", mask="a")), "empty"),
    (recipe(plate(), node("a", "select", body="core", selector="cap:end"),
            node("b", "mirror", body="core"), node("c", "tag", body="b", mask="a")), "different body"),
    (recipe(plate(), node("a", "round", body="core", selector="wall:outer")), "untreated cap"),
    (recipe(plate(), node("a", "bevel", body="core", selector="cap:start"),
            node("b", "round", body="a", selector="cap:start")), "untreated cap"),
    (recipe(plate(), node("a", "mirror", body="core"), node("b", "mirror", body="a"),
            node("c", "mirror", body="b")), "operation budget"),
    (recipe(node("huge", "loft", {"axis": "z", "segments": 64, "power": 2,
                                 "sections": [[i / 9, 1, 1] for i in range(10)]})), "huge.budget"),
    (recipe(node("huge", "revolve", {"axis": "z", "segments": 64,
                                    "profile": [[.5, i / 16] for i in range(17)]})), "huge.budget"),
    (recipe(node("base", "extrude", {"axis": "z", "outline": [[i, i] for i in range(64)], "depth_m": .05}),
            node("costly", "round", {"steps": 4, "amount_m": .01}, body="base", selector="rim")), "costly.budget"),
    (recipe(node("raw", "mesh", {"vertices_m": [[0, 0, 0]] * 129, "faces": [[0, 1, 2]] * 4})), "vertices_m"),
    (recipe({**plate(), "result": "curve"}), "core.result"),
    (recipe(node("bad", "mirror", {"axis": "w"}, body="core")), "bad.params.axis"),
    (recipe(plate(), node("bad", "bevel", {"amount_m": 0}, body="core", selector="rim")), "bad.params.amount_m"),
    (recipe(plate(), node("bad", "round", {"amount_m": .001, "steps": 9}, body="core", selector="rim")),
     "bad.params.steps"),
    (recipe(node("bad", "curve_extrude", {"axis": "z", "depth_m": 1, "steps": 2, "start": [0, 0],
                                         "curves": [[[1, 0], [1, 1], [0, 1]], [[0, 0], [1, 1], [1, 0]]]})),
     "bad.curves"),
    (recipe(node("bad", "revolve", {"axis": "z", "segments": 8, "profile": [[1, 0], [1, 0]]})), "bad.profile"),
    (recipe(node("bad", "loft", {"axis": "z", "segments": 8, "power": 2,
                                 "sections": [[0, 1, 1], [1, 0, 1]]})), "bad.sections"),
    (recipe(plate(), version=1), "version"),
    (recipe(plate(), output="missing"), "output"),
    (recipe(plate(), transform="fit_to_box"), "transform"),
    (recipe(plate(), script="bpy.ops.object.delete()"), "script"),
    (recipe({**plate(), "op": "read_file"}), "unknown operation"),
])
def test_invalid_graph_fails_before_calling_any_kernel(graph, error, monkeypatch):
    for func in ("metric_outline", "metric_extrude", "metric_revolve", "metric_loft"):
        monkeypatch.setattr(kernels, func, lambda *args: pytest.fail("entered mesh kernel before preflight"))
    with pytest.raises(ValueError, match=error):
        build_recipe(graph, PART)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), True, "0.05", "x*0.1", "https://bad", "../part"])
def test_invalid_parameter_reports_operation_id_and_field(invalid):
    base = plate()
    base["params"]["depth_m"] = invalid
    with pytest.raises(ValueError, match=r"core.params.depth_m"):
        compile_recipe(recipe(base), PART)


def test_preflight_accepts_exact_vertex_and_triangle_ceiling():
    import math

    ring = [[.3 + .3 * math.cos(i * math.pi / 32), .2 + .2 * math.sin(i * math.pi / 32)] for i in range(64)]
    graph = recipe(node("base", "extrude", {"axis": "z", "outline": ring, "depth_m": .05}),
                   node("rounded", "round", {"steps": 3, "amount_m": .01}, body="base", selector="rim"))
    _, instructions = compile_recipe(graph, PART)
    result = instructions[-1].shape
    assert (result.vertices, result.triangles) == (512, 1020)


def test_depth_and_fanout_are_bounded_independently_of_triangle_count():
    tags = [node(f"t{i}", "tag", body=f"t{i-1}" if i else "core", selector="cap:start") for i in range(6)]
    with pytest.raises(ValueError, match="depth"):
        compile_recipe(recipe(plate(), *tags), PART)
    with pytest.raises(ValueError, match="fan-out"):
        compile_recipe(recipe(plate(), *(node(f"s{i}", "select", body="core", selector="cap:end")
                                         for i in range(5))), PART)


def test_registry_filters_pass_and_input_type_and_keeps_model_links_fixed():
    assert not available_operations("bake", {})
    assert set(available_operations("build_primary", {"profile": "profile"})) == {"extrude", "sweep"}
    assert "round" not in available_operations("build_primary", {})
    header = Feature(id="sweep", op="extrude", inputs={"profile": "outline"}, result="body")
    fragment = fragment_schema(header, [])
    assert "outline" not in fragment["anyOf"][0]["properties"]["params"]["properties"]
    variants = geometry_schema("plate", revolve_axes=[])["anyOf"]
    plan = next(v for v in variants if v["properties"].get("method") == {"const": "features"})
    assert any(v["properties"]["op"]["const"] == "revolve" for v in plan["properties"]["operations"]["items"]["anyOf"])
    turn = fragment_schema(Feature(id="wedge", op="revolve", inputs={}, result="body"), [])
    for params in turn["anyOf"][0]["properties"]["params"]["anyOf"]:
        assert "angle_deg" in params["required"]
        assert params["properties"]["angle_deg"]["exclusiveMaximum"] == 360


def test_model_generates_short_checked_fragments_and_only_retries_the_bad_feature():
    part = {**PART, "purpose": "plate with two different edges"}
    plan = {"name": "tray", "size_m": part["size_m"], "parts": [part],
            "instances": [{"id": "a", "part": "plate"}], "joints": []}
    ops = [plate(), node("mark", "select", body="core", selector="cap:end"),
           node("top", "round", {"steps": 3, "amount_m": .01}, body="core", mask="mark"),
           node("foot", "bevel", {"amount_m": .005}, body="top", selector="cap:start")]
    headers = [{k: v for k, v in op.items() if k not in ("params", "selector")} for op in ops]
    payloads = [{k: v for k, v in op.items() if k in ("params", "selector")} for op in ops]
    model = Replies({"part": "plate", "method": "features", "output": "foot", "operations": headers},
                    *payloads[:2], {"params": {"steps": 3, "amount_m": .08}}, *payloads[2:])
    trace = {}
    result = asyncio.run(generate_assembly_part(model, plan, "plate", trace, prompt="Two distinct rims"))
    assert result == build_recipe(recipe(*ops), part)
    assert [json.loads(m[1]["content"])["feature"]["id"] for m in model.requests[1:]] == [
        "core", "mark", "top", "top", "foot",
    ]
    assert "top.amount_m" in model.requests[4][-1]["content"]
    assert trace["model_calls"] == 6 and trace["attempts"] == 2


def test_undeclared_section_is_drawn_by_the_model_and_survives_offline_rebuild():
    part = {**PART, "purpose": "asymmetric plate"}
    plan = {"name": "tray", "size_m": part["size_m"], "parts": [part],
            "instances": [{"id": "a", "part": "plate"}], "joints": []}
    header = {"part": "plate", "method": "features", "output": "base", "operations": [
        {"id": "base", "op": "extrude", "inputs": {"profile": "oval_1m"}, "result": "body"},
    ]}
    outline = [[0, 0], [.6, 0], [.6, .25], [.4, .4], [0, .4]]
    client = Replies(header, {"params": {"outline": outline}}, {"params": {"axis": "z", "depth_m": .05}})
    trace = {}
    mesh = asyncio.run(generate_assembly_part(client, plan, "plate", trace, prompt="Asymmetric plate"))
    assert [.6, .25, .05] in mesh["vertices_m"] and [.6, .4, .05] not in mesh["vertices_m"]
    assert mesh == build_recipe(mesh["recipe"], part)
    assert trace["model_calls"] == 3 and trace["attempts"] == 1


def test_a_forward_profile_reference_is_not_a_missing_sketch():
    part = {**PART, "purpose": "plate"}
    plan = {"name": "tray", "size_m": part["size_m"], "parts": [part],
            "instances": [{"id": "a", "part": "plate"}], "joints": []}
    bad = {"part": "plate", "method": "features", "output": "base", "operations": [
        {"id": "base", "op": "extrude", "inputs": {"profile": "late"}, "result": "body"},
        {"id": "late", "op": "profile", "inputs": {}, "result": "profile"},
    ]}
    client = Replies(bad, {"part": "plate", "method": "procedural",
                           "base": {"op": "extrude", "axis": "z", "outline": OUTLINE}})
    trace = {}
    mesh = asyncio.run(generate_assembly_part(client, plan, "plate", trace, prompt="Plate"))
    assert "forward" in trace["validation_errors"][0]
    assert mesh["method"] == "procedural"


def test_unknown_input_names_the_legal_ids_and_the_profile_shortcut() -> None:
    """A bare 'unknown reference' made the model repeat the same class of link.

    The live run sent ``extrude.inputs.profile = "oval_1m"`` and
    ``array.inputs.surface = "bedding_set"``: a profile name and a part ID, neither
    a node of the graph. Each attempt failed the same way because the message named
    only the rejected string. The diagnostic must list the legal IDs and say that a
    section can be passed as parameters instead of a linked node.
    """
    from shapeforge.geometry_recipe import check_graph

    profile = [Feature.model_validate(
        {"id": "base", "op": "extrude", "inputs": {"profile": "oval_1m"}, "result": "body"},
    )]
    with pytest.raises(ValueError) as excinfo:
        check_graph(profile, "base")
    message = str(excinfo.value)
    assert "oval_1m" in message
    assert "IDs defined before this node: none yet" in message
    assert "give the section as extrude parameters" in message

    surface = [Feature.model_validate(op) for op in (
        {"id": "pillow_base", "op": "extrude", "inputs": {}, "result": "body"},
        {"id": "pillow_pair", "op": "array",
         "inputs": {"body": "pillow_base", "surface": "bedding_set"}, "result": "instances"},
    )]
    with pytest.raises(ValueError) as excinfo:
        check_graph(surface, "pillow_pair")
    message = str(excinfo.value)
    assert "IDs defined before this node: pillow_base" in message
    assert "surface must name an earlier node that produces body" in message
    assert "parameters" not in message.split("surface must")[1], "a body slot is never a parameter"


def test_a_fragment_that_removes_a_contact_plane_is_named_by_its_own_id():
    """FIX-09: a fragment build keeps each earlier operation and blames the one at fault.

    A cut in the middle of the graph erased the material under a planned anchor,
    yet only the final node was checked, so the last operation was told to fix a
    contact it never touched. Each accepted fragment is now executed once and its
    output held to the interface contract, so the diagnostic names the cut.
    """
    from shapeforge.geometry_recipe import RecipeBuild

    part = {"id": "plate", "size_m": [.6, .4, .05],
            "anchors": [{"id": "mount", "position": [.5, .5, 1], "normal": "+z"}]}
    core = Operation.model_validate(node("core", "extrude", {"axis": "z", "depth_m": .05,
                                                             "outline": deepcopy(OUTLINE)}))
    bore = {"mode": "through", "surface": "+z", "centers_m": [[.3, .2]], "diameter_m": .3, "margin_m": .01}
    cut = Operation.model_validate(node("cut", "difference", {"feature": "mount", "material_from": "body",
                                                              "bore": bore}, body="core"))
    build = RecipeBuild(part)
    validate_fragment([core], part, build=build)
    assert build.executions == {"core": 1}
    assert build.interfaces["core"]["status"] == "preserved"
    with pytest.raises(ValueError, match="^cut: .*needs a contact on this face"):
        validate_fragment([core, cut], part, build=build)
    # The rejected operation is dropped, so the fault is not inherited as state.
    # Its execution is still counted: the retry costs another build, and the
    # trace must price the work done rather than the work that survived.
    assert build.executions == {"core": 1, "cut": 1} and "cut" not in build.values
    # A cut that spares the anchor is accepted and executed once.
    safe = Operation.model_validate(node("cut", "difference", {
        "feature": "rim", "material_from": "body",
        "bore": {"mode": "through", "surface": "+z", "centers_m": [[.12, .1]],
                 "diameter_m": .05, "margin_m": .005},
    }, body="core"))
    validate_fragment([core, safe], part, build=build)
    # The corrected cut is a second run of the same node, so its retry is priced.
    assert build.executions == {"core": 1, "cut": 2}
    assert build.interfaces["cut"]["status"] == "preserved"
    assert build.check_interfaces(validate_fragment([core, safe], part, build=build), "cut") is None


def test_a_body_built_in_pieces_is_only_judged_once_it_spans_the_part():
    """A half-built body must not be rejected for contacts it has not reached yet."""
    part = {"id": "plate", "size_m": [.6, .4, .05],
            "anchors": [{"id": "mount", "position": [.5, .5, 1], "normal": "+z"}]}
    # A half-height slab never reaches the declared +Z face, so the anchor is not
    # assessable on it; treating that as a break would refuse a legal first step.
    half = [tuple(point) for point in ((0, 0, 0), (.6, 0, 0), (.6, .4, 0), (0, .4, 0),
                                       (0, 0, .025), (.6, 0, .025), (.6, .4, .025), (0, .4, .025))]
    faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
             (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    recipe = GeometryRecipe.model_validate({
        "version": 2, "basis": "xyz", "transform": "identity",
        "operations": [{"id": "half", "op": "mesh", "inputs": {}, "result": "body",
                        "params": {"vertices_m": [list(v) for v in half], "faces": [list(f) for f in faces]}}],
        "output": "half",
    })
    assert interface_status(recipe, Mesh(half, faces), part)["status"] == "not_assessable"
    assert RecipeBuild(part).interface_state is None


def test_the_first_body_that_spans_the_part_already_owns_its_contacts():
    """A single-operation design is judged on that operation, not on a later one.

    Blaming only a *regression* from an earlier preserved verdict left the first
    body unchecked: a plate whose only cut erases the mount point spans the whole
    part, so nothing else can carry the anchor either.
    """
    part = {"id": "plate", "size_m": [.6, .4, .05],
            "anchors": [{"id": "mount", "position": [.5, .5, 1], "normal": "+z"}]}
    # An L-shaped slab spans the whole part yet leaves no material under the
    # anchor, so the very first body is already missing the planned contact.
    corner = Operation.model_validate(node("corner", "extrude", {
        "axis": "z", "depth_m": .05,
        "outline": [[0, 0], [.6, 0], [.6, .1], [.1, .1], [.1, .4], [0, .4]],
    }))
    build = RecipeBuild(part)
    with pytest.raises(ValueError, match="^corner: .*needs a contact on this face"):
        validate_fragment([corner], part, build=build)
    assert build.interface_state is None, "a refused fragment must not become the baseline"


def test_a_final_fragment_is_retried_without_duplicating_its_operation():
    """A refused output fragment is rebuilt from the accepted prefix on its retry."""
    part = {"id": "plate", "size_m": [.6, .4, .05],
            "anchors": [{"id": "mount", "position": [.5, .5, 1], "normal": "+z"}]}
    plan = {"name": "plate", "size_m": [.6, .4, .05], "parts": [part],
            "instances": [{"id": "plate", "part": "plate"}], "joints": []}
    structure = {"part": "plate", "method": "features", "output": "cut", "operations": [
        {"id": "core", "op": "extrude", "inputs": {}, "result": "body"},
        {"id": "cut", "op": "difference", "inputs": {"body": "core"}, "result": "body"},
    ]}
    core = {"params": {"axis": "z", "depth_m": .05, "outline": deepcopy(OUTLINE)}}
    bore = {"mode": "through", "surface": "+z", "centers_m": [[.3, .2]],
            "diameter_m": .3, "margin_m": .01}
    bad = {"params": {"feature": "mount", "material_from": "body", "bore": bore}}
    good = {"params": {"feature": "rim", "material_from": "body", "bore": {
        **bore, "centers_m": [[.12, .1]], "diameter_m": .05, "margin_m": .005}}}
    model = Replies(structure, core, bad, good)
    model.supports_json_schema = True
    trace: dict = {}
    mesh = asyncio.run(generate_assembly_part(model, plan, "plate", trace, prompt="plate"))
    assert len(mesh["faces"]) == 144
    # The cut ran twice — once refused, once corrected — and the base only once.
    assert trace["feature_builds"] == {"core": 1, "cut": 2}
    # Two breadths of work: the graph, then the one refused fragment. The rejected
    # cut was not re-executed as part of the accepted prefix, so it costs two runs
    # of itself and nothing else.
    assert trace["attempts"] == 2
    assert "needs a contact on this face" in trace["validation_errors"][0]
