"""F14: face-region editing, shells, chamfers, seats and shading at the recipe boundary."""

import json
import math
from copy import deepcopy

import pytest

from shapeforge.assembly_export import parse_scene_document
from shapeforge.face_mesh import Solid, bevel_region, inset, solidify
from shapeforge.geometry_recipe import build_recipe, compile_recipe
from shapeforge.mesh_spec import fit_solid_to_unit_box, validate_solid_mesh
from tests.test_geometry_recipe import node, plate, recipe
from tests.test_recipe_profiles import _flat_area, _triangles

PART = {"size_m": [.6, .4, .05], "anchors": []}


def solid_of(geometry):
    labels = [""] * len(geometry["faces"])
    for name, frame in geometry["surfaces"].items():
        for start, end in frame["face_ranges"]:
            for i in range(start, end):
                labels[i] = name
    return Solid([tuple(v) for v in geometry["vertices_m"]], [tuple(f) for f in geometry["faces"]], labels)


def closed(geometry):
    unit, faces = fit_solid_to_unit_box([tuple(v) for v in geometry["vertices_m"]],
                                        [tuple(f) for f in geometry["faces"]],
                                        max_vertices=512, max_triangles=1020)
    validate_solid_mesh(unit, faces, max_vertices=512, max_triangles=1020)


def again(graph, part=PART):
    copy = deepcopy(graph)
    body = build_recipe(graph, part)
    assert graph == copy
    return body, build_recipe(json.loads(json.dumps(body["recipe"])), part) == body


def rim_inset(amount=.05):
    return recipe(plate(), node("rim", "inset", {"label": "rim_inset", "amount_m": amount},
                                body="core", selector="cap:end"))


def pocket(depth=-.02, selector="cap:end"):
    return recipe(plate(),
                  node("rim", "inset", {"label": "rim_inset", "amount_m": .05},
                       body="core", selector=selector),
                  node("depth", "extrude_faces", {"label": "pocket", "distance_m": depth},
                       body="rim", selector="rim_inset:" + selector))


def test_inset_shrinks_the_face_and_keeps_its_outer_ring_editable():
    body, stable = again(rim_inset())
    assert stable and closed(body) is None
    assert sorted(body["surfaces"]) == ["cap:end", "cap:start", "rim_inset:cap:end", "wall:outer"]
    inner = body["surfaces"]["rim_inset:cap:end"]
    assert _flat_area(body, "rim_inset:cap:end") == pytest.approx(.5 * .3)
    assert _flat_area(body, "cap:end") == pytest.approx(.6 * .4 - .5 * .3)
    assert body["costs"]["rim"]["actual"] == {"vertices": 12, "triangles": 20}
    assert inner["created_by"] == "rim"


def test_pocket_has_a_floor_and_no_internal_faces():
    body, stable = again(pocket())
    assert stable
    closed(body)
    assert {round(v[2], 6) for v in body["vertices_m"]} == {0, .03, .05}
    floors = [triangle for triangle in _triangles(body, "rim_inset:cap:end")]
    assert len(floors) == 2 and all(v[2] == pytest.approx(.03) for tri in floors for v in tri)
    # Outer top ring, pocket floor and its side walls: no duplicates of either.
    assert len(body["surfaces"]["cap:end"]["face_ranges"]) == 1
    assert len(body["surfaces"]["pocket:rim_inset:cap:end"]["face_ranges"]) == 1


def test_inset_and_chamfer_report_the_largest_admissible_amount():
    body = build_recipe(rim_inset(.19), PART)
    assert len(body["faces"]) == 20
    with pytest.raises(ValueError, match=r"limited to less than 0\.2 m"):
        build_recipe(rim_inset(.2), PART)
    graph = recipe(plate(),
                   node("rim", "inset", {"label": "rim_inset", "amount_m": .05},
                        body="core", selector="cap:end"),
                   node("fillet", "edge_bevel", {"label": "fillet", "amount_m": .02, "steps": 3},
                        body="rim", selector="rim_inset:cap:end"))
    body, stable = again(graph)
    assert stable and closed(body) is None
    assert body["costs"]["fillet"]["limit_m"] >= .02
    # A boundary chamfer recedes inside the face plane: the cap height is
    # unchanged and the silhouette shrinks, so the levels stay two sheets.
    assert {round(v[2], 6) for v in body["vertices_m"]} == {0, .05}
    assert len(body["surfaces"]["fillet:rim_inset:cap:end"]["face_ranges"]) == 1
    assert body["surfaces"]["fillet:rim_inset:cap:end"]["normals"]
    insets = {round(v[0], 6) for v in body["vertices_m"]}
    assert min(insets) == 0 and max(insets) == pytest.approx(.6)
    # A chamfer near the limit is refused with the maximum, not a raw failure.
    too_big = recipe(plate(),
                     node("rim", "inset", {"label": "rim_inset", "amount_m": .05},
                          body="core", selector="cap:end"),
                     node("fillet", "edge_bevel", {"label": "fillet", "amount_m": .2, "steps": 3},
                          body="rim", selector="rim_inset:cap:end"))
    with pytest.raises(ValueError, match=r"limited to less than"):
        build_recipe(too_big, PART)
    assert len(body["surfaces"]["fillet:rim_inset:cap:end"]["face_ranges"]) == 1


def test_open_vessel_stays_open_and_closed_shell_rejects_impossible_thickness():
    vessel = recipe(plate(),
                    node("rim", "inset", {"label": "rim_inset", "amount_m": .05},
                         body="core", selector="cap:end"),
                    node("walls", "solidify", {"label": "shell", "thickness_m": .004,
                                               "direction": "inward",
                                               "open_labels": ["rim_inset:cap:end"]}, body="rim"))
    body, stable = again(vessel)
    assert stable
    closed(body)
    assert body["surfaces"]["cap:end:inner"]["face_ranges"]
    assert "rim_inset:cap:end" not in body["surfaces"]  # the opening stays open
    assert body["costs"]["walls"]["measured_thickness_m"] == pytest.approx(.004, rel=1e-6)
    rebuilt = build_recipe(json.loads(json.dumps(body["recipe"])), PART)
    assert rebuilt == body and "rim_inset:cap:end" not in rebuilt["surfaces"]
    assert body["costs"]["walls"]["actual"]["triangles"] == len(body["faces"])
    # The decisive limit is half the part's own wall. It must hold for an
    # OPEN vessel (the case a closed-only check misses) and at both sides of
    # the boundary, in every direction.
    def vessel(thickness, direction="inward", thickness_total=.05):
        graph = recipe(plate(),
                       node("rim", "inset", {"label": "rim_inset", "amount_m": .05},
                            body="core", selector="cap:end"),
                       node("walls", "solidify", {"label": "shell", "thickness_m": thickness,
                                                  "direction": direction,
                                                  "open_labels": ["rim_inset:cap:end"]}, body="rim"),
                       transform="translate_to_origin")
        return build_recipe(graph, {**PART, "size_m": [.6, .4, thickness_total]})

    # 0.05 m plate: half its wall is the hard limit in every direction, for an
    # open vessel and for a closed body alike. Checked on the shell kernel so a
    # separate envelope complaint cannot mask a clearance regression.
    flat = solid_of(build_recipe(recipe(plate()), PART))
    opened = solid_of(build_recipe(recipe(plate(), node("r", "inset",
                                                        {"label": "rim_inset", "amount_m": .05},
                                                        body="core", selector="cap:end")), PART))
    for target, labels in ((flat, ()), (opened, ("rim_inset:cap:end",))):
        # A wall at most half the part is safe in every direction.
        for direction in ("inward", "symmetric"):
            assert solidify(target, .02, direction, "shell", opened=labels)
        # Beyond the part's own wall the layer turns itself inside out.
        for direction in ("inward", "symmetric"):
            with pytest.raises(ValueError, match="clearance"):
                solidify(target, .06, direction, "shell", opened=labels)
        # An outward shell grows away from the material and has no such limit.
        assert solidify(target, .2, "outward", "shell", opened=labels)
    with pytest.raises(ValueError, match="clearance"):
        build_recipe(recipe(plate(), node("walls", "solidify",
                                          {"label": "shell", "thickness_m": .2}, body="core")), PART)


def test_locked_seat_cannot_be_inset_but_other_faces_can():
    locked = {**PART, "anchors": [{"id": "mount", "position": [.5, .5, 0], "normal": "-z"}]}
    with pytest.raises(ValueError, match="seating plane"):
        build_recipe(recipe(plate(), node("rim", "inset", {"label": "rim_inset", "amount_m": .05},
                                          body="core", selector="cap:start")), locked)
    # The opposite cap carries no anchor, so it stays editable.
    top = recipe(plate(), node("rim", "inset", {"label": "lid_inset", "amount_m": .05},
                               body="core", selector="cap:end"))
    assert closed(build_recipe(top, locked)) is None


def test_shading_threshold_never_implies_a_missing_fillet():
    smooth = build_recipe(recipe(plate(), smooth_deg=30), PART)
    assert smooth["surfaces"]["wall:outer"]["smooth_edges"]
    assert smooth["surfaces"]["cap:end"]["smooth_edges"] == [[[5, 7]], [[5, 7]]]
    assert len(smooth["surfaces"]["wall:outer"]["smooth_edges"]) == 8
    sharp = build_recipe(recipe(plate()), PART)
    assert "smooth_edges" not in sharp["surfaces"]["wall:outer"]
    assert all(math.hypot(*n) == pytest.approx(1) for n in smooth["surfaces"]["wall:outer"]["normals"])


def test_region_operations_reject_empty_ambiguous_or_missing_selections():
    inner = recipe(plate(),
                   node("walls", "solidify", {"label": "shell", "thickness_m": .004}, body="core"),
                   node("cut", "inset", {"label": "x", "amount_m": .002}, body="walls",
                        selector="cap:end:inner"))
    with pytest.raises(ValueError, match="inner shell surface"):
        compile_recipe(inner, PART)
    with pytest.raises(ValueError, match="empty selection"):
        compile_recipe(recipe(plate(), node("cut", "inset", {"label": "x", "amount_m": .002},
                                            body="core", selector="cap:side")), PART)


def test_direct_face_kernels_keep_closed_topology_and_respect_limits():
    body = build_recipe(recipe(plate()), PART)
    solid = solid_of(body)
    region = solid.region(["cap:end"])
    shrunk, allowed = inset(solid, region, .05, "rim")
    assert allowed == pytest.approx(.2) and len(shrunk.faces) == 20
    with pytest.raises(ValueError, match="limited to"):
        inset(solid, region, allowed, "rim")
    with pytest.raises(ValueError, match="planar"):
        bevel_region(solid, region | solid.region(["wall:outer"]), .002, 3, "x")


def test_scene_round_trip_and_protected_faces_in_export():
    scene = deepcopy(__import__("tests.test_assembly_compose", fromlist=["_document"])._document())
    # The base's locked anchor sits on +Z, so cut the free lower face instead.
    graph = pocket(selector="cap:start")
    graph["transform"] = "translate_to_origin"  # the pocket dips below z=0
    scene["parts"][0]["geometry"] = {"method": "recipe", "recipe": graph}
    # The declared size must follow the pocket: a real cut changes the extent.
    bigger = deepcopy(scene)
    bigger["plan"]["parts"][0]["size_m"] = [.6, .4, .07]
    parsed = parse_scene_document(bigger)
    assert parsed.parts["base"].geometry == build_recipe(graph, {**PART, "size_m": [.6, .4, .07]})
    shortened = deepcopy(scene)
    with pytest.raises(Exception, match="no implicit fit"):
        parse_scene_document(shortened)
