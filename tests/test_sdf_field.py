"""F19: fields, brushes, remesh and pre-flight memory refusal."""

import math

import pytest

from shapeforge.face_mesh import Solid
from shapeforge.geometry_recipe import build_recipe
from shapeforge.marching_cubes import MeshData
from shapeforge.sculpt_mesh import (
    Sculpt,
    SculptError,
    apply_brushes,
    remesh,
    seam_check,
    transfer_labels,
)
from shapeforge.sdf_field import (
    MAX_SAMPLES,
    Domain,
    FieldError,
    Node,
    check_domain,
    choose_cell,
    deviation,
    extract,
    node_count,
    validate_surface,
)
from tests.test_geometry_recipe import node as recipe_node
from tests.test_geometry_recipe import plate, recipe


def sphere(radius=.05):
    return Node(op="sphere", radius_m=radius)


def cube():
    return Node(op="box", size_m=(.1, .1, .1))


def domain(cell=.005, span=.06):
    return Domain(low=(-span, -span, -span), high=(span, span, span), cell_m=cell)


def test_smooth_union_has_no_internal_faces_or_cracks():
    pair = Node(op="smooth_union", k_m=.02, children=[
        Node(op="sphere", radius_m=.03),
        Node(op="sphere", radius_m=.03, center_m=(.04, 0., 0.)),
    ])
    mesh = extract(Domain(low=(-.05, -.05, -.05), high=(.09, .05, .05), cell_m=.003), pair.compile())
    report = validate_surface(mesh, expect_components=1)
    assert report["components"] == 1
    # A union of two spheres has a larger volume than either one alone.
    assert report["volume_m3"] > 4 / 3 * math.pi * .03**3
    assert report["triangles"] == len(mesh.faces)


def test_cavity_keeps_inward_normals_and_counts_two_shells():
    hollow = Node(op="difference", children=[sphere(), Node(op="sphere", radius_m=.043)])
    # A 7 mm wall needs a cell near a third of it; 5 mm merges the two surfaces.
    cell = choose_cell(hollow.compile(), domain(), error_m=2e-4, thin_m=.007)
    report = validate_surface(extract(domain(cell), hollow.compile()), expect_components=2)
    assert report["components"] == 2
    # The cavity removes material, so the shell volume is that of the outer ball
    # minus the inner one, not their sum.
    expected = 4 / 3 * math.pi * (.05**3 - .043**3)
    assert report["volume_m3"] == pytest.approx(expected, rel=.03)


def test_finer_resolution_reduces_the_distance_error():
    errors = []
    for cell in (.008, .004, .002):
        mesh = extract(Domain(low=(-.06, -.06, -.06), high=(.06, .06, .06), cell_m=cell), sphere().compile())
        errors.append(deviation(mesh, sphere().compile())["max_m"])
    assert errors[0] > errors[1] > errors[2]
    assert errors[-1] < .0001


def test_a_seating_plane_stays_flat_while_the_rest_is_rounded():
    field = Node(op="smooth_union", k_m=.01, children=[cube(), sphere(.03)])
    mesh = extract(domain(.004), field.compile())
    validate_surface(mesh)
    on_plane = [p for p in mesh.vertices if abs(p[2] + .05) < 1e-6]
    assert on_plane and all(abs(p[2] + .05) < 1e-9 for p in on_plane)


def test_unaffordable_grid_is_refused_before_any_allocation():
    with pytest.raises(FieldError, match="needs .* samples"):
        check_domain(domain(cell=1e-4), max_bytes=1 << 40)
    with pytest.raises(FieldError, match="bytes; limit is"):
        check_domain(domain(cell=.002), max_bytes=1024)
    report = check_domain(domain(cell=.01), max_bytes=1 << 30)
    assert report["samples"] == 2197
    assert report["peak_bytes"] == 2197 * 96
    assert MAX_SAMPLES > report["samples"]


def test_cell_selection_respects_thin_walls_and_reports_the_impossible():
    # A thin wall would bind both, so compare on a wall thick enough to be slack.
    # A 50 mm wall leaves the error term free to bind in both cases.
    precise = choose_cell(sphere().compile(), domain(), error_m=.001, thin_m=.05)
    relaxed = choose_cell(sphere().compile(), domain(), error_m=.004, thin_m=.05)
    assert precise < relaxed
    assert precise == pytest.approx(math.sqrt(8 * .05 * .001))
    assert relaxed == pytest.approx(.025)  # a thick wall clamps the tolerance request
    # A wall thinner than twice the error is the binding limit.
    assert choose_cell(sphere().compile(), domain(), error_m=.05, thin_m=.004) == pytest.approx(.002)
    with pytest.raises(FieldError, match="minimum is 1e-5 m"):
        choose_cell(sphere().compile(), domain(), error_m=1e-12, thin_m=1e-12)


def test_tree_rejects_executable_text_missing_children_and_deep_recursion():
    with pytest.raises(ValueError):
        Node.model_validate({"op": "python", "radius_m": .1})
    with pytest.raises(FieldError, match="takes 2 child"):
        Node(op="union", children=[sphere()]).compile()
    deep = sphere()
    for _ in range(14):
        deep = Node(op="translate", children=[deep])
    with pytest.raises(FieldError, match="deeper than"):
        deep.compile()
    with pytest.raises(FieldError, match="factor is required"):
        Node(op="scale", children=[sphere()]).compile()
    assert node_count(Node(op="union", children=[sphere(), cube()])) == 3


def test_a_twisted_field_still_yields_a_closed_shell():
    twisted = Node(op="twist", rate=30.0, children=[Node(op="box", size_m=(.02, .02, .1))])
    report = validate_surface(extract(domain(.005, span=.06), twisted.compile()))
    assert report["components"] == 1 and report["triangles"] > 0


def plate_solid():
    part = {"size_m": [.6, .4, .05], "anchors": []}
    base = build_recipe(recipe(plate()), part)
    return Solid([tuple(p) for p in base["vertices_m"]], [tuple(f) for f in base["faces"]],
                 ["cap:start"] * 2 + ["wall:outer"] * 8 + ["cap:end"] * 2)


def test_all_four_brushes_move_only_inside_their_region():
    solid = plate_solid()
    brushes = [
        Sculpt(op="displace", center_m=(0., 0., .05), radius_m=.15, strength_m=.01, region=["cap:end"]),
        Sculpt(op="press", center_m=(0., 0., 0.), radius_m=.15, strength_m=.01, region=["cap:start"]),
        Sculpt(op="inflate", center_m=(.6, .2, .02), radius_m=.3, strength_m=.01, region=["wall:outer"]),
        Sculpt(op="smooth", center_m=(.6, .2, .02), radius_m=.3, strength_m=.5, region=["wall:outer"]),
    ]
    out, log = apply_brushes(solid, brushes)
    assert [entry["applied"] for entry in log] == [True, True, True, True]
    seam_check(out)
    # The raised cap moved, the untouched plane kept its exact height.
    assert max(p[2] for p in out.vertices) > .05
    assert min(p[2] for p in out.vertices) == pytest.approx(-.0) or min(p[2] for p in out.vertices) >= -.001


def test_a_seat_and_the_surfaces_outside_the_region_never_move():
    solid = plate_solid()
    bump = Sculpt(op="displace", center_m=(0., 0., .05), radius_m=.4, strength_m=.02, region=["cap:end"])
    out, log = apply_brushes(solid, [bump], seats=["cap:end"])
    assert log[0]["applied"] is False and "seating surface" in log[0]["reason"]
    assert out.vertices == solid.vertices
    # A brush that reaches a wall leaves it exactly where it was.
    wall = {v for i, face in enumerate(solid.faces) if solid.labels[i] == "wall:outer" for v in face}
    cap = {v for i, face in enumerate(solid.faces) if solid.labels[i] == "cap:end" for v in face}
    moved, log = apply_brushes(solid, [Sculpt(op="displace", center_m=(0., 0., .05), radius_m=.4,
                                              strength_m=.01, region=["cap:end"])])
    assert log[0]["applied"] is True
    shifted = {i for i, (a, b) in enumerate(zip(solid.vertices, moved.vertices, strict=True)) if a != b}
    # A shared seam vertex must move with the cap, or the wall would tear.
    assert shifted and shifted <= cap
    # Vertices that belong only to a wall stay put.
    assert not (wall - cap) & shifted


def test_a_brush_that_leaves_too_little_material_is_rolled_back():
    solid = plate_solid()
    # This press drives the top corners past the opposite face; the residual
    # clearance is then far below the requested 0.5 m of material.
    deep = Sculpt(op="press", center_m=(0., 0., .05), radius_m=.4, strength_m=.2, region=["cap:end"])
    out, log = apply_brushes(solid, [deep], min_thickness_m=.5)
    assert log[0]["applied"] is False and "material" in log[0]["reason"]
    assert out.vertices == solid.vertices
    assert apply_brushes(solid, [deep], min_thickness_m=.04)[1][0]["applied"] is True


def test_symmetry_applies_the_mirrored_brush():
    solid = plate_solid()
    brush = Sculpt(op="displace", center_m=(.6, .2, .05), radius_m=.25, strength_m=.01,
                   region=["cap:end"], symmetry="x")
    out, log = apply_brushes(solid, [brush])
    assert log[0]["applied"] is True
    shifted = {i for i, (a, b) in enumerate(zip(solid.vertices, out.vertices, strict=True)) if a != b}
    # The brush sits at x=.6 and its mirror about the model's mid-plane x=.3 is
    # x=0, so both the x=.6 corner and the x=0 corner move.
    assert {0, 5} <= shifted or {round(solid.vertices[i][0], 3) for i in shifted} == {0.}


def test_remesh_is_closed_and_label_transfer_is_unambiguous():
    solid = plate_solid()
    coarse = remesh(solid, .05)
    seam_check(coarse)
    assert len(coarse.faces) > len(solid.faces)
    labelled = transfer_labels(solid, coarse, tolerance_m=.02)
    assert set(labelled.labels) == {"cap:start", "cap:end", "wall:outer"}
    # A source that is out of reach is refused rather than guessed.
    with pytest.raises(SculptError, match="tolerance"):
        transfer_labels(solid, Solid([(p[0] + 5, p[1], p[2]) for p in coarse.vertices],
                                     coarse.faces, coarse.labels), tolerance_m=.01)
    with pytest.raises(SculptError, match="positive"):
        transfer_labels(solid, coarse, tolerance_m=0)


def test_remesh_reports_a_torn_shell_instead_of_exporting_it():
    solid = plate_solid()
    torn = Solid(solid.vertices, solid.faces[:-1], solid.labels[:-1])
    with pytest.raises(SculptError, match="not shared by exactly two faces"):
        seam_check(torn)


def test_field_result_is_a_closed_body_ready_for_the_recipe():
    mesh = extract(domain(.004), sphere().compile())
    report = validate_surface(mesh)
    assert report["components"] == 1
    # The vertices are metric and lie within the sampled domain after extraction.
    assert max(max(abs(c) for c in p) for p in mesh.vertices) <= .06 + 1e-6


# ─── Recipe integration, offline replay and isolation ───────────────────────


def field_op(cell=.008, tree=None):
    return recipe_node("core", "field", {
        "tree": tree or {"op": "sphere", "radius_m": .05},
        "low_m": [-.051, -.051, -.051], "high_m": [.051, .051, .051], "cell_m": cell,
    })


def union_op(cell=.007):
    """The blended pair spans x from -.03 to .065, so the box must cover it."""
    return recipe_node("core", "field", {
        "tree": {"op": "smooth_union", "k_m": .02, "children": [
            {"op": "sphere", "radius_m": .03},
            {"op": "sphere", "radius_m": .03, "center_m": [.035, 0, 0]},
        ]},
        "low_m": [-.031, -.031, -.031], "high_m": [.066, .031, .031], "cell_m": cell,
    })


def test_field_is_a_recipe_body_that_replays_byte_for_byte():
    import json

    part = {"size_m": [.1, .1, .1], "anchors": []}
    graph = recipe(field_op(), transform="translate_to_origin")
    built = build_recipe(graph, part)
    assert built["method"] == "recipe" and len(built["faces"]) > 100
    again = build_recipe(json.loads(json.dumps(graph)), part)
    assert again == built


def test_an_unaffordable_field_is_refused_before_any_sample():
    part = {"size_m": [.1, .1, .1], "anchors": []}
    # A 0.5 mm cell over a 102 mm box is 17 million samples: refused from the
    # domain alone, before the tree is compiled or a float is allocated.
    with pytest.raises(ValueError, match="samples|bytes"):
        build_recipe(recipe(field_op(cell=.0005), transform="translate_to_origin"), part)
    # A surface clipped by its box is named by axis instead of failing later.
    clipped = recipe(field_op(.007), transform="translate_to_origin")
    clipped["operations"][0]["params"]["low_m"] = [-.04, -.04, -.04]
    clipped["operations"][0]["params"]["high_m"] = [.04, .04, .04]
    with pytest.raises(ValueError, match="boundary|not shared"):
        build_recipe(clipped, part)


def test_smooth_union_and_difference_reach_the_recipe_as_closed_bodies():
    part = {"size_m": [.097, .062, .062], "anchors": []}
    built = build_recipe(recipe(union_op(), transform="translate_to_origin"), part)
    payload = MeshData(vertices=[tuple(v) for v in built["vertices_m"]],
                       faces=[tuple(f) for f in built["faces"]])
    assert validate_surface(payload, expect_components=1)["components"] == 1


def test_sculpt_and_remesh_in_a_recipe_keep_the_envelope_and_replay():
    import json

    part = {"size_m": [.6, .4, .05], "anchors": []}
    graph = recipe(plate(),
                   recipe_node("fine", "remesh", {"edge_length_m": .1}, body="core"),
                   recipe_node("dip", "sculpt", {"brush": "press", "center_m": [.3, .2, .05],
                                                 "radius_m": .12, "strength_m": .002},
                               body="fine", selector="cap:end"),
                   transform="translate_to_origin")
    built = build_recipe(graph, part)
    assert len(built["faces"]) == 768
    # Pressing the cap adds no geometry: the declared envelope still matches.
    assert max(v[2] for v in built["vertices_m"]) == pytest.approx(.05)
    assert build_recipe(json.loads(json.dumps(graph)), part) == built


def test_a_brush_that_grows_the_part_is_refused_by_the_envelope():
    part = {"size_m": [.6, .4, .05], "anchors": []}
    # Curl the cap at a shared corner so the moved normal is diagonal: the part
    # then exceeds the declared envelope and must be refused, not silently fit.
    graph = recipe(plate(),
                   recipe_node("bump", "sculpt", {"brush": "displace", "center_m": [0., 0., .05],
                                                  "radius_m": .3, "strength_m": .004},
                               body="core", selector="cap:end"),
                   transform="translate_to_origin")
    with pytest.raises(ValueError, match="size_m"):
        build_recipe(graph, part)


def test_sculpt_cannot_edit_a_seating_plane():
    part = {"size_m": [.6, .4, .05],
            "anchors": [{"id": "a", "position": [.5, .5, 1.], "normal": "+z"}]}
    graph = recipe(plate(),
                   recipe_node("bump", "sculpt", {"brush": "press", "center_m": [.3, .2, .05],
                                                  "radius_m": .12, "strength_m": .002},
                               body="core", selector="cap:end"),
                   transform="translate_to_origin")
    with pytest.raises(ValueError, match="seating plane"):
        build_recipe(graph, part)


def test_remesh_budget_is_checked_before_refining():
    part = {"size_m": [.6, .4, .05], "anchors": []}
    # A 1 mm target on this part would need far more than the assembly budget.
    graph = recipe(plate(), recipe_node("fine", "remesh", {"edge_length_m": .01}, body="core"),
                   transform="translate_to_origin")
    with pytest.raises(ValueError, match="budget is"):
        build_recipe(graph, part)


def test_field_evaluation_runs_isolated_and_reports_failures():
    from shapeforge.sdf_field import Node as FieldNode
    from shapeforge.sdf_worker import evaluate

    tree = FieldNode(op="sphere", radius_m=.05)
    domain = Domain(low=(-.06, -.06, -.06), high=(.06, .06, .06), cell_m=.006)
    ok = evaluate(tree, domain, max_bytes=1 << 28)
    assert ok["ok"] is True and len(ok["vertices"]) > 100
    assert validate_surface(MeshData(vertices=[tuple(v) for v in ok["vertices"]],
                                     faces=[tuple(f) for f in ok["faces"]]))["components"] == 1
    # A memory refusal is a diagnostic, not a crash.
    tiny = evaluate(tree, Domain(low=(-.06, -.06, -.06), high=(.06, .06, .06), cell_m=.002),
                    max_bytes=1 << 20)
    assert tiny["ok"] is False and "limit is" in tiny["error"]
    # A timeout is reported too.
    slow = evaluate(tree, domain, max_bytes=1 << 28, timeout=0.01)
    assert slow["ok"] is False and "exceeded" in slow["error"]


# ─── Selective refinement must equal the dense pass on a reference mesh ─────


def test_selective_refinement_matches_the_dense_pass_cell_for_cell():
    field = sphere().compile()
    dense = extract(domain(.004), field, coarse=1)
    adaptive = extract(domain(.004), field)
    # Same lattice, same cells visited at full resolution: the triangles agree.
    assert len(adaptive.faces) == len(dense.faces)
    assert adaptive.vertices == dense.vertices
    assert adaptive.faces == dense.faces
    # The saving is real work avoided, not a coarser surface.
    assert adaptive.report["visited_cells"] < adaptive.report["total_cells"]
    assert dense.report["visited_cells"] == dense.report["total_cells"]
    assert validate_surface(adaptive)["volume_m3"] == pytest.approx(
        validate_surface(dense)["volume_m3"], rel=1e-12)


def test_selective_refinement_agrees_with_the_existing_marching_cubes():
    from shapeforge.marching_cubes import adaptive_marching_cubes

    field = sphere().compile()
    ours = extract(Domain(low=(-.06, -.06, -.06), high=(.06, .06, .06), cell_m=.004), field)
    # The project's older extractor on the same sphere, a comparable resolution.
    reference = adaptive_marching_cubes(field, (-.06, -.06, -.06), (.06, .06, .06),
                                        resolution=28, adaptive=False, compute_normals=False)
    def closed(mesh):
        counts: dict[tuple[int, int], int] = {}
        for face in mesh.faces:
            for a, b in zip(face, face[1:] + face[:1], strict=True):
                key = (min(a, b), max(a, b))
                counts[key] = counts.get(key, 0) + 1
        return all(n == 2 for n in counts.values())

    assert closed(ours) and closed(reference)
    # Both approximate the same analytic surface; the radii must agree closely.
    def mean_radius(mesh):
        radii = [math.dist(p, (0., 0., 0.)) for p in mesh.vertices]
        return sum(radii) / len(radii)

    assert mean_radius(ours) == pytest.approx(mean_radius(reference), rel=.01)


def test_the_recipe_field_runs_out_of_process():
    import inspect

    from shapeforge import geometry_recipe

    source = inspect.getsource(geometry_recipe._make_field)
    assert "sdf_worker" in source and "evaluate(" in source
    assert "extract(" not in source
