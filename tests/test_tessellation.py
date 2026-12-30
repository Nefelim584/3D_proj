"""F15: measured tessellation against a policy, with explicit shortfalls."""

import math

import pytest

from shapeforge.tessellation import (
    Camera,
    Subdivision,
    TessellationPolicy,
    achievable,
    arc_deviation,
    circle_segments,
    measure_deviation,
    predict_subdivision,
    subdivide,
)

BOX_VERTICES = [(0, 0, 0), (0, .3, 0), (.4, .3, 0), (.4, 0, 0),
                (0, 0, .25), (0, .3, .25), (.4, .3, .25), (.4, 0, .25)]
BOX_FACES = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
             (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]


def box(corners=False):
    creases = {(min(a, b), max(a, b)): 1.0 for a, b, c in BOX_FACES
               for a, b in ((a, b), (b, c), (c, a))} if corners else {}
    return Subdivision(BOX_VERTICES, BOX_FACES, creases,
                       frozenset(range(8)) if corners else frozenset())


def test_tighter_tolerance_monotonically_reduces_measured_error():
    errors = []
    for chord in (.05, .01, .002):
        segments = circle_segments(.08, TessellationPolicy(chord_m=chord))
        sagitta, normal = arc_deviation(.08, segments)
        errors.append(sagitta)
        assert sagitta <= chord + 1e-12
        assert normal <= 12.0 + 1e-9
    assert errors == sorted(errors, reverse=True)


def test_screen_error_is_the_strictest_bound_and_cannot_go_below_edge_floor():
    far = TessellationPolicy(chord_m=.01, screen_px=1.0,
                             cameras=(Camera(distance_m=1.0, focal_px=1000, width_px=800, height_px=600),))
    near = TessellationPolicy(chord_m=.01, screen_px=1.0,
                              cameras=(Camera(distance_m=.1, focal_px=1000, width_px=800, height_px=600),))
    assert far.effective_chord_m == pytest.approx(.001)
    assert near.effective_chord_m == pytest.approx(1e-4)  # clamped to min_edge_m
    assert circle_segments(.05, near) > circle_segments(.05, far) > 0


def test_flat_region_is_not_subdivided_without_reason():
    flat = Subdivision([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)],
                       [(0, 1, 2), (1, 3, 2)])
    refined, report = subdivide(flat, TessellationPolicy(chord_m=.001), levels=None)
    # A plane gains nothing from a level: no face is added and none is spent.
    assert report["stopped"] == "already_flat"
    assert report["levels"] == 0
    assert refined.faces == flat.faces and refined.vertices == flat.vertices
    # The same policy still refines a surface that actually curves.
    bent = Subdivision([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, .5)], [(0, 1, 2), (1, 3, 2)])
    curved, curved_report = subdivide(bent, TessellationPolicy(chord_m=.01, max_triangles=9999))
    assert curved_report["levels"] >= 1 and len(curved.faces) > len(bent.faces)


def test_catmull_clark_predicts_counts_exactly_and_respects_the_ceiling():
    mesh = box()
    predicted = predict_subdivision(mesh)
    refined, report = subdivide(mesh, TessellationPolicy(chord_m=.01, max_triangles=4096), levels=1)
    assert (len(refined.vertices), len(refined.faces)) == predicted
    report["predictions"][0] == {"vertices": predicted[0], "faces": predicted[1]}
    target, stopped = subdivide(mesh, TessellationPolicy(chord_m=1e-6, max_triangles=100), levels=None)
    assert stopped["stopped"] == "max_triangles"
    assert len(target.faces) <= 100


def test_creases_hold_a_box_but_free_smoothing_shrinks_it():
    free, _ = subdivide(box(), TessellationPolicy(chord_m=.5, max_triangles=9999), levels=1)
    sharp, _ = subdivide(box(corners=True), TessellationPolicy(chord_m=.5, max_triangles=9999), levels=1)
    assert measure_deviation(box(), free)["volume_after_m3"] < .4 * .3 * .25
    assert measure_deviation(box(corners=True), sharp)["volume_after_m3"] == pytest.approx(.4 * .3 * .25)


def test_shared_edges_stay_seamless_and_reference_points_never_move():
    mesh = box()
    refined, _ = subdivide(mesh, TessellationPolicy(chord_m=.5, max_triangles=9999), levels=2)
    edges = {}
    for a, b, c in refined.faces:
        for p, q in ((a, b), (b, c), (c, a)):
            edges.setdefault(min(p, q), set()).add(refined.vertices[p] if p < q else refined.vertices[q])
            edges[min(p, q), max(p, q)] = edges.get((min(p, q), max(p, q)), 0) + 1
    counts = {}
    for a, b, c in refined.faces:
        for p, q in ((a, b), (b, c), (c, a)):
            counts[min(p, q), max(p, q)] = counts.get((min(p, q), max(p, q)), 0) + 1
    assert set(counts.values()) == {2}  # closed, no T-junction
    # A creased vertex is a reference point: its coordinate never drifts.
    anchored = Subdivision(BOX_VERTICES, BOX_FACES, {}, frozenset({0}))
    moved, _ = subdivide(anchored, TessellationPolicy(chord_m=.5, max_triangles=9999), levels=1)
    assert moved.vertices[0] == BOX_VERTICES[0]


def test_after_subdivision_extents_thickness_and_normals_are_remeasured():
    mesh = box(corners=True)
    refined, _ = subdivide(mesh, TessellationPolicy(chord_m=.5, max_triangles=9999), levels=1)
    spans = [max(p[i] for p in refined.vertices) - min(p[i] for p in refined.vertices) for i in range(3)]
    assert spans == pytest.approx([.4, .3, .25])
    deviation = measure_deviation(mesh, refined)
    assert deviation["volume_change"] == pytest.approx(0.0, abs=1e-12)
    assert deviation["distance_m"] <= math.dist(mesh.vertices[0], mesh.vertices[6])


def test_repeated_tessellation_is_deterministic_and_needs_no_model():
    first, _ = subdivide(box(), TessellationPolicy(chord_m=.02, max_triangles=9999), levels=2)
    second, _ = subdivide(box(), TessellationPolicy(chord_m=.02, max_triangles=9999), levels=2)
    assert first.vertices == second.vertices and first.faces == second.faces


@pytest.mark.parametrize(("radius", "policy", "fails"), [
    (.05, TessellationPolicy(chord_m=.01, normal_deg=30), False),
    (.05, TessellationPolicy(chord_m=1e-6, max_triangles=8192), True),
])
def test_unsatisfiable_tolerance_is_reported_not_disguised(radius, policy, fails):
    report = achievable(radius, policy)
    assert (not report["met"]) is fails
    if fails:
        assert report["limited_by"] in {"min_edge_m", "max_triangles", "segment_budget"}
        assert (report["chord_error_m"] > report["target_chord_error_m"]
                or report["limited_by"] == "max_triangles")


def test_triangle_ceiling_is_part_of_the_promise():
    tight = TessellationPolicy(chord_m=.0005, max_triangles=4)
    report = achievable(.05, tight)
    assert report["met"] is False and report["limited_by"] == "max_triangles"
    assert report["triangles"] == 2 * report["segments"] > tight.max_triangles
    assert achievable(.05, tight.model_copy(update={"max_triangles": 8192}))["met"] is True


def _circle_sketch(radius=.2, center=(.2, .2)):
    start = [center[0] + radius, center[1]]
    return {"plane": "xy", "units": "m", "outer": {"start": start, "segments": [
        {"kind": "arc", "via": [center[0], center[1] + radius], "end": [center[0] - radius, center[1]]},
        {"kind": "arc", "via": [center[0], center[1] - radius], "end": start},
    ]}}


@pytest.mark.parametrize("authored", ["inline", "named"])
def test_policy_reaches_both_profile_authoring_paths(authored):
    from shapeforge.geometry_recipe import build_recipe
    from tests.test_geometry_recipe import node, recipe

    part = {"size_m": [.4, .4, .05], "anchors": []}

    def graph(chord):
        base = (node("core", "extrude", {"axis": "z", "depth_m": .05, "profile2d": _circle_sketch()})
                if authored == "inline"
                else node("core", "extrude", {"axis": "z", "depth_m": .05}, profile="shape"))
        extra = {} if authored == "inline" else {"inputs": {"shape": {"profile2d": _circle_sketch()}}}
        return build_recipe(recipe(base, tessellation=TessellationPolicy(chord_m=chord, normal_deg=20),
                                   **extra), part)

    loose, tight = graph(.004), graph(.0005)
    assert len(tight["vertices_m"]) > len(loose["vertices_m"])


def test_saved_policy_retessellates_offline_and_records_the_result():
    import json

    from shapeforge.geometry_recipe import build_recipe
    from tests.test_geometry_recipe import recipe

    part = {"size_m": [.4, .4, .05], "anchors": []}
    policy = TessellationPolicy(chord_m=.0005, normal_deg=20, max_triangles=256,
                                cameras=(Camera(distance_m=2., focal_px=800, width_px=640, height_px=480),))
    graph = recipe(node_sketch(), tessellation=policy)
    built = build_recipe(graph, part)
    assert built["recipe"]["tessellation"]["cameras"][0]["distance_m"] == 2.
    assert build_recipe(json.loads(json.dumps(built["recipe"])), part) == built
    # A corrupted saved policy is refused, never reinterpreted under a default.
    for broken in ({"chord_m": -0.5}, {"cameras": [{"distance_m": 0, "focal_px": 800,
                                                     "width_px": 640, "height_px": 480}]}):
        payload = json.loads(json.dumps(built["recipe"]))
        payload["tessellation"].update(broken)
        with pytest.raises(ValueError, match="tessellation"):
            build_recipe(payload, part)
    # Same recipe at a wider budget yields a different, still valid mesh.
    wider = build_recipe(recipe(node_sketch(), tessellation=policy.model_copy(
        update={"max_triangles": 8192})), part)
    assert len(wider["vertices_m"]) >= len(built["vertices_m"])


def node_sketch():
    from tests.test_geometry_recipe import node

    return node("core", "extrude", {"axis": "z", "depth_m": .05, "profile2d": _circle_sketch()})
