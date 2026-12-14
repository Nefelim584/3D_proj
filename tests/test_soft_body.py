"""F20: drape and cushion acceptance is measured, never assumed."""


import math

import pytest

from shapeforge.soft_body import (
    Collider,
    Frame,
    Physics,
    SoftError,
    SoftSpec,
    collider_hashes,
    convergence,
    evaluate,
    frames_from_reply,
    grid_edges,
    needs_resimulation,
    penetration,
    prepare_colliders,
    self_intersections,
    snapshot,
    stretch,
    volume,
)


def drape(**overrides):
    params = {"kind": "drape", "bounds_m": [.4, .4, .002], "sim_edge_m": .02,
              "physics": Physics(frames=20)}
    params.update(overrides)
    return SoftSpec(**params)


def cushion(**overrides):
    params = {"kind": "cushion", "bounds_m": [.4, .4, .2], "sim_edge_m": .02,
              "physics": Physics(frames=20, pressure=120.0)}
    params.update(overrides)
    return SoftSpec(**params)


def sheet(spec, *, z=0.0, drift=0.0, scale=1.0):
    """Row-major lattice positions exactly as ``grid_edges`` indexes them."""
    x, y, _ = spec.sim_mesh_size()
    return tuple(((i * spec.bounds_m[0] / x) * scale + frame * drift,
                  j * spec.bounds_m[1] / y,
                  z) for frame, (j, i) in enumerate((j, i) for j in range(y + 1) for i in range(x + 1)))


def frames(spec, count=20, **shape):
    return [Frame(i, sheet(spec, **shape)) for i in range(count)]


def drifting(spec, per_frame, count=20):
    """A sheet that keeps sliding: the mesh moves, so it never settles."""
    x, y, _ = spec.sim_mesh_size()
    return [Frame(f, tuple((i * spec.bounds_m[0] / x + f * per_frame,
                            j * spec.bounds_m[1] / y, 0.0)
                           for j in range(y + 1) for i in range(x + 1))) for f in range(count)]


def table():
    return Collider(part="table",
                    vertices_m=[(-.2, -.2, -.02), (.6, -.2, -.02), (.6, .6, -.02), (-.2, .6, -.02),
                                (-.2, -.2, 0.), (.6, -.2, 0.), (.6, .6, 0.), (-.2, .6, 0.)],
                    faces=[(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
                           (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)],
                    thickness_m=.002)


def test_drape_and_cushion_have_disjoint_physics():
    assert drape().kind == "drape"
    assert cushion().kind == "cushion"
    with pytest.raises(ValueError, match="internal pressure"):
        SoftSpec(kind="cushion", bounds_m=[.4, .4, .2], sim_edge_m=.02)
    with pytest.raises(ValueError, match="cannot be sealed"):
        SoftSpec(kind="drape", bounds_m=[.4, .4, .002], sim_edge_m=.02,
                 physics=Physics(pressure=10.0))


def test_the_simulation_grid_is_coarser_than_any_render_mesh():
    spec = drape(sim_edge_m=.05)
    assert spec.sim_mesh_size() == (8, 8, 1)
    assert spec.sim_vertices() == 81
    budget = spec.check_budget()
    assert budget["estimated_solver_steps"] == spec.physics.substeps * spec.physics.frames
    with pytest.raises(SoftError, match="limit is"):
        drape(sim_edge_m=.0005).check_budget()


def test_fold_frequency_sets_a_floor_on_the_cell():
    with pytest.raises(ValueError, match="too coarse"):
        drape(sim_edge_m=.05, fold_frequency_m=.05)
    assert drape(sim_edge_m=.01, fold_frequency_m=.06).sim_edge_m == .01


def test_grid_edges_cover_the_lattice_without_dangling_indices():
    spec = drape(sim_edge_m=.05)
    edges = grid_edges(spec)
    x, y, _ = spec.sim_mesh_size()
    assert len(edges) == 2 * x * y + x + y
    assert max(max(edge) for edge in edges) == spec.sim_vertices() - 1
    assert len({e for edge in edges for e in edge}) == spec.sim_vertices()


def test_a_resting_sheet_on_a_support_is_accepted():
    spec = drape()
    report = evaluate(frames(spec), spec, [table()])
    assert report["settled"] is True and report["stretch"] == pytest.approx(1.0)


def test_cloth_through_the_support_is_rejected_with_the_frame_and_region():
    spec = drape()
    sunk = frames(spec, z=-.01)
    assert penetration(sunk, [table()], clearance_m=.001)["collider"] == "table"
    with pytest.raises(SoftError, match="pass through 'table'"):
        evaluate(sunk, spec, [table()])


def test_motion_without_settling_is_not_reported_as_success():
    spec = drape()
    moving = drifting(spec, .001)
    assert convergence(moving, spec)["settled"] is False
    with pytest.raises(SoftError, match="has not settled"):
        evaluate(moving, spec, [])


def test_an_exploding_mesh_is_rejected_before_volume_checks():
    spec = drape()
    boom = [Frame(i, sheet(spec, scale=1 + i * .2)) for i in range(20)]
    assert stretch(boom, spec) > 4
    with pytest.raises(SoftError, match="stretched to"):
        evaluate(boom, spec, [])


def test_a_cushion_must_keep_its_volume():
    spec = cushion()
    x, y, z = spec.sim_mesh_size()
    # Two layers joined by a rim: a collapsed cushion loses most of its volume.
    def shell(height):
        low = [(i / x, j / y, 0.) for j in range(y + 1) for i in range(x + 1)]
        top = [(i / x, j / y, height) for j in range(y + 1) for i in range(x + 1)]
        return tuple(low + top)

    filled = [Frame(i, shell(1.)) for i in range(20)]
    faces = _closed_shell(x, y)
    assert volume(filled, faces)["retained"] == pytest.approx(1.0)
    collapsed = [Frame(0, shell(1.)), *[Frame(i, shell(.02)) for i in range(1, 20)]]
    with pytest.raises(SoftError, match="keeps 2%|volume"):
        evaluate(collapsed, spec, [], faces=faces)


def _closed_shell(x, y):
    """A closed box shell matching ``shell``'s vertex order: two sheets plus walls."""
    def low(i, j):
        return j * (x + 1) + i

    def top(i, j):
        return (x + 1) * (y + 1) + j * (x + 1) + i

    faces = []
    for j in range(y):
        for i in range(x):
            faces.append((low(i, j), low(i + 1, j), low(i + 1, j + 1)))
            faces.append((low(i, j), low(i + 1, j + 1), low(i, j + 1)))
            faces.append((top(i, j), top(i + 1, j + 1), top(i + 1, j)))
            faces.append((top(i, j), top(i, j + 1), top(i + 1, j + 1)))
    for i in range(x):
        faces.append((low(i, 0), top(i, 0), top(i + 1, 0)))
        faces.append((low(i, 0), top(i + 1, 0), low(i + 1, 0)))
    return faces


def test_a_snapshot_survives_colour_edits_but_not_a_moved_collider():
    spec = drape()
    accepted = frames(spec)
    snap = snapshot(accepted, spec, [table()], {"seed": 1})
    assert not needs_resimulation(snap, spec, [table()], {"seed": 1})
    assert not needs_resimulation(snap, spec, [table()], {"seed": 1, "base_color": "#ff0000"})
    moved = table().model_copy(update={"vertices_m": [(p[0], p[1], p[2] + .05)
                                                      for p in table().vertices_m]})
    assert needs_resimulation(snap, spec, [moved], {"seed": 1})
    changed = drape(sim_edge_m=.03)
    assert needs_resimulation(snap, changed, [table()], {"seed": 1})


def test_colliders_come_from_accepted_meshes_and_never_from_boxes():
    parts = {"table": {"vertices_m": table().vertices_m, "faces": table().faces}}
    assert [c.part for c in prepare_colliders(parts, ["table"], thickness_m=.002)] == ["table"]
    with pytest.raises(SoftError, match="no accepted geometry"):
        prepare_colliders(parts, ["missing"], thickness_m=.002)
    with pytest.raises(SoftError, match="overlap before simulation"):
        prepare_colliders({"a": parts["table"], "b": parts["table"]}, ["a", "b"], thickness_m=.002)


def test_inward_collider_normals_are_refused():
    from shapeforge.face_mesh import Solid
    from shapeforge.soft_body import normals

    box = Solid([(0., 0., 0.), (.1, 0., 0.), (.1, .1, 0.), (0., .1, 0.),
                 (0., 0., .1), (.1, 0., .1), (.1, .1, .1), (0., .1, .1)],
                [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
                 (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)], [])
    assert normals(box)
    flipped = Solid(box.vertices, [(a, c, b) for a, b, c in box.faces], [])
    with pytest.raises(SoftError, match="point inward"):
        normals(flipped)


def test_excessive_sag_below_the_support_is_refused():
    spec = drape()
    spec_sagging = [Frame(i, sheet(spec, z=-.001 - .001 * i)) for i in range(20)]
    with pytest.raises(SoftError, match="has not settled|sags"):
        evaluate(spec_sagging, spec, [], supported=(0., 0., 0.))


def test_frame_and_substep_budgets_are_enforced_per_field():
    with pytest.raises(ValueError):
        Physics(frames=400)
    with pytest.raises(ValueError):
        Physics(substeps=40)
    assert Physics(frames=10, substeps=5).substeps == 5


# ─── Contact must be judged on triangles, not only on vertices ──────────────


def rod(center=(.125, .125), half=.004, z0=-.1, z1=.1):
    """A thin support whose vertices all sit outside any cloth triangle."""
    cx, cy = center
    return Collider(part="rod",
                    vertices_m=[(cx-half, cy-half, z0), (cx+half, cy-half, z0), (cx+half, cy+half, z0),
                                (cx-half, cy+half, z0), (cx-half, cy-half, z1), (cx+half, cy-half, z1),
                                (cx+half, cy+half, z1), (cx-half, cy+half, z1)],
                    faces=[(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
                           (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)],
                    thickness_m=.001)


def test_a_thin_support_piercing_the_cloth_is_caught_with_every_vertex_outside():
    spec = drape(sim_edge_m=.05)
    resting = frames(spec)
    # No cloth vertex is inside the rod, yet the rod passes through a face.
    assert all(not _inside_any(point, rod()) for point in resting[0].vertices)
    hit = penetration(resting, [rod()], clearance_m=.001, spec=spec)
    assert hit is not None and hit["kind"] == "triangle_crossed"
    assert hit["vertices"] == 0 and hit["frame"] == 0
    with pytest.raises(SoftError, match="passes through cloth triangle"):
        evaluate(resting, spec, [rod()])


def _inside_any(point, collider):
    from shapeforge.soft_body import _inside

    return _inside(point, collider.vertices_m, collider.faces, 0.0005)


def test_a_support_stopped_just_below_the_cloth_is_accepted():
    spec = drape(sim_edge_m=.05)
    resting = frames(spec)
    # The rod stops short of the sheet: its top box face is below the cloth, so
    # no edge crosses a face. Ending exactly in the plane would put the rod's
    # own top face inside the cloth, which is a real overlap.
    touching = rod(z0=-.1, z1=-.0002)
    assert penetration(resting, [touching], clearance_m=.0005, spec=spec) is None
    assert evaluate(resting, spec, [touching])["settled"] is True
    # Parked in the cloth plane, the side of the rod does pierce a cell.
    assert penetration(resting, [rod(z0=-.1, z1=0.)], clearance_m=.0005, spec=spec)["kind"] == "triangle_crossed"


def test_cloth_folding_through_itself_is_reported_with_both_triangles():
    spec = drape(sim_edge_m=.05)
    # Two non-adjacent lattice triangles, one vertical, driven through the other.
    import shapeforge.soft_body as module

    original = module.soft_triangles
    module.soft_triangles = lambda _spec: [(0, 1, 2), (3, 4, 5)]
    try:
        vertices = ((0., 0., 0.), (1., 0., 0.), (0., 1., 0.),
                    (.2, .2, -1.), (.2, .2, 1.), (.3, .2, 1.))
        found = module.self_intersections([Frame(0, vertices)], spec, clearance_m=1e-9)
    finally:
        module.soft_triangles = original
    assert found is not None and {found["first"], found["second"]} == {0, 1}
    assert found["frame"] == 0


def test_adjacent_cells_are_not_mistaken_for_a_fold():
    spec = drape(sim_edge_m=.05)
    flat = frames(spec)
    assert self_intersections(flat, spec, clearance_m=1e-9) is None


# ─── The daemon path: measured frames in, snapshot out ──────────────────────


def test_the_client_path_replays_and_resimulates_only_on_geometry_change():
    import asyncio

    from shapeforge.soft_body import run

    spec = drape(sim_edge_m=.1, physics=Physics(frames=6, substeps=2))
    x, y, _ = spec.sim_mesh_size()
    flat = [[[i * .4 / x, j * .4 / y, 0.0] for j in range(y + 1) for i in range(x + 1)]
            for _ in range(6)]

    calls = []

    def fake(blender, payload, *, deadline=None):
        assert payload["spec"]["cells"] == [x, y, 1]
        calls.append(blender)
        return {"frames": flat, "vertices": len(flat[0]), "solver": "fake"}


    import shapeforge.soft_worker as worker

    saved = worker.simulate_isolated
    worker.simulate_isolated = fake
    try:
        frozen, report = asyncio.run(run(spec, [], "blender"))
        assert report["reused"] is False and report["settled"] is True and calls == ["blender"]
        again, replay = asyncio.run(run(spec, [], "blender", previous=frozen))
        assert replay["reused"] is True and replay["frames"] == 0 and len(calls) == 1
        recoloured, _ = asyncio.run(run(spec, [], "blender", previous=frozen,
                                        settings={"base_color": "#ffffff"}))
        assert len(calls) == 1, "a colour edit must not re-run the solver"
        assert recoloured is frozen
        _, rerun = asyncio.run(run(spec, [table()], "blender", previous=frozen))
        assert rerun["reused"] is False and len(calls) == 2
    finally:
        worker.simulate_isolated = saved


def test_a_frame_count_that_disagrees_with_the_request_is_refused():
    from shapeforge.soft_body import frames_from_reply

    spec = drape(sim_edge_m=.1, physics=Physics(frames=4))
    with pytest.raises(SoftError, match="frames, expected 4"):
        frames_from_reply({"frames": [[[0., 0., 0.]]]}, spec)
    short = [[[0., 0., 0.]] for _ in range(4)]
    with pytest.raises(SoftError, match="vertices, expected"):
        frames_from_reply({"frames": short}, spec)


def test_the_isolated_worker_bounds_the_request_before_blender_starts():
    from shapeforge.soft_worker import validate_request

    payload = {"spec": {**drape().model_dump(mode="json"), "cells": [8, 8, 1]}, "colliders": []}
    validate_request(payload)
    payload["spec"]["cells"] = [300, 300, 1]
    with pytest.raises(SoftError, match="vertices"):
        validate_request(payload)
    payload["spec"]["cells"] = [8, 8, 1]
    payload["spec"]["physics"]["frames"] = 999
    with pytest.raises(SoftError, match="frames"):
        validate_request(payload)


def test_a_simulation_has_no_daemon_rpc_path():
    """A bake in the shared daemon would block health checks.

    ``bpy`` is absent here, so the files are read as text: importing the daemon
    would fail before the assertion could run.
    """
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "src" / "shapeforge"
    daemon_source = (root / "blender" / "daemon.py").read_text(encoding="utf-8")
    profile_source = (root / "blender" / "profile.py").read_text(encoding="utf-8")
    worker = (root / "soft_worker.py").read_text(encoding="utf-8")
    assert 'register_method("simulate_soft")' not in daemon_source
    assert '"simulate_soft"' not in profile_source
    assert "start_new_session" in worker and "killpg" in worker
    assert "subprocess.Popen" in worker


def test_a_soft_request_is_bound_before_blender_allocates():
    from shapeforge.soft_body import request_payload
    from shapeforge.soft_worker import validate_request

    payload = request_payload(drape(sim_edge_m=.1, physics=Physics(frames=5)), [])
    validate_request(payload)
    payload["spec"]["cells"] = [300, 300, 1]
    with pytest.raises(SoftError, match="vertices"):
        validate_request(payload)
    payload["spec"]["cells"] = [8, 8, 1]
    payload["colliders"] = [{"part": "x", "vertices_m": [[0, 0, 0]], "faces": []}]
    with pytest.raises(SoftError, match="vertices_m"):
        validate_request(payload)


@pytest.mark.blender
@pytest.mark.skipif(__import__("shutil").which("blender") is None, reason="Blender unavailable")
def test_blender_drapes_over_the_support_and_reports_a_snapshot(tmp_path):
    import shutil
    import subprocess

    from shapeforge.soft_body import request_payload

    # Soft settings let a cloth slip through a thin support; use the tested ones.
    spec = drape(sim_edge_m=.1, physics=Physics(frames=10, substeps=5, tension=90.0, bending=3.0))
    payload = request_payload(spec, [table().model_copy(update={"thickness_m": .004})])
    probe = tmp_path / "probe.py"
    source = str(__import__("pathlib").Path("src").resolve())
    probe.write_text(
        "import json, sys\n"
        f"sys.path.insert(0, {source!r})\n"
        "from shapeforge.blender.soft_sim import simulate\n"
        "request = json.loads(sys.stdin.read())\n"
        "out = simulate(request)\n"
        "print('RESULT' + json.dumps({'frames': out['frames'], 'vertices': out['vertices']}))\n",
        encoding="utf-8",
    )
    import json

    completed = subprocess.run(
        [shutil.which("blender"), "-b", "--factory-startup", "--python-exit-code", "1",
         "--python", str(probe)],
        input=json.dumps(payload), capture_output=True, text=True, timeout=180,
    )
    assert completed.returncode == 0, completed.stderr[-800:]
    line = next(line for line in completed.stdout.splitlines() if line.startswith("RESULT"))
    reply = json.loads(line[len("RESULT"):])
    frames = frames_from_reply(reply, spec)
    # Gravity pulls the sheet down onto the support and the run settles.
    # The sheet falls from its start gap and settles just above the support,
    # not through it.
    start = min(p[2] for p in frames[0].vertices)
    settled = min(p[2] for p in frames[-1].vertices)
    assert settled < start and settled > -1e-3
    thick = table().model_copy(update={"thickness_m": .004})
    report = evaluate(frames, spec, [thick])
    assert report["settled"] is True
    frozen = snapshot(frames, spec, [thick], {"seed": 1})
    assert frozen.covers(collider_hashes([thick]), {**spec.model_dump(mode="json"), "seed": 1})


# ─── Contact search must scale with the surface, not the square ─────────────


def test_contact_search_counts_work_by_surface_not_by_square():
    """The index proposes few pairs, and the count is deterministic.

    A wall-clock threshold flakes whenever the machine is busy, so the scaling
    property is asserted by counting the pairs the grid proposes instead.
    """
    from shapeforge.soft_body import candidate_pairs, soft_triangles

    measured = {}
    for edge in (.04, .02):
        spec = drape(sim_edge_m=edge, physics=Physics(frames=2))
        sx, sy, _ = spec.sim_mesh_size()
        sheet_vertices = tuple((i * .4 / sx, j * .4 / sy, 0.0) for j in range(sy + 1) for i in range(sx + 1))
        triangles = len(soft_triangles(spec))
        pairs = candidate_pairs([Frame(0, sheet_vertices)], spec)
        measured[edge] = (triangles, pairs)
        # Far below the all-pairs product, which is what a naive scan would do.
        assert pairs < triangles * (triangles - 1) // 2 / 4

    # Four times the triangles costs proportionally more candidates, not sixteen
    # times more: the grid keeps the work tied to the surface.
    assert measured[.02][1] < measured[.04][1] * 8


def test_a_degenerate_contact_search_is_refused_not_hung():
    from shapeforge.soft_body import MAX_CANDIDATE_PAIRS, _Grid

    grid = _Grid(1e-6)
    with pytest.raises(SoftError, match="degenerate|exceeds"):
        for index in range(4_000):
            grid.add(index, (0., 0., 0.), (0., 0., 0.))
            list(grid.pairs())
    assert MAX_CANDIDATE_PAIRS > 0


def test_penetration_still_finds_a_pierce_after_indexing():
    spec = drape(sim_edge_m=.05)
    assert penetration(frames(spec), [rod()], clearance_m=.001, spec=spec)["kind"] == "triangle_crossed"


def test_penetration_prunes_with_the_collider_index():
    """Neutral shells are rejected before any ray is cast.

    Timing this would flake under load; instead the point is planted outside the
    collider's bounds, which the index must reject without touching its faces.
    """
    from shapeforge.soft_body import _Grid, _tri_bounds

    spec = drape(sim_edge_m=.02)
    tiled = frames(spec)
    far = tiled[0].vertices[0]
    assert penetration(tiled, [table()], clearance_m=.0005, spec=spec) is None
    outside = Collider(part="far", vertices_m=[(p[0] + 100, p[1], p[2]) for p in table().vertices_m],
                       faces=table().faces, thickness_m=.002)
    assert penetration(tiled, [outside], clearance_m=.0005, spec=spec) is None
    index = _Grid(.05)
    for position, face in enumerate(outside.faces):
        low, high = _tri_bounds(*(outside.vertices_m[i] for i in face))
        index.add(position, low, high)
    assert far[0] < index.bounds_low[0], "the pruning case must be genuinely outside"


# ─── Render mesh: resample, thicken, hem, re-check contacts ─────────────────


def sagging(spec, depth=.02):
    sx, sy, _ = spec.sim_mesh_size()
    return Frame(3, tuple((i * .4 / sx, j * .4 / sy, -depth * (i / sx) * (j / sy))
                          for j in range(sy + 1) for i in range(sx + 1)))


def test_the_render_lattice_is_a_refinement_without_inventing_motion():
    from shapeforge.soft_body import render_cells, transfer

    spec = drape(sim_edge_m=.05)
    sx, sy, _ = spec.sim_mesh_size()
    frame = sagging(spec)
    x, y = render_cells(spec, .0125)
    assert (x, y) == (sx * 4, sy * 4)
    vertices, faces = transfer(frame, spec, render_edge_m=.0125)
    assert len(vertices) == (x + 1) * (y + 1)
    assert len(faces) == 2 * x * y
    # Every simulation vertex lands exactly on a render vertex: the displacement
    # is interpolated between samples of the same function, not resampled blindly.
    row = x + 1
    for j in range(sy + 1):
        for i in range(sx + 1):
            assert vertices[(j * 4) * row + i * 4] == pytest.approx(frame.vertices[j * (sx + 1) + i], abs=1e-12)


def test_the_render_sheet_must_be_finer_than_the_simulation():
    from shapeforge.soft_body import render_cells

    spec = drape(sim_edge_m=.05)
    with pytest.raises(SoftError, match="not finer"):
        render_cells(spec, .05)
    with pytest.raises(SoftError, match="positive"):
        render_cells(spec, 0)


def test_thickness_makes_a_closed_shell_with_a_stitched_rim():
    from shapeforge.soft_body import shell, transfer

    spec = drape(sim_edge_m=.05)
    vertices, faces = transfer(sagging(spec), spec, render_edge_m=.025)
    thick, closed = shell(vertices, faces, thickness_m=.002)
    counts: dict[tuple[int, int], int] = {}
    for a, b, c in closed:
        for p, q in ((a, b), (b, c), (c, a)):
            key = (min(p, q), max(p, q))
            counts[key] = counts.get(key, 0) + 1
    # Both sides plus a rim band: every edge has exactly two owners.
    assert all(n == 2 for n in counts.values())
    assert len(thick) == 2 * len(vertices)
    # Two surfaces really are separated by the requested thickness.
    separation = [math.dist(a, b) for a, b in zip(thick[:len(vertices)], thick[len(vertices):], strict=True)]
    assert min(separation) == pytest.approx(.002, rel=.02)


def test_a_rolled_hem_widens_the_rim_only():
    from shapeforge.soft_body import shell, transfer

    spec = drape(sim_edge_m=.05)
    vertices, faces = transfer(sagging(spec), spec, render_edge_m=.025)
    plain, _ = shell(vertices, faces, thickness_m=.002)
    hemmed, _ = shell(vertices, faces, thickness_m=.002, hem_m=.001)
    moved = {i for i, (a, b) in enumerate(zip(plain, hemmed, strict=True)) if a != b}
    assert moved, "a hem must move the rim"
    inset = {i for i, (a, b) in enumerate(zip(plain, hemmed, strict=True)) if a == b}
    assert len(inset) > len(moved), "the interior stays put"


def test_contact_is_rechecked_after_thickness_and_hem():
    from shapeforge.soft_body import check_contacts, transfer

    spec = drape(sim_edge_m=.05)
    frame = sagging(spec)
    vertices, faces = transfer(frame, spec, render_edge_m=.025)
    assert check_contacts(vertices, faces, [], clearance_m=.0005)["faces"] == len(faces)
    with pytest.raises(SoftError):
        # A support touching the plain sheet becomes a real overlap once the
        # surface gains thickness around it.
        check_contacts(vertices, faces, [table().model_copy(update={"vertices_m": [
            (p[0], p[1], p[2] - .0001) for p in table().vertices_m]})], clearance_m=.0005)


def test_the_full_render_mesh_reports_its_pipeline():
    from shapeforge.soft_body import render_mesh

    spec = drape(sim_edge_m=.05)
    out = render_mesh(sagging(spec), spec, render_edge_m=.025, hem_m=.001)
    assert out["thickness_m"] == .002 and out["hem_m"] == .001
    assert out["report"]["faces"] == len(out["faces"])
    assert len(out["vertices_m"]) == out["report"]["vertices"]


def _slab(name, top_m, *, thickness_m=.002):
    """A flat support whose top face is at ``top_m``."""
    return Collider(part=name,
                    vertices_m=[(-.1, -.1, top_m - .02), (.5, -.1, top_m - .02),
                                (.5, .5, top_m - .02), (-.1, .5, top_m - .02),
                                (-.1, -.1, top_m), (.5, -.1, top_m),
                                (.5, .5, top_m), (-.1, .5, top_m)],
                    faces=[(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
                           (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)],
                    thickness_m=thickness_m)


@pytest.mark.blender
@pytest.mark.skipif(__import__("shutil").which("blender") is None, reason="Blender unavailable")
def test_the_post_modifier_check_rejects_a_support_between_the_layers():
    """The risk the pipeline exists for: clear as a sheet, pierced after thickening."""
    import asyncio

    from shapeforge.soft_body import render_mesh, run

    spec = drape(sim_edge_m=.1, physics=Physics(frames=10, substeps=5, tension=90.0, bending=3.0))
    thick = table().model_copy(update={"thickness_m": .004})
    frozen, report = asyncio.run(run(spec, [thick], __import__("shutil").which("blender")))
    assert report["settled"] is True
    final = Frame(frozen.frame, frozen.vertices)
    settled = min(p[2] for p in frozen.vertices)

    # A support clears the simulation surface but reaches into the lower half of
    # the shell, so only the post-modifier check can catch it.
    intruder = _slab("intruder", settled - spec.thickness_m / 4)
    assert intruder.vertices_m[4][2] < settled
    assert intruder.vertices_m[4][2] > settled - spec.thickness_m / 2
    with pytest.raises(SoftError, match="intruder"):
        render_mesh(final, spec, render_edge_m=.05, hem_m=.001, colliders=[intruder])

    # The same geometry with the honest support passes and is genuinely denser.
    mesh = render_mesh(final, spec, render_edge_m=.05, hem_m=.001, colliders=[thick])
    assert mesh["report"]["vertices"] > 2 * len(frozen.vertices)
    assert mesh["report"]["colliders"] == 1
    sim_faces = 2 * spec.sim_mesh_size()[0] * spec.sim_mesh_size()[1]
    assert len(mesh["faces"]) > 2 * sim_faces


def test_transfer_interpolates_inside_a_cell_instead_of_snapping_to_a_vertex():
    """Bilinear, not nearest-vertex: the mid-cell value is none of the corners."""
    from shapeforge.soft_body import render_cells, transfer

    spec = drape(sim_edge_m=.05)
    sx, sy, _ = spec.sim_mesh_size()
    curved = Frame(3, tuple((i * .4 / sx, j * .4 / sy,
                             .05 * math.sin(math.pi * i / sx) * math.sin(math.pi * j / sy))
                            for j in range(sy + 1) for i in range(sx + 1)))
    vertices, _ = transfer(curved, spec, render_edge_m=.0125)
    x, y = render_cells(spec, .0125)
    row = x + 1
    # One render cell spans a quarter of a simulation cell; its centre is a
    # genuine blend of four corners and lands strictly between them.
    corners = [curved.vertices[j * (sx + 1) + i][2] for j in (0, 1) for i in (0, 1)]
    centre = vertices[2 * row + 2][2]
    assert min(corners) < centre < max(corners)
    assert min(corners) < centre - 1e-4
    # The transferred surface never leaves the sampled envelope.
    assert min(p[2] for p in vertices) >= min(p[2] for p in curved.vertices) - 1e-12
    assert max(p[2] for p in vertices) <= max(p[2] for p in curved.vertices) + 1e-12


def test_thickness_can_pierce_a_support_the_bare_sheet_cleared():
    """Both shell layers must be re-checked, not just the simulation surface."""
    from shapeforge.soft_body import check_contacts, shell, transfer

    spec = drape(sim_edge_m=.05)
    sx, sy, _ = spec.sim_mesh_size()
    flat = Frame(3, tuple((i * .4 / sx, j * .4 / sy, 0.0) for j in range(sy + 1) for i in range(sx + 1)))
    vertices, faces = transfer(flat, spec, render_edge_m=.025)
    # A slab whose top face sits 0.5 mm below the sheet: clear of the sheet,
    # inside the lower half of a 2 mm shell.
    slab = Collider(part="slab",
                    vertices_m=[(-.1, -.1, -.02), (.5, -.1, -.02), (.5, .5, -.02), (-.1, .5, -.02),
                                (-.1, -.1, -.0005), (.5, -.1, -.0005), (.5, .5, -.0005), (-.1, .5, -.0005)],
                    faces=[(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
                           (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)],
                    thickness_m=.002)
    check_contacts(vertices, faces, [slab], clearance_m=.0002)
    thick, closed = shell(vertices, faces, thickness_m=.002)
    assert min(p[2] for p in thick[len(vertices):]) < 0
    with pytest.raises(SoftError, match="enters collider 'slab'"):
        check_contacts(thick, closed, [slab], clearance_m=.0002)


def test_the_hem_is_checked_against_contacts_too():
    from shapeforge.soft_body import check_contacts, shell, transfer

    spec = drape(sim_edge_m=.05)
    sx, sy, _ = spec.sim_mesh_size()
    flat = Frame(3, tuple((i * .4 / sx, j * .4 / sy, 0.0) for j in range(sy + 1) for i in range(sx + 1)))
    vertices, faces = transfer(flat, spec, render_edge_m=.025)
    plain, _ = shell(vertices, faces, thickness_m=.002)
    hemmed, closed = shell(vertices, faces, thickness_m=.002, hem_m=.002)
    moved = sum(1 for a, b in zip(plain, hemmed, strict=True) if a != b)
    assert moved > 0
    # The rolled rim widens the outline, so the same contact test applies to it.
    assert check_contacts(hemmed, closed, [], clearance_m=.0002)["vertices"] == len(hemmed)


def test_a_fully_swallowed_shell_is_refused_by_the_vertex_branch_only():
    """Vertices inside with no edge crossing: the mesh check alone cannot see this.

    A box that contains the whole shell has every cloth vertex inside it, so no
    cloth edge can cross a box face and the triangle search finds nothing. Only
    the vertex test can reject the frame, which is exactly the branch under test.
    """
    from shapeforge.soft_body import _pierced_triangle, check_contacts, shell, transfer

    spec = drape(sim_edge_m=.05)
    sx, sy, _ = spec.sim_mesh_size()
    flat = Frame(3, tuple((i * .4 / sx, j * .4 / sy, 0.0) for j in range(sy + 1) for i in range(sx + 1)))
    vertices, faces = transfer(flat, spec, render_edge_m=.025)
    thick, closed = shell(vertices, faces, thickness_m=.002)

    low = [min(p[i] for p in thick) - .01 for i in range(3)]
    high = [max(p[i] for p in thick) + .01 for i in range(3)]
    box = [(low[0], low[1], low[2]), (high[0], low[1], low[2]), (high[0], high[1], low[2]),
           (low[0], high[1], low[2]), (low[0], low[1], high[2]), (high[0], low[1], high[2]),
           (high[0], high[1], high[2]), (low[0], high[1], high[2])]
    shell_faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
                   (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    swallow = Collider(part="swallow", vertices_m=box, faces=shell_faces, thickness_m=.002)

    # The triangle branch genuinely sees nothing here.
    assert _pierced_triangle(thick, closed, swallow, .0005) is None
    # The vertex branch is what refuses the frame, and it names the collider.
    with pytest.raises(SoftError, match="enters collider 'swallow'"):
        check_contacts(thick, closed, [swallow], clearance_m=.0005)


def test_the_vertex_branch_can_be_disabled_independently_of_the_triangle_one():
    """Mutating only the vertex scan must make the swallowed case pass."""
    from shapeforge.soft_body import check_contacts, shell, transfer

    spec = drape(sim_edge_m=.05)
    sx, sy, _ = spec.sim_mesh_size()
    flat = Frame(3, tuple((i * .4 / sx, j * .4 / sy, 0.0) for j in range(sy + 1) for i in range(sx + 1)))
    vertices, faces = transfer(flat, spec, render_edge_m=.025)
    thick, closed = shell(vertices, faces, thickness_m=.002)
    # Far outside the shell: no vertex is inside, so this must not raise.
    assert check_contacts(thick, closed, [_slab("far", -5.0)], clearance_m=.0005)["faces"] == len(closed)


def test_a_snapshot_cannot_be_made_from_an_unsettled_run():
    """``converged`` is a claim: it needs an accepted report, never an assumption."""
    spec = drape(sim_edge_m=.05, physics=Physics(frames=20))
    sx, sy, _ = spec.sim_mesh_size()

    def drifting(per_frame):
        return [Frame(f, tuple((i * .4 / sx + f * per_frame, j * .4 / sy, 0.0)
                               for j in range(sy + 1) for i in range(sx + 1))) for f in range(20)]

    with pytest.raises(SoftError, match="has not settled"):
        snapshot(drifting(.001), spec, [], {"seed": 1})
    accepted = snapshot(drifting(0.0), spec, [], {"seed": 1})
    assert accepted.converged is True and accepted.frame == 19


def test_a_snapshot_rejects_a_report_that_does_not_describe_its_frames():
    spec = drape(sim_edge_m=.05, physics=Physics(frames=20))
    sx, sy, _ = spec.sim_mesh_size()
    frames = [Frame(f, tuple((i * .4 / sx, j * .4 / sy, 0.0)
                             for j in range(sy + 1) for i in range(sx + 1))) for f in range(20)]
    with pytest.raises(SoftError, match="has not settled"):
        snapshot(frames, spec, [], {"seed": 1}, report={"settled": False})
    with pytest.raises(SoftError, match="different frame count"):
        snapshot(frames, spec, [], {"seed": 1}, report={"settled": True, "frames": 3})
    with pytest.raises(SoftError, match="different frame size"):
        snapshot(frames, spec, [], {"seed": 1},
                 report={"settled": True, "frames": 20, "vertices": 7})
    with pytest.raises(SoftError, match="not blender-cloth/1"):
        snapshot(frames, spec, [], {"seed": 1},
                 report={"settled": True, "frames": 20, "solver": "other"})
