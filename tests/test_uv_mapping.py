"""F21 unit, contract, budget and offline-rebuild tests for surface coordinates and UV mapping."""

from __future__ import annotations

import io
import math
from pathlib import Path

import pytest
from PIL import Image

from shapeforge.assembly_export import AssemblySceneError, parse_scene_document
from shapeforge.assembly_scene_file import pack_scene, unpack_scene
from shapeforge.face_mesh import Solid
from shapeforge.part_materials import (
    COORD_SOURCES,
    MaterialCoordinates,
    PartMaterialError,
    parse_material_coordinates,
    parse_part_material,
)
from shapeforge.path3d import Path3D, PathNode
from shapeforge.quality_profile import MAX_UV_ISLANDS, resolve_profile, use_profile
from shapeforge.sculpt_mesh import remesh
from shapeforge.section_mesh import Sweep, build_sections, plan_sweep
from shapeforge.turned_profile import execute_turn, plan_turn
from shapeforge.uv_mapping import (
    ATLAS_SIDES,
    SeamSelector,
    UVError,
    UVIsland,
    build_part_uvs,
    compute_corner_tangents,
    compute_padding_px,
    compute_vertex_tangents,
    estimate_visible_share,
    generate_checker_png,
    measure_uv_quality,
    pack_islands,
    plan_atlas_size,
    plan_seams,
    plan_udim_to_glb,
    require_final_uv,
    save_checker_texture,
    save_uv_layout_png,
    topology_digest,
    transfer_uvs,
    unwrap_complex_solid,
    unwrap_panel,
    unwrap_sweep,
)
from tests.test_assembly_compose import _document


def _box_mesh(
    sx: float, sy: float, sz: float,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]], list[str]]:
    verts = [
        (0.0, 0.0, 0.0), (sx, 0.0, 0.0), (sx, sy, 0.0), (0.0, sy, 0.0),
        (0.0, 0.0, sz), (sx, 0.0, sz), (sx, sy, sz), (0.0, sy, sz),
    ]
    faces = [
        (0, 3, 2), (0, 2, 1),  # cap:start (-Z)
        (4, 5, 6), (4, 6, 7),  # cap:end (+Z)
        (0, 1, 5), (0, 5, 4),  # wall:front (-Y)
        (1, 2, 6), (1, 6, 5),  # wall:right (+X)
        (2, 3, 7), (2, 7, 6),  # wall:back (+Y)
        (3, 0, 4), (3, 4, 7),  # wall:left (-X)
    ]
    labels = [
        "cap:start", "cap:start",
        "cap:end", "cap:end",
        "wall:front", "wall:front",
        "wall:right", "wall:right",
        "wall:back", "wall:back",
        "wall:left", "wall:left",
    ]
    return verts, faces, labels


def _vase_mesh(segments: int = 24, *, hollow: bool = False):
    outer = [
        [0.06, 0.0],
        [0.10, 0.06],
        [0.13, 0.14],
        [0.11, 0.22],
        [0.055, 0.28],
        [0.07, 0.34],
    ]
    inner = (
        [
            [0.045, 0.02],
            [0.085, 0.07],
            [0.11, 0.14],
            [0.09, 0.22],
            [0.04, 0.28],
            [0.055, 0.34],
        ]
        if hollow
        else None
    )
    plan = plan_turn(outer, axis="z", segments=segments, inner_profile=inner)
    return execute_turn(plan)


def _bent_sweep_mesh(length_m: float = 0.5, radius_m: float = 0.03):
    ring = tuple(
        (radius_m * math.cos(math.tau * i / 16), radius_m * math.sin(math.tau * i / 16))
        for i in range(16)
    )
    path = Path3D(
        nodes=[
            PathNode(point_m=[0.0, 0.0, 0.0]),
            PathNode(point_m=[0.0, 0.04, length_m * 0.5]),
            PathNode(point_m=[0.0, 0.0, length_m]),
        ],
        normal=[1.0, 0.0, 0.0],
        chord_m=0.004,
    )
    plan = plan_sweep(Sweep(path=path), (ring,))
    verts, faces, labels, curves = build_sections(plan)
    return verts, faces, labels, curves, plan.grid


def _uv_sphere_mesh(radius: float = 0.15, lat_steps: int = 8, lon_steps: int = 16):
    verts: list[tuple[float, float, float]] = [(0.0, 0.0, -radius)]
    for i in range(1, lat_steps):
        phi = -math.pi * 0.5 + math.pi * i / lat_steps
        r = radius * math.cos(phi)
        z = radius * math.sin(phi)
        for j in range(lon_steps):
            theta = math.tau * j / lon_steps
            verts.append((r * math.cos(theta), r * math.sin(theta), z))
    top_idx = len(verts)
    verts.append((0.0, 0.0, radius))
    faces: list[tuple[int, int, int]] = []
    # Bottom cap fan
    for j in range(lon_steps):
        jn = (j + 1) % lon_steps
        faces.append((0, 1 + jn, 1 + j))
    # Middle bands
    for i in range(lat_steps - 2):
        row0 = 1 + i * lon_steps
        row1 = 1 + (i + 1) * lon_steps
        for j in range(lon_steps):
            jn = (j + 1) % lon_steps
            faces.append((row0 + j, row0 + jn, row1 + jn))
            faces.append((row0 + j, row1 + jn, row1 + j))
    # Top cap fan
    last_row = 1 + (lat_steps - 2) * lon_steps
    for j in range(lon_steps):
        jn = (j + 1) % lon_steps
        faces.append((last_row + j, last_row + jn, top_idx))
    return verts, faces, ["shell"] * len(faces)


# ─── 1. Authored material coordinates vs bake UVs ───────────────────────────


@pytest.mark.parametrize(
    "payload",
    [
        {"source": "local_meters"},
        {"source": "profile"},
        {"source": "uv", "uv_layer": "UVMap", "scale_m": 0.25},
        {"source": "planar", "axis": "y"},
        {"source": "triplanar", "blend": 0.3},
    ],
)
def test_material_coordinates_round_trip_all_five_sources(payload: dict[str, object]) -> None:
    parsed = parse_material_coordinates(payload)
    assert parsed.source in COORD_SOURCES
    assert parsed.to_dict() == payload

    material = parse_part_material({
        "base_color": "#885522",
        "roughness": 0.5,
        "metallic": 0.0,
        "texture": {
            "pattern": {"op": "bands", "axis": "z", "spacing_m": 0.04, "distortion": 0.1},
            "color": "#553311",
            "roughness": 0.6,
            "relief_m": 0.001,
            "coordinates": payload,
        },
    })
    assert material.texture is not None
    assert material.texture.effective_coordinates == parsed
    assert material.to_dict()["texture"]["coordinates"] == payload


def test_material_coordinates_default_omitted_for_backward_compat() -> None:
    raw = {
        "base_color": "#885522",
        "roughness": 0.5,
        "metallic": 0.0,
        "texture": {
            "pattern": {"op": "bands", "axis": "z", "spacing_m": 0.04, "distortion": 0.1},
            "color": "#553311",
            "roughness": 0.6,
            "relief_m": 0.001,
        },
    }
    material = parse_part_material(raw)
    assert material.texture is not None
    assert material.texture.coordinates is None
    assert material.texture.effective_coordinates == MaterialCoordinates(source="local_meters")
    assert "coordinates" not in material.to_dict()["texture"]


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        ({"source": "world"}, "coordinates.source"),
        ({"source": "local_meters", "uv_layer": "UVMap"}, "only allowed when source is 'uv'"),
        ({"source": "uv", "uv_layer": "__sf_bake_uv_deadbeef"}, "internal bake UV"),
        ({"source": "uv", "axis": "z"}, "only allowed when source is 'planar'"),
        ({"source": "planar", "blend": 0.5}, "only allowed when source is 'triplanar'"),
        ({"source": "triplanar", "blend": 1.5}, "between 0 and 1"),
        ({"source": "uv", "scale_m": 0.0}, "between"),
        ({"source": "local_meters", "extra": 1}, "unexpected field"),
    ],
)
def test_material_coordinates_rejects_invalid_specs(bad: dict[str, object], match: str) -> None:
    with pytest.raises(PartMaterialError, match=match):
        parse_material_coordinates(bad)


# ─── 2. Revolve & sweep unwraps + curved checker + 2x length wood grain ─────


def test_revolve_vase_unwraps_arc_length_with_separate_caps_and_no_collapse() -> None:
    verts, faces, labels, _ = _vase_mesh(segments=24, hollow=False)
    result = build_part_uvs(verts, faces, labels, method="revolve", axis="z", max_atlas_side=512)
    uv_map = result["uv_map"]
    quality = result["quality"]

    assert uv_map.method == "revolve"
    assert quality.passed is True
    assert quality.flipped_triangles == ()
    assert quality.degenerate_triangles == ()
    assert quality.undeclared_overlaps == ()
    assert quality.out_of_bounds_triangles == ()
    # Curved vase wall must have no local collapses: bounded anisotropy and area distortion.
    assert quality.anisotropy_max < 2.6
    assert quality.area_distortion_max < 2.6

    island_labels = {isl.label for isl in uv_map.islands}
    assert "wall:outer" in island_labels
    assert "cap:start" in island_labels
    assert "cap:end" in island_labels
    # Wall and caps are strictly separate islands.
    assert len(uv_map.islands) >= 3


def test_hollow_revolve_vessel_keeps_positive_winding_on_inner_and_outer_walls() -> None:
    verts, faces, labels, _ = _vase_mesh(segments=24, hollow=True)
    result = build_part_uvs(verts, faces, labels, method="revolve", axis="z", max_atlas_side=512)
    quality = result["quality"]
    assert quality.passed is True
    assert quality.flipped_triangles == ()
    assert quality.undeclared_overlaps == ()
    labels_present = {isl.label for isl in result["uv_map"].islands}
    assert {"wall:outer", "wall:inner", "cap:start", "cap:end", "floor"} <= labels_present


def test_sweep_unwraps_by_arc_length_and_perimeter_with_separate_caps() -> None:
    verts, faces, labels, _, grid = _bent_sweep_mesh(length_m=0.5, radius_m=0.03)
    result = build_part_uvs(
        verts, faces, labels,
        method="sweep",
        grid_widths=grid.widths,
        grid_distances=grid.distances,
        grid_closed=grid.closed,
        max_atlas_side=512,
    )
    quality = result["quality"]
    assert quality.passed is True
    assert quality.flipped_triangles == ()
    assert quality.undeclared_overlaps == ()
    assert quality.anisotropy_max < 1.25
    assert {"wall:outer", "cap:start", "cap:end"} <= {isl.label for isl in result["uv_map"].islands}


def test_doubling_part_length_preserves_wood_grain_scale_without_stretching() -> None:
    """Acceptance #2: doubling length keeps physical grain scale and U/V stretch invariant."""
    v_short, f_short, l_short, _, g_short = _bent_sweep_mesh(length_m=0.40, radius_m=0.025)
    v_long, f_long, l_long, _, g_long = _bent_sweep_mesh(length_m=0.80, radius_m=0.025)

    # 1. Metric profile coordinates: V doubles with physical arc length while U stays identical.
    isl_short, _ = unwrap_sweep(
        v_short, f_short, l_short, grid_widths=g_short.widths, grid_distances=g_short.distances,
    )
    isl_long, _ = unwrap_sweep(
        v_long, f_long, l_long, grid_widths=g_long.widths, grid_distances=g_long.distances,
    )
    wall_s = next(i for i in isl_short if i.label == "wall:outer")
    wall_l = next(i for i in isl_long if i.label == "wall:outer")
    su0, sv0, su1, sv1 = wall_s.bounds()
    lu0, lv0, lu1, lv1 = wall_l.bounds()
    assert (lu1 - lu0) == pytest.approx(su1 - su0, rel=0.02)
    assert (lv1 - lv0) / (sv1 - sv0) == pytest.approx(g_long.distances[-1] / g_short.distances[-1], rel=0.01)

    # 2. Packed UVs at fixed texel density: neither length stretches wood grain.
    short_pack = build_part_uvs(
        v_short, f_short, l_short,
        method="sweep",
        grid_widths=g_short.widths,
        grid_distances=g_short.distances,
        base_texels_per_m=512.0,
        grain_locked=True,
        enforce_profile_cap=False,
        max_atlas_side=2048,
    )
    long_pack = build_part_uvs(
        v_long, f_long, l_long,
        method="sweep",
        grid_widths=g_long.widths,
        grid_distances=g_long.distances,
        base_texels_per_m=512.0,
        grain_locked=True,
        enforce_profile_cap=False,
        max_atlas_side=2048,
    )
    assert short_pack["quality"].passed and long_pack["quality"].passed
    assert short_pack["quality"].u_stretch_mean == pytest.approx(1.0, abs=0.05)
    assert short_pack["quality"].v_stretch_mean == pytest.approx(1.0, abs=0.05)
    assert long_pack["quality"].u_stretch_mean == pytest.approx(1.0, abs=0.05)
    assert long_pack["quality"].v_stretch_mean == pytest.approx(1.0, abs=0.05)
    # Physical texel density stays constant across both lengths!
    assert long_pack["uv_map"].texel_density == pytest.approx(short_pack["uv_map"].texel_density, rel=0.02)
    # Atlas grew automatically for the longer part rather than squashing grain into a smaller map.
    assert long_pack["atlas"].atlas_size >= short_pack["atlas"].atlas_size


def test_panel_planar_unwrap_is_metric_and_preserves_grain_orientation() -> None:
    verts, faces, labels = _box_mesh(0.80, 0.30, 0.04)
    result = build_part_uvs(
        verts, faces, labels,
        method="panel",
        grain_axis="x",
        grain_locked=True,
        max_atlas_side=512,
    )
    quality = result["quality"]
    assert quality.passed is True
    assert quality.anisotropy_max == pytest.approx(1.0, abs=1e-4)
    assert quality.area_distortion_max == pytest.approx(1.0, abs=1e-4)
    assert all(not isl.rotated_90 for isl in result["uv_map"].islands)


# ─── 3. Seam planner & complex solid unwrap ─────────────────────────────────


def test_seam_planner_respects_visibility_sharp_material_contact_grain_and_manual_pins() -> None:
    verts, faces, labels, curves = _vase_mesh(segments=24, hollow=False)
    # Assign distinct material group on upper half of wall to verify forced material boundary seam.
    mat_groups = [
        "top_glaze" if (verts[a][2] + verts[b][2] + verts[c][2]) / 3.0 > 0.17 else "clay"
        for a, b, c in faces
    ]
    pin_bottom = SeamSelector(kind="between_surfaces", surfaces=("wall:outer", "cap:start"))
    pin_curve = SeamSelector(kind="edge_curve", curve="profile:outer")
    plan = plan_seams(
        verts, faces, labels,
        material_groups=mat_groups,
        sharp_angle_deg=45.0,
        contact_regions={"cap:start"},
        view_direction=(0.0, -1.0, 0.0),
        grain_axis="z",
        pinned_seams=[pin_bottom, pin_curve],
        curves=curves,
    )
    assert plan.pinned_edges
    all_reasons = {r for rs in plan.reasons.values() for r in rs}
    assert {"pinned", "material_boundary", "sharp_edge", "contact_zone"} <= all_reasons

    # Every topological cut on the smooth cylinder wall must prefer the back side (Y >= 0 when viewing from -Y).
    topo_cuts = [e for e, rs in plan.reasons.items() if "topological_cut" in rs]
    if topo_cuts:
        avg_y = sum(0.5 * (verts[a][1] + verts[b][1]) for a, b in topo_cuts) / len(topo_cuts)
        center_y = 0.5 * (min(v[1] for v in verts) + max(v[1] for v in verts))
        assert avg_y >= center_y - 1e-3

    # Unmatchable pinned selector must fail loudly instead of silently ignoring.
    with pytest.raises(UVError, match="matched no edges"):
        plan_seams(
            verts, faces, labels,
            pinned_seams=[SeamSelector(kind="surface_boundary", surface="nonexistent_surface")],
        )

    # Pin + forbid conflict must fail loudly.
    with pytest.raises(UVError, match="conflict"):
        plan_seams(
            verts, faces, labels,
            pinned_seams=[pin_bottom],
            forbidden_seams=[pin_bottom],
        )


def test_complex_solid_sphere_unwraps_via_seams_with_zero_flips_or_overlaps() -> None:
    verts, faces, labels = _uv_sphere_mesh(radius=0.15, lat_steps=8, lon_steps=16)
    islands, seams = unwrap_complex_solid(verts, faces, labels, view_direction=(0.0, -1.0, 0.0))
    assert seams
    assert len(islands) >= 1
    uv_map = pack_islands(
        islands,
        face_count=len(faces),
        topology_hash=topology_digest(verts, faces),
        atlas_size=512,
        texels_per_m=512.0,
        scale_mode="maximize_fill",
        seams=seams,
    )
    quality = measure_uv_quality(verts, faces, uv_map.corner_uvs, islands=uv_map.islands, atlas_size=512)
    assert quality.passed is True
    assert quality.flipped_triangles == ()
    assert quality.degenerate_triangles == ()
    assert quality.undeclared_overlaps == ()
    assert quality.out_of_bounds_triangles == ()


# ─── 4. Post-topology-change final UV & pre-displacement transfer ───────────


def test_topology_change_invalidates_uv_and_transfer_uvs_bridges_refinement() -> None:
    verts, faces, labels = _box_mesh(0.4, 0.3, 0.2)
    bundle = build_part_uvs(verts, faces, labels, method="panel", max_atlas_side=512)
    uv_map = bundle["uv_map"]

    # Pure displacement (same connectivity) preserves topology_digest.
    displaced = [(x, y, z + 0.005 * (z > 0.1)) for x, y, z in verts]
    require_final_uv(uv_map, displaced, faces)

    # Remesh changes topology -> stale UV must be rejected loudly.
    refined = remesh(Solid(verts, faces, labels), edge_length_m=0.15)
    assert len(refined.faces) > len(faces)
    with pytest.raises(UVError, match="stale"):
        require_final_uv(uv_map, refined.vertices, refined.faces)

    # Explicit transfer maps source corner UVs cleanly onto the refined mesh.
    transferred, report = transfer_uvs(
        verts, faces, uv_map.corner_uvs, refined.vertices, refined.faces, max_distance_m=0.005,
    )
    assert len(transferred) == len(refined.faces) * 3
    assert report.max_distance_m < 1e-6
    assert report.source_topology_digest != report.target_topology_digest

    # Transfer across an unrelated distant mesh fails loudly instead of returning garbage UVs.
    far_verts = [(x + 5.0, y, z) for x, y, z in refined.vertices]
    with pytest.raises(UVError, match="max_distance_m"):
        transfer_uvs(verts, faces, uv_map.corner_uvs, far_verts, refined.faces, max_distance_m=0.01)


# ─── 5. Texel density, closeup boost, physical-area atlas sizing & budgets ──


def test_atlas_sizing_scales_with_physical_area_visibility_and_closeup() -> None:
    small = plan_atlas_size(0.03, visible_share=0.9, view_distance_m=1.5, enforce_profile_cap=False)
    medium = plan_atlas_size(0.40, visible_share=0.9, view_distance_m=1.5, enforce_profile_cap=False)
    large = plan_atlas_size(5.00, visible_share=0.9, view_distance_m=1.5, enforce_profile_cap=False)

    # Small part does NOT get a 4K atlas.
    assert small.atlas_size <= 256
    assert small.atlas_size < medium.atlas_size < large.atlas_size
    assert large.atlas_size <= 4096
    assert small.atlas_size in ATLAS_SIDES

    # Closeup boosts texel density and atlas size over distant view.
    distant = plan_atlas_size(0.15, visible_share=1.0, view_distance_m=3.5, enforce_profile_cap=False)
    closeup = plan_atlas_size(0.15, visible_share=1.0, view_distance_m=0.35, closeup=True, enforce_profile_cap=False)
    assert closeup.requested_texels_per_m > distant.requested_texels_per_m
    assert closeup.atlas_size > distant.atlas_size

    # Mostly hidden object gets smaller atlas than fully visible object of same total area.
    hidden = plan_atlas_size(0.50, visible_share=0.15, view_distance_m=1.5, enforce_profile_cap=False)
    exposed = plan_atlas_size(0.50, visible_share=1.0, view_distance_m=1.5, enforce_profile_cap=False)
    assert hidden.atlas_size <= exposed.atlas_size

    # Active preview profile caps atlas_size at 512 and reports capped_by_profile.
    with use_profile(resolve_profile("preview")):
        capped = plan_atlas_size(6.0, visible_share=1.0, enforce_profile_cap=True)
        assert capped.atlas_size == 512
        assert capped.capped_by_profile is True
        # Excessive part count rejected against budget BEFORE allocation.
        with pytest.raises(ValueError, match="budget"):
            plan_atlas_size(0.5, part_count=500, enforce_profile_cap=True)


def test_estimate_visible_share_discounts_contact_regions() -> None:
    verts, faces, labels = _box_mesh(0.5, 0.5, 0.2)
    full = estimate_visible_share(verts, faces, labels)
    seated = estimate_visible_share(verts, faces, labels, contact_regions={"wall:front", "wall:back"})
    assert 0.05 <= seated < full <= 1.0


# ─── 6. Deterministic packing, mip padding, grain lock & intentional sharing ─


def test_packer_is_deterministic_enforces_mip_padding_and_intentional_sharing() -> None:
    assert compute_padding_px(2, mip_levels=4) == 8
    assert compute_padding_px(12, mip_levels=3) == 12

    verts, faces, labels = _box_mesh(0.4, 0.2, 0.1)
    islands, seams = unwrap_panel(verts, faces, labels, grain_axis="x", grain_locked=True)
    topo = topology_digest(verts, faces)

    pack_a = pack_islands(
        islands, face_count=len(faces), topology_hash=topo,
        atlas_size=512, texels_per_m=256.0, padding_px=2, mip_levels=4,
        preserve_grain=True, seams=seams,
    )
    pack_b = pack_islands(
        islands, face_count=len(faces), topology_hash=topo,
        atlas_size=512, texels_per_m=256.0, padding_px=2, mip_levels=4,
        preserve_grain=True, seams=seams,
    )
    assert pack_a.corner_uvs == pack_b.corner_uvs
    assert pack_a.padding_px == 8
    # Every pair of distinct islands is separated by at least effective_padding_px / atlas_size.
    min_gap = 8 / 512 - 1e-6
    boxes = [isl.bounds() for isl in pack_a.islands]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            dx = max(0.0, b[0] - a[2], a[0] - b[2])
            dy = max(0.0, b[1] - a[3], a[1] - b[3])
            assert max(dx, dy) >= min_gap

    # Intentional sharing: two identical faces explicitly marked with same shared_group.
    shared_islands = [
        UVIsland("a", "wall:left", (0,), (((0.0, 0.0), (0.2, 0.0), (0.2, 0.2)),), shared_group="leg"),
        UVIsland("b", "wall:right", (1,), (((0.0, 0.0), (0.2, 0.0), (0.2, 0.2)),), shared_group="leg"),
        UVIsland("c", "cap:end", (2,), (((0.0, 0.0), (0.2, 0.0), (0.2, 0.2)),), shared_group=None),
    ]
    tri_verts = [
        (0.0, 0.0, 0.0), (0.2, 0.0, 0.0), (0.2, 0.2, 0.0),
        (0.0, 0.0, 0.1), (0.2, 0.0, 0.1), (0.2, 0.2, 0.1),
        (0.0, 0.0, 0.2), (0.2, 0.0, 0.2), (0.2, 0.2, 0.2),
    ]
    tri_faces = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]
    packed_shared = pack_islands(
        shared_islands, face_count=3, topology_hash=topology_digest(tri_verts, tri_faces),
        atlas_size=256, texels_per_m=256.0,
    )
    q = measure_uv_quality(
        tri_verts, tri_faces, packed_shared.corner_uvs, islands=packed_shared.islands, atlas_size=256,
    )
    assert q.passed is True
    assert q.declared_overlaps == 1
    assert q.undeclared_overlaps == ()

    # Asymmetric mask island cannot share UVs.
    with pytest.raises(UVError, match="asymmetric"):
        UVIsland("x", "mask", (0,), (((0.0, 0.0), (0.2, 0.0), (0.2, 0.2)),), asymmetric=True, shared_group="dup")

    # Exceeding MAX_UV_ISLANDS or overflowing padding fails loudly before packing.
    with pytest.raises(UVError, match="MAX_UV_ISLANDS"):
        too_many = [
            UVIsland(f"i{k}", "s", (0,), (((0.0, 0.0), (0.01, 0.0), (0.01, 0.01)),))
            for k in range(MAX_UV_ISLANDS + 1)
        ]
        pack_islands(too_many, face_count=1, topology_hash="abc")
    with pytest.raises(UVError, match="padding"):
        pack_islands(islands, face_count=len(faces), topology_hash=topo, atlas_size=64, padding_px=32, mip_levels=1)


# ─── 7. Quality metrics & diagnostic checker PNG ────────────────────────────


def test_quality_metrics_catch_flipped_degenerate_overlap_and_oob_and_save_checker(tmp_path: Path) -> None:
    verts = [
        (0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.5, 0.5, 0.0),
        (0.0, 0.0, 0.1), (0.5, 0.0, 0.1), (0.5, 0.5, 0.1),
        (0.0, 0.0, 0.2), (0.5, 0.0, 0.2), (0.5, 0.5, 0.2),
        (0.0, 0.0, 0.3), (0.5, 0.0, 0.3), (0.5, 0.5, 0.3),
    ]
    faces = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11)]
    bad_uvs = [
        # Tri 0: valid in [0.1, 0.4]
        (0.1, 0.1), (0.4, 0.1), (0.4, 0.4),
        # Tri 1: undeclared overlap with Tri 0 + flipped winding (CW)
        (0.15, 0.15), (0.35, 0.35), (0.35, 0.15),
        # Tri 2: degenerate collinear
        (0.6, 0.6), (0.7, 0.6), (0.8, 0.6),
        # Tri 3: out of bounds (> 1.0)
        (0.9, 0.1), (1.2, 0.1), (1.2, 0.4),
    ]
    report = measure_uv_quality(verts, faces, bad_uvs, atlas_size=256)
    assert report.passed is False
    assert 1 in report.flipped_triangles
    assert 2 in report.degenerate_triangles
    assert (0, 1) in report.undeclared_overlaps
    assert 3 in report.out_of_bounds_triangles

    # Diagnostic checker texture & wireframe overlay PNG.
    checker_bytes = generate_checker_png(size=128, cells=8)
    assert checker_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    checker_path = save_checker_texture(tmp_path / "checker.png", size=128, cells=8)
    img = Image.open(io.BytesIO(checker_path.read_bytes()))
    assert img.size == (128, 128)
    # 4 quadrants have distinct dominant hues.
    quad_samples = {
        img.getpixel((10, 10)),
        img.getpixel((100, 10)),
        img.getpixel((10, 100)),
        img.getpixel((100, 100)),
    }
    assert len(quad_samples) == 4

    bv, bf, bl = _box_mesh(0.4, 0.3, 0.2)
    bundle = build_part_uvs(bv, bf, bl, method="panel", max_atlas_side=256)
    overlay_path = save_uv_layout_png(bundle["uv_map"], tmp_path / "uv_layout.png", size=128)
    assert Image.open(overlay_path).size == (128, 128)


# ─── 8. UDIM -> GLB slot mapping & post-triangulation tangents ──────────────


def test_udim_to_glb_maps_multi_tile_uvs_to_slots_and_rejects_straddling_faces() -> None:
    verts, faces, labels = _box_mesh(0.8, 0.8, 0.8)
    islands, seams = unwrap_panel(verts, faces, labels, grain_locked=True)
    # Pack 6 large 0.8m x 0.8m faces at 512 texels/m into 512px tiles -> must spill across multiple UDIM tiles.
    uv_map = pack_islands(
        islands,
        face_count=len(faces),
        topology_hash=topology_digest(verts, faces),
        atlas_size=512,
        texels_per_m=512.0,
        allow_udim=True,
        max_udim_tiles=16,
        seams=seams,
    )
    assert len(uv_map.udim_tiles) >= 2
    assert uv_map.udim_tiles[0] == 1001

    slot_plan = plan_udim_to_glb(uv_map, "oak_panel")
    assert len(slot_plan.slots) == len(uv_map.udim_tiles)
    assert sum(len(s.face_indices) for s in slot_plan.slots) == len(faces)
    # Every remapped GLB UV lives strictly inside [0, 1]^2.
    assert all(0.0 <= u <= 1.0 and 0.0 <= v <= 1.0 for u, v in slot_plan.remapped_corner_uvs)
    assert slot_plan.to_dict()["tile_to_slot"]["1001"] == 0

    # A triangle straddling u=1.0 across UDIM tiles 1001 and 1002 must be rejected loudly.
    bad_uv_map = pack_islands(
        [UVIsland("s", "f", (0,), (((0.8, 0.1), (1.2, 0.1), (1.2, 0.5)),))],
        face_count=1, topology_hash=topology_digest(verts[:3], [(0, 1, 2)]),
        atlas_size=256, texels_per_m=128.0,
    )
    from dataclasses import replace as dc_replace

    straddling = dc_replace(bad_uv_map, corner_uvs=((0.8, 0.1), (1.2, 0.1), (1.2, 0.5)))
    with pytest.raises(UVError, match="straddles"):
        plan_udim_to_glb(straddling, "bad")


def test_post_triangulation_tangents_are_orthonormal_and_track_handedness() -> None:
    verts, faces, labels, _ = _vase_mesh(segments=16, hollow=False)
    bundle = build_part_uvs(verts, faces, labels, method="revolve", axis="z", max_atlas_side=512)
    normals = bundle["normals"]
    c_tangents = bundle["corner_tangents"]
    v_tangents = bundle["tangents"]

    assert len(c_tangents) == len(faces) * 3
    assert len(v_tangents) == len(verts)
    for n, (tx, ty, tz, w) in zip(normals, v_tangents, strict=True):
        assert math.hypot(tx, ty, tz) == pytest.approx(1.0, abs=1e-6)
        assert abs(n[0] * tx + n[1] * ty + n[2] * tz) < 1e-5
        assert w in (-1.0, 1.0)

    # Mirroring U flips tangent handedness sign w.
    tri_v = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
    tri_f = [(0, 1, 2)]
    t_pos = compute_corner_tangents(tri_v, tri_f, [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)])
    t_neg = compute_corner_tangents(tri_v, tri_f, [(1.0, 0.0), (0.0, 0.0), (1.0, 1.0)])
    assert t_pos[0][3] == 1.0
    assert t_neg[0][3] == -1.0

    # Non-triangle face is rejected loudly before tangent computation.
    with pytest.raises(UVError, match="triangulate"):
        compute_vertex_tangents([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [(0, 1, 2, 3)], [(0, 0)] * 4)


# ─── 9. SFSC v2 container + offline rebuild round-trip ──────────────────────


def test_sfsc_v2_round_trip_preserves_f21_uvs_tangents_and_rejects_stale_topology() -> None:
    doc = _document()
    base_geom = doc["parts"][0]["geometry"]
    bundle = build_part_uvs(base_geom["vertices_m"], base_geom["faces"], method="panel", max_atlas_side=512)
    base_geom["uvs"] = [[u, v] for u, v in bundle["uv_map"].corner_uvs]
    base_geom["normals"] = [list(n) for n in bundle["normals"]]
    base_geom["tangents"] = [list(t) for t in bundle["tangents"]]
    base_geom["uv_metadata"] = bundle["uv_map"].to_dict()

    packed, _ = pack_scene(doc)
    restored = unpack_scene(packed)
    scene = parse_scene_document(restored, dense=True)
    rebuilt_geom = scene.parts["base"].geometry
    assert len(rebuilt_geom["uvs"]) == len(base_geom["faces"]) * 3
    assert len(rebuilt_geom["tangents"]) == len(base_geom["vertices_m"])
    assert rebuilt_geom["uv_metadata"]["topology_digest"] == bundle["uv_map"].topology_digest

    # Tampering topology_digest simulates stale UVs after a topology change -> rejected on rebuild.
    stale = {
        **restored,
        "parts": [
            {
                **restored["parts"][0],
                "geometry": {
                    **restored["parts"][0]["geometry"],
                    "uv_metadata": {
                        **restored["parts"][0]["geometry"]["uv_metadata"],
                        "topology_digest": "0" * 64,
                    },
                },
            },
            *restored["parts"][1:],
        ],
    }
    with pytest.raises(AssemblySceneError, match="stale"):
        parse_scene_document(stale, dense=True)
