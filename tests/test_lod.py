"""F29 tests: LOD tiers, parametric re-tessellation, QEM, High->LOD bake, verification, optimization and GLB."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import pytest

from shapeforge.assembly_glb import _read as read_glb
from shapeforge.assembly_glb import measure_glb
from shapeforge.assembly_publication import _publication_status
from shapeforge.geometry_recipe import build_recipe
from shapeforge.lod import (
    AttributeOrderError,
    CollisionSubstitutionError,
    LodError,
    LodInstanceInput,
    LodMeshData,
    LodPartInput,
    LodTarget,
    ProtectedAnchor,
    ProtectedOpening,
    ProtectionRules,
    SceneResourceBundle,
    SimplificationStopReason,
    SourceMutationError,
    SupportPlane,
    TextureAsset,
    UnsupportedViewerExtensionError,
    ViewerExtensionPolicy,
    bake_high_to_lod_normal_map,
    build_collision_proxy,
    build_lod_level,
    compare_switch_distance_frames,
    compute_acmr,
    decimate_mesh_qem,
    default_lod_targets,
    export_lod_package,
    finalize_and_optimize_mesh_buffer,
    generate_assembly_lods,
    generate_lod_bundle,
    measure_normal_deviation,
    measure_silhouette_metrics,
    measure_surface_distances,
    optimize_index_order_forsyth,
    optimize_scene_resources,
    prepare_lod_uvs_and_tangents,
    resolve_viewer_extensions,
    resolve_visual_mesh,
    retessellate_parametric_recipe,
    to_publication_lod_block,
    validate_lod_bundle,
    verify_lod_quality,
    write_lod_glb,
)
from shapeforge.microdetail import save_png_rgb
from shapeforge.tessellation import Camera
from shapeforge.uv_mapping import build_part_uvs, require_final_uv

# --------------------------------------------------------------------------- Mesh Builders for Tests


def _subdivided_box_mesh(
    mesh_id: str = "box_high",
    size: tuple[float, float, float] = (0.4, 0.3, 0.2),
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    divs: tuple[int, int, int] = (4, 4, 3),
    *,
    role: str = "high_source",
    bump_top_m: float = 0.0,
    two_materials: bool = False,
) -> LodMeshData:
    """Closed manifold subdivided box with exact outward normals, optional top bump and split materials."""
    sx, sy, sz = size
    ox, oy, oz = origin
    nx, ny, nz = divs

    vert_map: dict[tuple[int, int, int], int] = {}
    verts: list[tuple[float, float, float]] = []

    def _vid(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        idx = vert_map.get(key)
        if idx is None:
            x = ox + sx * (ix / nx)
            y = oy + sy * (iy / ny)
            z = oz + sz * (iz / nz)
            if bump_top_m != 0.0 and iz == nz and 0 < ix < nx and 0 < iy < ny:
                ux = math.sin(math.pi * ix / nx)
                uy = math.sin(math.pi * iy / ny)
                z += bump_top_m * ux * uy
            idx = len(verts)
            vert_map[key] = idx
            verts.append((x, y, z))
        return idx

    faces: list[tuple[int, int, int]] = []
    labels: list[str] = []
    mats: list[str] = []

    def _add_quad(v0: int, v1: int, v2: int, v3: int, lbl: str, mat: str) -> None:
        faces.append((v0, v1, v2))
        faces.append((v0, v2, v3))
        labels.extend((lbl, lbl))
        mats.extend((mat, mat))

    # Bottom (z = 0, outward -Z) & Top (z = nz, outward +Z)
    for ix in range(nx):
        for iy in range(ny):
            mat_side = "mat_right" if (two_materials and ix >= nx // 2) else "mat_left"
            _add_quad(
                _vid(ix, iy, 0),
                _vid(ix, iy + 1, 0),
                _vid(ix + 1, iy + 1, 0),
                _vid(ix + 1, iy, 0),
                "cap:start",
                mat_side,
            )
            _add_quad(
                _vid(ix, iy, nz),
                _vid(ix + 1, iy, nz),
                _vid(ix + 1, iy + 1, nz),
                _vid(ix, iy + 1, nz),
                "cap:end",
                mat_side,
            )
    # Front (y = 0, outward -Y) & Back (y = ny, outward +Y)
    for ix in range(nx):
        for iz in range(nz):
            mat_side = "mat_right" if (two_materials and ix >= nx // 2) else "mat_left"
            _add_quad(
                _vid(ix, 0, iz),
                _vid(ix + 1, 0, iz),
                _vid(ix + 1, 0, iz + 1),
                _vid(ix, 0, iz + 1),
                "wall:front",
                mat_side,
            )
            _add_quad(
                _vid(ix, ny, iz),
                _vid(ix, ny, iz + 1),
                _vid(ix + 1, ny, iz + 1),
                _vid(ix + 1, ny, iz),
                "wall:back",
                mat_side,
            )
    # Left (x = 0, outward -X) & Right (x = nx, outward +X)
    for iy in range(ny):
        for iz in range(nz):
            _add_quad(
                _vid(0, iy, iz),
                _vid(0, iy, iz + 1),
                _vid(0, iy + 1, iz + 1),
                _vid(0, iy + 1, iz),
                "wall:left",
                "mat_left",
            )
            _add_quad(
                _vid(nx, iy, iz),
                _vid(nx, iy + 1, iz),
                _vid(nx, iy + 1, iz + 1),
                _vid(nx, iy, iz + 1),
                "wall:right",
                "mat_right" if two_materials else "mat_left",
            )

    return LodMeshData(
        mesh_id=mesh_id,
        role=role,  # type: ignore[arg-type]
        vertices=tuple(verts),
        faces=tuple(faces),
        labels=tuple(labels),
        material_ids=tuple(mats),
    )


def _parametric_revolve_cylinder(segments: int = 64) -> LodMeshData:
    """Real F15 v2 parametric revolved cylinder built through geometry_recipe.build_recipe."""
    part_spec: dict[str, Any] = {
        "id": "column_part",
        "size_m": [0.2, 0.2, 0.4],
        "anchors": [
            {"name": "base", "position": [0.5, 0.5, 0.0], "normal": "-z"},
            {"name": "top", "position": [0.5, 0.5, 1.0], "normal": "+z"},
        ],
    }
    recipe: dict[str, Any] = {
        "version": 2,
        "basis": "xyz",
        "transform": "translate_to_origin",
        "operations": [
            {
                "id": "body",
                "op": "revolve",
                "inputs": {},
                "params": {
                    "axis": "z",
                    "segments": segments,
                    "profile": [[0.1, 0.0], [0.1, 0.2], [0.1, 0.4]],
                },
                "result": "body",
            }
        ],
        "output": "body",
    }
    built = build_recipe(recipe, part_spec)
    return LodMeshData.from_recipe_output("column_high", built, role="high_source", part_spec=part_spec)


def _plate_with_through_hole(
    mesh_id: str = "plate_hole_high",
    outer_r: float = 0.20,
    inner_r: float = 0.06,
    height: float = 0.05,
    segments: int = 24,
) -> LodMeshData:
    """Closed manifold annular washer/plate with an explicit ``hole:0`` inner through-hole."""
    verts: list[tuple[float, float, float]] = []
    # Ring layout: 0..n-1 outer bottom, n..2n-1 outer top, 2n..3n-1 inner bottom, 3n..4n-1 inner top
    for z in (0.0, height):
        for i in range(segments):
            ang = 2.0 * math.pi * i / segments
            verts.append((outer_r * math.cos(ang), outer_r * math.sin(ang), z))
    for z in (0.0, height):
        for i in range(segments):
            ang = 2.0 * math.pi * i / segments
            verts.append((inner_r * math.cos(ang), inner_r * math.sin(ang), z))

    faces: list[tuple[int, int, int]] = []
    labels: list[str] = []
    n = segments
    for i in range(n):
        j = (i + 1) % n
        ob0, ob1 = i, j
        ot0, ot1 = n + i, n + j
        ib0, ib1 = 2 * n + i, 2 * n + j
        it0, it1 = 3 * n + i, 3 * n + j
        # Outer wall (+radial)
        faces.extend(((ob0, ob1, ot1), (ob0, ot1, ot0)))
        labels.extend(("wall:outer", "wall:outer"))
        # Inner through-hole wall (-radial, inward-facing opening)
        faces.extend(((ib0, it1, ib1), (ib0, it0, it1)))
        labels.extend(("hole:0", "hole:0"))
        # Top annulus (+Z)
        faces.extend(((ot0, ot1, it1), (ot0, it1, it0)))
        labels.extend(("cap:end", "cap:end"))
        # Bottom annulus (-Z)
        faces.extend(((ob0, ib1, ob1), (ob0, ib0, ib1)))
        labels.extend(("cap:start", "cap:start"))

    return LodMeshData(
        mesh_id=mesh_id,
        role="high_source",
        vertices=tuple(verts),
        faces=tuple(faces),
        labels=tuple(labels),
        material_ids=("mat_metal",) * len(faces),
    )


def _make_png_texture(tmp_path: Path, name: str, color: tuple[int, int, int], size: int = 32) -> TextureAsset:
    p = tmp_path / f"{name}.png"
    save_png_rgb(p, size, size, [color] * (size * size))
    return TextureAsset(
        texture_id=name,
        channel="base_color",
        width=size,
        height=size,
        png_bytes=p.read_bytes(),
        colorspace="sRGB",
    )


# --------------------------------------------------------------------------- 1. Tier Separation & Collision Guard


def test_tier_separation_and_collision_proxy_never_substitutes_visual() -> None:
    high = _subdivided_box_mesh("housing_high", divs=(4, 4, 3))
    before_digest = high.geometry_digest()

    bundle = generate_lod_bundle(
        "housing",
        high,
        build_collision=True,
        collision_kind="convex_hull",
        bake_normal=True,
        bake_resolution=64,
    )

    # 1. high_source is untouched.
    assert high.geometry_digest() == before_digest
    assert bundle.high_source_digest == before_digest
    assert bundle.high_source.role == "high_source"

    # 2. Visual tiers lod0/lod1/lod2 exist and strictly separate from collision proxy.
    assert set(bundle.visual_lods.keys()) == {"lod0", "lod1", "lod2"}
    assert bundle.collision is not None
    assert bundle.collision.visual is False
    assert bundle.collision.mesh.role == "collision"
    assert bundle.collision.is_convex is True

    # 3. Collision proxy can NEVER be substituted for a visual model.
    with pytest.raises(CollisionSubstitutionError):
        resolve_visual_mesh(bundle, "collision")
    with pytest.raises(LodError):
        LodTarget(level="collision", switch_distance_m=1.0, max_screen_error_px=1.0, target_triangles=12)
    with pytest.raises(CollisionSubstitutionError):
        build_lod_level(
            bundle.collision.mesh,
            LodTarget(level="lod0", switch_distance_m=1.0, max_screen_error_px=1.0, target_triangles=12),
        )
    with pytest.raises(CollisionSubstitutionError):
        verify_lod_quality(
            high,
            bundle.collision.mesh,
            LodTarget(level="lod0", switch_distance_m=1.0, max_screen_error_px=1.0, target_triangles=12),
        )

    # 4. Mutated digest detection raises SourceMutationError.
    tampered = type(bundle)(
        part_id=bundle.part_id,
        high_source=bundle.high_source,
        high_source_digest="0" * 64,
        visual_lods=bundle.visual_lods,
        collision=bundle.collision,
        transitions=bundle.transitions,
        passed=bundle.passed,
    )
    with pytest.raises(SourceMutationError):
        validate_lod_bundle(tampered)

    # 5. Bounding-box and simplified-shell collision proxies also stay strictly role='collision'.
    bbox_col = build_collision_proxy(high, kind="bounding_box")
    shell_col = build_collision_proxy(high, kind="simplified_shell", target_triangles=24)
    assert bbox_col.mesh.triangle_count == 12
    assert bbox_col.mesh.role == "collision" and bbox_col.visual is False
    assert shell_col.mesh.role == "collision" and shell_col.visual is False


# --------------------------------------------------------------------------- 2. Targets, Screen Error & Stop Reasons


def test_targets_screen_error_and_feature_conflict_stop_reporting() -> None:
    plate = _plate_with_through_hole(segments=20)
    # Ask for an impossibly low triangle budget (10 tris) while protecting the through-hole & support plane!
    target = LodTarget(
        level="lod2",
        switch_distance_m=4.0,
        max_screen_error_px=2.0,
        target_triangles=10,
        camera=Camera(distance_m=4.0, focal_px=1200.0, width_px=1024, height_px=1024),
    )
    assert math.isclose(target.max_world_error_m, 2.0 / (1200.0 / 4.0), rel_tol=1e-9)

    rules = ProtectionRules(
        support_planes=(SupportPlane(name="bottom", normal=(0.0, 0.0, -1.0), offset_m=0.0, surface_label="cap:start"),),
        openings=(ProtectedOpening(name="center_bore", surface_label="hole:0", min_rim_vertices=12),),
    )
    res = build_lod_level(plate, target, protection=rules, bake_normal=False)

    # Simplification MUST stop early rather than destroying the mandatory hole, reporting achievable size!
    assert res.budget_met is False
    assert res.achieved_triangles > target.resolved_target_triangles(plate.triangle_count)
    assert res.stop_reason is SimplificationStopReason.MANDATORY_FEATURE_CONFLICT
    assert str(res.achieved_triangles) in res.stop_detail
    assert res.quality_report.openings_preserved is True
    assert "hole:0" in set(res.mesh.labels)
    assert res.quality_report.orientation_preserved is True


def test_screen_error_limit_stops_before_over_simplifying_curved_surface() -> None:
    cyl = _parametric_revolve_cylinder(segments=48)
    # Tiny screen error at very close distance (0.3 m) -> max_world_error_m ~ 0.00005 m!
    tight_target = LodTarget(
        level="lod0",
        switch_distance_m=0.3,
        max_screen_error_px=0.2,
        target_triangles=16,
        camera=Camera(distance_m=0.3, focal_px=1200.0, width_px=1024, height_px=1024),
    )
    res = build_lod_level(cyl, tight_target, allow_parametric=False, bake_normal=False)
    assert res.budget_met is False
    assert res.stop_reason in (
        SimplificationStopReason.SCREEN_ERROR_LIMIT,
        SimplificationStopReason.MANDATORY_FEATURE_CONFLICT,
    )
    assert res.achieved_triangles > 16
    assert bool(res.stop_detail.strip())


# --------------------------------------------------------------------------- 3. Parametric First + Attribute QEM


def test_parametric_retessellation_runs_first_and_keeps_source_immutable() -> None:
    cyl_high = _parametric_revolve_cylinder(segments=64)
    before_digest = cyl_high.geometry_digest()
    before_recipe = json.dumps(cyl_high.source_recipe, sort_keys=True)

    target_lod1 = LodTarget(
        level="lod1",
        switch_distance_m=4.0,
        max_screen_error_px=2.0,
        target_triangles=120,
        camera=Camera(distance_m=4.0, focal_px=1200.0, width_px=1024, height_px=1024),
    )
    param_mesh, meta = retessellate_parametric_recipe(cyl_high, target_lod1)
    assert param_mesh is not None
    assert meta["applied"] is True
    assert param_mesh.triangle_count < cyl_high.triangle_count
    assert param_mesh.size_m() == pytest.approx(cyl_high.size_m(), abs=1e-5)

    res = build_lod_level(cyl_high, target_lod1, bake_normal=True, bake_resolution=64)
    assert res.method in ("parametric_retessellation", "hybrid_parametric_plus_qem")
    assert res.achieved_triangles < cyl_high.triangle_count
    assert res.quality_report.passed is True
    assert res.quality_report.orientation_preserved is True
    assert cyl_high.geometry_digest() == before_digest
    assert json.dumps(cyl_high.source_recipe, sort_keys=True) == before_recipe


def test_qem_preserves_material_boundaries_sharp_edges_and_uv_seams() -> None:
    box = _subdivided_box_mesh("split_mat_box", divs=(6, 4, 3), two_materials=True)
    # Build initial F21 UVs on high_source so UV seams exist.
    uv_built = build_part_uvs(
        box.vertices,
        box.faces,
        box.labels,
        material_groups=box.material_ids,
        enforce_profile_cap=False,
    )
    high = LodMeshData(
        mesh_id=box.mesh_id,
        role="high_source",
        vertices=box.vertices,
        faces=box.faces,
        labels=box.labels,
        material_ids=box.material_ids,
        uv_seams=frozenset(uv_built["uv_map"].seams),
        corner_uvs=uv_built["glb_slots"].remapped_corner_uvs,
    )
    target = LodTarget(
        level="lod1",
        switch_distance_m=3.0,
        max_screen_error_px=1.5,
        target_triangles=max(24, high.triangle_count // 3),
    )
    dec, stop_reason, _, _ = decimate_mesh_qem(high, target)
    assert dec.triangle_count < high.triangle_count
    # Both material regions MUST survive with clean split at x = 0.20 m.
    assert set(dec.material_ids) == {"mat_left", "mat_right"}
    left_max_x = max(
        dec.vertices[v][0]
        for fi, f in enumerate(dec.faces)
        if dec.material_ids[fi] == "mat_left"
        for v in f
    )
    right_min_x = min(
        dec.vertices[v][0]
        for fi, f in enumerate(dec.faces)
        if dec.material_ids[fi] == "mat_right"
        for v in f
    )
    assert math.isclose(left_max_x, 0.20, abs_tol=1e-4)
    assert math.isclose(right_min_x, 0.20, abs_tol=1e-4)
    # Exact world bounds preserved (silhouette/sharp box edges intact).
    assert dec.size_m() == pytest.approx(high.size_m(), abs=1e-4)
    assert stop_reason in (
        SimplificationStopReason.TARGET_REACHED,
        SimplificationStopReason.MANDATORY_FEATURE_CONFLICT,
    )


# --------------------------------------------------------------------------- 4. Feature Protection & Independent Parts


def test_anchors_support_planes_thin_walls_and_mask_boundaries_protected() -> None:
    # Thin-walled slab: thickness = 0.006 m along Z, subdivided 6x6x2.
    slab = _subdivided_box_mesh("thin_slab", size=(0.3, 0.3, 0.006), divs=(6, 6, 2))
    anchor_pt = (0.15, 0.15, 0.006)
    rules = ProtectionRules(
        anchors=(ProtectedAnchor(name="mount_pin", position_m=anchor_pt, radius_m=0.01, max_drift_m=0.0005),),
        support_planes=(
            SupportPlane(name="seat_bottom", normal=(0.0, 0.0, -1.0), offset_m=0.0, surface_label="cap:start"),
        ),
        min_wall_thickness_m=0.005,
        protected_mask_labels=frozenset({"cap:end"}),
    )
    target = LodTarget(
        level="lod1",
        switch_distance_m=3.0,
        max_screen_error_px=1.5,
        target_triangles=32,
        max_contact_drift_m=0.0005,
    )
    res = build_lod_level(slab, target, protection=rules, bake_normal=False)
    assert res.achieved_triangles < slab.triangle_count
    assert res.quality_report.passed is True
    assert res.quality_report.contacts_preserved is True
    # Anchor witness preserved in exact position.
    min_anchor_dist = min(math.dist(p, anchor_pt) for p in res.mesh.vertices)
    assert min_anchor_dist <= 1e-4
    # Wall thickness preserved (Z span remains 0.006 m, not collapsed flat).
    assert res.mesh.size_m()[2] == pytest.approx(0.006, abs=1e-4)


def test_flush_independent_assembly_parts_are_never_merged_and_keep_contact() -> None:
    # Two structurally independent parts touching flush at z = 0.20 m (0.0 mm clearance!).
    base = _subdivided_box_mesh("base_high", size=(0.4, 0.4, 0.2), origin=(0.0, 0.0, 0.0), divs=(4, 4, 2))
    top = _subdivided_box_mesh("top_high", size=(0.2, 0.2, 0.15), origin=(0.1, 0.1, 0.2), divs=(4, 4, 2))

    parts = {
        "base": LodPartInput(
            part_id="base",
            high_source=base,
            protection=ProtectionRules(
                support_planes=(
                    SupportPlane(name="top_seat", normal=(0.0, 0.0, 1.0), offset_m=0.2, surface_label="cap:end"),
                ),
            ),
        ),
        "top": LodPartInput(
            part_id="top",
            high_source=top,
            protection=ProtectionRules(
                support_planes=(
                    SupportPlane(name="bottom_seat", normal=(0.0, 0.0, -1.0), offset_m=-0.2, surface_label="cap:start"),
                ),
            ),
        ),
    }
    instances = (
        LodInstanceInput(instance_id="base_0", part_id="base"),
        LodInstanceInput(instance_id="top_0", part_id="top"),
    )
    asm = generate_assembly_lods(parts, instances, bake_normal=False, verify_transitions=False)
    assert asm.independent_parts_preserved is True
    assert asm.passed is True
    assert set(asm.part_bundles.keys()) == {"base", "top"}
    assert len(asm.instances) == 2
    for pid in ("base", "top"):
        b = asm.part_bundles[pid]
        assert b.visual_lods["lod1"].achieved_triangles < b.high_source.triangle_count
        assert b.visual_lods["lod1"].quality_report.contacts_preserved is True


# --------------------------------------------------------------------------- 5. F21 UV/Tangents & F25 High->LOD Bake


def test_high_to_lod_normal_bake_and_uv_tangent_recalculation() -> None:
    # High source has a real geometric dome bump (+12 mm) on top face; simplified box is flatter.
    high = _subdivided_box_mesh("panel_high", size=(0.3, 0.3, 0.06), divs=(6, 6, 2), bump_top_m=0.012)
    flat_lod = _subdivided_box_mesh("panel_lod1", size=(0.3, 0.3, 0.06), divs=(2, 2, 1), role="lod1", bump_top_m=0.0)

    # Topology changed -> F21 UV + tangent pipeline rebuilds final UVs and orthonormal 4-component tangents.
    uv_res = prepare_lod_uvs_and_tangents(high, flat_lod, atlas_side=128)
    assert uv_res.uv_rebuilt is True
    assert uv_res.tangents_recomputed is True
    assert uv_res.uv_quality.passed is True
    assert uv_res.uv_map is not None
    require_final_uv(uv_res.uv_map, uv_res.mesh.vertices, uv_res.mesh.faces)
    assert uv_res.mesh.tangents is not None
    assert all(abs(t[3]) == 1.0 for t in uv_res.mesh.tangents)

    # F25 High->Low baking projects the +12 mm dome relief onto flat_lod's tangent-space normal map.
    bake_res = bake_high_to_lod_normal_map(high, uv_res.mesh, resolution=64, ray_distance_m=0.04)
    assert bake_res.job.mode == "high_to_low"
    assert bake_res.job.source_mesh == "panel_high"
    assert bake_res.job.target_mesh == "panel_lod1"
    assert bake_res.alignment.ok is True
    assert bake_res.miss_mask.miss_rate < 0.05
    assert bake_res.normal_audit.passed is True
    assert bake_res.max_relief_m > 0.005  # Captured the real 12 mm dome height difference!

    # Tangent-space normals contain real non-flat slope tilts from the dome.
    tilted = [n for n in bake_res.normal_map.normals if math.hypot(n[0], n[1]) > 0.05]
    assert len(tilted) > 10

    # Normal deviation check verifies baked normal map stays accurate relative to high_source.
    ndev = measure_normal_deviation(high, uv_res.mesh, baked_normal_map=bake_res.normal_map)
    assert ndev["used_baked_normal_map"] == 1.0
    assert ndev["normal_mean_deg"] <= ndev["geometric_normal_mean_deg"] + 2.0


# --------------------------------------------------------------------------- 6. Verification & Switch-Distance Popping


def test_surface_distance_silhouette_and_switch_distance_popping_detection() -> None:
    high = _subdivided_box_mesh("block_high", size=(0.4, 0.3, 0.2), divs=(4, 4, 2))
    good_lod = _subdivided_box_mesh("block_lod1", size=(0.4, 0.3, 0.2), divs=(2, 2, 1), role="lod1")
    shrunk_lod = _subdivided_box_mesh("block_bad", size=(0.25, 0.20, 0.12), divs=(2, 2, 1), role="lod1")
    # Inverted winding mesh.
    flipped_lod = LodMeshData(
        mesh_id="block_flipped",
        role="lod1",
        vertices=good_lod.vertices,
        faces=tuple((a, c, b) for a, b, c in good_lod.faces),
        labels=good_lod.labels,
        material_ids=good_lod.material_ids,
    )

    dists = measure_surface_distances(high, good_lod)
    assert dists["hausdorff_max_m"] <= 1e-6
    assert dists["hausdorff_max_m"] >= dists["distance_p99_m"] >= dists["distance_p95_m"] >= dists["distance_p50_m"]

    sil_good = measure_silhouette_metrics(high, good_lod)
    assert sil_good["silhouette_iou_min"] > 0.99
    assert sil_good["orientation_preserved"] is True

    target = LodTarget(level="lod1", switch_distance_m=3.0, max_screen_error_px=1.5, target_triangles=64)
    rep_bad = verify_lod_quality(high, shrunk_lod, target)
    assert rep_bad.passed is False
    assert any("bounds" in f or "silhouette" in f or "screen error" in f for f in rep_bad.failures)

    rep_flip = verify_lod_quality(high, flipped_lod, target)
    assert rep_flip.passed is False
    assert rep_flip.orientation_preserved is False

    # Switch-distance frame comparison: good transition has zero popping; shrunk LOD triggers popping!
    cam = Camera(distance_m=2.0, focal_px=1200.0, width_px=1024, height_px=1024)
    smooth = compare_switch_distance_frames(high, good_lod, switch_distance_m=2.0, camera=cam, resolution=64)
    assert smooth.popping_detected is False
    assert smooth.silhouette_iou > 0.98

    pop = compare_switch_distance_frames(high, shrunk_lod, switch_distance_m=2.0, camera=cam, resolution=64)
    assert pop.popping_detected is True
    assert pop.recommended_switch_distance_m > 2.0

    # External frame comparison path also works deterministically.
    ext_same = compare_switch_distance_frames(
        high,
        good_lod,
        switch_distance_m=2.0,
        camera=cam,
        frames_a=[[(120, 120, 120)] * 64],
        frames_b=[[(120, 120, 120)] * 64],
    )
    assert ext_same.popping_detected is False
    assert ext_same.mean_pixel_diff == 0.0


# --------------------------------------------------------------------------- 7. Dedup, GC, Forsyth Cache & Real Memory


def test_post_attribute_forsyth_optimization_improves_acmr() -> None:
    # Build a dense 12x12 subdivided box and scramble its face order to simulate cache-hostile indices.
    dense = _subdivided_box_mesh("grid_mesh", divs=(8, 8, 2))
    rng = random.Random(42)
    scrambled_faces = list(dense.faces)
    rng.shuffle(scrambled_faces)
    scrambled = LodMeshData(
        mesh_id="grid_scrambled",
        role="lod0",
        vertices=dense.vertices,
        faces=tuple(scrambled_faces),
        labels=dense.labels,
        material_ids=dense.material_ids,
    )

    # Attribute-order guard: forbidding index optimization before attributes are locked.
    with pytest.raises(AttributeOrderError):
        finalize_and_optimize_mesh_buffer(scrambled, optimize_indices=True, attributes_locked=False)

    opt_faces, acmr_before, acmr_after = optimize_index_order_forsyth(
        scrambled.vertex_count, scrambled.faces, cache_size=32
    )
    assert len(opt_faces) == len(scrambled.faces)
    assert sorted(opt_faces) == sorted(scrambled.faces)
    assert acmr_after < acmr_before
    assert compute_acmr(opt_faces, cache_size=32) == pytest.approx(acmr_after)

    buf = finalize_and_optimize_mesh_buffer(scrambled, optimize_indices=True, cache_size=32)
    assert buf.attributes_locked is True
    assert buf.acmr_after <= buf.acmr_before
    assert buf.triangle_count == scrambled.triangle_count


def test_resource_dedup_unreachable_gc_and_real_vram_savings(tmp_path: Path) -> None:
    m1 = _subdivided_box_mesh("leg_a", divs=(3, 3, 2), role="lod1")
    m2_dup = _subdivided_box_mesh("leg_b_dup", divs=(3, 3, 2), role="lod1")
    m_orphan = _subdivided_box_mesh("unused_cutter", divs=(3, 3, 2), role="lod1")

    tex_a = _make_png_texture(tmp_path, "wood_albedo_a", (160, 110, 70), size=64)
    tex_a_dup = _make_png_texture(tmp_path, "wood_albedo_dup", (160, 110, 70), size=64)
    tex_orphan = _make_png_texture(tmp_path, "orphan_unused", (10, 20, 30), size=64)

    bundle = SceneResourceBundle(
        nodes=(
            {"id": "leg_inst_0", "mesh_id": "leg_a", "location": (0.0, 0.0, 0.0)},
            {"id": "leg_inst_1", "mesh_id": "leg_b_dup", "location": (0.5, 0.0, 0.0)},
        ),
        meshes={"leg_a": m1, "leg_b_dup": m2_dup, "unused_cutter": m_orphan},
        materials={
            "mat_left": {"textures": {"base_color": "wood_albedo_a", "alt": "wood_albedo_dup"}},
            "mat_orphan": {"textures": {"base_color": "orphan_unused"}},
        },
        textures={"wood_albedo_a": tex_a, "wood_albedo_dup": tex_a_dup, "orphan_unused": tex_orphan},
    )

    report = optimize_scene_resources(bundle, optimize_indices=True)

    # Identical reachable mesh and texture are deduplicated into single shared instances.
    assert len(report.buffers) == 1
    assert len(report.textures) == 1
    assert "leg_b_dup" in report.deduplicated_meshes
    assert "wood_albedo_dup" in report.deduplicated_textures
    assert report.nodes[0]["mesh_id"] == report.nodes[1]["mesh_id"]

    # ONLY unreachable resources were deleted; all reachable resources stayed intact!
    assert report.removed_unreachable["meshes"] == ("unused_cutter",)
    assert report.removed_unreachable["materials"] == ("mat_orphan",)
    assert report.removed_unreachable["textures"] == ("orphan_unused",)
    assert "mat_left" in report.materials

    # Real VRAM accounting (uncompressed 64x64 RGBA8 * 4/3 mip chain per texture + vertex/index buffers!).
    expected_one_tex_vram = round(64 * 64 * 4 * (4.0 / 3.0))
    assert report.memory_savings.after.texture_vram_bytes == expected_one_tex_vram
    assert report.memory_savings.before.texture_vram_bytes == 3 * expected_one_tex_vram
    assert report.memory_savings.texture_vram_bytes_saved == 2 * expected_one_tex_vram
    assert report.memory_savings.gpu_bytes_saved > 0
    assert report.memory_savings.gpu_reduction_ratio > 0.5


# ----------------------------------------------------------- 8. Portable Separate GLBs, Manifest & Viewer Extensions


def test_portable_separate_glb_export_manifest_and_viewer_extensions(tmp_path: Path) -> None:
    cyl = _parametric_revolve_cylinder(segments=48)
    targets = default_lod_targets(cyl.triangle_count, base_texture_resolution=64)
    bundle = generate_lod_bundle(
        "column",
        cyl,
        targets=targets,
        build_collision=True,
        bake_normal=True,
        bake_resolution=64,
        verify_transitions=True,
    )
    assert bundle.passed is True
    assert validate_lod_bundle(bundle) == []

    # 1. Default portable export: separate lod0.glb / lod1.glb / lod2.glb + collision.glb + lod_manifest.json.
    out_dir = tmp_path / "portable_pkg"
    exported = export_lod_package(
        out_dir,
        bundle,
        instances=(
            LodInstanceInput(instance_id="col_left", part_id="column", location=(0.0, 0.0, 0.0)),
            LodInstanceInput(instance_id="col_right", part_id="column", location=(0.6, 0.0, 0.0)),
        ),
    )

    assert exported.manifest_path.is_file()
    manifest_data = json.loads(exported.manifest_path.read_text(encoding="utf-8"))
    assert manifest_data["schema_version"] == 1
    assert manifest_data["viewer_extensions"]["portable_core_gltf"] is True
    assert [lvl["level"] for lvl in manifest_data["levels"]] == ["lod0", "lod1", "lod2"]
    assert all(lvl["role"] != "collision" for lvl in manifest_data["levels"])
    assert manifest_data["collision"]["visual"] is False
    assert manifest_data["collision"]["glb_path"] == "collision.glb"

    # Every visual GLB passes assembly_glb.measure_glb with exact dimensions, shared mesh instancing & embedded texels!
    for level in ("lod0", "lod1", "lod2"):
        glb_path = exported.glb_paths[level]
        assert glb_path.is_file()
        meas = measure_glb(glb_path)
        assert set(meas.parts.keys()) == {"col_left", "col_right"}
        # World size (Blender Z-up) spans two 0.2m columns 0.6m apart along X, 0.2m Y, 0.4m Z;
        # per-node glTF span is in Y-up (0.2 X, 0.4 Y-height, 0.2 Z-depth).
        assert meas.size == pytest.approx((0.8, 0.2, 0.4), abs=1e-3)
        assert meas.parts["col_left"] == pytest.approx((0.2, 0.4, 0.2), abs=1e-3)
        assert meas.parts["col_right"] == pytest.approx((0.2, 0.4, 0.2), abs=1e-3)
        assert meas.texels == 64 * 64
        doc, _ = read_glb(glb_path)
        assert "extensionsUsed" not in doc
        assert "extensionsRequired" not in doc
        # Both instances share 1 unique glTF mesh!
        assert len(doc["meshes"]) == 1
        assert len(doc["nodes"]) == 2

    # 2. Viewer extensions: rejected unless explicitly chosen AND supported by both target and exporter!
    with pytest.raises(UnsupportedViewerExtensionError):
        resolve_viewer_extensions(
            ViewerExtensionPolicy(
                requested=("KHR_draco_mesh_compression",),
                supported_by_target=frozenset({"KHR_draco_mesh_compression"}),
            )
        )
    with pytest.raises(UnsupportedViewerExtensionError):
        resolve_viewer_extensions(
            ViewerExtensionPolicy(requested=("MSFT_lod",), supported_by_target=frozenset())
        )

    # With allow_fallback=True, unsupported extension is rejected cleanly and core glTF is preserved.
    fb = resolve_viewer_extensions(
        ViewerExtensionPolicy(
            requested=("KHR_draco_mesh_compression", "MSFT_lod"),
            supported_by_target=frozenset({"MSFT_lod", "KHR_draco_mesh_compression"}),
            allow_fallback=True,
        )
    )
    assert fb.enabled_used == ("MSFT_lod",)
    assert "KHR_draco_mesh_compression" in fb.rejected

    # Explicit opt-in supported extension gets written into GLB extensionsUsed.
    opt_in_glb = tmp_path / "opt_in.glb"
    buf = finalize_and_optimize_mesh_buffer(bundle.visual_lods["lod1"].mesh)
    write_lod_glb(
        opt_in_glb,
        {buf.buffer_id: buf},
        [{"id": "col_0", "mesh_id": buf.buffer_id}],
        extension_policy=ViewerExtensionPolicy(
            requested=("MSFT_lod",),
            supported_by_target=frozenset({"MSFT_lod"}),
        ),
    )
    opt_doc, _ = read_glb(opt_in_glb)
    assert opt_doc["extensionsUsed"] == ["MSFT_lod"]


def test_publication_status_respects_f29_lod_gate() -> None:
    base_report: dict[str, Any] = {
        "status": "ok",
        "acceptance": {"status": "ok"},
        "conformance": {"status": "ok"},
        "export": {"status": "ok"},
    }
    cyl = _parametric_revolve_cylinder(segments=32)
    bundle = generate_lod_bundle("column", cyl, bake_normal=False, verify_transitions=False)
    ok_block = to_publication_lod_block(bundle)
    assert ok_block["status"] == "ok"
    assert _publication_status({**base_report, "lod": ok_block}) == "accepted"
    assert _publication_status({**base_report, "lod": {**ok_block, "status": "rejected"}}) == "rejected"
    assert _publication_status({**base_report, "lod": {**ok_block, "status": "unverified"}}) == "unverified"
    assert _publication_status({**base_report, "lod": {**ok_block, "status": "failed"}}) == "failed"
