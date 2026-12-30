"""F24 unit, contract, invalid-input, budget, rebuild, anti-aliasing and observability tests."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from shapeforge.assembly_limits import check_lighting_budget
from shapeforge.blender.profile import AssemblyProfile, ProfileError, validate_request
from shapeforge.material_graph import (
    CoatingLayer,
    MaterialGraphError,
    MaterialRecipe,
    SubstrateLayer,
    compile_micro_detail_material,
    validate_physical_consistency,
)
from shapeforge.microdetail import (
    CameraSpec,
    ContactZone,
    DetailEntry,
    DisplacementSpec,
    DoubleApplicationError,
    FrequencyBand,
    FrequencyBandMap,
    MeshSurface,
    MicroDetailBudgetError,
    MicroDetailError,
    MicroDetailIntentError,
    MicroDetailPackage,
    MicroLayerSpec,
    NeighborMesh,
    PhysicalMaskParams,
    ProtectedZone,
    ScalarMap,
    SurfaceIntent,
    allocate_detail_representations,
    analyze_detail_observability,
    apply_localized_displacement,
    bake_surface_difference_normal_map,
    combine_normal_maps_rnm,
    compare_on_off_renders,
    compute_physical_masks,
    evaluate_micro_layer,
    filter_micro_layers_for_intent,
    height_to_normal_map,
    measure_aliasing_ratio,
    parse_surface_intent,
    pixels_per_meter,
    plan_grazing_closeup_rig,
    resample_normal_map,
    resample_scalar_map,
    select_representation,
)

# ---------------------------------------------------------- Geometry helpers for metric test solids


def _make_box_mesh(
    size: tuple[float, float, float] = (0.10, 0.10, 0.10),
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    divs: tuple[int, int, int] = (1, 1, 1),
    face_labels: dict[str, str] | None = None,
) -> MeshSurface:
    """Build a watertight subdivided metric box with named faces and top-face planar UVs."""
    sx, sy, sz = size
    ox, oy, oz = origin
    nx, ny, nz = divs
    lbl_map = {
        "+z": "cap:top",
        "-z": "cap:bottom",
        "+x": "wall:pos_x",
        "-x": "wall:neg_x",
        "+y": "wall:pos_y",
        "-y": "wall:neg_y",
        **(face_labels or {}),
    }

    vert_index: dict[tuple[int, int, int], int] = {}
    verts: list[tuple[float, float, float]] = []

    def _vid(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        if key not in vert_index:
            vert_index[key] = len(verts)
            verts.append((
                ox + sx * (ix / nx),
                oy + sy * (iy / ny),
                oz + sz * (iz / nz),
            ))
        return vert_index[key]

    faces: list[tuple[int, int, int]] = []
    labels: list[str] = []

    def _emit_quad(v0: int, v1: int, v2: int, v3: int, lbl: str) -> None:
        faces.append((v0, v1, v2))
        faces.append((v0, v2, v3))
        labels.extend((lbl, lbl))

    # +Z and -Z faces
    for ix in range(nx):
        for iy in range(ny):
            _emit_quad(
                _vid(ix, iy, nz), _vid(ix + 1, iy, nz), _vid(ix + 1, iy + 1, nz), _vid(ix, iy + 1, nz),
                lbl_map["+z"],
            )
            _emit_quad(
                _vid(ix, iy, 0), _vid(ix, iy + 1, 0), _vid(ix + 1, iy + 1, 0), _vid(ix + 1, iy, 0),
                lbl_map["-z"],
            )
    # +Y and -Y faces
    for ix in range(nx):
        for iz in range(nz):
            _emit_quad(
                _vid(ix, ny, iz), _vid(ix, ny, iz + 1), _vid(ix + 1, ny, iz + 1), _vid(ix + 1, ny, iz),
                lbl_map["+y"],
            )
            _emit_quad(
                _vid(ix, 0, iz), _vid(ix + 1, 0, iz), _vid(ix + 1, 0, iz + 1), _vid(ix, 0, iz + 1),
                lbl_map["-y"],
            )
    # +X and -X faces
    for iy in range(ny):
        for iz in range(nz):
            _emit_quad(
                _vid(nx, iy, iz), _vid(nx, iy + 1, iz), _vid(nx, iy + 1, iz + 1), _vid(nx, iy, iz + 1),
                lbl_map["+x"],
            )
            _emit_quad(
                _vid(0, iy, iz), _vid(0, iy, iz + 1), _vid(0, iy + 1, iz + 1), _vid(0, iy + 1, iz),
                lbl_map["-x"],
            )

    uvs = tuple(((v[0] - ox) / sx, (v[1] - oy) / sy) for v in verts)
    seams: list[tuple[int, int]] = []
    for ix in range(nx):
        seams.append((_vid(ix, 0, nz), _vid(ix + 1, 0, nz)))
    return MeshSurface(
        vertices=tuple(verts),
        faces=tuple(faces),
        labels=tuple(labels),
        uvs=uvs,
        seams=tuple(seams),
    )


def _make_l_corner_sheet(divs: int = 4, extent: float = 0.08) -> MeshSurface:
    """Open L-shaped concave corner (floor Z=0, wall X=0) for physical-scale curvature & accessibility tests."""
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    labels: list[str] = []

    # Floor grid: x in [0, extent], y in [0, extent], z = 0, normal = +Z
    floor_idx: dict[tuple[int, int], int] = {}
    for ix in range(divs + 1):
        for iy in range(divs + 1):
            floor_idx[(ix, iy)] = len(verts)
            verts.append((extent * ix / divs, extent * iy / divs, 0.0))
    for ix in range(divs):
        for iy in range(divs):
            v00 = floor_idx[(ix, iy)]
            v10 = floor_idx[(ix + 1, iy)]
            v11 = floor_idx[(ix + 1, iy + 1)]
            v01 = floor_idx[(ix, iy + 1)]
            faces.extend(((v00, v10, v11), (v00, v11, v01)))
            labels.extend(("floor", "floor"))

    # Wall grid: x = 0, y in [0, extent], z in [0, extent], normal = +X (shares crease ix=0, iz=0!)
    wall_idx: dict[tuple[int, int], int] = {}
    for iz in range(divs + 1):
        for iy in range(divs + 1):
            if iz == 0:
                wall_idx[(iz, iy)] = floor_idx[(0, iy)]
            else:
                wall_idx[(iz, iy)] = len(verts)
                verts.append((0.0, extent * iy / divs, extent * iz / divs))
    for iz in range(divs):
        for iy in range(divs):
            v00 = wall_idx[(iz, iy)]
            v10 = wall_idx[(iz + 1, iy)]
            v11 = wall_idx[(iz + 1, iy + 1)]
            v01 = wall_idx[(iz, iy + 1)]
            faces.extend(((v00, v01, v11), (v00, v11, v10)))
            labels.extend(("wall", "wall"))

    seams = tuple((floor_idx[(0, iy)], floor_idx[(0, iy + 1)]) for iy in range(divs))
    return MeshSurface(vertices=tuple(verts), faces=tuple(faces), labels=tuple(labels), seams=seams)


def _make_uv_patch(width_m: float = 0.12, height_m: float = 0.12, nx: int = 2, ny: int = 2) -> MeshSurface:
    """Flat metric UV-mapped patch in XY plane (Z=0, normal=+Z) for displacement & surface-diff baking."""
    verts: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    for iy in range(ny + 1):
        for ix in range(nx + 1):
            u, v = ix / nx, iy / ny
            verts.append((u * width_m, v * height_m, 0.0))
            uvs.append((u, v))
    faces: list[tuple[int, int, int]] = []
    labels: list[str] = []
    stride = nx + 1
    for iy in range(ny):
        for ix in range(nx):
            v00 = iy * stride + ix
            v10 = v00 + 1
            v01 = (iy + 1) * stride + ix
            v11 = v01 + 1
            faces.extend(((v00, v10, v11), (v00, v11, v01)))
            labels.extend(("panel", "panel"))
    return MeshSurface(vertices=tuple(verts), faces=tuple(faces), labels=tuple(labels), uvs=tuple(uvs))


# ---------------------------------------------------------- 1 & 2. DetailLedger & Representation Selection


def test_detail_entry_projection_representation_and_ledger_bridge() -> None:
    """F24 #1 & #2: physical metrics, pixel width, mandatory vs background, and representation selection."""
    entries = [
        # Contour-changing structural ribs -> geometry
        DetailEntry(
            id="fluted_ribs",
            region="wall:belt",
            characteristic_size_m=0.008,
            amplitude_m=0.0035,
            view_distance_m=0.8,
            category="mandatory",
            affects_silhouette=True,
            purpose="visible vertical fluted ribs on vase silhouette",
        ),
        # Close-up reproducible embossed carving -> displacement
        DetailEntry(
            id="carved_relief",
            region="wall:panel",
            characteristic_size_m=0.005,
            amplitude_m=0.001,
            view_distance_m=0.25,
            category="mandatory",
            affects_silhouette=False,
            purpose="close-up embossed relief band",
        ),
        # Fine ceramic pores -> normal_bump (never bloats flat panels)
        DetailEntry(
            id="ceramic_pores",
            region="wall:body",
            characteristic_size_m=0.0004,
            amplitude_m=0.00008,
            view_distance_m=0.30,
            category="background",
            purpose="subtle glaze pinholes",
        ),
        # Pure specular sheen variation -> roughness
        DetailEntry(
            id="satin_sheen",
            region="wall:body",
            characteristic_size_m=0.01,
            amplitude_m=0.0,
            view_distance_m=0.5,
            category="background",
            affects_reflectance_only=True,
        ),
        # Pure color mottled glaze -> base_color
        DetailEntry(
            id="glaze_tint",
            region="wall:body",
            characteristic_size_m=0.02,
            amplitude_m=0.0,
            view_distance_m=0.5,
            category="background",
            affects_color_only=True,
        ),
    ]

    ledger = allocate_detail_representations(entries, mask_digest="a" * 64)
    assert ledger.decisions["fluted_ribs"].representation == "geometry"
    assert ledger.decisions["carved_relief"].representation == "displacement"
    assert ledger.decisions["ceramic_pores"].representation == "normal_bump"
    assert ledger.decisions["satin_sheen"].representation == "roughness"
    assert ledger.decisions["glaze_tint"].representation == "base_color"

    assert [e.id for e in ledger.mandatory_entries] == ["fluted_ribs", "carved_relief"]
    assert [e.id for e in ledger.background_entries] == ["ceramic_pores", "satin_sheen", "glaze_tint"]

    # Optical projection sanity check: 50mm lens, 36mm sensor, 1024px at 0.8m -> ~1777.8 px/m
    expected_ppm = pixels_per_meter(0.8, focal_length_mm=50.0, sensor_width_mm=36.0, render_width_px=1024)
    assert abs(entries[0].expected_width_px - 0.008 * expected_ppm) < 1e-6

    # Bridges cleanly into F17 DetailLedger with zero duplicates!
    f17_ledger = ledger.to_detail_ledger()
    rep = f17_ledger.report()
    assert rep["duplicated"] == []
    assert set(f17_ledger.geometry) == {"fluted_ribs", "carved_relief"}
    assert set(f17_ledger.deferred) == {"ceramic_pores", "satin_sheen", "glaze_tint"}
    assert "fluted_ribs" in f17_ledger.micro_specs

    # Round-trip ledger serialization
    reloaded = type(ledger).from_dict(ledger.to_dict())
    assert reloaded.to_dict() == ledger.to_dict()


def test_detail_entry_rejects_invalid_inputs_and_silhouette_faking() -> None:
    """Invalid inputs & attempting to fake a silhouette detail with normal_bump must fail loudly."""
    with pytest.raises(MicroDetailError, match="characteristic_size_m"):
        DetailEntry(id="bad", region="wall", characteristic_size_m=0.0, amplitude_m=0.001, view_distance_m=0.5)
    with pytest.raises(MicroDetailError, match="amplitude_m > 0"):
        DetailEntry(
            id="bad", region="wall", characteristic_size_m=0.01, amplitude_m=0.0,
            view_distance_m=0.5, affects_silhouette=True,
        )
    with pytest.raises(MicroDetailError, match="amplitude_m == 0"):
        DetailEntry(
            id="bad", region="wall", characteristic_size_m=0.01, amplitude_m=0.001,
            view_distance_m=0.5, affects_color_only=True,
        )

    rib = DetailEntry(
        id="rib", region="wall", characteristic_size_m=0.008, amplitude_m=0.004,
        view_distance_m=0.6, affects_silhouette=True,
    )
    with pytest.raises(MicroDetailError, match="cannot be faked with normal_bump"):
        select_representation(rib, force_representation="normal_bump")


# ---------------------------------------------------------- 3. Physical-Scale Masks (Mesh-Density Invariant!)


def test_physical_masks_are_mesh_density_invariant_across_subdivisions() -> None:
    """F24 #3: curvature, accessibility, seam/edge distance, orientation, region & contact invariant to density."""
    # Compare coarse (4x4) vs fine (8x8) L-corner at identical physical 3D query points!
    coarse = _make_l_corner_sheet(divs=4, extent=0.08)
    fine = _make_l_corner_sheet(divs=8, extent=0.08)

    contact = ContactZone(
        name="joint_end", kind="plane", point_m=(0.08, 0.04, 0.0), normal=(1.0, 0.0, 0.0), radius_m=0.02,
    )
    params = PhysicalMaskParams(
        curvature_radius_m=0.016,
        accessibility_radius_m=0.025,
        edge_band_width_m=0.015,
        orientation_axis=(0.0, 0.0, 1.0),
        target_regions=("floor",),
        region_feather_m=0.012,
        contact_band_m=0.02,
    )
    m_coarse = compute_physical_masks(coarse, params, contacts=(contact,))
    m_fine = compute_physical_masks(fine, params, contacts=(contact,))

    # Build lookup of identical 3D positions between coarse and fine meshes.
    fine_by_pos = {(round(p[0], 5), round(p[1], 5), round(p[2], 5)): idx for idx, p in enumerate(fine.vertices)}

    # Sample interior floor point near concave crease (x=0.02, y=0.04, z=0) and far flat point (x=0.06, y=0.04, z=0).
    for target_pt in ((0.02, 0.04, 0.0), (0.06, 0.04, 0.0), (0.0, 0.04, 0.0)):
        c_idx = next(
            i for i, p in enumerate(coarse.vertices)
            if math.dist(p, target_pt) < 1e-6
        )
        f_idx = fine_by_pos[(round(target_pt[0], 5), round(target_pt[1], 5), round(target_pt[2], 5))]

        # Physical invariance: coarse vs fine masks must agree closely in metres!
        assert abs(m_coarse.curvature[c_idx] - m_fine.curvature[f_idx]) < 0.08
        assert abs(m_coarse.accessibility[c_idx] - m_fine.accessibility[f_idx]) < 0.08
        assert abs(m_coarse.seam_edge_distance[c_idx] - m_fine.seam_edge_distance[f_idx]) < 1e-6
        assert abs(m_coarse.orientation[c_idx] - m_fine.orientation[f_idx]) < 1e-6
        assert abs(m_coarse.named_region[c_idx] - m_fine.named_region[f_idx]) < 1e-6
        assert abs(m_coarse.contact[c_idx] - m_fine.contact[f_idx]) < 1e-6

    # Physical semantics check:
    crease_idx = fine_by_pos[(0.0, 0.04, 0.0)]
    open_flat_idx = fine_by_pos[(0.06, 0.04, 0.0)]
    wall_top_idx = fine_by_pos[(0.0, 0.04, 0.06)]

    # Concave crease has lower accessibility & negative curvature (<0.5); open flat is ~0.5 curvature & ~1.0 open.
    assert m_fine.accessibility[crease_idx] < m_fine.accessibility[open_flat_idx] - 0.1
    assert m_fine.curvature[crease_idx] < 0.45
    assert abs(m_fine.curvature[open_flat_idx] - 0.5) < 0.05
    # Orientation (+Z): floor is ~1.0, vertical wall (+X) is ~0.0.
    assert m_fine.orientation[open_flat_idx] > 0.95
    assert m_fine.orientation[wall_top_idx] < 0.05
    # Seam/edge distance: right on crease seam = 1.0, far away interior = 0.0.
    assert m_fine.seam_edge_distance[crease_idx] == pytest.approx(1.0)
    assert m_fine.seam_edge_distance[open_flat_idx] < 0.05
    # Contact proximity at x=0.08 vs x=0.0:
    contact_edge_idx = fine_by_pos[(0.08, 0.04, 0.0)]
    assert m_fine.contact[contact_edge_idx] == pytest.approx(1.0)
    assert m_fine.contact[crease_idx] == pytest.approx(0.0)
    # Named region: floor interior = 1.0, wall interior = 0.0.
    assert m_fine.named_region[open_flat_idx] == pytest.approx(1.0)
    assert m_fine.named_region[wall_top_idx] == pytest.approx(0.0)
    # Deterministic digest & Blender attribute export.
    assert len(m_fine.mask_digest) == 64
    attrs = m_fine.to_blender_attributes()
    assert set(attrs) == {
        "sf_mask_curvature", "sf_mask_accessibility", "sf_mask_edge_dist",
        "sf_mask_orientation", "sf_mask_region", "sf_mask_contact",
    }
    assert all(len(v) == len(fine.vertices) for v in attrs.values())


# ---------------------------------------------------------- 4. Procedural Micro Layers & Intent Guard


def test_procedural_micro_layers_direction_seed_and_intent_guard() -> None:
    """F24 #4: pores, fibers, weave, scratches, scuffs; direction/seed control; no unsolicited dirt/aging."""
    clean_intent = parse_surface_intent("new glazed ceramic mug, smooth clean finish")
    assert not clean_intent.allow_dirt and not clean_intent.allow_aging and not clean_intent.allow_wear

    aged_ru = parse_surface_intent("состаренный деревянный молоток с потёртостями и лёгкими царапинами без грязи")
    assert aged_ru.allow_aging and aged_ru.allow_wear and aged_ru.allow_scratches
    assert not aged_ru.allow_dirt

    pores = MicroLayerSpec(id="pores", kind="pores", scale_m=0.002, amplitude_m=0.0002, density=0.6, seed=7)
    fibers_0 = MicroLayerSpec(id="fib0", kind="fibers", scale_m=0.004, amplitude_m=0.0003, direction_deg=0.0, seed=1)
    fibers_90 = MicroLayerSpec(id="fib90", kind="fibers", scale_m=0.004, amplitude_m=0.0003, direction_deg=90.0, seed=1)
    weave = MicroLayerSpec(id="weave", kind="weave", scale_m=0.003, amplitude_m=0.0002, seed=2)
    scratches = MicroLayerSpec(
        id="scratches", kind="scratches", scale_m=0.005, amplitude_m=0.0002, direction_deg=30.0, seed=3,
    )
    scuffs = MicroLayerSpec(
        id="scuffs", kind="wear_scuffs", scale_m=0.01, amplitude_m=0.0001, distribution="edge_biased", seed=4,
    )
    dirt = MicroLayerSpec(id="dirt", kind="dirt", scale_m=0.01, amplitude_m=0.0001, distribution="crevice_biased")

    # Clean surface refuses dirt/scratches/wear_scuffs, allows pores/fibers/weave!
    kept, rejected = filter_micro_layers_for_intent([pores, fibers_0, weave, scratches, scuffs, dirt], clean_intent)
    assert [k.id for k in kept] == ["pores", "fib0", "weave"]
    assert set(rejected) == {"scratches", "scuffs", "dirt"}

    recipe = MaterialRecipe(
        id="clean_ceramic",
        substrate=SubstrateLayer(kind="ceramic", base_color="#dcd6cc", roughness=0.28, metallic=0.0),
    )
    with pytest.raises(MicroDetailIntentError, match="unsolicited"):
        compile_micro_detail_material(recipe, [dirt], intent=clean_intent)

    # Also refuses unsolicited F22 weathering coating when intent is clean!
    dirty_recipe = MaterialRecipe(
        id="dirty_wood",
        substrate=SubstrateLayer(kind="wood", base_color="#8a623c", roughness=0.5, metallic=0.0),
        coatings=(CoatingLayer(id="grime", kind="dirt", color="#3a2f24", roughness=0.9),),
    )
    with pytest.raises(MaterialGraphError, match="refused without matching surface intent"):
        compile_micro_detail_material(dirty_recipe, [pores], intent=clean_intent)

    # With explicit intent, compiles a valid F22 MaterialGraph with all micro layers!
    full_intent = SurfaceIntent(allow_dirt=True, allow_aging=True, allow_wear=True, allow_scratches=True)
    graph = compile_micro_detail_material(
        recipe,
        [pores, fibers_0, weave, scratches, scuffs, dirt],
        intent=full_intent,
    )
    audit = validate_physical_consistency(graph)
    assert audit.passed, audit.violations
    assert graph.metadata["applied_micro_layers"] == ["pores", "fib0", "weave", "scratches", "scuffs", "dirt"]

    # Deterministic evaluator responds to direction and seed.
    pts = [(0.001 * i, 0.0015 * j, 0.0) for i in range(6) for j in range(6)]
    v_f0 = [evaluate_micro_layer(fibers_0, x, y, z) for x, y, z in pts]
    v_f90 = [evaluate_micro_layer(fibers_90, x, y, z) for x, y, z in pts]
    v_p1 = [evaluate_micro_layer(pores, x, y, z) for x, y, z in pts]
    pores_99 = MicroLayerSpec(id="pores", kind="pores", scale_m=0.002, amplitude_m=0.0002, density=0.6, seed=99)
    v_p2 = [evaluate_micro_layer(pores_99, x, y, z) for x, y, z in pts]
    assert v_f0 != v_f90
    assert v_p1 != v_p2
    assert any(abs(v) > 1e-6 for v in v_p1)


# ---------------------------------------------------------- 5 & 6. Localized Displacement, Clamps & Post-Recheck


def test_localized_displacement_changes_silhouette_without_flat_bloat_or_joint_break() -> None:
    """F24 #5, #6 & Acceptance: ribs change silhouette, flats stay coarse, joints & neighbors stay safe."""
    # Solid box: +Z is active ribbed panel, -Z/+X/-X/+Y/-Y are untouched/protected.
    # Place a mating collar neighbor 2 mm above the right side of the +Z face (x >= 0.075).
    box = _make_box_mesh(size=(0.10, 0.06, 0.02), divs=(2, 2, 2))
    collar = _make_box_mesh(size=(0.03, 0.06, 0.01), origin=(0.075, 0.0, 0.022))
    neighbor = NeighborMesh(name="mating_collar", vertices=collar.vertices, faces=collar.faces)
    joint_zone = ProtectedZone(
        name="left_joint",
        kind="box",
        bounds_m=((0.0, 0.0, 0.019), (0.02, 0.06, 0.021)),
        fade_distance_m=0.008,
    )

    spec_normal = DisplacementSpec(
        id="top_ribs",
        region="cap:top",
        amplitude_m=0.003,
        wavelength_m=0.02,
        zero_level=0.0,
        pattern="ribs",
        rib_axis="x",
        samples_per_wavelength=4.0,
        protected_zones=(joint_zone,),
        min_remaining_thickness_m=0.004,
        min_neighbor_clearance_m=0.0005,
        max_subdivision_levels=3,
    )
    res_1 = apply_localized_displacement(box, spec_normal, neighbors=(neighbor,))
    ver_1 = res_1.verification

    # 1. Noticeable ribs genuinely change the silhouette (+Z extent grows!).
    assert ver_1.silhouette_delta_m >= 0.0025
    assert ver_1.manifold_ok and ver_1.flipped_faces == 0
    # 2. Protected joint zone has ZERO vertex drift.
    assert ver_1.protected_max_drift_m == 0.0
    assert ver_1.clamped_by_protected > 0
    # 3. No neighbor collisions & clearance preserved!
    assert ver_1.neighbor_collisions == ()
    assert ver_1.min_neighbor_clearance_after_m >= 0.00049
    # 4. Flat untouched regions (-Z bottom face) were NOT bloated!
    bottom_before = sum(1 for lbl in box.labels if lbl == "cap:bottom")
    bottom_after = sum(1 for lbl in res_1.high_source.labels if lbl == "cap:bottom")
    assert bottom_after == bottom_before

    # 5. Acceptance invariant: cranking relief strength 4x NEVER breaks the joint or causes collisions!
    spec_strong = DisplacementSpec(
        id="top_ribs_strong",
        region="cap:top",
        amplitude_m=0.012,
        wavelength_m=0.02,
        zero_level=0.0,
        pattern="ribs",
        rib_axis="x",
        samples_per_wavelength=4.0,
        protected_zones=(joint_zone,),
        min_remaining_thickness_m=0.004,
        min_neighbor_clearance_m=0.0005,
        max_subdivision_levels=3,
    )
    res_2 = apply_localized_displacement(box, spec_strong, neighbors=(neighbor,))
    assert res_2.verification.protected_max_drift_m == 0.0
    assert res_2.verification.neighbor_collisions == ()
    assert res_2.verification.min_neighbor_clearance_after_m >= 0.00049
    assert res_2.verification.clamped_by_neighbor > 0


def test_displacement_clamps_residual_thickness_gradient_and_enforces_budget() -> None:
    """F24 #5 & #6: inward displacement preserves min wall thickness, limits gradient, and honors triangle budget."""
    thin_slab = _make_box_mesh(size=(0.08, 0.08, 0.006), divs=(4, 4, 1))
    spec = DisplacementSpec(
        id="deep_carve",
        region="cap:top",
        amplitude_m=0.008,  # Deeper than the 6 mm slab!
        wavelength_m=0.02,
        zero_level=1.0,  # Purely inward carving
        max_gradient=1.0,
        samples_per_wavelength=3.0,
        min_remaining_thickness_m=0.003,
        max_subdivision_levels=2,
    )
    res = apply_localized_displacement(thin_slab, spec, height_fn=lambda _p: 0.0)
    assert res.verification.clamped_by_thickness > 0
    assert res.verification.min_wall_thickness_after_m >= 0.0029
    assert res.verification.manifold_ok and res.verification.flipped_faces == 0

    # Budget gate rejects mandatory over-budget subdivision BEFORE allocating!
    tiny_budget = DisplacementSpec(
        id="too_dense",
        region="cap:top",
        amplitude_m=0.001,
        wavelength_m=0.004,
        samples_per_wavelength=4.0,
        max_subdivision_levels=4,
        triangle_budget=120,
        mandatory=True,
    )
    with pytest.raises(MicroDetailBudgetError, match="budget is 120"):
        apply_localized_displacement(thin_slab, tiny_budget)


# ---------------------------------------------------------- 7 & 8. Anti-Double-Counting, Package & Anti-Aliasing


def test_no_double_application_and_high_vs_render_target_package_roundtrip(tmp_path: Path) -> None:
    """F24 #7 & #8: dense high_source strips displaced bands; render_target bakes surface diff; package round-trips."""
    # Direct double-application validator rejects overlapping IDs and overlapping frequency bands.
    bad_dup = FrequencyBandMap(
        mesh_cutoff_hz_m=60.0,
        bands=(
            FrequencyBand("displacement", 20.0, 60.0, ("ribs",)),
            FrequencyBand("normal_bump", 60.0, 200.0, ("ribs",)),
        ),
        detail_assignments={"ribs": "displacement"},
        normal_high_source_min_hz_m=60.0,
    )
    with pytest.raises(DoubleApplicationError, match="both geometry/displacement and dense normal_bump"):
        bad_dup.validate_no_double_application()

    bad_overlap = FrequencyBandMap(
        mesh_cutoff_hz_m=60.0,
        bands=(
            FrequencyBand("displacement", 20.0, 60.0, ("ribs",)),
            FrequencyBand("normal_bump", 40.0, 200.0, ("pores",)),
        ),
        detail_assignments={"ribs": "displacement", "pores": "normal_bump"},
        normal_high_source_min_hz_m=40.0,
    )
    with pytest.raises(DoubleApplicationError, match="overlapping"):
        bad_overlap.validate_no_double_application()

    # Allocate cleanly: ribs (displacement, ~50 cyc/m) + fine pores (normal_bump, 2000 cyc/m).
    entries = [
        DetailEntry(id="ribs", region="panel", characteristic_size_m=0.02, amplitude_m=0.002, view_distance_m=0.35),
        DetailEntry(id="pores", region="panel", characteristic_size_m=0.0005, amplitude_m=0.0001, view_distance_m=0.35),
    ]
    ledger = allocate_detail_representations(entries, mask_digest="b" * 64)
    fmap = ledger.frequency_map
    assert fmap.detail_assignments == {"ribs": "displacement", "pores": "normal_bump"}

    recipe = MaterialRecipe(
        id="ceramic_vase",
        substrate=SubstrateLayer(kind="ceramic", base_color="#d8d2c6", roughness=0.3, metallic=0.0),
    )
    rib_micro = MicroLayerSpec(id="ribs", kind="weave", scale_m=0.02, amplitude_m=0.002)
    pore_micro = MicroLayerSpec(id="pores", kind="pores", scale_m=0.0005, amplitude_m=0.0001)

    # Strict mode raises if caller attempts to also put displaced "ribs" into high_source normal chain!
    with pytest.raises(DoubleApplicationError, match="already represented by displacement"):
        compile_micro_detail_material(
            recipe, [rib_micro, pore_micro], frequency_map=fmap, target_mode="high_source", strict_frequency_check=True,
        )

    # Standard high_source mode strips "ribs" automatically and keeps only high-frequency "pores".
    high_graph = compile_micro_detail_material(
        recipe, [rib_micro, pore_micro], frequency_map=fmap, target_mode="high_source",
    )
    assert high_graph.metadata["applied_micro_layers"] == ["pores"]
    assert "ribs" in high_graph.metadata["excluded_micro_layers"]

    # Build displaced high_source vs simplified render_target and bake surface difference!
    base_patch = _make_uv_patch(width_m=0.12, height_m=0.12, nx=2, ny=2)
    disp_spec = DisplacementSpec(
        id="ribs", region="panel", amplitude_m=0.003, wavelength_m=0.03,
        zero_level=0.5, pattern="ribs", rib_axis="x", samples_per_wavelength=4.0, max_subdivision_levels=3,
    )
    disp_res = apply_localized_displacement(base_patch, disp_spec)
    diff_h, diff_nrm = bake_surface_difference_normal_map(
        disp_res.high_source,
        base_patch,
        width=64,
        height=64,
        physical_extent_m=(0.12, 0.12),
        frequency_band_hz_m=(20.0, 60.0),
    )
    assert max(diff_h.values) - min(diff_h.values) > 0.001
    # Baked surface-diff normal map has non-flat tilted normals!
    assert any(abs(nx) > 0.05 for nx, _ny, _nz in diff_nrm.normals)

    # Combine surface difference + fine micro normal via RNM for simplified render_target.
    fine_h = ScalarMap(
        width=64,
        height=64,
        values=tuple(
            evaluate_micro_layer(pore_micro, (x + 0.5) / 64 * 0.12, (y + 0.5) / 64 * 0.12)
            for y in range(64) for x in range(64)
        ),
        physical_extent_m=(0.12, 0.12),
        frequency_band_hz_m=(1000.0, 3000.0),
    )
    fine_nrm = height_to_normal_map(fine_h)
    combined_rt_nrm = combine_normal_maps_rnm(diff_nrm, fine_nrm)

    rt_graph = compile_micro_detail_material(
        recipe,
        [pore_micro],
        frequency_map=fmap,
        target_mode="render_target",
        surface_diff_normal_image_id="rt_ribs_diff_nrm",
    )
    assert rt_graph.metadata["surface_diff_normal_image_id"] == "rt_ribs_diff_nrm"
    assert any(n.id == "rt_surface_diff_tex" for n in rt_graph.nodes)

    # Save & reload MicroDetailPackage (separate high_source & render_target + frequency map + mask digest).
    pkg = MicroDetailPackage(
        part_id="vase_body",
        high_source=disp_res.high_source,
        render_target=base_patch,
        ledger=ledger,
        frequency_map=fmap,
        mask_digest=ledger.mask_digest,
        high_source_normal_map=fine_nrm,
        render_target_normal_map=combined_rt_nrm,
    )
    pkg_dir = tmp_path / "vase_microdetail"
    pkg.save(pkg_dir)
    loaded = MicroDetailPackage.load(pkg_dir)
    assert loaded.high_source.topology_digest() == disp_res.high_source.topology_digest()
    assert loaded.render_target.topology_digest() == base_patch.topology_digest()
    assert len(loaded.high_source.faces) > len(loaded.render_target.faces)
    assert loaded.mask_digest == ledger.mask_digest
    assert loaded.frequency_map.to_dict() == fmap.to_dict()
    assert loaded.render_target_normal_map is not None
    assert loaded.render_target_normal_map.physical_extent_m == (0.12, 0.12)

    # Tampering with high_source.json must fail digest check loudly!
    bad_json = (pkg_dir / "high_source.json").read_text(encoding="utf-8").replace('"panel"', '"tampered"')
    (pkg_dir / "high_source.json").write_text(bad_json, encoding="utf-8")
    with pytest.raises(MicroDetailError, match="digest mismatch"):
        MicroDetailPackage.load(pkg_dir)


def test_resampling_preserves_physical_scale_and_prevents_moire() -> None:
    """F24 #8 & Acceptance: filtered downsampling preserves physical_extent_m and eliminates moire aliasing."""
    w_hi, h_hi = 256, 256
    extent = (0.20, 0.20)
    # 59 cycles across 256px (0.23 cycles/px -> exceeds 64px Nyquist of 32 cycles -> severe moire if unfiltered!).
    cycles = 59.0
    vals = tuple(
        0.001 * math.sin(2.0 * math.pi * cycles * (x + 0.5) / w_hi)
        * math.cos(2.0 * math.pi * cycles * (y + 0.5) / h_hi)
        for y in range(h_hi)
        for x in range(w_hi)
    )
    hi_map = ScalarMap(
        width=w_hi, height=h_hi, values=vals, physical_extent_m=extent, frequency_band_hz_m=(200.0, 350.0),
    )

    # Filtered resampling to 64x64 preserves exact physical extent and suppresses moire energy!
    lo_filtered = resample_scalar_map(hi_map, 64, 64)
    assert lo_filtered.physical_extent_m == extent
    assert lo_filtered.width == 64 and lo_filtered.height == 64

    # Naive nearest point-sampling produces strong aliased moire beating!
    naive_vals = tuple(
        hi_map.at(int((x + 0.5) * (w_hi / 64)), int((y + 0.5) * (h_hi / 64)))
        for y in range(64) for x in range(64)
    )
    lo_naive = ScalarMap(width=64, height=64, values=naive_vals, physical_extent_m=extent)
    metrics = measure_aliasing_ratio(lo_filtered, lo_naive)
    assert metrics["aliasing_reduction_ratio"] < 0.20, metrics

    # Normal map downsampling preserves physical extent and produces Toksvig roughness compensation.
    hi_nrm = height_to_normal_map(hi_map)
    lo_nrm = resample_normal_map(hi_nrm, 64, 64)
    assert lo_nrm.physical_extent_m == extent
    assert lo_nrm.toksvig_roughness_delta is not None
    assert max(lo_nrm.toksvig_roughness_delta) > 0.05


# ---------------------------------------------------------- 9. Grazing-Light Observability & Profile Guards


def test_grazing_observability_separates_camera_cannot_see_from_no_effect() -> None:
    """F24 #9: clearly distinguish 'effect_verified', 'no_effect', and 'camera_cannot_see'."""
    pores = DetailEntry(
        id="pores",
        region="cap:top",
        characteristic_size_m=0.001,
        amplitude_m=0.0002,
        view_distance_m=0.12,
    )
    pt = (0.05, 0.05, 0.02)
    normal = (0.0, 0.0, 1.0)
    rig = plan_grazing_closeup_rig(
        pt, normal, pores.characteristic_size_m, target_feature_px=6.0, resolution_x=128, resolution_y=128,
    )
    assert 3.0 <= rig.grazing_elevation_deg <= 25.0

    # Synthetic ON/OFF images: flat gray OFF vs speckled grazing-shadow ON.
    w, h = 128, 128
    flat_off = [(140, 140, 140)] * (w * h)
    textured_on = [
        (140 + (35 if ((x // 3 + y // 3) % 2 == 0) else -35),) * 3
        for y in range(h) for x in range(w)
    ]

    # 1. Close-up observable camera + actual texture difference -> effect_verified!
    rep_ok = compare_on_off_renders(
        pores, rig.camera, surface_point=pt, surface_normal=normal,
        image_off=(w, h, flat_off), image_on=(w, h, textured_on), light_direction=rig.light_direction,
    )
    assert rep_ok.status == "effect_verified"
    assert rep_ok.observability.observable is True
    assert rep_ok.roi_p95_abs_diff > 0.1

    # 2. Close-up observable camera + identical images -> no_effect!
    rep_none = compare_on_off_renders(
        pores, rig.camera, surface_point=pt, surface_normal=normal,
        image_off=(w, h, flat_off), image_on=(w, h, flat_off), light_direction=rig.light_direction,
    )
    assert rep_none.status == "no_effect"
    assert rep_none.observability.observable is True

    # 3. Distant camera (pores < 1.5 px) -> camera_cannot_see (NEVER falsely reported as no_effect!).
    far_cam = CameraSpec(location=(0.05, 0.05, 2.5), target=pt, resolution_x=128, resolution_y=128)
    rep_far = compare_on_off_renders(
        pores, far_cam, surface_point=pt, surface_normal=normal,
        image_off=(w, h, flat_off), image_on=(w, h, flat_off), light_direction=rig.light_direction,
    )
    assert rep_far.status == "camera_cannot_see"
    assert not rep_far.observability.observable
    assert any("below" in r for r in rep_far.observability.reasons)

    # 4. Back-facing camera -> camera_cannot_see!
    back_cam = CameraSpec(location=(0.05, 0.05, -0.05), target=pt, resolution_x=128, resolution_y=128)
    obs_back = analyze_detail_observability(pores, back_cam, surface_point=pt, surface_normal=normal)
    assert not obs_back.observable and not obs_back.facing_camera

    # 5. Occluded camera -> camera_cannot_see!
    blocker = _make_box_mesh(size=(0.10, 0.10, 0.005), origin=(0.0, 0.0, 0.03))
    obs_occ = analyze_detail_observability(pores, rig.camera, surface_point=pt, surface_normal=normal, occluder=blocker)
    assert not obs_occ.observable and obs_occ.occluded


def test_profile_validates_mesh_attributes_and_grazing_lighting(tmp_path: Path) -> None:
    """Blender RPC profile & assembly_limits validate F24 mesh_attributes and GRAZING lighting strictly."""
    profile = AssemblyProfile(root=tmp_path)
    check_lighting_budget("GRAZING", {"surface_point": [0, 0, 0], "surface_normal": [0, 0, 1], "elevation_deg": 14.0})
    with pytest.raises(ValueError, match="elevation_deg"):
        check_lighting_budget("GRAZING", {"elevation_deg": 85.0})

    validate_request(
        "set_lighting",
        {"rig": "GRAZING", "params": {"elevation_deg": 12.0, "key_energy": 5.0}},
        assembly=profile,
    )
    # Valid mesh_attributes matching vertex count.
    validate_request(
        "add_custom_mesh",
        {
            "name": "panel",
            "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            "faces": [[0, 1, 2]],
            "mesh_attributes": {"sf_mask_curvature": [0.5, 0.5, 0.5]},
        },
        assembly=profile,
    )
    # Length mismatch rejected!
    with pytest.raises(ProfileError, match="one float per vertex"):
        validate_request(
            "add_custom_mesh",
            {
                "name": "panel2",
                "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                "faces": [[0, 1, 2]],
                "mesh_attributes": {"sf_mask_curvature": [0.5, 0.5]},
            },
            assembly=profile,
        )
