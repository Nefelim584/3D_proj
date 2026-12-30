"""F25 unit, contract, budget, alignment, cage, audit, cache, normal-G and render parity tests."""

from __future__ import annotations

import math
import struct
import sys
import zlib
from pathlib import Path

import pytest

from shapeforge.bake import (
    BakeBudget,
    BakeBudgetError,
    BakeCache,
    BakeCancelledError,
    BakeCancelToken,
    BakeDependencies,
    BakeError,
    BakeJob,
    BakeValidationError,
    CageSpec,
    MeshBakeDescriptor,
    ProjectionPair,
    analyze_miss_mask,
    build_clearance_cage,
    channel_dependency_key,
    check_ao_not_baked_into_base_color,
    compare_procedural_vs_baked,
    pack_orm_pixels,
    plan_memory_batches,
    rasterize_uv_islands,
    recommended_padding_px,
    save_png_gray16,
    validate_bake_alignment,
    validate_baked_map,
    verify_normal_green_convention,
)
from shapeforge.blender.profile import AssemblyProfile, ProfileError, validate_request
from shapeforge.microdetail import NeighborMesh, ScalarMap, height_to_normal_map, load_png_rgb, save_png_rgb
from tests.test_microdetail import _make_box_mesh, _make_uv_patch

# ---------------------------------------------------------- 1. BakeJob, 2K/4K & Budget Batching


def test_bake_job_supports_2k_4k_and_enforces_budgets_and_colorspaces() -> None:
    """F25 #1 & #6: BakeJob replaces fixed 512px, enforces linear Non-Color and memory/texel budgets."""
    job_2k = BakeJob(
        id="vase_2k",
        source_mesh="vase_body",
        target_mesh="vase_body",
        mode="same_mesh",
        resolution=2048,
        channels=("base_color", "roughness", "metallic", "ao", "normal", "height"),
    )
    assert job_2k.resolution == 2048
    assert job_2k.padding_px == recommended_padding_px(2048) == 32
    assert job_2k.channel_colorspace("base_color") == "sRGB"
    assert job_2k.channel_colorspace("roughness") == "Non-Color"
    assert job_2k.channel_colorspace("normal") == "Non-Color"
    assert BakeJob.from_dict(job_2k.to_dict()).to_dict() == job_2k.to_dict()

    job_4k = BakeJob(
        id="vase_4k",
        source_mesh="vase_high",
        target_mesh="vase_low",
        mode="high_to_low",
        resolution=4096,
        channels=("base_color", "normal"),
        budget=BakeBudget(max_resolution=4096, max_memory_mb=512.0, max_total_texels=64 * 1024 * 1024),
    )
    assert job_4k.resolution == 4096
    assert job_4k.allowed_pairs == (ProjectionPair("vase_high", "vase_low"),)

    # Sequential / memory-bounded batching: 4K map needs ~320 MiB -> 1 map per batch under 512 MiB!
    batches_4k = plan_memory_batches(job_4k.channels, 4096, job_4k.budget)
    assert batches_4k == [("base_color",), ("normal",)]
    # 1K map needs ~20 MiB -> multiple channels fit in a bounded batch under 64 MiB.
    batches_1k = plan_memory_batches(
        ("base_color", "roughness", "metallic", "ao", "normal"),
        1024,
        BakeBudget(max_memory_mb=64.0),
    )
    assert len(batches_1k) == 2
    assert sum(len(b) for b in batches_1k) == 5

    # Invalid inputs & budget rejections:
    with pytest.raises(BakeError, match="same_mesh"):
        BakeJob(id="bad", source_mesh="a", target_mesh="b", mode="same_mesh")
    with pytest.raises(BakeError, match="high_to_low"):
        BakeJob(id="bad", source_mesh="a", target_mesh="a", mode="high_to_low")
    with pytest.raises(BakeError, match="Non-Color"):
        BakeJob(id="bad", source_mesh="a", target_mesh="a", colorspaces={"roughness": "sRGB"})
    with pytest.raises(BakeBudgetError, match="max_resolution"):
        BakeJob(id="too_big", source_mesh="a", target_mesh="a", resolution=2048, budget=BakeBudget(max_resolution=1024))
    with pytest.raises(BakeBudgetError, match="texels; budget"):
        BakeJob(
            id="too_many_tx",
            source_mesh="a",
            target_mesh="a",
            resolution=2048,
            channels=("base_color", "normal"),
            budget=BakeBudget(max_total_texels=4 * 1024 * 1024),
        )
    with pytest.raises(BakeBudgetError, match="exceeding budget"):
        BakeJob(id="oom", source_mesh="a", target_mesh="a", resolution=2048, budget=BakeBudget(max_memory_mb=32.0))


# ---------------------------------------------------------- 2. Alignment & Projection Pair Validation


def test_validate_bake_alignment_checks_coords_scale_normals_groups_and_pairs() -> None:
    """F25 #2: pre-render alignment catches mismatched origin, scale, normals, groups, pairs & cage."""
    high_mesh = _make_box_mesh(size=(0.10, 0.10, 0.10))
    low_mesh = _make_box_mesh(size=(0.10, 0.10, 0.10))
    src = MeshBakeDescriptor.from_mesh_surface("part_hi", high_mesh)
    tgt = MeshBakeDescriptor.from_mesh_surface("part_lo", low_mesh)

    job = BakeJob(
        id="xfer",
        source_mesh="part_hi",
        target_mesh="part_lo",
        mode="high_to_low",
        resolution=256,
        allowed_pairs=(ProjectionPair("part_hi", "part_lo"),),
    )
    ok_rep = validate_bake_alignment(job, src, tgt)
    assert ok_rep.ok, ok_rep.errors

    # Misaligned local origin & non-overlapping bounds:
    shifted_src = MeshBakeDescriptor.from_mesh_surface(
        "part_hi", _make_box_mesh(origin=(1.0, 0.0, 0.0)), location=(1.0, 0.0, 0.0),
    )
    bad_orig = validate_bake_alignment(job, shifted_src, tgt)
    assert not bad_orig.ok
    assert any("origins differ" in e for e in bad_orig.errors)
    assert any("bounds do not overlap" in e for e in bad_orig.errors)

    # Scale mismatch & negative/inverted scale:
    bad_scale = validate_bake_alignment(
        job,
        MeshBakeDescriptor.from_mesh_surface("part_hi", high_mesh, scale=(2.0, 1.0, 1.0)),
        tgt,
    )
    assert not bad_scale.ok and any("scale mismatch" in e for e in bad_scale.errors)

    neg_scale = validate_bake_alignment(
        job,
        MeshBakeDescriptor.from_mesh_surface("part_hi", high_mesh, scale=(-1.0, 1.0, 1.0)),
        tgt,
    )
    assert not neg_scale.ok and any("non-positive" in e for e in neg_scale.errors)

    # Unlisted projection pair rejected!
    restricted_job = BakeJob(
        id="xfer2",
        source_mesh="part_hi",
        target_mesh="part_lo",
        mode="high_to_low",
        resolution=256,
        allowed_pairs=(ProjectionPair("other_hi", "part_lo"),),
    )
    bad_pair = validate_bake_alignment(restricted_job, src, tgt)
    assert not bad_pair.ok and any("allowed_pairs" in e for e in bad_pair.errors)

    # Missing surface group on source rejected!
    mismatch_src = MeshBakeDescriptor.from_mesh_surface("part_hi", _make_box_mesh(face_labels={"+z": "renamed_top"}))
    bad_grp = validate_bake_alignment(job, mismatch_src, tgt)
    assert not bad_grp.ok and any("surface group" in e for e in bad_grp.errors)

    # Mismatched custom cage topology rejected!
    cage_job = BakeJob(
        id="xfer_cage",
        source_mesh="part_hi",
        target_mesh="part_lo",
        mode="high_to_low",
        resolution=256,
        cage=CageSpec(mode="custom_mesh", custom_mesh_name="bad_cage"),
    )
    bad_cage = MeshBakeDescriptor.from_mesh_surface("bad_cage", _make_box_mesh(divs=(2, 2, 2)))
    bad_cage_rep = validate_bake_alignment(cage_job, src, tgt, cage=bad_cage)
    assert not bad_cage_rep.ok and any("custom cage" in e for e in bad_cage_rep.errors)


# ---------------------------------------------------------- 3. Clearance Cage & Miss Mask


def test_clearance_cage_clamps_near_neighbor_and_miss_mask_counts_misses(tmp_path: Path) -> None:
    """F25 #3: auto-cage respects local neighbor gaps; custom inward cage rejected; miss mask counts misses."""
    target = _make_box_mesh(size=(0.10, 0.10, 0.04), origin=(0.0, 0.0, 0.0), divs=(2, 2, 1))
    # Place a neighbor 1.2 mm above the top (+Z) face!
    nb_box = _make_box_mesh(size=(0.10, 0.10, 0.02), origin=(0.0, 0.0, 0.0412))
    neighbor = NeighborMesh(name="adjacent_lid", vertices=nb_box.vertices, faces=nb_box.faces)

    cage = build_clearance_cage(target, max_extrusion_m=0.005, clearance_fraction=0.45, neighbors=(neighbor,))
    assert cage.clamped_vertices > 0
    assert cage.min_neighbor_gap_m == pytest.approx(0.0012, abs=1e-4)

    # Every top vertex (z == 0.04) must stay strictly below the 0.0412 neighbor plane!
    for tv, cv, ext in zip(target.vertices, cage.vertices, cage.per_vertex_extrusion_m, strict=True):
        if tv[2] > 0.039:
            assert ext <= 0.0012 * 0.45 + 1e-6
            assert cv[2] < 0.0410
        elif tv[2] < 0.001:
            # Bottom face far from neighbor keeps full 5 mm extrusion.
            assert ext == pytest.approx(0.005, abs=1e-6)

    # Custom cage pushed inward must be rejected!
    inward_verts = [(v[0] * 0.8 + 0.01, v[1] * 0.8 + 0.01, v[2] * 0.8 + 0.004) for v in target.vertices]
    with pytest.raises(BakeValidationError, match="lies inside target surface"):
        build_clearance_cage(target, custom_vertices=inward_verts)

    # Miss-mask counter & PNG export:
    uv_tris = [((0.1, 0.1), (0.9, 0.1), (0.9, 0.9)), ((0.1, 0.1), (0.9, 0.9), (0.1, 0.9))]
    grid = rasterize_uv_islands(uv_tris, 32, 32)
    # Mark upper-left corner inside UV as misses (0.0), rest as hits (1.0).
    hits = [0.0 if (y < 10 and x < 10) else 1.0 for y in range(32) for x in range(32)]
    miss_png = tmp_path / "miss_mask.png"
    rep = analyze_miss_mask(grid, hits, 32, 32, output_png=miss_png)
    assert rep.covered_texels > 400
    assert rep.missed_texels > 0
    assert 0.0 < rep.miss_rate < 0.5
    assert miss_png.is_file() and miss_png.stat().st_size > 100


# ---------------------------------------------------------- 4 & 5. ORM Packing, AO Check & Normal-G Polarity


def test_orm_packing_ao_double_bake_guard_and_normal_green_calibration(tmp_path: Path) -> None:
    """F25 #4 & #5: ORM R=AO/G=R/B=M, AO not baked into Base Color, and dome normal +Y polarity check."""
    w, h = 64, 64
    ao_px = [(200, 200, 200)] * (w * h)
    rg_px = [(90, 90, 90)] * (w * h)
    mt_px = [(240, 240, 240)] * (w * h)
    orm = pack_orm_pixels(w, h, ao_pixels=ao_px, roughness_pixels=rg_px, metallic_pixels=mt_px)
    assert orm[0] == (200, 90, 240)

    # Detect accidental AO double-bake into Base Color:
    grid = [0] * (w * h)
    varied_ao = [(80 if x < 32 else 245,) * 3 for _y in range(h) for x in range(w)]
    clean_bc = [(180, 160, 140)] * (w * h)
    ok_clean, _ = check_ao_not_baked_into_base_color(clean_bc, varied_ao, grid, expected_unlit_luma_0_1=0.65)
    assert ok_clean

    # Multiplied AO into Base Color must be caught!
    dirty_bc = [
        (round(180 * (a[0] / 255.0)), round(160 * (a[0] / 255.0)), round(140 * (a[0] / 255.0)))
        for a in varied_ao
    ]
    ok_dirty, msg_dirty = check_ao_not_baked_into_base_color(dirty_bc, varied_ao, grid, expected_unlit_luma_0_1=0.65)
    assert not ok_dirty and "baked twice" in msg_dirty

    # Convex dome normal calibration:
    # Build height dome centered at (0.5, 0.5) in top-down image coords (y=0 is top = V=1, y=h-1 is bottom = V=0).
    # Note: height_to_normal_map computes dh/dy in array-index direction (+y downward); flip ny for OpenGL +V up!
    dome_vals: list[float] = []
    for y in range(h):
        v = 1.0 - (y + 0.5) / h
        for x in range(w):
            u = (x + 0.5) / w
            r2 = (u - 0.5) ** 2 + (v - 0.5) ** 2
            dome_vals.append(0.015 * math.exp(-r2 / 0.03))
    # Exact analytical OpenGL (+Y up = +V) normal of dome: n = normalize(-dh/du, -dh/dv, 1)
    # On upper half (v > 0.5, y < h/2): dh/dv < 0 -> -dh/dv > 0 -> G > 128!
    # On lower half (v < 0.5, y > h/2): dh/dv > 0 -> -dh/dv < 0 -> G < 128!
    opengl_px: list[tuple[int, int, int]] = []
    dx_px: list[tuple[int, int, int]] = []
    for y in range(h):
        v = 1.0 - (y + 0.5) / h
        for x in range(w):
            u = (x + 0.5) / w
            r2 = (u - 0.5) ** 2 + (v - 0.5) ** 2
            e = math.exp(-r2 / 0.03)
            dh_du = 0.015 * e * (-2.0 * (u - 0.5) / 0.03)
            dh_dv = 0.015 * e * (-2.0 * (v - 0.5) / 0.03)
            nx, ny, nz = -dh_du, -dh_dv, 1.0
            ln = math.sqrt(nx * nx + ny * ny + nz * nz)
            nx, ny, nz = nx / ln, ny / ln, nz / ln
            opengl_px.append((
                round((nx * 0.5 + 0.5) * 255), round((ny * 0.5 + 0.5) * 255), round((nz * 0.5 + 0.5) * 255),
            ))
            dx_px.append((round((nx * 0.5 + 0.5) * 255), round((-ny * 0.5 + 0.5) * 255), round((nz * 0.5 + 0.5) * 255)))

    gl_rep = verify_normal_green_convention(opengl_px, w, h, expect_opengl=True)
    assert gl_rep.ok and gl_rep.detected_convention == "opengl_y_up"
    assert gl_rep.top_half_mean_g > gl_rep.bottom_half_mean_g + 4.0

    dx_rep = verify_normal_green_convention(dx_px, w, h, expect_opengl=True)
    assert not dx_rep.ok and dx_rep.detected_convention == "directx_y_down"

    # Also verify 16-bit PNG auxiliary writer produces valid PNG header (bit_depth=16).
    p16 = save_png_gray16(tmp_path / "height_16.png", 16, 16, [i / 255.0 for i in range(256)])
    raw = p16.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[24] == 16  # IHDR bit depth byte == 16!
    assert height_to_normal_map(ScalarMap(w, h, tuple(dome_vals), (0.1, 0.1))).width == w


def test_load_png_rgb_decodes_16bit_pngs_with_and_without_pillow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """load_png_rgb decodes 16-bit grayscale and RGB PNGs identically with or without Pillow."""
    # 1. 16-bit grayscale PNG written by save_png_gray16 (bit_depth=16, color_type=0).
    p16 = save_png_gray16(tmp_path / "gray16.png", 4, 1, [0.0, 0.25, 0.5, 1.0])
    w_pil, h_pil, px_pil = load_png_rgb(p16)
    assert (w_pil, h_pil) == (4, 1)
    assert px_pil == [(0, 0, 0), (64, 64, 64), (128, 128, 128), (255, 255, 255)]

    # 2. 16-bit RGB PNG with filter=1 (Sub) to exercise multi-byte bpp unfiltering in stdlib fallback.
    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw_row = struct.pack(">HHHHHH", 0x1020, 0x4080, 0xC000, 0x2010, 0x8040, 0xFF00)
    bpp = 6
    sub_row = bytes([1]) + bytes(
        raw_row[i] if i < bpp else ((raw_row[i] - raw_row[i - bpp]) & 0xFF)
        for i in range(len(raw_row))
    )
    rgb16 = tmp_path / "rgb16.png"
    rgb16.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 1, 16, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(sub_row))
        + _chunk(b"IEND", b"")
    )

    # Force pure-stdlib fallback (same path taken inside Blender 5.2.5 LTS without Pillow).
    monkeypatch.setitem(sys.modules, "PIL", None)
    monkeypatch.setitem(sys.modules, "PIL.Image", None)

    w_std, h_std, px_std = load_png_rgb(p16)
    assert (w_std, h_std) == (4, 1)
    assert px_std == px_pil

    w_rgb, h_rgb, px_rgb = load_png_rgb(rgb16)
    assert (w_rgb, h_rgb) == (2, 1)
    assert px_rgb == [(0x10, 0x40, 0xC0), (0x20, 0x80, 0xFF)]


# ---------------------------------------------------------- 7. Map Audits (Coverage, Bleed, Constant Guard)


def test_validate_baked_map_catches_bleed_empty_and_unexpected_constant() -> None:
    """F25 #7: verifies coverage, empty texels, cross-island bleed, seam diff & constant-channel guard."""
    # Two well-separated UV islands with clear gutter:
    good_tris = [
        ((0.05, 0.05), (0.40, 0.05), (0.40, 0.90)),
        ((0.05, 0.05), (0.40, 0.90), (0.05, 0.90)),
        ((0.60, 0.05), (0.95, 0.05), (0.95, 0.90)),
        ((0.60, 0.05), (0.95, 0.90), (0.60, 0.90)),
    ]
    w = h = 64
    good_grid = rasterize_uv_islands(good_tris, w, h)
    varied_px = [((x * 4) % 256, (y * 4) % 256, 140) for y in range(h) for x in range(w)]
    ok_audit = validate_baked_map("base_color", varied_px, w, h, expected_resolution=64, island_grid=good_grid)
    assert ok_audit.passed, ok_audit.violations

    # Unexpectedly constant channel fails unless allow_constant=True!
    flat_px = [(128, 128, 128)] * (w * h)
    bad_const = validate_baked_map(
        "roughness", flat_px, w, h, expected_resolution=64, island_grid=good_grid, allow_constant=False,
    )
    assert not bad_const.passed and any("unexpectedly constant" in v for v in bad_const.violations)
    ok_const = validate_baked_map(
        "roughness", flat_px, w, h, expected_resolution=64, island_grid=good_grid, allow_constant=True,
    )
    assert ok_const.passed

    # Empty (0,0,0) normal texel inside UV island fails!
    bad_nrm = [(128, 128, 255) if (x != 10 or y != 10) else (0, 0, 0) for y in range(h) for x in range(w)]
    bad_empty = validate_baked_map(
        "normal", bad_nrm, w, h, expected_resolution=64, island_grid=good_grid, allow_constant=True,
    )
    assert not bad_empty.passed and bad_empty.empty_covered_pixels == 1

    # Two DIFFERENT islands touching directly with zero gutter -> bleed violation!
    touching_tris = [
        ((0.1, 0.1), (0.5, 0.1), (0.5, 0.9)),
        ((0.1, 0.1), (0.5, 0.9), (0.1, 0.9)),
        ((0.501, 0.1), (0.9, 0.1), (0.9, 0.9)),
        ((0.501, 0.1), (0.9, 0.9), (0.501, 0.9)),
    ]
    touch_grid = rasterize_uv_islands(touching_tris, w, h, triangle_island_ids=[0, 0, 1, 1])
    bad_bleed = validate_baked_map("base_color", varied_px, w, h, expected_resolution=64, island_grid=touch_grid)
    assert not bad_bleed.passed and bad_bleed.island_bleed_pixels > 0


# ---------------------------------------------------------- 8. Per-Channel Dependency Cache


def test_per_channel_cache_isolates_tint_changes_and_invalidates_on_uv_topology(tmp_path: Path) -> None:
    """F25 #8: tint edit invalidates ONLY base_color; UV/topology edit invalidates ALL channels."""
    job = BakeJob(
        id="chair_leg",
        source_mesh="leg",
        target_mesh="leg",
        mode="same_mesh",
        resolution=256,
        channels=("base_color", "roughness", "metallic", "ao", "normal"),
    )
    deps_v1 = BakeDependencies(
        topology_digest="topo_1",
        uv_digest="uv_1",
        base_color_digest="tint_oak_light",
        roughness_digest="rough_satin",
        metallic_digest="metal_0",
        normal_digest="grain_nrm",
        ao_digest="ao_geom",
    )
    # 1. Change ONLY tint -> ONLY base_color key changes! Normal, AO, roughness, metallic stay cache hits!
    deps_tint = BakeDependencies(
        topology_digest="topo_1",
        uv_digest="uv_1",
        base_color_digest="tint_walnut_dark",
        roughness_digest="rough_satin",
        metallic_digest="metal_0",
        normal_digest="grain_nrm",
        ao_digest="ao_geom",
    )
    assert channel_dependency_key(job, "base_color", deps_v1) != channel_dependency_key(job, "base_color", deps_tint)
    for untouched in ("roughness", "metallic", "ao", "normal"):
        assert channel_dependency_key(job, untouched, deps_v1) == channel_dependency_key(job, untouched, deps_tint)

    # 2. Change UV or topology -> EVERY channel key invalidates!
    deps_uv = BakeDependencies(
        topology_digest="topo_1",
        uv_digest="uv_2_repacked",
        base_color_digest="tint_oak_light",
        roughness_digest="rough_satin",
        metallic_digest="metal_0",
        normal_digest="grain_nrm",
        ao_digest="ao_geom",
    )
    for ch in job.channels:
        assert channel_dependency_key(job, ch, deps_v1) != channel_dependency_key(job, ch, deps_uv)

    # 3. Disk cache stores, verifies SHA-256 on lookup, and rejects corrupted entries!
    cache = BakeCache(tmp_path / "cache")
    src_png = save_png_rgb(tmp_path / "nrm.png", 8, 8, [(128, 128, 255)] * 64)
    n_key = channel_dependency_key(job, "normal", deps_v1)
    cached = cache.store("leg", "normal", n_key, src_png)
    assert cache.lookup("leg", "normal", n_key) == cached

    # Corrupting cached file causes safe cache miss (never silently reused!).
    cached.write_bytes(b"corrupted")
    assert cache.lookup("leg", "normal", n_key) is None


# ---------------------------------------------------------- 9. Procedural vs Baked Parity, Cancel & Profile


def test_procedural_vs_baked_parity_cancel_token_and_profile_confinement(tmp_path: Path) -> None:
    """F25 #9 & #6: render parity detects color/shading/effect loss; cancel fires cleanly; profile confines paths."""
    w = h = 64
    neutral_proc = [(160, 140, 120)] * (w * h)
    neutral_baked_ok = [(162, 141, 119)] * (w * h)
    dir_proc = [((180 if (x // 4 + y // 4) % 2 == 0 else 110),) * 3 for y in range(h) for x in range(w)]
    dir_baked_ok = [((176 if (x // 4 + y // 4) % 2 == 0 else 114),) * 3 for y in range(h) for x in range(w)]

    rep_ok = compare_procedural_vs_baked(
        procedural_neutral=(w, h, neutral_proc),
        baked_neutral=(w, h, neutral_baked_ok),
        procedural_directional=(w, h, dir_proc),
        baked_directional=(w, h, dir_baked_ok),
    )
    assert rep_ok.passed and rep_ok.effect_loss_tiles == ()

    # Baked render that flattened out all relief under directional lighting must fail with effect_loss_tiles!
    dir_baked_flat = [(145, 145, 145)] * (w * h)
    rep_lost = compare_procedural_vs_baked(
        procedural_neutral=(w, h, neutral_proc),
        baked_neutral=(w, h, neutral_baked_ok),
        procedural_directional=(w, h, dir_proc),
        baked_directional=(w, h, dir_baked_flat),
    )
    assert not rep_lost.passed and len(rep_lost.effect_loss_tiles) > 10

    # Cancel token raises BakeCancelledError deterministically.
    tok = BakeCancelToken()
    tok.raise_if_cancelled()
    tok.cancel("user abort")
    with pytest.raises(BakeCancelledError, match="user abort"):
        tok.raise_if_cancelled()

    # Profile validation confines bake_pbr_job paths to workspace!
    profile = AssemblyProfile(root=tmp_path)
    (tmp_path / "bakes").mkdir()
    validate_request(
        "bake_pbr_job",
        {
            "job": {"id": "j1", "source_mesh": "a", "target_mesh": "a"},
            "output_dir": str(tmp_path / "bakes"),
            "glb_path": str(tmp_path / "bakes" / "out.glb"),
        },
        assembly=profile,
    )
    with pytest.raises(ProfileError, match="inside the assembly workspace"):
        validate_request(
            "bake_pbr_job",
            {
                "job": {"id": "j1", "source_mesh": "a", "target_mesh": "a"},
                "output_dir": str(tmp_path.parent / "escape"),
            },
            assembly=profile,
        )
    assert _make_uv_patch().faces
