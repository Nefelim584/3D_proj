"""F26 unit, contract, invalidation, locked-camera, auto-framing, coverage, material, and VLM packaging tests."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from shapeforge.blender.profile import AssemblyProfile, ProfileError, validate_request
from shapeforge.microdetail import MeshSurface, load_png_rgb, save_png_rgb
from shapeforge.review_bundle import (
    ColorManagementSpec,
    DiagnosticColorMisuseError,
    FocusTarget,
    LightingSpec,
    PassArtifact,
    VerdictTransferError,
    ViewBudget,
    VlmProfile,
    analyze_view_masks,
    annotate_closeup_scalebar,
    annotate_context_roi,
    assert_verdict_transferable,
    audit_lit_appearance,
    audit_shader_parameters,
    build_camera_lock,
    build_standard_views,
    compute_scene_dependencies,
    deterministic_id_color,
    evaluate_coverage,
    extract_focus_targets,
    load_png_gray16,
    load_review_bundle,
    package_for_vlm,
    plan_adaptive_extra_views,
    plan_focus_views,
    render_blockout_bundle,
    require_real_color_evidence,
    select_standard_view_names,
    stage_policy,
    transform_mesh_to_world,
    validate_verdict_against,
)


def _box_mesh(sx: float, sy: float, sz: float) -> tuple[list[list[float]], list[list[int]]]:
    """Axis-aligned box spanning [0..sx, 0..sy, 0..sz] with outward CCW triangles."""
    v = [
        [0.0, 0.0, 0.0],
        [sx, 0.0, 0.0],
        [sx, sy, 0.0],
        [0.0, sy, 0.0],
        [0.0, 0.0, sz],
        [sx, 0.0, sz],
        [sx, sy, sz],
        [0.0, sy, sz],
    ]
    f = [
        [0, 2, 1], [0, 3, 2],  # bottom (-Z)
        [4, 5, 6], [4, 6, 7],  # top (+Z)
        [0, 1, 5], [0, 5, 4],  # front (-Y)
        [2, 3, 7], [2, 7, 6],  # back (+Y)
        [1, 2, 6], [1, 6, 5],  # right (+X)
        [3, 0, 4], [3, 4, 7],  # left (-X)
    ]
    return v, f


def _make_two_part_scene(
    *,
    roll_deg: float = 0.0,
    top_scale: float = 1.0,
    base_color: str = "#8a5a32",
    thin_plate: bool = False,
) -> dict[str, Any]:
    bv, bf = _box_mesh(0.20, 0.16, 0.08)
    tz = 0.006 if thin_plate else 0.04
    tv, tf = _box_mesh(0.10 * top_scale, 0.10 * top_scale, tz)
    return {
        "schema_version": 1,
        "prompt": "wooden block with mounted bracket",
        "plan": {
            "name": "bracket_block",
            "parts": [
                {"id": "base", "size_m": [0.20, 0.16, 0.08]},
                {"id": "bracket", "size_m": [0.10 * top_scale, 0.10 * top_scale, tz]},
            ],
            "instances": [
                {"id": "base_0", "part": "base"},
                {"id": "bracket_0", "part": "bracket"},
            ],
        },
        "parts": [
            {
                "part_id": "base",
                "geometry": {
                    "vertices_m": bv,
                    "faces": bf,
                    "seams": [[0, 4], [1, 5]],
                    "uvs": [[0.0, 0.0]] * len(bv),
                },
                "material": {"base_color": base_color, "roughness": 0.55, "metallic": 0.0},
            },
            {
                "part_id": "bracket",
                "geometry": {
                    "vertices_m": tv,
                    "faces": tf,
                    "seams": [[0, 1]],
                    "uvs": [[0.0, 0.0]] * len(tv),
                },
                "material": {"base_color": "#b0b4ba", "roughness": 0.30, "metallic": 0.85},
            },
        ],
        "instances": [
            {"id": "base_0", "part": "base", "location": [0.0, 0.0, 0.04], "rotation": [0.0, 0.0, 0.0]},
            {
                "id": "bracket_0",
                "part": "bracket",
                "location": [0.0, 0.0, 0.08 + tz * 0.5],
                "rotation": [0.0, 0.0, roll_deg],
            },
        ],
    }


def _surface_from_box(
    sx: float, sy: float, sz: float, *, location: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> MeshSurface:
    v, f = _box_mesh(sx, sy, sz)
    local = MeshSurface(
        vertices=tuple((p[0], p[1], p[2]) for p in v),
        faces=tuple((t[0], t[1], t[2]) for t in f),
        labels=("box",) * len(f),
    )
    return transform_mesh_to_world(local, location=location, pivot=(sx * 0.5, sy * 0.5, sz * 0.5))


# ------------------------------------ 1. Dependency Hashing & Verdict Guard


def test_verdict_invalidated_by_roll_baked_map_camera_material_and_stage(tmp_path: Path) -> None:
    scene_v1 = _make_two_part_scene(roll_deg=0.0)
    map_path = tmp_path / "base_color.png"
    save_png_rgb(map_path, 8, 8, [(140, 90, 50)] * 64)

    lock = build_camera_lock((-0.12, -0.10, 0.0), (0.12, 0.10, 0.14), resolution_x=128, resolution_y=128)
    cams = build_standard_views(lock, stage="micro")
    lights = {c.view_id: LightingSpec(rig="THREE_POINT") for c in cams}
    rset = {"stage": "micro", "samples": 32, "cm": ColorManagementSpec().to_dict()}

    deps_v1 = compute_scene_dependencies(
        scene_v1, stage="micro", cameras=cams, lighting=lights, render_settings=rset,
        baked_maps={"base:base_color": map_path},
    )
    # Build a blockout bundle to issue a real bound verdict, then test against deps_v1.
    b1 = render_blockout_bundle(scene_v1, tmp_path / "b1", bundle_id="rev1", camera_lock=lock, resolution=(96, 96))
    verdict_b1 = b1.issue_verdict("v1", "approved", part_ids=("base", "bracket"))
    assert assert_verdict_transferable(verdict_b1, b1).valid

    # A. Changing final roll invalidates poses_digest while keeping candidate_digest unchanged!
    scene_roll = _make_two_part_scene(roll_deg=18.5)
    b2_roll = render_blockout_bundle(
        scene_roll, tmp_path / "b2_roll", bundle_id="rev2_roll", camera_lock=lock, resolution=(96, 96),
    )
    assert b2_roll.dependencies.candidate_digest == b1.dependencies.candidate_digest
    assert b2_roll.dependencies.poses_digest != b1.dependencies.poses_digest
    rep_roll = validate_verdict_against(verdict_b1, b2_roll.dependencies, current_bundle=b2_roll)
    assert not rep_roll.valid
    assert "poses_digest" in rep_roll.stale_dependencies
    with pytest.raises(VerdictTransferError, match="poses_digest"):
        assert_verdict_transferable(verdict_b1, b2_roll)

    # B. Changing a baked map file on disk invalidates bake_maps_digest!
    save_png_rgb(map_path, 8, 8, [(141, 90, 50)] * 64)
    deps_map_changed = compute_scene_dependencies(
        scene_v1, stage="micro", cameras=cams, lighting=lights, render_settings=rset,
        baked_maps={"base:base_color": map_path},
    )
    assert deps_map_changed.bake_maps_digest != deps_v1.bake_maps_digest
    verdict_v1 = replace(verdict_b1, bundle_digest=deps_v1.bundle_digest, dependencies=deps_v1, evidence_digests={})
    rep_map = validate_verdict_against(verdict_v1, deps_map_changed)
    assert not rep_map.valid
    assert "bake_maps_digest" in rep_map.stale_dependencies

    # C. Changing a camera invalidates cameras_digest and the cited view!
    moved_cams = list(cams)
    loc0 = moved_cams[0].location
    moved_cams[0] = replace(moved_cams[0], location=(loc0[0] + 0.05, loc0[1], loc0[2]))
    deps_cam_changed = compute_scene_dependencies(
        scene_v1, stage="micro", cameras=moved_cams, lighting=lights, render_settings=rset,
        baked_maps={"base:base_color": map_path},
    )
    verdict_cam_base = replace(
        verdict_b1,
        bundle_digest=deps_map_changed.bundle_digest,
        dependencies=deps_map_changed,
        evidence_digests={},
    )
    rep_cam = validate_verdict_against(verdict_cam_base, deps_cam_changed)
    assert not rep_cam.valid
    assert "cameras_digest" in rep_cam.stale_dependencies

    # D. Changing material color or detail_level invalidates verdict!
    scene_mat = _make_two_part_scene(roll_deg=0.0, base_color="#335577")
    deps_mat = compute_scene_dependencies(
        scene_mat, stage="micro", cameras=cams, lighting=lights, render_settings=rset,
    )
    assert deps_mat.materials_digest != deps_v1.materials_digest
    deps_stage = compute_scene_dependencies(
        scene_v1, stage="secondary", cameras=cams, lighting=lights, render_settings=rset,
    )
    assert "detail_level" in deps_v1.diff(deps_stage)


# ------------------------------------ 2. Stage Policies & Locked Cameras


def test_stage_render_policies_match_f26_progression() -> None:
    p_blk = stage_policy("blockout")
    p_pri = stage_policy("primary")
    p_sec = stage_policy("secondary")
    p_mic = stage_policy("micro")

    assert p_blk.use_ortho_standard_views and not p_blk.use_final_materials and not p_blk.use_baked_export
    assert "neutral_geometry" in p_pri.passes and not p_pri.use_final_materials
    assert p_sec.include_focus_closeups and "changed_region" in p_sec.focus_kinds and "material_id" in p_sec.passes
    assert p_mic.use_final_materials and p_mic.use_baked_export and p_mic.include_grazing_light
    micro_required = {
        "color", "grazing_color", "neutral_geometry", "silhouette",
        "depth", "normal", "instance_id", "material_id",
    }
    assert micro_required <= set(p_mic.passes)
    assert p_mic.color_management.is_neutral_calibrated


def test_locked_cameras_preserve_scale_across_shrunk_revision(tmp_path: Path) -> None:
    # Revision A: full-size top bracket; Revision B: top bracket shrunk 50%.
    scene_a = _make_two_part_scene(top_scale=1.0)
    scene_b = _make_two_part_scene(top_scale=0.5)
    lock = build_camera_lock((-0.12, -0.10, 0.0), (0.12, 0.10, 0.14), resolution_x=128, resolution_y=128)

    ba = render_blockout_bundle(scene_a, tmp_path / "rev_a", camera_lock=lock, resolution=(128, 128))
    bb = render_blockout_bundle(scene_b, tmp_path / "rev_b", camera_lock=lock, resolution=(128, 128))

    # Every standard view MUST keep identical camera parameters and scale across revisions.
    cams_a = {v.view_id: v.camera for v in ba.views if v.camera.kind == "standard"}
    cams_b = {v.view_id: v.camera for v in bb.views if v.camera.kind == "standard"}
    assert set(cams_a) == {"front", "side", "top", "three_quarter"}
    assert set(cams_b) == set(cams_a)
    for vid in cams_a:
        assert cams_a[vid].location == cams_b[vid].location
        assert cams_a[vid].ortho_scale_m == cams_b[vid].ortho_scale_m
        assert cams_a[vid].pixels_per_meter_at() == pytest.approx(cams_b[vid].pixels_per_meter_at())

    # Because frames are NOT independently re-normalized, bracket_0 visible pixels in TOP view MUST drop ~4x!
    vis_a_top = next(
        m.visible_pixels for m in ba.visibility_metrics if m.view_id == "top" and m.instance_id == "bracket_0"
    )
    vis_b_top = next(
        m.visible_pixels for m in bb.visibility_metrics if m.view_id == "top" and m.instance_id == "bracket_0"
    )
    assert vis_a_top > 200
    assert 0.15 < (vis_b_top / vis_a_top) < 0.40


def test_back_and_bottom_views_added_when_features_face_back_or_bottom() -> None:
    back_feat = FocusTarget(
        target_id="rear_slot", kind="detail_feature", part_ids=("p",), instance_ids=("i",),
        center_m=(0.0, 0.1, 0.05), normal=(0.0, 1.0, 0.0), extent_m=(0.02, 0.01, 0.02),
        characteristic_size_m=0.004,
    )
    bottom_feat = FocusTarget(
        target_id="foot_pad", kind="detail_feature", part_ids=("p",), instance_ids=("i",),
        center_m=(0.0, 0.0, 0.0), normal=(0.0, 0.0, -1.0), extent_m=(0.02, 0.02, 0.01),
        characteristic_size_m=0.004,
    )
    assert select_standard_view_names() == ("front", "side", "top", "three_quarter")
    assert select_standard_view_names(focus_targets=(back_feat, bottom_feat)) == (
        "front", "side", "top", "three_quarter", "back", "bottom",
    )


# --------------------------- 3. Auto-Framing Joints, Seams, Thin Walls & DetailLedger


def test_auto_framing_extracts_all_target_kinds_and_annotates_scale(tmp_path: Path) -> None:
    scene = _make_two_part_scene(thin_plate=True)
    ledger = {
        "planned": ["groove_rim"],
        "geometry": ["groove_rim"],
        "micro_specs": {
            "groove_rim": {
                "part_id": "base",
                "origin_m": [0.10, 0.0, 0.06],
                "normal": [0.0, -1.0, 0.2],
                "characteristic_size_m": 0.004,
                "priority": "requested",
            }
        },
    }
    world = {
        "base_0": ("base", _surface_from_box(0.20, 0.16, 0.08, location=(0.0, 0.0, 0.04))),
        "bracket_0": ("bracket", _surface_from_box(0.10, 0.10, 0.006, location=(0.0, 0.0, 0.083))),
    }
    targets = extract_focus_targets(
        world,
        seams_by_instance={"base_0": [(0, 4), (1, 5)]},
        detail_ledger=ledger,
        changed_regions=[
            {
                "id": "bevel_fix",
                "part_ids": ["bracket"],
                "instance_ids": ["bracket_0"],
                "center_m": [0.05, -0.05, 0.083],
                "normal": [0.6, -0.6, 0.5],
                "extent_m": [0.02, 0.02, 0.01],
                "characteristic_size_m": 0.003,
            }
        ],
    )
    kinds = {t.kind for t in targets}
    assert {"joint", "seam", "thin_wall", "detail_feature", "changed_region"} <= kinds

    lock = build_camera_lock((-0.12, -0.10, 0.0), (0.12, 0.10, 0.10), resolution_x=256, resolution_y=256)
    std = build_standard_views(lock, stage="secondary")
    pairs = plan_focus_views(targets, std, closeup_resolution=(256, 256), min_feature_px=10.0)
    assert len(pairs) == len(targets)
    for fp in pairs:
        assert fp.scale.zoom_factor_vs_context > 1.2
        assert fp.scale.scale_bar_px >= 16
        assert "mm" in fp.scale.scale_bar_label or "m" in fp.scale.scale_bar_label
        assert fp.closeup_camera.clip_start <= 0.001
        assert fp.target.characteristic_size_m * fp.scale.pixels_per_meter >= 6.0

    # Render blockout WITH focus closeups and verify overlays + untouched originals + 16-bit depth!
    bundle = render_blockout_bundle(
        scene,
        tmp_path / "focused",
        include_focus_closeups=True,
        detail_ledger=ledger,
        resolution=(128, 128),
    )
    assert len(bundle.focus_pairs) >= 3
    loaded = load_review_bundle(tmp_path / "focused", verify_files=True)
    assert len(loaded["part_reports"]) == 2
    for pid in ("base", "bracket"):
        pr = loaded["part_reports"][pid]
        assert len(pr["overview_views"]) >= 4
        assert len(pr["closeup_views"]) >= 1
        assert len(pr["maps"]) >= 4
        # Every linked file in per-part report must actually exist on disk!
        for entry in pr["overview_views"] + pr["closeup_views"] + pr["maps"]:
            assert (tmp_path / "focused" / entry["path"]).is_file()
        cu0 = pr["closeup_views"][0]
        assert (tmp_path / "focused" / cu0["scalebar_overlay_path"]).is_file()
        assert (tmp_path / "focused" / cu0["context_overlay_path"]).is_file()

    # Verify lossless 16-bit depth PNG decoding on front view.
    front_view = next(v for v in bundle.views if v.view_id == "front")
    dw, dh, depth_samples = load_png_gray16(tmp_path / "focused" / front_view.passes["depth"].path)
    assert (dw, dh) == (128, 128)
    assert min(depth_samples) < 65535 and max(depth_samples) == 65535


# ---------------------------- 4. Separate Passes & Anti-ID-Color-Misuse


def test_diagnostic_id_passes_cannot_be_used_for_real_color_verification(tmp_path: Path) -> None:
    id_art = PassArtifact(
        pass_kind="instance_id",
        path="originals/front__instance_id.png",
        width=64,
        height=64,
        color_verified_source=True,  # Must be forcibly overridden to False!
    )
    assert id_art.is_diagnostic_id is True
    assert id_art.color_verified_source is False

    for bad_kind in ("instance_id", "material_id", "neutral_geometry", "silhouette", "depth", "normal"):
        art = PassArtifact(pass_kind=bad_kind, path=f"originals/front__{bad_kind}.png", width=64, height=64)  # type: ignore[arg-type]
        with pytest.raises(DiagnosticColorMisuseError):
            require_real_color_evidence(art)

    for ok_kind in ("color", "grazing_color", "baked_color"):
        art = PassArtifact(pass_kind=ok_kind, path=f"originals/front__{ok_kind}.png", width=64, height=64)  # type: ignore[arg-type]
        assert require_real_color_evidence(art) is art

    # Attempting lit appearance audit on an ID pass raises immediately!
    px = [(224, 64, 64)] * 64
    with pytest.raises(DiagnosticColorMisuseError):
        audit_lit_appearance("m1", "front", px, px, (224, 64, 64), color_pass_kind="instance_id")

    # Non-destructive overlay helpers leave source image byte-identical.
    src = tmp_path / "src.png"
    save_png_rgb(src, 64, 64, [(120, 120, 120)] * (64 * 64))
    before_bytes = src.read_bytes()
    annotate_context_roi(src, tmp_path / "roi.png", (10, 10, 40, 40))
    from shapeforge.review_bundle import ScaleAnnotation
    annotate_closeup_scalebar(
        src,
        tmp_path / "bar.png",
        ScaleAnnotation(0.1, 0.05, 0.05, 1280.0, 0.78, 3.0, 0.01, 20, "10 mm"),
    )
    assert src.read_bytes() == before_bytes
    assert load_png_rgb(tmp_path / "roi.png")[2] != load_png_rgb(src)[2]
    assert load_png_rgb(tmp_path / "bar.png")[2] != load_png_rgb(src)[2]


# ------------------------ 5. Mask Coverage, Adaptive Views & Missing Evidence


def test_mask_coverage_triggers_adaptive_extra_view_and_marks_missing_evidence() -> None:
    # Big shield plate in front of a small rear lug, plus a completely sealed interior core.
    world = {
        "shield": ("shield", _surface_from_box(0.40, 0.02, 0.40, location=(0.0, 0.0, 0.20))),
        "rear_lug": ("lug", _surface_from_box(0.08, 0.04, 0.08, location=(0.0, 0.05, 0.20))),
        "sealed_core": ("core", _surface_from_box(0.01, 0.005, 0.01, location=(0.0, 0.0, 0.20))),
    }
    palette = {k: deterministic_id_color(i + 1) for i, k in enumerate(sorted(world))}
    i2p = {k: v[0] for k, v in world.items()}
    lock = build_camera_lock((-0.22, -0.05, 0.0), (0.22, 0.10, 0.42), resolution_x=128, resolution_y=128)
    front_only = build_standard_views(lock, stage="primary", view_names=("front",))

    # Synthetic front mask: only shield is visible; rear_lug & sealed_core have 0 visible pixels!
    mask_px = [palette["shield"]] * 4000 + [(0, 0, 0)] * (128 * 128 - 4000)
    vis = analyze_view_masks(
        "front", mask_px, 128, 128, palette, i2p,
        unoccluded_pixels_by_instance={"shield": 4000, "rear_lug": 400, "sealed_core": 80},
    )
    cov0 = evaluate_coverage(vis)
    by_id0 = {c.subject_id: c for c in cov0}
    assert by_id0["shield"].coverage_status == "covered"
    assert by_id0["rear_lug"].coverage_status == "missing_evidence"
    assert by_id0["sealed_core"].coverage_status == "missing_evidence"

    # With budget allowing extra views, planner adds a back view resolving rear_lug!
    extra_cams, exhausted = plan_adaptive_extra_views(
        cov0, world, lock, front_only, ViewBudget(max_extra_views=2, max_total_views=6), stage="primary",
    )
    assert len(extra_cams) >= 1
    assert any(c.view_id in ("back", "three_quarter_back", "extra_rear_lug") for c in extra_cams)

    # With budget=0 extra views, planner adds nothing and marks budget_exhausted!
    extra_none, exhausted_zero = plan_adaptive_extra_views(
        cov0, world, lock, front_only, ViewBudget(max_extra_views=0, max_total_views=4), stage="primary",
    )
    assert extra_none == ()
    assert exhausted_zero is True
    cov_exhausted = evaluate_coverage(vis, extra_view_budget_exhausted=True)
    rear_summary = next(c for c in cov_exhausted if c.subject_id == "rear_lug")
    assert rear_summary.coverage_status == "missing_evidence"
    assert "budget_exhausted" in (rear_summary.missing_evidence_reason or "")


# ----------------------- 6. Separated Shader vs Lit Appearance & VLM Packaging


def test_shader_audit_and_lit_appearance_remain_strictly_separate() -> None:
    mcode = (64, 192, 96)
    mat_mask = [mcode] * 100
    # Case 1: Physically valid shader, but blown-out white lit render -> shader OK, lit FAILED!
    sh_ok = audit_shader_parameters("wood", "base", {"base_color": "#8a5a32", "roughness": 0.55, "metallic": 0.0})
    lit_blown = audit_lit_appearance(
        "wood", "front", [(255, 255, 255)] * 100, mat_mask, mcode,
        declared_base_color_hex="#8a5a32",
    )
    assert sh_ok.status == "ok"
    assert lit_blown.status == "failed"
    assert any("clipped" in v for v in lit_blown.violations)

    # Case 2: Invalid shader (roughness > 1), but well-exposed lit render -> shader FAILED, lit OK!
    sh_bad = audit_shader_parameters("bad", "base", {"base_color": "#8a5a32", "roughness": 1.6, "metallic": 0.0})
    grazing_px = [(80, 50, 30) if i % 2 == 0 else (180, 120, 75) for i in range(100)]
    lit_ok = audit_lit_appearance(
        "bad", "front", [(140, 95, 58)] * 100, mat_mask, mcode,
        declared_base_color_hex="#8a5a32",
        grazing_color_rgb=grazing_px,
    )
    assert sh_bad.status == "failed"
    assert lit_ok.status == "ok"
    assert lit_ok.grazing_contrast_p95 is not None and lit_ok.grazing_contrast_p95 > 0.25

    # Case 3: Non-neutral exposure violates lit calibration; too few pixels -> unverified!
    lit_bad_cm = audit_lit_appearance(
        "wood", "front", [(140, 95, 58)] * 100, mat_mask, mcode,
        color_management=ColorManagementSpec(exposure=1.5),
    )
    assert lit_bad_cm.status == "failed"
    lit_unv = audit_lit_appearance(
        "wood", "front", [(140, 95, 58)] * 10, [mcode] * 10, mcode, min_visible_pixels=32,
    )
    assert lit_unv.status == "unverified"


def test_vlm_packaging_preserves_originals_and_never_collages_closeups(tmp_path: Path) -> None:
    scene = _make_two_part_scene(thin_plate=True)
    bundle = render_blockout_bundle(
        scene, tmp_path / "vlm_test", include_focus_closeups=True, resolution=(512, 512),
    )
    tight = VlmProfile(
        name="compact_local",
        max_image_edge_px=512,
        tile_size_px=256,
        tokens_per_tile=144,
        max_images_per_call=2,
        max_vision_tokens_per_call=1200,
        min_feature_px_after_scale=8.0,
        allow_overview_collage=True,
        min_collage_cell_px=384,
    )
    pkg = package_for_vlm(
        bundle.views, stage="secondary", profile=tight,
        focus_pairs=bundle.focus_pairs, coverage_metrics=bundle.visibility_metrics,
    )
    # Every original frame is preserved in preserved_originals.
    assert len(pkg.preserved_originals) == sum(len(v.passes) for v in bundle.views)
    # Every packet respects max_images_per_call & token budget.
    for pkt in pkg.packets:
        assert len(pkt.images) <= tight.max_images_per_call
        assert pkt.total_estimated_tokens <= tight.max_vision_tokens_per_call
        if pkt.purpose == "focus_inspection":
            for im in pkt.images:
                assert im.is_collage is False
                assert im.collage_forbidden_reason is not None
                assert im.scale_factor >= 0.75


def test_profile_confinement_for_render_review_bundle(tmp_path: Path) -> None:
    profile = AssemblyProfile(root=tmp_path)
    out_dir = tmp_path / "rev"
    out_dir.mkdir()
    glb = tmp_path / "model.glb"
    glb.write_bytes(b"glTF")

    validate_request(
        "render_review_bundle",
        {
            "request": {"stage": "micro", "baked_glb_path": str(glb), "resolution": [256, 256]},
            "output_dir": str(out_dir),
        },
        assembly=profile,
    )
    with pytest.raises(ProfileError):
        validate_request(
            "render_review_bundle",
            {"request": {"stage": "micro"}, "output_dir": str(tmp_path.parent / "escape")},
            assembly=profile,
        )
    with pytest.raises(ProfileError):
        validate_request(
            "render_review_bundle",
            {
                "request": {"stage": "micro", "baked_glb_path": str(tmp_path.parent / "escape.glb")},
                "output_dir": str(out_dir),
            },
            assembly=profile,
        )
    assert json.dumps(deterministic_id_color(17))
