"""Real-Blender F26 acceptance tests: multi-pass ReviewBundle, invalidation (roll/map/camera), & per-part report."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from shapeforge.blender.client import BlenderDaemonClient
from shapeforge.microdetail import load_png_rgb, save_png_rgb
from shapeforge.review_bundle import (
    EvidenceDependencies,
    ReviewVerdict,
    VerdictTransferError,
    assert_verdict_transferable,
    load_png_gray16,
    load_review_bundle,
    validate_verdict_against,
)

pytestmark = pytest.mark.blender


def _box_mesh_centered(sx: float, sy: float, sz: float) -> tuple[list[list[float]], list[list[int]]]:
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    v = [
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
    ]
    f = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [1, 2, 6, 5],
        [3, 0, 4, 7],
    ]
    return v, f


def _uvs_for_box_24() -> list[list[float]]:
    # 6 quad faces * 4 loops = 24 loop UVs packed into 3x2 grid.
    uvs: list[list[float]] = []
    for fi in range(6):
        col = fi % 3
        row = fi // 3
        u0, u1 = col / 3.0 + 0.03, (col + 1) / 3.0 - 0.03
        v0, v1 = row / 2.0 + 0.03, (row + 1) / 2.0 - 0.03
        uvs.extend([[u0, v0], [u1, v0], [u1, v1], [u0, v1]])
    return uvs


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


def test_blender_f26_micro_multipass_per_part_report_and_invalidation(tmp_path: Path) -> None:
    """F26 Acceptance: all passes + baked GLB + per-part drilldown + roll/map/camera invalidation."""

    async def _exercise() -> dict[str, Any]:
        client = BlenderDaemonClient()
        await client.start_daemon(assembly_workspace=tmp_path)
        try:
            await client.call("clear_scene")
            bv, bf = _box_mesh_centered(0.24, 0.18, 0.08)
            tv, tf = _box_mesh_centered(0.10, 0.10, 0.05)

            await client.call("add_custom_mesh", {
                "name": "inst_base",
                "vertices": bv,
                "faces": bf,
                "uvs": _uvs_for_box_24(),
                "seams": [[0, 4], [1, 5]],
                "transform": {"location": [0.0, 0.0, 0.04], "rotation": [0.0, 0.0, 0.0]},
                "part_material": {"base_color": "#8a5a32", "roughness": 0.55, "metallic": 0.0},
            })
            await client.call("add_custom_mesh", {
                "name": "inst_bracket",
                "vertices": tv,
                "faces": tf,
                "uvs": _uvs_for_box_24(),
                "seams": [[0, 1]],
                "transform": {"location": [0.0, 0.0, 0.105], "rotation": [0.0, 0.0, 0.0]},
                "part_material": {"base_color": "#3d6b99", "roughness": 0.35, "metallic": 0.8},
            })

            # Export a real GLB + write a real baked map for micro-stage verification!
            glb_path = tmp_path / "exported.glb"
            await client.call("export_part_materials_glb", {
                "path": str(glb_path),
                "objects": ["inst_base", "inst_bracket"],
                "resolution": 64,
            })
            baked_bc = tmp_path / "base_base_color.png"
            save_png_rgb(baked_bc, 16, 16, [(138, 90, 50)] * 256)

            ledger = {
                "planned": ["top_seam_lip"],
                "geometry": ["top_seam_lip"],
                "micro_specs": {
                    "top_seam_lip": {
                        "part_id": "base",
                        "origin_m": [0.0, -0.09, 0.075],
                        "normal": [0.0, -1.0, 0.25],
                        "characteristic_size_m": 0.005,
                        "priority": "requested",
                    }
                },
            }

            rev1_dir = tmp_path / "rev1"
            rev1_dir.mkdir()
            req_base: dict[str, Any] = {
                "bundle_id": "rev1",
                "stage": "micro",
                "object_names": ["inst_base", "inst_bracket"],
                "instance_to_part": {"inst_base": "base", "inst_bracket": "bracket"},
                "material_specs": {
                    "base": {"base_color": "#8a5a32", "roughness": 0.55, "metallic": 0.0},
                    "bracket": {"base_color": "#3d6b99", "roughness": 0.35, "metallic": 0.8},
                },
                "resolution": [96, 96],
                "samples": 4,
                "denoise": False,
                "baked_glb_path": str(glb_path),
                "baked_maps_by_part": {"base": {"base_color": str(baked_bc)}},
                "detail_ledger": ledger,
                "budget": {"max_total_views": 8, "max_extra_views": 1, "max_focus_targets": 2},
                "verdict": {
                    "verdict_id": "verdict_rev1",
                    "status": "approved",
                    "part_ids": ["base", "bracket"],
                    "reasons": ["all passes checked"],
                },
            }
            rev1 = await client.call("render_review_bundle", {"request": req_base, "output_dir": str(rev1_dir)})

            # --- Case A: Mutate baked map on disk -> invalidates bake_maps_digest!
            save_png_rgb(baked_bc, 16, 16, [(165, 90, 50)] * 256)
            rev2_map_dir = tmp_path / "rev2_map"
            rev2_map_dir.mkdir()
            req_map = {**req_base, "bundle_id": "rev2_map", "camera_lock": rev1["camera_lock"]}
            rev2_map = await client.call("render_review_bundle", {"request": req_map, "output_dir": str(rev2_map_dir)})

            # --- Case B: Change camera location -> invalidates cameras_digest!
            cams_moved = [dict(v["camera"]) for v in rev1["views"] if v["camera"]["kind"] == "standard"]
            cams_moved[0] = {
                **cams_moved[0],
                "location": [
                    cams_moved[0]["location"][0] + 0.06,
                    cams_moved[0]["location"][1],
                    cams_moved[0]["location"][2],
                ],
            }
            rev2_cam_dir = tmp_path / "rev2_cam"
            rev2_cam_dir.mkdir()
            req_cam = {
                **req_base,
                "bundle_id": "rev2_cam",
                "camera_lock": rev1["camera_lock"],
                "cameras": cams_moved,
                "include_focus_closeups": False,
            }
            rev2_cam = await client.call("render_review_bundle", {"request": req_cam, "output_dir": str(rev2_cam_dir)})

            # --- Case C: Change final roll on inst_bracket (25 deg around Z) -> invalidates poses_digest!
            await client.call("clear_scene")
            await client.call("add_custom_mesh", {
                "name": "inst_base",
                "vertices": bv,
                "faces": bf,
                "uvs": _uvs_for_box_24(),
                "seams": [[0, 4], [1, 5]],
                "transform": {"location": [0.0, 0.0, 0.04], "rotation": [0.0, 0.0, 0.0]},
                "part_material": {"base_color": "#8a5a32", "roughness": 0.55, "metallic": 0.0},
            })
            await client.call("add_custom_mesh", {
                "name": "inst_bracket",
                "vertices": tv,
                "faces": tf,
                "uvs": _uvs_for_box_24(),
                "seams": [[0, 1]],
                "transform": {"location": [0.0, 0.0, 0.105], "rotation": [0.0, 0.0, 25.0]},
                "part_material": {"base_color": "#3d6b99", "roughness": 0.35, "metallic": 0.8},
            })
            rev2_roll_dir = tmp_path / "rev2_roll"
            rev2_roll_dir.mkdir()
            req_roll = {
                **req_base,
                "bundle_id": "rev2_roll",
                "camera_lock": rev1["camera_lock"],
                "include_focus_closeups": False,
            }
            rev2_roll = await client.call(
                "render_review_bundle", {"request": req_roll, "output_dir": str(rev2_roll_dir)},
            )

            health = await client.call("health_check")
            return {
                "rev1": rev1,
                "rev2_map": rev2_map,
                "rev2_cam": rev2_cam,
                "rev2_roll": rev2_roll,
                "health": health,
            }
        finally:
            await client.stop_daemon()

    res = _run(_exercise())
    rev1 = res["rev1"]
    rev1_dir = tmp_path / "rev1"

    # 1. Verify manifest & all files exist on disk!
    loaded = load_review_bundle(rev1_dir, verify_files=True)
    assert loaded["stage"] == "micro"
    assert (rev1_dir / "review_report.html").is_file()

    # 2. Verify all 9 passes rendered on standard views (including baked_color, grazing_color, depth16, IDs)!
    front = next(v for v in rev1["views"] if v["view_id"] == "front")
    expected_passes = {
        "color", "grazing_color", "baked_color", "neutral_geometry",
        "silhouette", "depth", "normal", "instance_id", "material_id",
    }
    assert expected_passes <= set(front["passes"])

    # Verify neutral_geometry is truly achromatic (no ID color contamination!).
    _, _, clay_px = load_png_rgb(rev1_dir / front["passes"]["neutral_geometry"]["path"])
    assert all(max(abs(r - g), abs(g - b)) <= 4 for r, g, b in clay_px)

    # Verify silhouette is crisp binary mask with foreground & background.
    _, _, sil_px = load_png_rgb(rev1_dir / front["passes"]["silhouette"]["path"])
    fg_sil = sum(1 for r, g, b in sil_px if r > 240 and g > 240 and b > 240)
    bg_sil = sum(1 for r, g, b in sil_px if r < 10 and g < 10 and b < 10)
    assert fg_sil > 400 and bg_sil > 400

    # Verify 16-bit lossless depth PNG decodes cleanly with near < far == 65535.
    dw, dh, depth16 = load_png_gray16(rev1_dir / front["passes"]["depth"]["path"])
    assert (dw, dh) == (96, 96)
    assert min(depth16) < 60000 and max(depth16) == 65535

    # Verify instance_id pass matches exact palette RGB codes for BOTH instances!
    _, _, iid_px = load_png_rgb(rev1_dir / front["passes"]["instance_id"]["path"])
    for inst_name, rgb_list in rev1["instance_palette"].items():
        code = tuple(rgb_list)
        hits = sum(1 for px in iid_px if sum(abs(a - b) for a, b in zip(px, code, strict=True)) <= 6)
        assert hits > 150, f"instance {inst_name} not accurately encoded in instance_id pass ({hits} hits)"

    # Verify grazing_color differs from neutral studio color.
    _, _, col_px = load_png_rgb(rev1_dir / front["passes"]["color"]["path"])
    _, _, grz_px = load_png_rgb(rev1_dir / front["passes"]["grazing_color"]["path"])
    total_diff = sum(
        abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2])
        for a, b in zip(col_px, grz_px, strict=True)
    )
    mean_diff = total_diff / (3 * len(col_px))
    assert mean_diff > 5.0

    # Verify separated shader_audit vs lit_appearance for every material.
    assert len(rev1["material_inspections"]) >= 2
    for mi in rev1["material_inspections"]:
        assert mi["shader_audit"]["status"] == "ok"
        assert mi["lit_appearance"]["masked_pixels"] > 100
        assert mi["lit_appearance"]["grazing_contrast_p95"] is not None

    # 3. Acceptance: per-part report lets you open overview, local fragment, and map!
    for pid in ("base", "bracket"):
        pr_file = rev1_dir / "part_reports" / f"{pid}.json"
        assert pr_file.is_file()
        pr = json.loads(pr_file.read_text(encoding="utf-8"))
        assert len(pr["overview_views"]) >= 4
        assert (rev1_dir / pr["overview_views"][0]["path"]).is_file()
        assert len(pr["closeup_views"]) >= 1
        assert (rev1_dir / pr["closeup_views"][0]["path"]).is_file()
        assert (rev1_dir / pr["closeup_views"][0]["scalebar_overlay_path"]).is_file()
        assert len(pr["maps"]) >= 5
        assert (rev1_dir / pr["maps"][0]["path"]).is_file()
        assert "verdict_rev1" in pr["verdict_refs"]
    base_pr = json.loads((rev1_dir / "part_reports" / "base.json").read_text(encoding="utf-8"))
    assert any(m["kind"] == "baked:base_color" and (rev1_dir / m["path"]).is_file() for m in base_pr["maps"])

    # 4. Acceptance: changing roll, baked map, OR camera invalidates rev1 verdict!
    v1 = ReviewVerdict.from_dict(rev1["verdicts"][0])
    deps_map = EvidenceDependencies.from_dict(res["rev2_map"]["dependencies"])
    deps_cam = EvidenceDependencies.from_dict(res["rev2_cam"]["dependencies"])
    deps_roll = EvidenceDependencies.from_dict(res["rev2_roll"]["dependencies"])

    rep_map = validate_verdict_against(v1, deps_map)
    assert not rep_map.valid and "bake_maps_digest" in rep_map.stale_dependencies

    rep_cam = validate_verdict_against(v1, deps_cam)
    assert not rep_cam.valid and "cameras_digest" in rep_cam.stale_dependencies

    rep_roll = validate_verdict_against(v1, deps_roll)
    assert not rep_roll.valid and "poses_digest" in rep_roll.stale_dependencies
    assert deps_roll.candidate_digest == v1.dependencies.candidate_digest

    # 5. Scene cleanliness: zero leaked review cameras/lights/temp objects!
    assert res["health"]["objects_count"] == 2


def test_blender_f26_adaptive_extra_view_recovers_occluded_part(tmp_path: Path) -> None:
    """F26 #6: occluded part gets an automatic extra view within budget and reaches coverage."""

    async def _exercise() -> dict[str, Any]:
        client = BlenderDaemonClient()
        await client.start_daemon(assembly_workspace=tmp_path)
        try:
            await client.call("clear_scene")
            sv, sf = _box_mesh_centered(0.40, 0.02, 0.40)
            lv, lf = _box_mesh_centered(0.10, 0.04, 0.10)
            await client.call("add_custom_mesh", {
                "name": "inst_shield",
                "vertices": sv,
                "faces": sf,
                "transform": {"location": [0.0, 0.0, 0.20]},
                "part_material": {"base_color": "#999999", "roughness": 0.6, "metallic": 0.0},
            })
            await client.call("add_custom_mesh", {
                "name": "inst_rear_lug",
                "vertices": lv,
                "faces": lf,
                "transform": {"location": [0.0, 0.06, 0.20]},
                "part_material": {"base_color": "#cc5533", "roughness": 0.5, "metallic": 0.0},
            })
            out_dir = tmp_path / "adaptive"
            out_dir.mkdir()
            # Start with ONLY a front camera where inst_rear_lug is 100% occluded by inst_shield!
            from shapeforge.review_bundle import build_camera_lock, build_standard_views
            lock = build_camera_lock((-0.22, -0.05, 0.0), (0.22, 0.10, 0.42), resolution_x=96, resolution_y=96)
            front_cam = build_standard_views(lock, stage="primary", view_names=("front",))[0]

            return await client.call("render_review_bundle", {
                "request": {
                    "bundle_id": "adaptive_test",
                    "stage": "primary",
                    "object_names": ["inst_shield", "inst_rear_lug"],
                    "instance_to_part": {"inst_shield": "shield", "inst_rear_lug": "rear_lug"},
                    "camera_lock": lock.to_dict(),
                    "cameras": [front_cam.to_dict()],
                    "passes": ["neutral_geometry", "silhouette", "instance_id"],
                    "resolution": [96, 96],
                    "samples": 2,
                    "denoise": False,
                    "include_focus_closeups": False,
                    "adaptive_extra_views": True,
                    "budget": {"max_total_views": 4, "max_extra_views": 2, "max_focus_targets": 0},
                },
                "output_dir": str(out_dir),
            })
        finally:
            await client.stop_daemon()

    res = _run(_exercise())
    view_ids = [v["view_id"] for v in res["views"]]
    assert "front" in view_ids
    assert len(view_ids) >= 2
    assert any(v["added_by_coverage_planner"] for v in res["views"])

    front_lug = next(
        m for m in res["visibility_metrics"]
        if m["view_id"] == "front" and m["instance_id"] == "inst_rear_lug"
    )
    assert front_lug["visible_pixels"] == 0

    lug_cov = next(c for c in res["coverage"] if c["subject_id"] == "inst_rear_lug")
    assert lug_cov["coverage_status"] == "insufficient_extra_view_added"
    assert lug_cov["max_visible_pixels"] > 100
    assert assert_verdict_transferable is not None
    assert VerdictTransferError is not None
