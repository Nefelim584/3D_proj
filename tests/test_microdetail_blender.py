"""Real-Blender F24 acceptance tests: silhouette ribs, joint safety, physical masks & grazing ON/OFF proofs."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import pytest

from shapeforge.blender.client import BlenderDaemonClient
from shapeforge.cli import find_blender
from shapeforge.material_graph import (
    CoatingLayer,
    MaskSpec,
    MaterialRecipe,
    SubstrateLayer,
    compile_micro_detail_material,
)
from shapeforge.microdetail import (
    CameraSpec,
    ContactZone,
    DetailEntry,
    DisplacementSpec,
    MeshSurface,
    MicroLayerSpec,
    NeighborMesh,
    PhysicalMaskParams,
    ProtectedZone,
    SurfaceIntent,
    allocate_detail_representations,
    apply_localized_displacement,
    bake_surface_difference_normal_map,
    compare_on_off_renders,
    compute_physical_masks,
    plan_grazing_closeup_rig,
)
from tests.test_microdetail import _make_box_mesh, _make_uv_patch
from tests.test_part_material_blender import DAEMON_SCRIPT, Glb

BLENDER: str | None
try:
    BLENDER = find_blender()
except SystemExit:
    BLENDER = None

pytestmark = [
    pytest.mark.blender,
    pytest.mark.skipif(BLENDER is None, reason="Blender not installed"),
]


def test_blender_f24_silhouette_ribs_physical_masks_and_render_target_glb(tmp_path: Path) -> None:
    """F24 Acceptance in real Blender: silhouette ribs + physical-scale mask attributes + high_source/render_target."""
    assert BLENDER is not None
    # 1. Displace ribs on top face while protecting joint band and clamping clearance to a neighbor collar.
    base_box = _make_box_mesh(size=(0.12, 0.08, 0.025), divs=(2, 2, 1))
    collar_box = _make_box_mesh(size=(0.03, 0.08, 0.015), origin=(0.095, 0.0, 0.027))
    neighbor = NeighborMesh(name="collar", vertices=collar_box.vertices, faces=collar_box.faces)
    joint_zone = ProtectedZone(
        name="left_mating_face",
        kind="box",
        bounds_m=((0.0, 0.0, 0.024), (0.025, 0.08, 0.026)),
        fade_distance_m=0.008,
    )
    disp_spec = DisplacementSpec(
        id="ribs",
        region="cap:top",
        amplitude_m=0.004,
        wavelength_m=0.024,
        zero_level=0.0,
        pattern="ribs",
        rib_axis="x",
        samples_per_wavelength=4.0,
        protected_zones=(joint_zone,),
        min_remaining_thickness_m=0.004,
        min_neighbor_clearance_m=0.0005,
        max_subdivision_levels=3,
    )
    disp_res = apply_localized_displacement(base_box, disp_spec, neighbors=(neighbor,))
    assert disp_res.verification.silhouette_delta_m >= 0.003
    assert disp_res.verification.protected_max_drift_m == 0.0
    assert disp_res.verification.neighbor_collisions == ()

    # 2. Compute physical-scale masks on high_source and bind as Blender mesh_attributes.
    contact = ContactZone(name="collar_contact", kind="box", bounds_m=collar_box.bounds(), radius_m=0.015)
    masks = compute_physical_masks(
        disp_res.high_source,
        PhysicalMaskParams(curvature_radius_m=0.012, edge_band_width_m=0.01, target_regions=("cap:top",)),
        contacts=(contact,),
    )
    attrs = masks.to_blender_attributes()

    # 3. Allocate disjoint frequency bands: ribs in displacement, fine pores in normal_bump.
    entries = [
        DetailEntry(id="ribs", region="cap:top", characteristic_size_m=0.024, amplitude_m=0.004, view_distance_m=0.35),
        DetailEntry(
            id="pores", region="cap:top", characteristic_size_m=0.001, amplitude_m=0.0002, view_distance_m=0.35,
        ),
    ]
    ledger = allocate_detail_representations(entries, mask_digest=masks.mask_digest)
    recipe = MaterialRecipe(
        id="ribbed_ceramic",
        substrate=SubstrateLayer(kind="ceramic", base_color="#c8bfb0", roughness=0.35, metallic=0.0),
        coatings=(
            CoatingLayer(
                id="edge_polish",
                kind="varnish",
                roughness=0.12,
                coat_weight=0.7,
                mask=MaskSpec(kind="edge_distance", threshold=0.4, softness=0.2),
            ),
        ),
    )
    pores_layer = MicroLayerSpec(id="pores", kind="pores", scale_m=0.001, amplitude_m=0.0002, density=0.6)
    high_graph = compile_micro_detail_material(
        recipe,
        [MicroLayerSpec(id="ribs", kind="weave", scale_m=0.024, amplitude_m=0.004), pores_layer],
        intent=SurfaceIntent(),
        frequency_map=ledger.frequency_map,
        target_mode="high_source",
    )
    assert high_graph.metadata["applied_micro_layers"] == ["pores"]

    # 4. Bake surface difference normal map for simplified render_target.
    _, diff_nrm = bake_surface_difference_normal_map(
        disp_res.high_source, base_box, width=64, height=64, physical_extent_m=(0.12, 0.08),
    )
    diff_png = tmp_path / "ribs_surface_diff.png"
    diff_nrm.save_png(diff_png)
    rt_graph = compile_micro_detail_material(
        recipe,
        [pores_layer],
        intent=SurfaceIntent(),
        frequency_map=ledger.frequency_map,
        target_mode="render_target",
        surface_diff_normal_image_id="ribs_diff_nrm",
    )

    blend_path = tmp_path / "f24_high_and_rt.blend"
    glb_path = tmp_path / "f24_render_target.glb"

    async def scenario() -> tuple[dict, dict]:
        client = BlenderDaemonClient()
        await client.start_daemon(
            command=[BLENDER, "--background", "--factory-startup", "--python", str(DAEMON_SCRIPT)],
            startup_timeout=90,
        )
        try:
            await client.call("clear_scene", {}, timeout=30)
            added_hi = await client.call("add_custom_mesh", {
                "name": "high_source_part",
                "vertices": [list(v) for v in disp_res.high_source.vertices],
                "faces": [list(f) for f in disp_res.high_source.faces],
                "uvs": [list(u) for u in (disp_res.high_source.uvs or ())],
                "mesh_attributes": attrs,
                "material_graph": high_graph.to_dict(),
            }, timeout=60)
            await client.call("add_custom_mesh", {
                "name": "render_target_part",
                "vertices": [list(v) for v in base_box.vertices],
                "faces": [list(f) for f in base_box.faces],
                "uvs": [list(u) for u in (base_box.uvs or ())],
                "transform": {"location": [0.25, 0.0, 0.0]},
                "material_graph": rt_graph.to_dict(),
                "texture_paths": {"ribs_diff_nrm": str(diff_png)},
            }, timeout=60)
            await client.call("export", {"path": str(blend_path), "format": "BLEND"}, timeout=60)
            exported_glb = await client.call("export_part_materials_glb", {
                "path": str(glb_path),
                "objects": ["render_target_part"],
                "resolution": 128,
            }, timeout=180)
            return added_hi, exported_glb
        finally:
            await client.stop_daemon()

    added_hi, exported_glb = asyncio.run(scenario())
    assert added_hi["face_count"] == len(disp_res.high_source.faces)
    assert exported_glb["objects"][0]["baked"] is True
    assert exported_glb["objects"][0]["normal"] is True

    # Probe saved .blend to verify physical-scale attributes replaced mesh-density-dependent Pointiness!
    probe = (
        "import bpy, json\n"
        "obj = bpy.data.objects['high_source_part']\n"
        "mat = obj.data.materials[0]\n"
        "info = {\n"
        "  'mesh_attrs': sorted(a.name for a in obj.data.attributes if a.name.startswith('sf_mask_')),\n"
        "  'mat_nodes': {n.name: n.bl_idname for n in mat.node_tree.nodes},\n"
        "  'z_max': max(v.co.z for v in obj.data.vertices),\n"
        "}\n"
        "print('PROBE_JSON:' + json.dumps(info))\n"
    )
    proc = subprocess.run(
        [BLENDER, "--background", str(blend_path), "--python-expr", probe],
        capture_output=True, text=True, check=True, timeout=60,
    )
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("PROBE_JSON:"))
    info = json.loads(line.removeprefix("PROBE_JSON:"))
    assert "sf_mask_curvature" in info["mesh_attrs"]
    assert "sf_mask_edge_dist" in info["mesh_attrs"]
    assert "SF_PhysicalCurvature" in info["mat_nodes"]
    assert "SF_PhysicalAccessibility" in info["mat_nodes"]
    assert "SF_Attr_EdgeDistance" in info["mat_nodes"]
    assert "SF_SurfaceCurvature" not in info["mat_nodes"]  # Pointiness was replaced by physical curvature!
    assert info["z_max"] > 0.028  # Silhouette ribs physically raised Z above 0.025m base!

    glb = Glb(glb_path)
    nrm_img = glb.normal_image("render_target_part")
    pixels = list(nrm_img.get_flattened_data()) if hasattr(nrm_img, "get_flattened_data") else list(nrm_img.getdata())
    non_black = [px for px in pixels if px != (0, 0, 0)]
    assert len(set(non_black)) > 15


def test_blender_f24_grazing_closeup_pores_on_off_and_camera_observability(tmp_path: Path) -> None:
    """F24 #9 & Acceptance in real Blender: pores readable on 2-tri flat slab under grazing light; ON/OFF vs far cam."""
    assert BLENDER is not None
    # Single 2-triangle flat slab (ZERO extra polygons on flat surface!).
    flat_slab: MeshSurface = _make_uv_patch(width_m=0.08, height_m=0.08, nx=1, ny=1)
    assert len(flat_slab.faces) == 2

    pore_entry = DetailEntry(
        id="glaze_pores",
        region="panel",
        characteristic_size_m=0.0025,
        amplitude_m=0.0005,
        view_distance_m=0.10,
        category="background",
    )
    pore_layer = MicroLayerSpec(
        id="glaze_pores",
        kind="pores",
        scale_m=0.0025,
        amplitude_m=0.0012,
        density=0.75,
        roughness_delta=0.2,
        seed=42,
    )
    recipe = MaterialRecipe(
        id="ceramic_tile",
        substrate=SubstrateLayer(kind="ceramic", base_color="#c4bdb0", roughness=0.35, metallic=0.0),
    )
    graph_off = compile_micro_detail_material(recipe, [pore_layer], micro_enabled=False)
    graph_on = compile_micro_detail_material(recipe, [pore_layer], micro_enabled=True)

    surf_pt = (0.04, 0.04, 0.0)
    surf_n = (0.0, 0.0, 1.0)
    rig = plan_grazing_closeup_rig(
        surf_pt,
        surf_n,
        pore_entry.characteristic_size_m,
        target_feature_px=7.0,
        resolution_x=192,
        resolution_y=192,
        grazing_elevation_deg=14.0,
    )
    far_cam = CameraSpec(
        location=(0.04, 0.04, 3.0),
        target=surf_pt,
        up=(0.0, 1.0, 0.0),
        resolution_x=192,
        resolution_y=192,
    )

    img_off = tmp_path / "closeup_off.png"
    img_on = tmp_path / "closeup_on.png"
    img_far_off = tmp_path / "far_off.png"
    img_far_on = tmp_path / "far_on.png"

    async def scenario() -> None:
        client = BlenderDaemonClient()
        await client.start_daemon(
            command=[BLENDER, "--background", "--factory-startup", "--python", str(DAEMON_SCRIPT)],
            startup_timeout=90,
        )
        try:
            render_cfg = {"engine": "CYCLES", "resolution_x": 192, "resolution_y": 192, "samples": 16, "denoise": False}
            for tag, graph, close_out, far_out in (
                ("off", graph_off, img_off, img_far_off),
                ("on", graph_on, img_on, img_far_on),
            ):
                await client.call("clear_scene", {}, timeout=30)
                await client.call("add_custom_mesh", {
                    "name": f"tile_{tag}",
                    "vertices": [list(v) for v in flat_slab.vertices],
                    "faces": [list(f) for f in flat_slab.faces],
                    "uvs": [list(u) for u in (flat_slab.uvs or ())],
                    "material_graph": graph.to_dict(),
                }, timeout=60)
                await client.call("set_lighting", rig.to_daemon_lighting_params(), timeout=30)
                await client.call("set_camera", rig.to_daemon_camera_params(), timeout=30)
                await client.call("render", {"output_path": str(close_out), "settings": render_cfg}, timeout=120)

                await client.call("set_camera", {
                    "type": "PERSP",
                    "params": {
                        "location": list(far_cam.location),
                        "rotation": list(far_cam.blender_rotation_deg()),
                        "focal_length": far_cam.focal_length_mm,
                    },
                }, timeout=30)
                await client.call("render", {"output_path": str(far_out), "settings": render_cfg}, timeout=120)
        finally:
            await client.stop_daemon()

    asyncio.run(scenario())

    # 1. Close-up grazing light ON vs OFF: pores clearly read on the 2-triangle flat slab!
    rep_verified = compare_on_off_renders(
        pore_entry,
        rig.camera,
        surface_point=surf_pt,
        surface_normal=surf_n,
        image_off=img_off,
        image_on=img_on,
        light_direction=rig.light_direction,
    )
    assert rep_verified.status == "effect_verified", rep_verified.to_dict()
    assert rep_verified.roi_p95_abs_diff > 0.03

    # 2. Close-up grazing light OFF vs OFF (simulating missing/broken shader effect): diagnosed as no_effect!
    rep_missing = compare_on_off_renders(
        pore_entry,
        rig.camera,
        surface_point=surf_pt,
        surface_normal=surf_n,
        image_off=img_off,
        image_on=img_off,
        light_direction=rig.light_direction,
    )
    assert rep_missing.status == "no_effect", rep_missing.to_dict()

    # 3. Distant camera where pores are sub-pixel: diagnosed as camera_cannot_see (not no_effect!).
    rep_far = compare_on_off_renders(
        pore_entry,
        far_cam,
        surface_point=surf_pt,
        surface_normal=surf_n,
        image_off=img_far_off,
        image_on=img_far_on,
        light_direction=rig.light_direction,
    )
    assert rep_far.status == "camera_cannot_see", rep_far.to_dict()
