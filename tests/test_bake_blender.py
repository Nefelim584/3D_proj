"""Real-Blender F25 acceptance: ORM glTF + editable BLEND, High->Low isolation, normal-G, cache, parity & abort."""

from __future__ import annotations

import asyncio
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import pytest

from shapeforge.bake import (
    BakeJob,
    CageSpec,
    ProjectionPair,
    compare_procedural_vs_baked,
    verify_normal_green_convention,
)
from shapeforge.blender.client import BlenderDaemonClient
from shapeforge.cli import find_blender
from shapeforge.material_graph import (
    CoatingLayer,
    MaskSpec,
    MaterialRecipe,
    SubstrateLayer,
    compile_material_recipe,
)
from shapeforge.microdetail import load_png_rgb, plan_grazing_closeup_rig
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


def _make_convex_dome_mesh(
    width_m: float = 0.12, height_m: float = 0.12, divs: int = 16, peak_m: float = 0.006,
) -> tuple[list[list[float]], list[list[int]], list[list[float]]]:
    """High-poly convex smooth dome above the XY plane for High->Low projection and normal +Y verification."""
    verts: list[list[float]] = []
    uvs: list[list[float]] = []
    for iy in range(divs + 1):
        v = iy / divs
        for ix in range(divs + 1):
            u = ix / divs
            r2 = (u - 0.5) ** 2 + (v - 0.5) ** 2
            z = peak_m * math.exp(-r2 / 0.035)
            verts.append([u * width_m, v * height_m, z])
            uvs.append([u, v])
    faces: list[list[int]] = []
    stride = divs + 1
    for iy in range(divs):
        for ix in range(divs):
            v00 = iy * stride + ix
            v10 = v00 + 1
            v01 = (iy + 1) * stride + ix
            v11 = v01 + 1
            faces.extend(([v00, v10, v11], [v00, v11, v01]))
    return verts, faces, uvs


def test_blender_f25_same_mesh_orm_glb_editable_blend_sidecars_and_cache(tmp_path: Path) -> None:
    """F25 Acceptance: self-contained ORM GLB, 16-bit sidecars, editable BLEND preserved, tint-only cache hit."""
    assert BLENDER is not None
    patch = _make_uv_patch(width_m=0.16, height_m=0.16, nx=2, ny=2)

    def _recipe(color_hex: str) -> MaterialRecipe:
        return MaterialRecipe(
            id="painted_metal",
            substrate=SubstrateLayer(
                kind="metal",
                base_color="#b8bcc2",
                roughness=0.22,
                metallic=0.95,
                pattern="brushed_metal",
                secondary_color="#969ca6",
                secondary_roughness=0.35,
                scale_m=(0.03, 0.03, 0.03),
                relief_m=0.0015,
            ),
            coatings=(
                CoatingLayer(
                    id="paint",
                    kind="paint",
                    color=color_hex,
                    roughness=0.55,
                    metallic=0.0,
                    mask=MaskSpec(kind="noise", scale_m=(0.04, 0.04, 0.04), threshold=0.45, softness=0.2),
                ),
            ),
        )

    graph_v1 = compile_material_recipe(_recipe("#3a6ea5"))
    graph_v2_tint = compile_material_recipe(_recipe("#a5423a"))

    out_v1 = tmp_path / "bake_v1"
    out_v2 = tmp_path / "bake_v2"
    cache_dir = tmp_path / "bake_cache"
    glb_path = tmp_path / "part_baked.glb"
    blend_path = tmp_path / "part_editable.blend"

    job = BakeJob(
        id="panel_pbr",
        source_mesh="metal_panel",
        target_mesh="metal_panel",
        mode="same_mesh",
        uv_layer="SF_BakeUV",
        channels=("base_color", "roughness", "metallic", "ao", "normal", "height", "curvature"),
        resolution=128,
        padding_px=4,
        samples=4,
        pack_gltf_orm=True,
        expected_constant_channels=frozenset({"ao"}),
    )

    async def scenario() -> tuple[dict[str, Any], dict[str, Any]]:
        client = BlenderDaemonClient()
        await client.start_daemon(
            command=[BLENDER, "--background", "--factory-startup", "--python", str(DAEMON_SCRIPT)],
            startup_timeout=90,
        )
        try:
            await client.call("clear_scene", {}, timeout=30)
            await client.call("add_custom_mesh", {
                "name": "metal_panel",
                "vertices": [list(v) for v in patch.vertices],
                "faces": [list(f) for f in patch.faces],
                "bake_uvs": [list(u) for u in (patch.uvs or ())],
                "material_graph": graph_v1.to_dict(),
            }, timeout=60)

            rep1 = await client.call("bake_pbr_job", {
                "job": job.to_dict(),
                "output_dir": str(out_v1),
                "glb_path": str(glb_path),
                "cache_dir": str(cache_dir),
            }, timeout=180)
            # Export .blend AFTER baking to prove the editable F22 MaterialGraph was restored untouched!
            await client.call("export", {"path": str(blend_path), "format": "BLEND"}, timeout=60)

            # Rebuild scene with ONLY the paint tint changed -> normal, ao, roughness, metallic must HIT cache!
            await client.call("clear_scene", {}, timeout=30)
            await client.call("add_custom_mesh", {
                "name": "metal_panel",
                "vertices": [list(v) for v in patch.vertices],
                "faces": [list(f) for f in patch.faces],
                "bake_uvs": [list(u) for u in (patch.uvs or ())],
                "material_graph": graph_v2_tint.to_dict(),
            }, timeout=60)
            rep2 = await client.call("bake_pbr_job", {
                "job": job.to_dict(),
                "output_dir": str(out_v2),
                "cache_dir": str(cache_dir),
            }, timeout=180)
            return rep1, rep2
        finally:
            await client.stop_daemon()

    rep1, rep2 = asyncio.run(scenario())

    # 1. Self-contained GLB has Base Color, ORM (shared AO+R+M image!), and Normal!
    assert rep1["glb_channels"]["base_color"] is True
    assert rep1["glb_channels"]["metallic_roughness"] is True
    assert rep1["glb_channels"]["occlusion"] is True
    assert rep1["glb_channels"]["normal"] is True
    assert rep1["glb_channels"]["shared_orm_image"] is True
    glb = Glb(glb_path)
    _, gmat = glb.primitive("metal_panel")
    assert "occlusionTexture" in gmat
    assert "metallicRoughnessTexture" in gmat["pbrMetallicRoughness"]
    assert "normalTexture" in gmat

    # 2. Auxiliary Height & Curvature saved as 16-bit PNG sidecars with manifest hashes.
    assert set(rep1["auxiliary"]) == {"height", "curvature"}
    assert rep1["auxiliary"]["height"]["bit_depth"] == 16
    assert Path(rep1["maps"]["height"]).read_bytes()[24] == 16

    # 3. Cache selectivity: tint-only edit re-baked ONLY base_color; normal/ao/roughness/metallic were CACHE HITS!
    assert all(not hit for hit in rep1["cache_hits"].values())
    assert rep2["cache_hits"]["base_color"] is False
    assert rep2["cache_hits"]["normal"] is True
    assert rep2["cache_hits"]["ao"] is True
    assert rep2["cache_hits"]["roughness"] is True
    assert rep2["cache_hits"]["metallic"] is True

    # 4. Saved .blend STILL carries the editable F22 SF_MaterialGraph (NOT replaced by baked images!).
    probe = (
        "import bpy, json\n"
        "mat = bpy.data.objects['metal_panel'].data.materials[0]\n"
        "info = {'has_group': 'SF_MaterialGraph' in mat.node_tree.nodes, "
        "'has_meta': bool(mat.get('shapeforge_material_graph'))}\n"
        "print('PROBE_JSON:' + json.dumps(info))\n"
    )
    proc = subprocess.run(
        [BLENDER, "--background", str(blend_path), "--python-expr", probe],
        capture_output=True, text=True, check=True, timeout=60,
    )
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("PROBE_JSON:"))
    info = json.loads(line.removeprefix("PROBE_JSON:"))
    assert info == {"has_group": True, "has_meta": True}


def test_blender_f25_high_to_low_close_surfaces_no_bleed_and_normal_green_polarity(tmp_path: Path) -> None:
    """F25 Acceptance: High->Low with 1.5mm neighbor has ZERO foreign bleed + verified OpenGL +Y normal."""
    assert BLENDER is not None
    # Low-poly target: flat 2-triangle quad on Z=0.
    low_patch = _make_uv_patch(width_m=0.12, height_m=0.12, nx=1, ny=1)
    # High-poly source: smooth convex dome peaking at +6 mm with warm beige albedo (#d6c6b0).
    hi_verts, hi_faces, hi_uvs = _make_convex_dome_mesh(width_m=0.12, height_m=0.12, divs=16, peak_m=0.006)
    # Close neighboring distractor slab ONLY 1.5 mm above the dome base with neon magenta (#ff00ff)!
    nb_box = _make_box_mesh(size=(0.12, 0.12, 0.005), origin=(0.0, 0.0, 0.0075))

    hi_mat = compile_material_recipe(MaterialRecipe(
        id="beige_dome",
        substrate=SubstrateLayer(kind="ceramic", base_color="#d6c6b0", roughness=0.4, metallic=0.0),
    ))
    nb_mat = compile_material_recipe(MaterialRecipe(
        id="neon_neighbor",
        substrate=SubstrateLayer(kind="plastic", base_color="#ff00ff", roughness=0.3, metallic=0.0),
    ))

    job = BakeJob(
        id="dome_xfer",
        source_mesh="dome_high",
        target_mesh="dome_low",
        mode="high_to_low",
        uv_layer="SF_BakeUV",
        channels=("base_color", "normal", "ao"),
        resolution=128,
        padding_px=4,
        cage=CageSpec(mode="extrusion", extrusion_m=0.009),
        ray_distance_m=0.015,
        samples=4,
        allowed_pairs=(ProjectionPair("dome_high", "dome_low"),),
        expected_constant_channels=frozenset({"base_color", "ao"}),
    )
    out_dir = tmp_path / "dome_bake"
    glb_path = tmp_path / "dome_low.glb"

    async def scenario() -> dict[str, Any]:
        client = BlenderDaemonClient()
        await client.start_daemon(
            command=[BLENDER, "--background", "--factory-startup", "--python", str(DAEMON_SCRIPT)],
            startup_timeout=90,
        )
        try:
            await client.call("clear_scene", {}, timeout=30)
            await client.call("add_custom_mesh", {
                "name": "dome_high",
                "vertices": hi_verts,
                "faces": hi_faces,
                "uvs": hi_uvs,
                "smooth_angle": 80.0,
                "material_graph": hi_mat.to_dict(),
            }, timeout=60)
            await client.call("add_custom_mesh", {
                "name": "dome_low",
                "vertices": [list(v) for v in low_patch.vertices],
                "faces": [list(f) for f in low_patch.faces],
                "bake_uvs": [list(u) for u in (low_patch.uvs or ())],
                "material_graph": hi_mat.to_dict(),
            }, timeout=60)
            # Distractor sits right above dome peak! Must NEVER imprint neon magenta onto dome_low!
            await client.call("add_custom_mesh", {
                "name": "close_neighbor",
                "vertices": [list(v) for v in nb_box.vertices],
                "faces": [list(f) for f in nb_box.faces],
                "material_graph": nb_mat.to_dict(),
            }, timeout=60)
            return await client.call("bake_pbr_job", {
                "job": job.to_dict(),
                "output_dir": str(out_dir),
                "glb_path": str(glb_path),
            }, timeout=180)
        finally:
            await client.stop_daemon()

    rep = asyncio.run(scenario())
    assert rep["miss_mask"]["miss_rate"] < 0.05
    assert Path(rep["maps"]["miss_mask"]).is_file()

    # 1. Zero magenta bleed from the close neighbor!
    w, h, bc_px = load_png_rgb(Path(rep["maps"]["base_color"]))
    magenta_pixels = sum(1 for r, g, b in bc_px if r > 200 and b > 200 and g < 80)
    assert magenta_pixels == 0, f"foreign neighbor leaked {magenta_pixels} magenta pixels onto target"

    # 2. Tangent-space normal green-channel polarity calibrated directly on baked Blender dome!
    nw, nh, nrm_px = load_png_rgb(Path(rep["maps"]["normal"]))
    conv = verify_normal_green_convention(nrm_px, nw, nh, expect_opengl=True)
    assert conv.ok, conv.to_dict()
    assert conv.detected_convention == "opengl_y_up"


def test_blender_f25_procedural_vs_baked_parity_and_cancelled_bake_never_publishes(tmp_path: Path) -> None:
    """F25 #9 & Acceptance: procedural vs baked parity under neutral+directional light; aborted bake is atomic."""
    assert BLENDER is not None
    patch = _make_uv_patch(width_m=0.14, height_m=0.14, nx=2, ny=2)
    recipe = MaterialRecipe(
        id="wood_plank",
        substrate=SubstrateLayer(
            kind="wood",
            base_color="#8a5a32",
            secondary_color="#5c381c",
            roughness=0.45,
            secondary_roughness=0.65,
            metallic=0.0,
            pattern="wood_grain",
            scale_m=(0.03, 0.03, 0.03),
            relief_m=0.0015,
        ),
    )
    graph = compile_material_recipe(recipe)

    surf_pt = (0.07, 0.07, 0.0)
    surf_n = (0.0, 0.0, 1.0)
    rig = plan_grazing_closeup_rig(
        surf_pt, surf_n, 0.015, target_feature_px=12.0, resolution_x=128, resolution_y=128, grazing_elevation_deg=18.0,
    )

    out_bake = tmp_path / "wood_bake"
    glb_path = tmp_path / "wood_baked.glb"
    p_neutral = tmp_path / "proc_neutral.png"
    p_dir = tmp_path / "proc_dir.png"
    b_neutral = tmp_path / "baked_neutral.png"
    b_dir = tmp_path / "baked_dir.png"

    job = BakeJob(
        id="wood_pbr",
        source_mesh="plank",
        target_mesh="plank",
        mode="same_mesh",
        uv_layer="SF_BakeUV",
        channels=("base_color", "roughness", "metallic", "ao", "normal"),
        resolution=128,
        padding_px=4,
        samples=4,
        expected_constant_channels=frozenset({"metallic", "ao"}),
    )

    async def scenario() -> None:
        client = BlenderDaemonClient()
        await client.start_daemon(
            command=[BLENDER, "--background", "--factory-startup", "--python", str(DAEMON_SCRIPT)],
            startup_timeout=90,
        )
        try:
            rcfg = {"engine": "CYCLES", "resolution_x": 128, "resolution_y": 128, "samples": 16, "denoise": False}
            await client.call("clear_scene", {}, timeout=30)
            await client.call("add_custom_mesh", {
                "name": "plank",
                "vertices": [list(v) for v in patch.vertices],
                "faces": [list(f) for f in patch.faces],
                "bake_uvs": [list(u) for u in (patch.uvs or ())],
                "material_graph": graph.to_dict(),
            }, timeout=60)
            await client.call("set_camera", rig.to_daemon_camera_params(), timeout=30)
            # 1. Procedural renders (neutral + directional grazing).
            await client.call("set_lighting", {"rig": "THREE_POINT", "params": {"key_energy": 4.0}}, timeout=30)
            await client.call("render", {"output_path": str(p_neutral), "settings": rcfg}, timeout=120)
            await client.call("set_lighting", rig.to_daemon_lighting_params(), timeout=30)
            await client.call("render", {"output_path": str(p_dir), "settings": rcfg}, timeout=120)

            # 2. Bake into self-contained GLB.
            await client.call("bake_pbr_job", {
                "job": job.to_dict(),
                "output_dir": str(out_bake),
                "glb_path": str(glb_path),
            }, timeout=180)

            # 3. Load baked GLB into a clean scene and render with identical camera & lights!
            await client.call("clear_scene", {}, timeout=30)
            await client.call("import_asset", {"path": str(glb_path), "name": "plank_glb"}, timeout=60)
            await client.call("set_camera", rig.to_daemon_camera_params(), timeout=30)
            await client.call("set_lighting", {"rig": "THREE_POINT", "params": {"key_energy": 4.0}}, timeout=30)
            await client.call("render", {"output_path": str(b_neutral), "settings": rcfg}, timeout=120)
            await client.call("set_lighting", rig.to_daemon_lighting_params(), timeout=30)
            await client.call("render", {"output_path": str(b_dir), "settings": rcfg}, timeout=120)
        finally:
            await client.stop_daemon()

    asyncio.run(scenario())

    parity = compare_procedural_vs_baked(
        procedural_neutral=p_neutral,
        baked_neutral=b_neutral,
        procedural_directional=p_dir,
        baked_directional=b_dir,
        max_color_mean_err=0.14,
        max_directional_mean_err=0.18,
    )
    assert parity.passed, parity.to_dict()

    # 4. Cancelled bake inside real Blender MUST publish ZERO files and restore scene state cleanly!
    aborted_dir = tmp_path / "aborted_out"
    aborted_glb = tmp_path / "aborted.glb"
    src_dir = Path(__file__).resolve().parents[1] / "src"
    abort_script = (
        f"import sys, json\n"
        f"sys.path.insert(0, {str(src_dir)!r})\n"
        f"import bpy\n"
        f"from pathlib import Path\n"
        f"from shapeforge.bake import BakeCancelToken, BakeCancelledError, BakeJob\n"
        f"from shapeforge.blender.bake import execute_bake_job\n"
        f"from shapeforge.blender.material_graph import create_graph_material\n"
        f"from shapeforge.material_graph import MaterialRecipe, SubstrateLayer, compile_material_recipe\n"
        f"bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        f"bpy.context.scene.render.engine = 'BLENDER_WORKBENCH'\n"
        f"bpy.ops.mesh.primitive_plane_add(size=0.1)\n"
        f"obj = bpy.context.active_object\n"
        f"obj.name = 'abort_plane'\n"
        f"obj.data.uv_layers[0].name = 'SF_BakeUV'\n"
        "sub = SubstrateLayer(kind='wood', base_color='#8a5a32', secondary_color='#5c381c', "
        "roughness=0.5, metallic=0.0, pattern='wood_grain')\n"
        "g = compile_material_recipe(MaterialRecipe(id='m', substrate=sub))\n"
        f"mat = create_graph_material(g)\n"
        f"obj.data.materials.append(mat)\n"
        f"before_imgs = len(bpy.data.images)\n"
        f"before_mats = len(bpy.data.materials)\n"
        f"calls = [0]\n"
        f"def _cancel_after_first():\n"
        f"    calls[0] += 1\n"
        f"    return calls[0] >= 4\n"
        f"tok = BakeCancelToken(_cancel_after_first)\n"
        "job = BakeJob(id='abort_job', source_mesh='abort_plane', target_mesh='abort_plane', "
        "resolution=64, channels=('base_color', 'roughness', 'normal'))\n"
        "caught = False\n"
        "try:\n"
        f"    execute_bake_job(job, output_dir=Path({str(aborted_dir)!r}), "
        f"glb_path=Path({str(aborted_glb)!r}), cancel_token=tok)\n"
        f"except BakeCancelledError:\n"
        f"    caught = True\n"
        f"info = {{\n"
        f"  'caught': caught,\n"
        f"  'engine_restored': bpy.context.scene.render.engine == 'BLENDER_WORKBENCH',\n"
        f"  'mat_restored': obj.data.materials[0].name == mat.name,\n"
        f"  'imgs_leaked': len(bpy.data.images) - before_imgs,\n"
        f"  'mats_leaked': len(bpy.data.materials) - before_mats,\n"
        f"}}\n"
        f"print('ABORT_JSON:' + json.dumps(info))\n"
    )
    proc = subprocess.run(
        [BLENDER, "--background", "--factory-startup", "--python-expr", abort_script],
        capture_output=True, text=True, check=True, timeout=120,
    )
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("ABORT_JSON:"))
    info = json.loads(line.removeprefix("ABORT_JSON:"))
    assert info == {
        "caught": True,
        "engine_restored": True,
        "mat_restored": True,
        "imgs_leaked": 0,
        "mats_leaked": 0,
    }
    assert not aborted_glb.exists()
    assert list(aborted_dir.iterdir()) == []  # ZERO partial files published!
