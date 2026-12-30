"""Real-Blender F23 acceptance tests: portable offline reproduction, DirectX normal flip, glossiness & ORM."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from shapeforge.blender.client import BlenderDaemonClient, BlenderDaemonError
from shapeforge.cli import find_blender
from shapeforge.material_graph import (
    CoatingLayer,
    compile_texture_set_material,
)
from shapeforge.texture_library import (
    TextureSelection,
    import_polyhaven_dir,
    import_texture_dir,
    load_portable_bundle,
    package_portable_bundle,
    resolve_texture_paths,
)
from tests.test_part_material_blender import CUBE_FACES, CUBE_VERTICES, DAEMON_SCRIPT, Glb

BLENDER: str | None
try:
    BLENDER = find_blender()
except SystemExit:
    BLENDER = None

pytestmark = [
    pytest.mark.blender,
    pytest.mark.skipif(BLENDER is None, reason="Blender not installed"),
]

REPO_OAK_DIR = Path(__file__).resolve().parents[1] / "src" / "shapeforge" / "textures" / "oak_veneer_01"

# Planar UV coordinates for the 6 quad faces (24 face corners) of CUBE_FACES.
CUBE_CORNER_UVS = [[u, v] for _ in range(6) for (u, v) in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))]


def _make_dx_gloss_orm_set(root: Path) -> Path:
    d = root / "brass_dx_set"
    d.mkdir(parents=True, exist_ok=True)
    w, h = 64, 64

    diff = Image.new("RGB", (w, h))
    gloss = Image.new("L", (w, h))
    nor_dx = Image.new("RGB", (w, h))
    orm = Image.new("RGB", (w, h))
    dpx, gpx, npx, opx = diff.load(), gloss.load(), nor_dx.load(), orm.load()
    for y in range(h):
        for x in range(w):
            stripe = 1 if (x // 8) % 2 == 0 else 0
            dpx[x, y] = (210, 165, 80) if stripe else (130, 95, 45)
            # High glossiness -> low roughness after (1 - glossiness) inversion.
            gpx[x, y] = 225 if stripe else 175
            # DirectX normal with clear green-channel slope (G != 128).
            npx[x, y] = (140, 210, 245) if stripe else (115, 60, 245)
            # R=AO(230), G=roughness(unused since gloss exists), B=metallic(240 vs 180)
            opx[x, y] = (230, 80, 240 if stripe else 180)

    diff.save(d / "brass_dx_diff_1k.png")
    gloss.save(d / "brass_dx_gloss_1k.png")
    nor_dx.save(d / "brass_dx_nor_dx_1k.png")
    orm.save(d / "brass_dx_orm_1k.png")
    return d


def test_blender_portable_bundle_reproduces_oak_offline_after_relocation(tmp_path: Path) -> None:
    """F23 Acceptance in real Blender: bundle -> relocate -> delete source -> offline render/BLEND/GLB."""
    assert BLENDER is not None
    # 1. Machine A: import real oak_veneer_01, compile material graph with tint + varnish, package portable bundle.
    src_copy = tmp_path / "machine_a" / "oak_veneer_01"
    shutil.copytree(REPO_OAK_DIR, src_copy)
    oak = import_polyhaven_dir(src_copy, metadata={"tile_size_m": [0.5, 0.5]})
    choice = TextureSelection(
        texture_set_id="oak_veneer_01", tint_color="#edd8c0", scale_multiplier=0.8, rotation_deg=20.0,
    )
    graph = compile_texture_set_material(
        oak,
        choice,
        coatings=(CoatingLayer(id="varnish", kind="varnish", roughness=0.18, coat_weight=0.8),),
        require_visible_pattern=True,
    )
    bundle_a = tmp_path / "machine_a_bundle"
    package_portable_bundle(
        bundle_a,
        [oak],
        target_resolution=256,
        materials={graph.id: graph.to_dict()},
    )

    # 2. Relocate bundle to Machine B and delete original files completely!
    bundle_b = tmp_path / "machine_b_offline" / "oak_bundle"
    shutil.copytree(bundle_a, bundle_b)
    shutil.rmtree(src_copy)
    shutil.rmtree(bundle_a)

    # 3. Load offline from relocated directory, compile in Blender, pack into BLEND and bake into GLB.
    idx_b, mats_b = load_portable_bundle(bundle_b)
    oak_b = idx_b.get("oak_veneer_01", verify_files=True)
    tex_paths = resolve_texture_paths(oak_b)
    graph_dict = mats_b[graph.id]

    blend_path = tmp_path / "oak_offline.blend"
    glb_path = tmp_path / "oak_offline.glb"

    async def scenario():
        client = BlenderDaemonClient()
        await client.start_daemon(
            command=[BLENDER, "--background", "--factory-startup", "--python", str(DAEMON_SCRIPT)],
            startup_timeout=90,
        )
        try:
            await client.call("clear_scene", {}, timeout=30)
            added = await client.call("add_custom_mesh", {
                "name": "oak_panel",
                "vertices": CUBE_VERTICES,
                "faces": CUBE_FACES,
                "uvs": CUBE_CORNER_UVS,
                "material_graph": graph_dict,
                "texture_paths": tex_paths,
            }, timeout=60)
            await client.call("export", {"path": str(blend_path), "format": "BLEND"}, timeout=60)
            exported = await client.call("export_part_materials_glb", {
                "path": str(glb_path),
                "objects": ["oak_panel"],
                "resolution": 128,
            }, timeout=180)

            # Missing texture path MUST fail loudly — never silently substitute a blank/fallback surface!
            incomplete_paths = dict(list(tex_paths.items())[:-1])
            with pytest.raises(BlenderDaemonError, match="missing verified texture path"):
                await client.call("add_custom_mesh", {
                    "name": "broken_panel",
                    "vertices": CUBE_VERTICES,
                    "faces": CUBE_FACES,
                    "uvs": CUBE_CORNER_UVS,
                    "material_graph": {**graph_dict, "id": "broken_oak"},
                    "texture_paths": incomplete_paths,
                }, timeout=60)
            return added, exported
        finally:
            await client.stop_daemon()

    added, exported = asyncio.run(scenario())
    assert added["material"] == f"SF_Mat_{graph.id}"
    assert exported["objects"][0]["baked"] is True
    assert exported["objects"][0]["normal"] is True
    assert blend_path.is_file() and glb_path.is_file()

    # Delete the relocated bundle too and inspect the saved .blend to prove images were packed offline!
    shutil.rmtree(bundle_b)
    probe = (
        "import bpy, json\n"
        "mat = bpy.data.objects['oak_panel'].data.materials[0]\n"
        "grp = mat.node_tree.nodes['SF_MaterialGraph'].node_tree\n"
        "imgs = {n.name: {'packed': bool(n.image and n.image.packed_file), "
        "'cs': n.image.colorspace_settings.name if n.image else None} "
        "for n in grp.nodes if n.bl_idname == 'ShaderNodeTexImage'}\n"
        "print('PROBE_JSON:' + json.dumps(imgs))\n"
    )
    proc = subprocess.run(
        [BLENDER, "--background", str(blend_path), "--python-expr", probe],
        capture_output=True, text=True, check=True, timeout=60,
    )
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("PROBE_JSON:"))
    imgs = json.loads(line.removeprefix("PROBE_JSON:"))
    assert imgs["tex_base_color"] == {"packed": True, "cs": "sRGB"}
    assert imgs["tex_roughness"] == {"packed": True, "cs": "Non-Color"}
    assert imgs["tex_normal"] == {"packed": True, "cs": "Non-Color"}

    # Verify baked GLB contains non-flat base color, roughness and normal maps.
    glb = Glb(glb_path)
    base_img = glb.base_color_image("oak_panel")
    non_black = [px for px in base_img.getdata() if px != (0, 0, 0)]
    assert len(set(non_black)) > 20
    normal_img = glb.normal_image("oak_panel")
    non_black_n = [px for px in normal_img.getdata() if px != (0, 0, 0)]
    assert len(set(non_black_n)) >= 3


def test_blender_directx_normal_glossiness_and_orm_channels_compile_and_bake(tmp_path: Path) -> None:
    """F23 #3 in real Blender: verify DirectX G-flip, glossiness 1-x inversion, and packed ORM R/B split."""
    assert BLENDER is not None
    src_dir = _make_dx_gloss_orm_set(tmp_path)
    tset = import_texture_dir(
        src_dir, set_id="brass_dx_set", metadata={"license": "CC0-1.0", "tile_size_m": [0.4, 0.4]},
    )
    graph = compile_texture_set_material(
        tset,
        TextureSelection(texture_set_id="brass_dx_set", normal_strength=1.0),
        require_visible_pattern=True,
    )
    tex_paths = resolve_texture_paths(tset)
    blend_path = tmp_path / "brass_dx.blend"
    glb_path = tmp_path / "brass_dx.glb"

    async def scenario():
        client = BlenderDaemonClient()
        await client.start_daemon(
            command=[BLENDER, "--background", "--factory-startup", "--python", str(DAEMON_SCRIPT)],
            startup_timeout=90,
        )
        try:
            await client.call("clear_scene", {}, timeout=30)
            await client.call("add_custom_mesh", {
                "name": "brass_plate",
                "vertices": CUBE_VERTICES,
                "faces": CUBE_FACES,
                "uvs": CUBE_CORNER_UVS,
                "material_graph": graph.to_dict(),
                "texture_paths": tex_paths,
            }, timeout=60)
            await client.call("export", {"path": str(blend_path), "format": "BLEND"}, timeout=60)
            return await client.call("export_part_materials_glb", {
                "path": str(glb_path),
                "objects": ["brass_plate"],
                "resolution": 128,
            }, timeout=180)
        finally:
            await client.stop_daemon()

    exported = asyncio.run(scenario())
    assert exported["objects"][0]["baked"] is True
    assert exported["objects"][0]["normal"] is True

    # Inspect Blender ShaderNodeGroup to verify exact conversion nodes for DirectX, Glossiness and ORM.
    probe = (
        "import bpy, json\n"
        "mat = bpy.data.objects['brass_plate'].data.materials[0]\n"
        "grp = mat.node_tree.nodes['SF_MaterialGraph'].node_tree\n"
        "info = {\n"
        "  'nodes': {n.name: n.bl_idname for n in grp.nodes},\n"
        "  'dx_flip_op': grp.nodes['tex_normal_dx_flip_g'].operation,\n"
        "  'gloss_inv_op': grp.nodes['tex_gloss_invert'].operation,\n"
        "  'orm_links': [(l.from_socket.name, l.to_node.name, l.to_socket.name) "
        "for l in grp.links if l.from_node.name == 'tex_orm_sep_rgb'],\n"
        "}\n"
        "print('PROBE_JSON:' + json.dumps(info))\n"
    )
    proc = subprocess.run(
        [BLENDER, "--background", str(blend_path), "--python-expr", probe],
        capture_output=True, text=True, check=True, timeout=60,
    )
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("PROBE_JSON:"))
    info = json.loads(line.removeprefix("PROBE_JSON:"))
    assert info["nodes"]["tex_normal_dx_flip_g"] == "ShaderNodeMath"
    assert info["nodes"]["tex_normal_dx_to_gl"] == "ShaderNodeCombineColor"
    assert info["dx_flip_op"] == "SUBTRACT"
    assert info["gloss_inv_op"] == "SUBTRACT"
    assert any(
        sock == "Blue" and dst == "principled" and dst_sock == "Metallic" for sock, dst, dst_sock in info["orm_links"]
    )
    assert any(sock == "Red" and dst == "output" and dst_sock == "AO" for sock, dst, dst_sock in info["orm_links"])

    # Verify baked metallicRoughnessTexture has BOTH low roughness (from inverted high glossiness!)
    # AND high metallic (from ORM Blue channel!).
    glb = Glb(glb_path)
    mr = glb.roughness_image("brass_plate")
    # Filter out unbaked atlas background texels (glTF fills unused R=255, G=0, B=0).
    painted = [px for px in mr.getdata() if px[1] > 0 or px[2] > 0]
    assert painted
    avg_rough = sum(px[1] for px in painted) / len(painted)
    avg_metal = sum(px[2] for px in painted) / len(painted)
    # Glossiness was 175..225/255 (~0.69..0.88) -> inverted roughness should be low (~0.12..0.31 -> 30..80/255).
    assert avg_rough < 110, f"expected inverted low roughness from high glossiness, got avg {avg_rough}"
    # Metallic from ORM B was 180..240/255 -> baked metallic should be high (~210/255).
    assert avg_metal > 180, f"expected high metallic from ORM Blue channel, got avg {avg_metal}"
