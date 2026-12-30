"""Real-Blender F22 acceptance tests: NodeGroups, coating stacks, chips, variation, regions & rebuild."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import pytest

from shapeforge.assembly_export import export_scene, parse_scene_document
from shapeforge.blender.client import BlenderDaemonClient
from shapeforge.cli import find_blender
from shapeforge.material_graph import (
    CoatingLayer,
    MaskSpec,
    MaterialRecipe,
    SubstrateLayer,
    VariationSpec,
    compile_material_recipe,
    load_material_sidecar,
)
from tests.test_assembly_compose import _document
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


def _painted_wood_graph() -> dict:
    return compile_material_recipe(
        MaterialRecipe(
            id="painted_oak",
            substrate=SubstrateLayer(
                kind="wood",
                base_color="#8a5a32",
                secondary_color="#583416",
                roughness=0.62,
                secondary_roughness=0.76,
                metallic=0.0,
                pattern="wood_grain",
                scale_m=(0.05, 0.05, 0.25),
                axis="z",
                distortion=0.3,
                relief_m=0.0015,
            ),
            coatings=(
                CoatingLayer(
                    id="paint",
                    kind="paint",
                    color="#a82828",
                    roughness=0.45,
                    opacity=0.75,
                    mask=MaskSpec(kind="noise", scale_m=(0.15, 0.15, 0.15), threshold=0.4, strength=0.85),
                ),
                CoatingLayer(id="varnish", kind="varnish", roughness=0.16, coat_weight=0.85),
            ),
            variation=VariationSpec(enabled=True, offset_range_m=(0.3, 0.3, 0.0), scale_jitter=0.08, seed=3),
            require_visible_pattern=True,
        )
    ).to_dict()


def _chipped_steel_graph() -> dict:
    return compile_material_recipe(
        MaterialRecipe(
            id="chipped_steel",
            substrate=SubstrateLayer(
                kind="metal",
                base_color="#d0d4da",
                secondary_color="#a8b0b8",
                roughness=0.18,
                secondary_roughness=0.28,
                metallic=0.96,
                pattern="brushed_metal",
                scale_m=(0.04, 0.04, 0.04),
                axis="x",
                relief_m=0.0008,
            ),
            coatings=(
                CoatingLayer(id="paint", kind="paint", color="#204a78", roughness=0.55, metallic=0.0, opacity=1.0),
                CoatingLayer(
                    id="chips",
                    kind="chip",
                    roughness=0.18,
                    expose_layer="substrate",
                    relief_m=0.0015,
                    mask=MaskSpec(
                        kind="noise", scale_m=(0.18, 0.18, 0.18), threshold=0.48, softness=0.06, strength=1.0,
                    ),
                ),
            ),
            require_visible_pattern=True,
        )
    ).to_dict()


def _fabric_graph() -> dict:
    return compile_material_recipe(
        MaterialRecipe(
            id="linen_fabric",
            substrate=SubstrateLayer(
                kind="fabric",
                base_color="#cfc6b0",
                secondary_color="#948870",
                roughness=0.88,
                secondary_roughness=0.96,
                metallic=0.0,
                pattern="weave",
                scale_m=(0.03, 0.03, 0.03),
                axis="z",
                relief_m=0.0015,
            ),
            require_visible_pattern=True,
        )
    ).to_dict()


def _uniform_graph() -> dict:
    return compile_material_recipe(
        MaterialRecipe(
            id="plain_ceramic",
            substrate=SubstrateLayer(
                kind="ceramic",
                base_color="#4070a0",
                roughness=0.22,
                metallic=0.0,
                pattern="uniform",
            ),
        )
    ).to_dict()


def test_blender_compiles_editable_node_groups_chipped_metallic_and_shared_instances(tmp_path: Path) -> None:
    """F22 Acceptance + Items 2, 6, 7, 9 in real Blender 5.3."""
    assert BLENDER is not None
    blend_path = tmp_path / "f22_materials.blend"
    glb_path = tmp_path / "f22_materials.glb"

    wood_graph = _painted_wood_graph()
    steel_graph = _chipped_steel_graph()
    fabric_graph = _fabric_graph()
    uniform_graph = _uniform_graph()

    async def scenario():
        client = BlenderDaemonClient()
        await client.start_daemon(
            command=[BLENDER, "--background", "--factory-startup", "--python", str(DAEMON_SCRIPT)],
            startup_timeout=90,
        )
        try:
            await client.call("clear_scene", {}, timeout=30)
            # Two copies sharing the EXACT same painted wood material + per-instance variation.
            await client.call("add_custom_mesh", {
                "name": "wood_copy_a",
                "vertices": CUBE_VERTICES,
                "faces": CUBE_FACES,
                "material_graph": wood_graph,
                "transform": {"location": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0]},
            }, timeout=30)
            await client.call("add_custom_mesh", {
                "name": "wood_copy_b",
                "vertices": CUBE_VERTICES,
                "faces": CUBE_FACES,
                "material_graph": wood_graph,
                "transform": {"location": [2.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0]},
            }, timeout=30)
            await client.call("add_custom_mesh", {
                "name": "chipped_steel_part",
                "vertices": CUBE_VERTICES,
                "faces": CUBE_FACES,
                "material_graph": steel_graph,
                "transform": {"location": [4.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0]},
            }, timeout=30)
            await client.call("add_custom_mesh", {
                "name": "fabric_part",
                "vertices": CUBE_VERTICES,
                "faces": CUBE_FACES,
                "material_graph": fabric_graph,
                "transform": {"location": [6.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0]},
            }, timeout=30)
            await client.call("add_custom_mesh", {
                "name": "uniform_part",
                "vertices": CUBE_VERTICES,
                "faces": CUBE_FACES,
                "material_graph": uniform_graph,
                "transform": {"location": [8.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0]},
            }, timeout=30)
            # Multi-region finish on one single mesh (top/bottom steel, side walls painted oak).
            await client.call("add_custom_mesh", {
                "name": "multi_region_part",
                "vertices": CUBE_VERTICES,
                "faces": CUBE_FACES,
                "region_materials": {
                    "materials": {"painted_oak": wood_graph, "chipped_steel": steel_graph},
                    "assignments": [
                        {"region": "cap", "material_id": "chipped_steel"},
                        {"region": "wall", "material_id": "painted_oak"},
                    ],
                    "face_labels": ["cap", "cap", "wall", "wall", "wall", "wall"],
                },
                "transform": {"location": [10.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0]},
            }, timeout=30)

            await client.call("export", {"path": str(blend_path), "format": "BLEND"}, timeout=60)
            return await client.call("export_part_materials_glb", {
                "path": str(glb_path),
                "objects": ["wood_copy_a", "chipped_steel_part", "fabric_part", "uniform_part"],
                "resolution": 128,
            }, timeout=180)
        finally:
            await client.stop_daemon()

    export_res = asyncio.run(scenario())
    by_id = {entry["object_id"]: entry for entry in export_res["objects"]}
    # Uniform MaterialGraph must NOT create baked textures!
    assert by_id["uniform_part"]["baked"] is False
    assert by_id["wood_copy_a"]["baked"] is True
    assert by_id["chipped_steel_part"]["baked"] is True
    assert by_id["fabric_part"]["baked"] is True

    # Inspect .blend: editable NodeGroups with named inputs, shared material identity, multi-region slots.
    probe = "\n".join([
        "import bpy, json",
        "wa = bpy.data.objects['wood_copy_a'].data.materials[0]",
        "wb = bpy.data.objects['wood_copy_b'].data.materials[0]",
        "mr = bpy.data.objects['multi_region_part']",
        "grp_w = wa.node_tree.nodes['SF_MaterialGraph'].node_tree",
        "ms = bpy.data.objects['chipped_steel_part'].data.materials[0]",
        "grp_s = ms.node_tree.nodes['SF_MaterialGraph'].node_tree",
        "grp_f = bpy.data.objects['fabric_part'].data.materials[0].node_tree.nodes['SF_MaterialGraph'].node_tree",
        "print('PROBE:' + json.dumps({",
        "  'shared_same_mat': wa.as_pointer() == wb.as_pointer(),",
        "  'wood_inputs': [s.name for s in grp_w.interface.items_tree if s.in_out == 'INPUT'],",
        "  'wood_outputs': [s.name for s in grp_w.interface.items_tree if s.in_out == 'OUTPUT'],",
        "  'wood_nodes': sorted({n.bl_idname for n in grp_w.nodes}),",
        "  'steel_nodes': sorted({n.bl_idname for n in grp_s.nodes}),",
        "  'fabric_nodes': sorted({n.bl_idname for n in grp_f.nodes}),",
        "  'multi_region_slots': len(mr.data.materials),",
        "  'multi_region_poly_slots': [p.material_index for p in mr.data.polygons],",
        "  'has_canonical_meta': bool(wa.get('shapeforge_material_graph')),",
        "}))",
    ])
    proc = subprocess.run(
        [BLENDER, "--background", str(blend_path), "--python-expr", probe],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(next(r for r in proc.stdout.splitlines() if r.startswith("PROBE:")).split("PROBE:", 1)[1])
    # Shared copies reuse the exact same Blender Material datablock (no duplicated shader network!).
    assert info["shared_same_mat"] is True
    assert info["has_canonical_meta"] is True
    assert "varnish Coat Roughness" in info["wood_inputs"]
    assert "Variation Offset" in info["wood_inputs"]
    assert {"BSDF", "Base Color", "Roughness", "Metallic", "Normal", "Height", "AO", "Curvature", "Mask"} <= set(
        info["wood_outputs"]
    )
    # Distinct compiled node families across wood, metal, and fabric.
    assert "ShaderNodeTexWave" in info["wood_nodes"]
    assert "ShaderNodeTexWave" not in info["steel_nodes"]
    assert "ShaderNodeTexWave" in info["fabric_nodes"]
    # Multi-region part assigns 2 materials across its cap vs wall faces.
    assert info["multi_region_slots"] == 2
    assert set(info["multi_region_poly_slots"]) == {0, 1}

    # Inspect exported GLB: chipped paint over bare steel exposes real metallic variation in metallicRoughnessTexture!
    glb = Glb(glb_path)
    mr_img = glb.roughness_image("chipped_steel_part")
    # In glTF metallicRoughnessTexture: G = roughness, B = metallic.
    blue_vals = [mr_img.getpixel((x, y))[2] for y in range(0, 128, 2) for x in range(0, 128, 2)]
    nonzero_g = [
        px
        for y in range(0, 128, 2)
        for x in range(0, 128, 2)
        if (px := mr_img.getpixel((x, y)))[1] > 0
    ]
    metallic_in_islands = [px[2] for px in nonzero_g]
    assert min(metallic_in_islands) < 30, "painted regions should be dielectric (metallic ~ 0)"
    assert max(metallic_in_islands) > 180, "chipped regions must expose bare metallic steel (metallic ~ 1)"
    assert max(blue_vals) > 180

    # Uniform MaterialGraph exported pure scalar PBR factors with no textures.
    u_prim, u_mat = glb.primitive("uniform_part")
    assert "baseColorTexture" not in u_mat["pbrMetallicRoughness"]
    assert "TEXCOORD_0" not in u_prim["attributes"]


def test_blender_unknown_socket_error_reports_blender_version_and_node_id() -> None:
    """F22 #9: unknown socket failure reports exact Blender version and offending node ID."""
    assert BLENDER is not None
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    script = "\n".join([
        "import bpy, json, sys",
        f"sys.path.insert(0, {src_dir!r})",
        "from shapeforge.blender.material_graph import MaterialGraphCompileError, resolve_blender_socket",
        "mat = bpy.data.materials.new('probe_mat')",
        "mat.use_nodes = True",
        "bsdf = mat.node_tree.nodes.new('ShaderNodeBsdfPrincipled')",
        "try:",
        "    resolve_blender_socket(bsdf, 'NonexistentSocketXYZ', is_output=False, node_id='my_bsdf_42')",
        "except MaterialGraphCompileError as exc:",
        "    print('ERR:' + json.dumps({'msg': str(exc), 'ver': exc.blender_version, 'nid': exc.node_id}))",
    ])
    proc = subprocess.run([BLENDER, "--background", "--factory-startup", "--python-expr", script],
                          capture_output=True, text=True, check=True)
    line = next(r for r in proc.stdout.splitlines() if r.startswith("ERR:"))
    err = json.loads(line.split("ERR:", 1)[1])
    assert err["ver"] in err["msg"]
    assert "my_bsdf_42" in err["msg"]
    assert "NonexistentSocketXYZ" in err["msg"]


def test_blender_export_scene_writes_canonical_materials_sidecar_and_rebuilds(tmp_path: Path) -> None:
    """F22 #9: export_scene saves canonical assembly_materials.json sidecar alongside .blend/.glb."""
    assert BLENDER is not None
    doc = _document()
    doc["parts"][0]["material_graph"] = _painted_wood_graph()
    scene = parse_scene_document(doc)

    result = asyncio.run(export_scene(scene, tmp_path / "out", BLENDER))
    assert "materials_sidecar" in result
    sidecar_path = Path(result["materials_sidecar"])
    assert sidecar_path.is_file()
    loaded = load_material_sidecar(sidecar_path)
    assert "base" in loaded
    assert loaded["base"].id == "painted_oak"
    assert Path(result["blend"]).is_file()
    assert Path(result["glb"]).is_file()
