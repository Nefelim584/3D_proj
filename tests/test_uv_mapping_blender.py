"""Real-Blender F21 acceptance tests: coordinate spaces, curved checker, 2x wood grain, UDIM->GLB and rebuild."""

from __future__ import annotations

import asyncio
import json
import math
import subprocess
from pathlib import Path

import pytest

from shapeforge.assembly_export import export_scene, parse_scene_document
from shapeforge.assembly_scene_file import read_scene_file, write_scene
from shapeforge.blender.client import BlenderDaemonClient
from shapeforge.cli import find_blender
from shapeforge.path3d import Path3D, PathNode
from shapeforge.section_mesh import Sweep, build_sections, plan_sweep
from shapeforge.turned_profile import execute_turn, plan_turn
from shapeforge.uv_mapping import (
    build_part_uvs,
    measure_uv_quality,
    pack_islands,
    topology_digest,
    unwrap_panel,
)
from tests.test_assembly_compose import _document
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


def _tri_box(sx: float, sy: float, sz: float) -> tuple[list[list[float]], list[list[int]], list[str]]:
    verts = [
        [0.0, 0.0, 0.0], [sx, 0.0, 0.0], [sx, sy, 0.0], [0.0, sy, 0.0],
        [0.0, 0.0, sz], [sx, 0.0, sz], [sx, sy, sz], [0.0, sy, sz],
    ]
    faces = [
        [0, 3, 2], [0, 2, 1],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6],
        [3, 0, 4], [3, 4, 7],
    ]
    labels = [
        "cap:start", "cap:start", "cap:end", "cap:end",
        "wall:f", "wall:f", "wall:r", "wall:r",
        "wall:b", "wall:b", "wall:l", "wall:l",
    ]
    return verts, faces, labels


def _centered(verts: list[list[float]]) -> list[list[float]]:
    lo = [min(v[i] for v in verts) for i in range(3)]
    hi = [max(v[i] for v in verts) for i in range(3)]
    mid = [0.5 * (a + b) for a, b in zip(lo, hi)]
    return [[v[i] - mid[i] for i in range(3)] for v in verts]


def test_blender_authored_coordinate_sources_are_separate_from_bake_uvs(tmp_path: Path) -> None:
    """F21 #1: local_meters, profile, uv, planar and triplanar all build and bake cleanly into GLB."""
    assert BLENDER is not None
    glb_path = tmp_path / "coord_sources.glb"
    verts, faces, labels = _tri_box(0.4, 0.3, 0.2)
    centered = _centered(verts)
    bundle = build_part_uvs(verts, faces, labels, method="panel", max_atlas_side=256)
    bake_uvs = [[u, v] for u, v in bundle["uv_map"].corner_uvs]
    profile_uvs = [[u, v] for u, v in bundle["profile_uvs"]]

    sources = [
        ("src_local", {"source": "local_meters"}),
        ("src_profile", {"source": "profile"}),
        ("src_uv", {"source": "uv", "uv_layer": "AuthoredUV", "scale_m": 0.4}),
        ("src_planar", {"source": "planar", "axis": "z"}),
        ("src_triplanar", {"source": "triplanar", "blend": 0.25}),
    ]

    async def scenario():
        client = BlenderDaemonClient()
        await client.start_daemon(
            command=[BLENDER, "--background", "--factory-startup", "--python", str(DAEMON_SCRIPT)],
            startup_timeout=90,
        )
        try:
            await client.call("clear_scene", {}, timeout=30)
            obj_ids = []
            for name, coords in sources:
                payload = {
                    "name": name,
                    "vertices": centered,
                    "faces": faces,
                    "uvs": bake_uvs,
                    "uv_layer": "AuthoredUV",
                    "bake_uvs": bake_uvs,
                    "profile_uvs": profile_uvs,
                    "seams": [[a, b] for a, b in bundle["uv_map"].seams],
                    "part_material": {
                        "base_color": "#8b5a2b",
                        "roughness": 0.45,
                        "metallic": 0.0,
                        "texture": {
                            "pattern": {"op": "bands", "axis": "z", "spacing_m": 0.06, "distortion": 0.0},
                            "color": "#4e2e10",
                            "roughness": 0.65,
                            "relief_m": 0.002,
                            "coordinates": coords,
                        },
                    },
                }
                added = await client.call("add_custom_mesh", payload, timeout=30)
                obj_ids.append(added["object_id"])

            result = await client.call("export_part_materials_glb", {
                "path": str(glb_path),
                "objects": obj_ids,
                "resolution": 128,
            }, timeout=180)
            return result
        finally:
            await client.stop_daemon()

    result = asyncio.run(scenario())
    assert len(result["objects"]) == 5
    glb = Glb(glb_path)
    for name, _ in sources:
        primitive, material = glb.primitive(name)
        assert "TEXCOORD_0" in primitive["attributes"]
        assert "TANGENT" in primitive["attributes"]
        assert "normalTexture" in material
        img = glb.base_color_image(name)
        assert img.size == (128, 128)
        # Non-flat baked texture (pattern actually evaluated in the chosen coordinate space).
        colors = {img.getpixel((x, y)) for y in range(0, 128, 4) for x in range(0, 128, 4)}
        colors.discard((0, 0, 0))
        assert len(colors) > 2, f"{name} baked flat"


def test_blender_revolved_vase_preserves_f21_uvs_seams_zero_overlaps_and_tangents(tmp_path: Path) -> None:
    """F21 Acceptance #1 & #3: curved revolved vase keeps F21 UVs, marked seams, zero overlaps and tangents."""
    assert BLENDER is not None
    blend_path = tmp_path / "vase.blend"
    glb_path = tmp_path / "vase.glb"

    plan = plan_turn(
        [[0.06, 0.0], [0.11, 0.08], [0.13, 0.16], [0.06, 0.28], [0.075, 0.34]],
        axis="z",
        segments=24,
    )
    verts, faces, labels, _ = execute_turn(plan)
    bundle = build_part_uvs(verts, faces, labels, method="revolve", axis="z", max_atlas_side=256)
    assert bundle["quality"].passed is True

    async def scenario():
        client = BlenderDaemonClient()
        await client.start_daemon(
            command=[BLENDER, "--background", "--factory-startup", "--python", str(DAEMON_SCRIPT)],
            startup_timeout=90,
        )
        try:
            await client.call("clear_scene", {}, timeout=30)
            await client.call("add_custom_mesh", {
                "name": "ceramic_vase",
                "vertices": [list(v) for v in verts],
                "faces": [list(f) for f in faces],
                "bake_uvs": [[u, v] for u, v in bundle["uv_map"].corner_uvs],
                "profile_uvs": [[u, v] for u, v in bundle["profile_uvs"]],
                "seams": [[a, b] for a, b in bundle["uv_map"].seams],
                "part_material": {
                    "base_color": "#c9b39c",
                    "roughness": 0.35,
                    "metallic": 0.0,
                    "texture": {
                        "pattern": {"op": "bands", "axis": "x", "spacing_m": 0.05, "distortion": 0.05},
                        "color": "#7b5e45",
                        "roughness": 0.55,
                        "relief_m": 0.002,
                        "coordinates": {"source": "profile"},
                    },
                },
            }, timeout=30)
            await client.call("export", {"path": str(blend_path), "format": "BLEND"}, timeout=60)
            return await client.call("export_part_materials_glb", {
                "path": str(glb_path),
                "objects": ["ceramic_vase"],
                "resolution": 256,
            }, timeout=180)
        finally:
            await client.stop_daemon()

    export_info = asyncio.run(scenario())
    assert export_info["objects"][0]["uv_layer"] == "SF_BakeUV"

    # Inspect .blend to prove F21 UV layer, profile coords attribute, and seams survived.
    probe = "\n".join([
        "import bpy, json",
        "obj = bpy.data.objects['ceramic_vase']",
        "m = obj.data",
        "print('PROBE:' + json.dumps({",
        "  'uvs': [l.name for l in m.uv_layers],",
        "  'has_profile': 'sf_profile_uv' in m.attributes,",
        "  'seam_edges': sum(1 for e in m.edges if e.use_seam),",
        "}))",
    ])
    proc = subprocess.run([BLENDER, "--background", str(blend_path), "--python-expr", probe],
                          capture_output=True, text=True, check=True)
    line = next(row for row in proc.stdout.splitlines() if row.startswith("PROBE:"))
    info = json.loads(line.split("PROBE:", 1)[1])
    assert "SF_BakeUV" in info["uvs"]
    assert info["has_profile"] is True
    assert info["seam_edges"] >= len(bundle["uv_map"].seams)

    # Verify exported GLB has zero overlaps, zero flips, no collapsed tris and valid TANGENT.
    glb = Glb(glb_path)
    primitive, _ = glb.primitive("ceramic_vase")
    assert "TEXCOORD_0" in primitive["attributes"]
    assert "TANGENT" in primitive["attributes"]
    uv_tris = glb.uv_triangles("ceramic_vase")
    flat_uvs = [pt for tri in uv_tris for pt in tri]
    pos = glb.accessor(primitive["attributes"]["POSITION"])
    idxs = [row[0] for row in glb.accessor(primitive["indices"])]
    tri_faces = [(idxs[i], idxs[i + 1], idxs[i + 2]) for i in range(0, len(idxs), 3)]
    # glTF flips V relative to Blender; unwrap either orientation for positive-area check.
    q = measure_uv_quality(pos, tri_faces, [(u, 1.0 - v) for u, v in flat_uvs], atlas_size=256)
    assert q.undeclared_overlaps == ()
    assert q.degenerate_triangles == ()
    assert q.out_of_bounds_triangles == ()
    assert q.anisotropy_max < 2.8


def test_blender_doubled_wood_beam_keeps_constant_grain_spacing_in_baked_glb(tmp_path: Path) -> None:
    """F21 Acceptance #2 in real Blender: doubling beam length keeps wood-band spacing constant."""
    assert BLENDER is not None
    glb_path = tmp_path / "beams.glb"

    def _beam(length_m: float):
        ring = tuple(
            (0.03 * math.cos(math.tau * i / 16), 0.03 * math.sin(math.tau * i / 16))
            for i in range(16)
        )
        path = Path3D(
            nodes=[PathNode(point_m=[0.0, 0.0, 0.0]), PathNode(point_m=[0.0, 0.0, length_m])],
            normal=[1.0, 0.0, 0.0],
            chord_m=0.005,
        )
        plan = plan_sweep(Sweep(path=path), (ring,))
        verts, faces, labels, _ = build_sections(plan)
        bundle = build_part_uvs(
            verts, faces, labels,
            method="sweep",
            grid_widths=plan.grid.widths,
            grid_distances=plan.grid.distances,
            base_texels_per_m=256.0,
            grain_locked=True,
            max_atlas_side=512,
        )
        return verts, faces, bundle

    v_short, f_short, b_short = _beam(0.40)
    v_long, f_long, b_long = _beam(0.80)

    # In part_material.py _PERPENDICULAR_AXIS["y"] == "z", so axis="y" bands vary along the Z beam length.
    wood_mat = {
        "base_color": "#d8a868",
        "roughness": 0.5,
        "metallic": 0.0,
        "texture": {
            "pattern": {"op": "bands", "axis": "y", "spacing_m": 0.08, "distortion": 0.0},
            "color": "#583416",
            "roughness": 0.7,
            "relief_m": 0.0,
            "coordinates": {"source": "local_meters"},
        },
    }

    async def scenario():
        client = BlenderDaemonClient()
        await client.start_daemon(
            command=[BLENDER, "--background", "--factory-startup", "--python", str(DAEMON_SCRIPT)],
            startup_timeout=90,
        )
        try:
            await client.call("clear_scene", {}, timeout=30)
            for name, verts, faces, bundle in (
                ("beam_short", v_short, f_short, b_short),
                ("beam_long", v_long, f_long, b_long),
            ):
                await client.call("add_custom_mesh", {
                    "name": name,
                    "vertices": [list(v) for v in verts],
                    "faces": [list(f) for f in faces],
                    "bake_uvs": [[u, v] for u, v in bundle["uv_map"].corner_uvs],
                    "profile_uvs": [[u, v] for u, v in bundle["profile_uvs"]],
                    "part_material": wood_mat,
                }, timeout=30)
            return await client.call("export_part_materials_glb", {
                "path": str(glb_path),
                "objects": ["beam_short", "beam_long"],
                "resolution": 512,
                "part_resolutions": {
                    "beam_short": b_short["atlas"].atlas_size,
                    "beam_long": b_long["atlas"].atlas_size,
                },
            }, timeout=180)
        finally:
            await client.stop_daemon()

    asyncio.run(scenario())
    glb = Glb(glb_path)

    def _band_transitions(obj_name: str, bundle: dict) -> int:
        img = glb.base_color_image(obj_name)
        w, h = img.size
        wall = next(i for i in bundle["uv_map"].islands if i.label == "wall:outer")
        u0, v0, u1, v1 = wall.bounds()
        # Sample down the centre of the wall island in V (along beam length).
        x_px = int(((u0 + u1) * 0.5) * (w - 1))
        y_start = int((1.0 - v1) * (h - 1)) + 3
        y_end = int((1.0 - v0) * (h - 1)) - 3
        luma = [0.3 * r + 0.6 * g + 0.1 * b for r, g, b in (img.getpixel((x_px, y)) for y in range(y_start, y_end))]
        mid = 0.5 * (min(luma) + max(luma))
        states = [v > mid for v in luma]
        return sum(1 for a, b in zip(states, states[1:]) if a != b)

    short_transitions = _band_transitions("beam_short", b_short)
    long_transitions = _band_transitions("beam_long", b_long)
    # 0.40m / 0.08m = 5 cycles (~10 transitions), 0.80m / 0.08m = 10 cycles (~20 transitions).
    assert short_transitions >= 8
    assert long_transitions >= short_transitions * 1.75


def test_blender_udim_multi_tile_exports_compatible_glb_slots_and_restores_mesh(tmp_path: Path) -> None:
    """F21 #8 in real Blender: multi-tile UDIM bakes into explicit per-slot GLB primitives with TANGENT."""
    assert BLENDER is not None
    glb_path = tmp_path / "udim_cube.glb"
    verts, faces, labels = _tri_box(0.8, 0.8, 0.8)
    islands, seams = unwrap_panel(verts, faces, labels, grain_locked=True)
    # Force spill across 2+ UDIM tiles by packing 0.8m faces at 512px/m into 512px tiles.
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

    async def scenario():
        client = BlenderDaemonClient()
        await client.start_daemon(
            command=[BLENDER, "--background", "--factory-startup", "--python", str(DAEMON_SCRIPT)],
            startup_timeout=90,
        )
        try:
            await client.call("clear_scene", {}, timeout=30)
            await client.call("add_custom_mesh", {
                "name": "udim_box",
                "vertices": _centered(verts),
                "faces": faces,
                "bake_uvs": [[u, v] for u, v in uv_map.corner_uvs],
                "part_material": {
                    "base_color": "#4477aa",
                    "roughness": 0.4,
                    "metallic": 0.0,
                    "texture": {
                        "pattern": {"op": "weave", "axis": "z", "spacing_m": 0.1},
                        "color": "#aaccff",
                        "roughness": 0.65,
                        "relief_m": 0.002,
                    },
                },
            }, timeout=30)
            return await client.call("export_part_materials_glb", {
                "path": str(glb_path),
                "objects": ["udim_box"],
                "resolution": 128,
            }, timeout=180)
        finally:
            await client.stop_daemon()

    result = asyncio.run(scenario())
    slots = result["objects"][0]["glb_slots"]
    assert len(slots) == len(uv_map.udim_tiles)
    assert [s["udim_tile"] for s in slots] == list(uv_map.udim_tiles)

    glb = Glb(glb_path)
    node = next(n for n in glb.document["nodes"] if n.get("name") == "udim_box")
    primitives = glb.document["meshes"][node["mesh"]]["primitives"]
    assert len(primitives) == len(uv_map.udim_tiles)
    for prim in primitives:
        assert "TEXCOORD_0" in prim["attributes"]
        assert "TANGENT" in prim["attributes"]
        uvs = glb.accessor(prim["attributes"]["TEXCOORD_0"])
        assert all(-1e-4 <= u <= 1.0 + 1e-4 and -1e-4 <= v <= 1.0 + 1e-4 for u, v in uvs)
        mat = glb.document["materials"][prim["material"]]
        assert "baseColorTexture" in mat["pbrMetallicRoughness"]
        assert "normalTexture" in mat


def test_blender_export_scene_and_sfsc_rebuild_with_f21_uvs(tmp_path: Path) -> None:
    """End-to-end export_scene + SFSC v2 container round-trip with F21 UVs and physical-area atlas sizing."""
    assert BLENDER is not None
    doc = _document()
    # Give base a procedural texture so F21 runs automatically during export_scene.
    doc["parts"][0]["material"]["texture"] = {
        "pattern": {"op": "bands", "axis": "x", "spacing_m": 0.05, "distortion": 0.1},
        "color": "#5a3d20",
        "roughness": 0.65,
        "relief_m": 0.002,
    }
    scene = parse_scene_document(doc)
    first = asyncio.run(export_scene(scene, tmp_path / "run1", BLENDER))

    assert "uv_reports" in first
    assert first["uv_reports"]["base"]["quality"]["passed"] is True
    assert first["uv_reports"]["base"]["quality"]["undeclared_overlap_count"] == 0
    assert first["uv_reports"]["base"]["atlas"]["atlas_size"] <= 512

    # Save into SFSC v2 with precomputed F21 UVs + tangents and rebuild offline without LLM.
    base_geom = doc["parts"][0]["geometry"]
    bundle = build_part_uvs(base_geom["vertices_m"], base_geom["faces"], method="panel", max_atlas_side=512)
    doc["parts"][0]["geometry"] = {
        **base_geom,
        "uvs": [[u, v] for u, v in bundle["uv_map"].corner_uvs],
        "normals": [list(n) for n in bundle["normals"]],
        "tangents": [list(t) for t in bundle["tangents"]],
        "uv_metadata": bundle["uv_map"].to_dict(),
    }
    sfsc_path = tmp_path / "scene.sfsc"
    write_scene(sfsc_path, doc)
    loaded, dense = read_scene_file(sfsc_path)
    rebuilt_scene = parse_scene_document(loaded, dense=dense)
    second = asyncio.run(export_scene(rebuilt_scene, tmp_path / "run2", BLENDER))
    assert Path(second["glb"]).is_file()
    assert second["exported_glb"]["size_m"] == pytest.approx(first["exported_glb"]["size_m"], abs=1e-4)
