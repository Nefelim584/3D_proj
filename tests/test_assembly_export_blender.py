"""Real-Blender test for composing and exporting an assembly scene without an LLM."""

from __future__ import annotations

import asyncio
import json
import math
import struct
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from shapeforge.assembly import AssemblyDraft
from shapeforge.assembly_agent import _validate_geometry
from shapeforge.assembly_export import export_scene, parse_scene_document
from shapeforge.blender.client import BlenderDaemonClient
from shapeforge.cli import find_blender, main
from shapeforge.composition import JointPlacement, compose

BLENDER: str | None
try:
    BLENDER = find_blender()
except SystemExit:
    BLENDER = None

pytestmark = [
    pytest.mark.blender,
    pytest.mark.skipif(BLENDER is None, reason="Blender not installed"),
]

DRAFT: dict[str, Any] = {
    "name": "plaque",
    "size_m": [0.6, 0.4, 0.15],
    "root": "base",
    "parts": [
        {"id": "base", "purpose": "supporting plank", "size_m": [0.6, 0.4, 0.05],
         "up": "+z", "front": "-y"},
        {"id": "panel", "purpose": "panel on top", "size_m": [0.5, 0.1, 0.1],
         "up": "+z", "front": "-y"},
    ],
    "instances": [{"id": "base", "part": "base"}, {"id": "panel", "part": "panel"}],
    "joints": [{
        "a": {"instance": "base", "uv": [0.5, 0.5], "normal": "+z"},
        "b": {"instance": "panel", "uv": [0.5, 0.5], "normal": "-z"},
    }],
}

_UNIT_BOX = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
             [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
_FACES = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
          [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
          [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]


def _box(size: tuple[float, float, float]) -> dict[str, Any]:
    return {
        "method": "mesh",
        "vertices_m": [[x * size[0], y * size[1], z * size[2]] for x, y, z in _UNIT_BOX],
        "faces": _FACES,
    }


def _document(draft: dict[str, Any] | None = None, roll: float = 0.0, *, detailed: bool = False) -> dict[str, Any]:
    plan = AssemblyDraft.model_validate(DRAFT if draft is None else draft).to_plan()
    meshes = {part.id: _box(part.size_m) for part in plan.parts}
    if detailed:
        panel = next(part for part in plan.parts if part.id == "panel")
        meshes["panel"] = _validate_geometry({
            "part": "panel", "method": "procedural",
            "base": {"op": "loft", "axis": "z", "segments": 48, "power": 6,
                     "sections": [[0, .8, .8], [.3, 1, 1], [.7, 1, 1], [1, .8, .8]]},
        }, panel.model_dump(mode="json"))
    composition = compose(plan, (JointPlacement("panel", roll),), meshes).to_dict()
    return {
        "schema_version": 1,
        "prompt": "plaque",
        "plan": plan.model_dump(mode="json"),
        "parts": [
            {"part_id": "base", "geometry": meshes["base"],
             "material": {"base_color": "#8a6a44", "roughness": 0.6, "metallic": 0.0}},
            {"part_id": "panel", "geometry": meshes["panel"],
             "material": {"base_color": "#b02030", "roughness": 0.7, "metallic": 0.0}},
        ],
        "instances": composition["instances"],
        "bounds": composition["bounds"],
        "size_m": composition["size_m"],
        "warnings": composition["warnings"],
        "render_settings": {
            "render": {"engine": "CYCLES", "resolution_x": 240, "resolution_y": 160,
                       "samples": 2, "denoise": False},
            "camera": {"direction": [0.35, -0.5, 0.95], "focal_length": 50.0},
            "lighting": {"rig": "THREE_POINT", "params": {}},
        },
    }


def _glb_document(path: Path) -> tuple[dict[str, Any], bytes]:
    data = path.read_bytes()
    assert data[:4] == b"glTF"
    offset, document, binary = 12, None, b""
    while offset + 8 <= len(data):
        length, chunk = struct.unpack_from("<II", data, offset)
        payload = data[offset + 8:offset + 8 + length]
        if chunk == 0x4E4F534A:
            document = json.loads(payload)
        elif chunk == 0x004E4942:
            binary = payload
        offset += 8 + length
    assert document is not None
    return document, binary


def test_export_scene_writes_placed_blend_glb_and_preview(tmp_path: Path) -> None:
    assert BLENDER is not None
    scene = parse_scene_document(_document(detailed=True))

    result = asyncio.run(export_scene(scene, tmp_path, BLENDER))

    blend = Path(result["blend"])
    glb = Path(result["glb"])
    render = Path(result["render"])
    with blend.open("rb") as stream:
        assert stream.read(7) == b"BLENDER"
    assert glb.is_file() and glb.stat().st_size > 0
    assert render.is_file() and render.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert result["isolation"]["mode"] == "assembly"

    document, _ = _glb_document(glb)
    nodes = {node["name"]: node for node in document["nodes"]}
    assert {"inst_base", "inst_panel"} <= set(nodes)
    mesh = document["meshes"][nodes["inst_panel"]["mesh"]]
    assert sum(document["accessors"][part["indices"]]["count"] // 3 for part in mesh["primitives"]) == 384
    # glTF is Y-up, so Blender's (x, y, z) placements arrive as (x, z, -y).
    base_location = nodes["inst_base"].get("translation", [0.0, 0.0, 0.0])
    panel_location = nodes["inst_panel"].get("translation", [0.0, 0.0, 0.0])
    assert base_location == pytest.approx([0.0, 0.025, 0.0], abs=1e-5)
    assert panel_location == pytest.approx([0.0, 0.1, 0.0], abs=1e-5)
    materials = document["materials"]
    colors = sorted(tuple(round(channel, 4) for channel in material["pbrMetallicRoughness"]["baseColorFactor"][:3])
                    for material in materials)
    assert len(colors) == 2
    assert result["camera"]["focal_length"] == 50.0
    assert result["render_settings"]["resolution_x"] == 240


def test_rebuild_is_byte_reproducible_from_the_saved_scene(tmp_path: Path) -> None:
    """Rebuilding the saved document must reproduce identical instance transforms."""
    assert BLENDER is not None
    original = _document()
    first = parse_scene_document(original)
    result_a = asyncio.run(export_scene(first, tmp_path / "a", BLENDER))
    second = parse_scene_document(original)
    result_b = asyncio.run(export_scene(second, tmp_path / "b", BLENDER))

    document_a, _ = _glb_document(Path(result_a["glb"]))
    document_b, _ = _glb_document(Path(result_b["glb"]))
    for name in {"inst_base", "inst_panel"}:
        node_a = next(node for node in document_a["nodes"] if node["name"] == name)
        node_b = next(node for node in document_b["nodes"] if node["name"] == name)
        assert node_a.get("translation") is not None
        assert node_a.get("translation") == pytest.approx(node_b.get("translation"), abs=1e-9)
        assert node_a.get("rotation") == pytest.approx(node_b.get("rotation"), abs=1e-9)


def test_saved_scene_with_the_fitted_camera_rebuilds_identically(tmp_path: Path) -> None:
    """Persist the returned camera and rebuild from that exact document."""
    assert BLENDER is not None
    scene = parse_scene_document(_document())
    first = asyncio.run(export_scene(scene, tmp_path / "first", BLENDER))
    saved = _document()
    saved["render_settings"] = {
        **saved["render_settings"],
        "camera": {**saved["render_settings"]["camera"], **first["camera"]},
    }

    rebuilt_scene = parse_scene_document(saved)
    second = asyncio.run(export_scene(rebuilt_scene, tmp_path / "second", BLENDER))

    first_document, _ = _glb_document(Path(first["glb"]))
    second_document, _ = _glb_document(Path(second["glb"]))
    for name in {"inst_base", "inst_panel"}:
        first_node = next(node for node in first_document["nodes"] if node["name"] == name)
        second_node = next(node for node in second_document["nodes"] if node["name"] == name)
        assert first_node.get("translation") == pytest.approx(second_node.get("translation"), abs=1e-9)
        assert first_node.get("rotation") == pytest.approx(second_node.get("rotation"), abs=1e-9)
    assert first["camera"] == second["camera"]


def test_offline_rebuild_compiles_a_branched_recipe_without_a_baked_mesh(tmp_path: Path) -> None:
    from tests.test_geometry_recipe import branched

    assert BLENDER is not None
    scene = _document()
    graph = branched()
    graph["regions"]["joint"] = "cap:end"
    scene["parts"][0]["geometry"] = {"method": "recipe", "recipe": graph}
    source = tmp_path / "recipe.json"
    source.write_text(json.dumps(scene), encoding="utf-8")
    output = tmp_path / "rebuilt"
    assert main(["assembly-rebuild", str(source), "-o", str(output), "--blender", BLENDER]) == 0
    glb, _ = _glb_document(output / "assembly.glb")
    base = next(n for n in glb["nodes"] if n["name"] == "inst_base")
    primitives = glb["meshes"][base["mesh"]]["primitives"]
    assert sum(glb["accessors"][p["indices"]]["count"] for p in primitives) == 44 * 3


def test_offline_rebuild_exports_a_curved_handle_with_two_joints(tmp_path: Path) -> None:
    from tests.test_recipe_paths import handle

    assert BLENDER is not None
    draft, graph = handle()
    scene = _document(draft)
    scene["parts"][1]["geometry"] = {"method": "recipe", "recipe": graph}
    source = tmp_path / "handle.json"
    source.write_text(json.dumps(scene), encoding="utf-8")
    output = tmp_path / "rebuilt"
    assert main(["assembly-rebuild", str(source), "-o", str(output), "--blender", BLENDER]) == 0
    glb, _ = _glb_document(output / "assembly.glb")
    panel = next(n for n in glb["nodes"] if n["name"] == "inst_panel")
    primitive = glb["meshes"][panel["mesh"]]["primitives"][0]
    positions = glb["accessors"][primitive["attributes"]["POSITION"]]
    assert sorted(b - a for a, b in zip(positions["min"], positions["max"])) == pytest.approx([.02, .1, .5])
    assert glb["accessors"][primitive["indices"]]["count"] > 36


@pytest.mark.parametrize("linked_tool", [False, True], ids=["profile", "boolean"])
def test_offline_rebuild_keeps_both_faces_of_the_panel_cutout(tmp_path: Path, linked_tool: bool) -> None:
    from tests.test_recipe_booleans import window
    from tests.test_recipe_profiles import panel_recipe

    assert BLENDER is not None
    scene = _document()
    scene["parts"][0]["geometry"] = {"method": "recipe", "recipe": window() if linked_tool else panel_recipe()}
    source = tmp_path / "panel.json"
    source.write_text(json.dumps(scene), encoding="utf-8")
    output = tmp_path / "rebuilt"
    assert main(["assembly-rebuild", str(source), "-o", str(output), "--blender", BLENDER]) == 0
    glb, binary = _glb_document(output / "assembly.glb")
    base = next(n for n in glb["nodes"] if n["name"] == "inst_base")
    assert {n["name"] for n in glb["nodes"] if "mesh" in n} == {"inst_base", "inst_panel"}

    def read_array(index):
        accessor = glb["accessors"][index]
        view = glb["bufferViews"][accessor["bufferView"]]
        offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        fmt = {5121: "<B", 5123: "<H", 5125: "<I", 5126: "<3f"}[accessor["componentType"]]
        stride = view.get("byteStride", struct.calcsize(fmt))
        return [struct.unpack_from(fmt, binary, offset + i * stride) for i in range(accessor["count"])]

    area = 0.0
    for primitive in glb["meshes"][base["mesh"]]["primitives"]:
        vertices = read_array(primitive["attributes"]["POSITION"])
        indices = [i for i, in read_array(primitive["indices"])]
        for offset in range(0, len(indices), 3):
            a, b, c = (vertices[i] for i in indices[offset:offset + 3])
            # Project to XZ (glTF is Y-up); the vertical walls contribute zero.
            area += abs((b[0] - a[0]) * (c[2] - a[2]) - (c[0] - a[0]) * (b[2] - a[2])) / 2
    assert area == pytest.approx(2 * (.6 * .4 - .15 * .2), abs=1e-6)


def test_offline_rebuild_preserves_tilt_and_anchor_in_glb(tmp_path: Path) -> None:
    assert BLENDER is not None
    draft = deepcopy(DRAFT)
    draft["parts"][1].update(size_m=[.35, .03, .35])
    draft["joints"] = [{
        "a": {"instance": "base", "uv": [.5, .5], "normal": "+y"},
        "b": {"instance": "panel", "uv": [.5, .1], "normal": "-y"},
    }]
    roll = 12.5
    scene = _document(draft, roll)
    source = tmp_path / "tilted.json"
    source.write_text(json.dumps(scene), encoding="utf-8")
    output = tmp_path / "rebuilt"
    assert main(["assembly-rebuild", str(source), "-o", str(output), "--blender", BLENDER]) == 0

    document, _ = _glb_document(output / "assembly.glb")
    nodes = {node["name"]: node for node in document["nodes"]}
    rotation = nodes["inst_panel"]["rotation"]
    if rotation[3] < 0:
        rotation = [-component for component in rotation]
    theta = math.radians(roll)
    # Blender -Y is glTF +Z, so a positive roll moves the top toward -X.
    assert rotation == pytest.approx((0, 0, math.sin(theta / 2), math.cos(theta / 2)), abs=1e-6)
    angle = 2 * math.atan2(rotation[2], rotation[3])
    x, y, z = nodes["inst_panel"]["translation"]
    anchor_height = (.1 - .5) * .35
    panel_anchor = (x - math.sin(angle) * anchor_height, y + math.cos(angle) * anchor_height, z + .015)
    bx, by, bz = nodes["inst_base"]["translation"]
    assert panel_anchor == pytest.approx((bx, by, bz - .2), abs=1e-6)
    assert (output / "assembly_render.png").is_file()


def test_export_refuses_to_clear_a_running_scene(tmp_path: Path) -> None:
    assert BLENDER is not None
    client = BlenderDaemonClient()

    async def scenario() -> None:
        await client.start_daemon(blender_executable=BLENDER, startup_timeout=90)
        try:
            with pytest.raises(Exception, match="already-running"):
                await export_scene(parse_scene_document(_document()), tmp_path, BLENDER, client)
        finally:
            await client.stop_daemon()

    asyncio.run(scenario())


def test_fix32_default_export_uses_three_quarter_camera_and_aimed_three_point_lights(tmp_path: Path) -> None:
    """FIX-32: default export frames a 3/4 angle and aims KeyLight/FillLight/RimLight at the origin."""
    import subprocess

    from shapeforge.assembly_export import DEFAULT_RENDER_SETTINGS

    assert BLENDER is not None
    doc = _document()
    doc["render_settings"] = {
        "render": {"engine": "CYCLES", "resolution_x": 240, "resolution_y": 160, "samples": 2, "denoise": False},
        "camera": dict(DEFAULT_RENDER_SETTINGS["camera"]),
        "lighting": dict(DEFAULT_RENDER_SETTINGS["lighting"]),
    }
    scene = parse_scene_document(doc)
    result = asyncio.run(export_scene(scene, tmp_path, BLENDER))
    assert Path(result["render"]).is_file()

    inspect_code = "\n".join([
        "import bpy, json, math",
        "from mathutils import Vector",
        "out = {}",
        "for name in ('KeyLight', 'FillLight', 'RimLight'):",
        "    obj = bpy.data.objects[name]",
        "    emit = (obj.matrix_world.to_3x3() @ Vector((0, 0, -1))).normalized()",
        "    to_origin = (-obj.location).normalized()",
        "    out[name] = {",
        "        'type': obj.data.type,",
        "        'emit': list(emit),",
        "        'dot_origin': emit.dot(to_origin),",
        "        'angle_deg': math.degrees(getattr(obj.data, 'angle', 0.0)),",
        "    }",
        "print('LIGHT_INFO:' + json.dumps(out))",
    ])
    proc = subprocess.run(
        [BLENDER, "--background", result["blend"], "--python-expr", inspect_code],
        check=True, capture_output=True, text=True, timeout=60,
    )
    line = next(row for row in proc.stdout.splitlines() if row.startswith("LIGHT_INFO:"))
    lights = json.loads(line.removeprefix("LIGHT_INFO:"))

    assert set(lights) == {"KeyLight", "FillLight", "RimLight"}
    # KeyLight must shine diagonally downward (NOT straight down -Z) toward back-right (+X, +Y, -Z).
    key_emit = lights["KeyLight"]["emit"]
    assert lights["KeyLight"]["type"] == "SUN"
    assert key_emit[0] > 0.2 and key_emit[1] > 0.2 and -0.85 < key_emit[2] < -0.35
    assert lights["KeyLight"]["dot_origin"] > 0.999
    assert lights["KeyLight"]["angle_deg"] == pytest.approx(5.0, abs=0.1)
    # FillLight and RimLight must also aim directly toward the origin.
    assert lights["FillLight"]["dot_origin"] > 0.999
    assert lights["RimLight"]["dot_origin"] > 0.999
