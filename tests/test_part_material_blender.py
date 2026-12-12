"""Real-Blender tests for per-part PBR shaders and baked GLB previews."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import struct
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from shapeforge.blender.client import BlenderDaemonClient, BlenderDaemonError
from shapeforge.cli import find_blender
from shapeforge.part_materials import srgb_to_linear

BLENDER: str | None
try:
    BLENDER = find_blender()
except SystemExit:
    BLENDER = None

DAEMON_SCRIPT = Path(__file__).resolve().parents[1] / "src" / "shapeforge" / "blender" / "daemon.py"

pytestmark = [
    pytest.mark.blender,
    pytest.mark.skipif(BLENDER is None, reason="Blender not installed"),
]

CUBE_VERTICES = [
    [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
    [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5],
]
CUBE_FACES = [
    [0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1],
    [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0],
]
ARBITRARY_VERTICES = [
    [0.0, 0.0, 0.0], [0.7, 0.1, 0.05], [0.15, 0.9, 0.02], [0.2, 0.25, 0.8],
]
ARBITRARY_FACES = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]


class Glb:
    """Minimal reader for the pieces the bake tests need from a binary glTF."""

    def __init__(self, path: Path) -> None:
        data = path.read_bytes()
        assert data[:4] == b"glTF"
        self.document, self.binary = self._parse(data)

    @staticmethod
    def _parse(data: bytes) -> tuple[dict[str, Any], bytes]:
        offset = 12
        document: dict[str, Any] | None = None
        binary = b""
        while offset + 8 <= len(data):
            length, chunk_type = struct.unpack_from("<II", data, offset)
            payload = data[offset + 8 : offset + 8 + length]
            if chunk_type == 0x4E4F534A:
                document = json.loads(payload)
            elif chunk_type == 0x004E4942:
                binary = payload
            offset += 8 + length
        assert document is not None
        return document, binary

    def node_names(self) -> list[str]:
        return [node["name"] for node in self.document.get("nodes", []) if "name" in node]

    def primitive(self, object_name: str) -> tuple[dict[str, Any], dict[str, Any]]:
        node = next(node for node in self.document["nodes"] if node.get("name") == object_name)
        mesh = self.document["meshes"][node["mesh"]]
        assert len(mesh["primitives"]) == 1
        primitive = mesh["primitives"][0]
        material = self.document["materials"][primitive["material"]]
        return primitive, material

    def accessor(self, index: int) -> list[tuple[float, ...]]:
        accessor = self.document["accessors"][index]
        view = self.document["bufferViews"][accessor["bufferView"]]
        offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        components = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[accessor["type"]]
        formats = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I", 5126: "f"}
        fmt = formats[accessor["componentType"]]
        element = struct.calcsize(fmt) * components
        stride = view.get("byteStride", element)
        return [
            struct.unpack_from(f"<{fmt * components}", self.binary, offset + row * stride)
            for row in range(accessor["count"])
        ]

    def image(self, texture: dict[str, Any]) -> Image.Image:
        source = self.document["textures"][texture["index"]]["source"]
        image = self.document["images"][source]
        view = self.document["bufferViews"][image["bufferView"]]
        offset = view.get("byteOffset", 0)
        payload = self.binary[offset : offset + view["byteLength"]]
        return Image.open(io.BytesIO(payload)).convert("RGB")

    def base_color_image(self, object_name: str) -> Image.Image:
        _, material = self.primitive(object_name)
        return self.image(material["pbrMetallicRoughness"]["baseColorTexture"])

    def roughness_image(self, object_name: str) -> Image.Image:
        _, material = self.primitive(object_name)
        return self.image(material["pbrMetallicRoughness"]["metallicRoughnessTexture"])

    def normal_image(self, object_name: str) -> Image.Image:
        _, material = self.primitive(object_name)
        return self.image(material["normalTexture"])

    def uv_triangles(self, object_name: str) -> list[tuple[tuple[float, float], ...]]:
        primitive, _ = self.primitive(object_name)
        uvs = self.accessor(primitive["attributes"]["TEXCOORD_0"])
        indices = [index[0] for index in self.accessor(primitive["indices"])]
        return [
            (uvs[indices[start]][:2], uvs[indices[start + 1]][:2], uvs[indices[start + 2]][:2])
            for start in range(0, len(indices), 3)
        ]


def _pixels(image: Image.Image) -> list[tuple[int, int, int]]:
    data = image.tobytes()
    return [tuple(data[index : index + 3]) for index in range(0, len(data), 3)]


def _image_digest(image: Image.Image) -> str:
    return hashlib.sha256(image.tobytes()).hexdigest()


def _triangle_area(triangle: tuple[tuple[float, float], ...]) -> float:
    (ax, ay), (bx, by), (cx, cy) = triangle
    return abs((bx - ax) * (cy - ay) - (cx - ax) * (by - ay)) / 2.0


def _triangles_overlap(first: tuple[tuple[float, float], ...], second: tuple[tuple[float, float], ...]) -> bool:
    """Separating-axis test; touching islands share an edge but not an area."""
    epsilon = 1e-7
    for polygon in (first, second):
        for index in range(3):
            x1, y1 = polygon[index]
            x2, y2 = polygon[(index + 1) % 3]
            axis = (-(y2 - y1), x2 - x1)
            length = (axis[0] ** 2 + axis[1] ** 2) ** 0.5
            if length <= epsilon:
                continue
            normal = (axis[0] / length, axis[1] / length)
            first_projection = [normal[0] * x + normal[1] * y for x, y in first]
            second_projection = [normal[0] * x + normal[1] * y for x, y in second]
            if min(max(first_projection), max(second_projection)) - max(
                min(first_projection), min(second_projection)
            ) <= epsilon:
                return False
    return True


def _uv_interior_samples(glb: Glb, object_name: str, *, flip_v: bool, size: int = 512) -> list[tuple[int, int]]:
    """Sample points strictly inside every UV triangle, avoiding edges."""
    weights = ((1 / 3, 1 / 3, 1 / 3), (0.6, 0.2, 0.2), (0.2, 0.6, 0.2), (0.2, 0.2, 0.6))
    samples: list[tuple[int, int]] = []
    for triangle in glb.uv_triangles(object_name):
        for first, second, third in weights:
            u = triangle[0][0] * first + triangle[1][0] * second + triangle[2][0] * third
            v = triangle[0][1] * first + triangle[1][1] * second + triangle[2][1] * third
            if flip_v:
                v = 1.0 - v
            x = min(size - 1, max(0, int(u * size)))
            y = min(size - 1, max(0, int(v * size)))
            samples.append((x, y))
    return samples


def _material_texture_keys(material: dict[str, Any]) -> set[str]:
    pbr = material.get("pbrMetallicRoughness", {})
    keys = {key for key in ("baseColorTexture", "metallicRoughnessTexture") if key in pbr}
    if "normalTexture" in material:
        keys.add("normalTexture")
    return keys


def test_baked_glb_channels_color_calibration_and_restore(tmp_path: Path) -> None:
    assert BLENDER is not None
    glb_path = tmp_path / "materials.glb"

    noise = {
        "base_color": "#336699",
        "roughness": 0.25,
        "metallic": 0.0,
        "texture": {
            "pattern": {"op": "noise", "scale_m": [0.1, 0.1, 0.1]},
            "color": "#336699",
            "roughness": 0.25,
            "relief_m": 0.002,
        },
    }
    bands = {
        "base_color": "#aa4422",
        "roughness": 0.4,
        "metallic": 0.1,
        "texture": {
            "pattern": {"op": "bands", "axis": "x", "spacing_m": 0.05, "distortion": 0.4},
            "color": "#ddccbb",
            "roughness": 0.7,
            "relief_m": 0.003,
        },
    }
    weave = {
        "base_color": "#225522",
        "roughness": 0.6,
        "metallic": 0.0,
        "texture": {
            "pattern": {"op": "weave", "axis": "z", "spacing_m": 0.04},
            "color": "#88bb88",
            "roughness": 0.8,
            "relief_m": 0.001,
        },
    }
    uniform = {"base_color": "#336699", "roughness": 0.25, "metallic": 0.0}

    async def scenario():
        client = BlenderDaemonClient()
        await client.start_daemon(
            command=[BLENDER, "--background", "--factory-startup", "--python", str(DAEMON_SCRIPT)],
            startup_timeout=90,
        )
        try:
            await client.call("clear_scene", {}, timeout=30)
            added = {}
            for name, material, transform in (
                ("noise_front", noise, None),
                (
                    "noise_display",
                    noise,
                    {
                        "location": [2.0, 0.0, 0.0],
                        "rotation": [0.0, 0.0, 45.0],
                        "scale": [2.0, 1.0, 1.0],
                    },
                ),
                ("bands", bands, None),
                ("weave", weave, None),
                ("uniform", uniform, None),
                ("not_exported", noise, None),
            ):
                added[name] = await client.call("add_custom_mesh", {
                    "name": name,
                    "vertices": CUBE_VERTICES,
                    "faces": CUBE_FACES,
                    "part_material": material,
                    "transform": transform,
                }, timeout=30)

            assert "ShaderNodeTexCoord" in added["noise_front"]["material_node_types"]
            assert "ShaderNodeBump" in added["noise_front"]["material_node_types"]
            assert "ShaderNodeMath" in added["bands"]["material_node_types"]
            assert "ShaderNodeTexNoise" in added["bands"]["material_node_types"]
            assert "ShaderNodeMath" in added["weave"]["material_node_types"]
            assert added["uniform"]["material_node_types"] == [
                "ShaderNodeBsdfPrincipled", "ShaderNodeOutputMaterial",
            ]

            result = await client.call("export_part_materials_glb", {
                "path": str(glb_path),
                "objects": ["noise_front", "noise_display", "bands", "weave", "uniform"],
            }, timeout=180)

            # Native procedural materials and the original geometry survive the bake.
            for name in ("noise_front", "noise_display", "bands", "weave", "uniform"):
                read = await client.call("get_mesh", {"name": name}, timeout=30)
                assert read["materials"] == [added[name]["material"]]
            restored = await client.call("get_mesh", {"name": "noise_front"}, timeout=30)
            assert all(uv == [0.0, 0.0] for uv in restored["uvs"])

            return result
        finally:
            await client.stop_daemon()

    result = asyncio.run(scenario())
    by_id = {entry["object_id"]: entry for entry in result["objects"]}
    assert result["resolution"] == 512
    assert by_id["uniform"]["baked"] is False
    assert by_id["uniform"]["normal"] is False
    assert by_id["noise_front"]["baked"] is True
    assert by_id["noise_front"]["normal"] is True

    glb = Glb(glb_path)
    expected_nodes = {"noise_front", "noise_display", "bands", "weave", "uniform"}
    assert expected_nodes <= set(glb.node_names())
    assert "not_exported" not in glb.node_names()
    assert len(glb.document.get("images", [])) == 12
    assert all("bufferView" in image and "uri" not in image for image in glb.document["images"])

    # The baked base color and roughness are calibrated: sRGB stays sRGB and
    # Non-Color roughness stays a raw fraction. Unused atlas texels stay black.
    base = glb.base_color_image("noise_front")
    base_colors = Counter(pixel for pixel in _pixels(base) if pixel != (0, 0, 0))
    dominant_base, dominant_count = base_colors.most_common(1)[0]
    assert dominant_base == (0x33, 0x66, 0x99)
    assert dominant_count > 1000
    roughness = glb.roughness_image("noise_front")
    green_values = Counter(pixel[1] for pixel in _pixels(roughness) if pixel[1] > 0)
    assert green_values.most_common(1)[0][0] in (63, 64)

    # A display transform changes nothing: Object coordinates are local meters.
    assert _image_digest(glb.base_color_image("noise_front")) == _image_digest(
        glb.base_color_image("noise_display")
    )
    assert _image_digest(glb.roughness_image("noise_front")) == _image_digest(
        glb.roughness_image("noise_display")
    )
    assert _image_digest(glb.normal_image("noise_front")) == _image_digest(
        glb.normal_image("noise_display")
    )

    # All three math/noise patterns produce different baked surfaces.
    base_images = [glb.base_color_image(name) for name in ("noise_front", "bands", "weave")]
    assert len({image.tobytes() for image in base_images}) == 3
    for name in ("noise_front", "bands", "weave"):
        primitive, material = glb.primitive(name)
        assert {"baseColorTexture", "metallicRoughnessTexture"} <= set(_material_texture_keys(material))
        assert "normalTexture" in _material_texture_keys(material)
        assert "TEXCOORD_0" in primitive["attributes"]
        assert "TANGENT" in primitive["attributes"]
    # Normal and roughness maps must be non-flat inside painted UV islands,
    # not merely present as GLB channels. glTF images are top-left origin, but
    # the exporter may flip V, so choose the orientation that lands on paint.
    no_flip = _uv_interior_samples(glb, "bands", flip_v=False)
    flipped = _uv_interior_samples(glb, "bands", flip_v=True)
    roughness_pixels = glb.roughness_image("bands")
    no_flip_paint = sum(1 for point in no_flip if roughness_pixels.getpixel(point)[1] > 0)
    flipped_paint = sum(1 for point in flipped if roughness_pixels.getpixel(point)[1] > 0)
    samples = flipped if flipped_paint > no_flip_paint else no_flip
    assert max(no_flip_paint, flipped_paint) > len(samples) // 2

    roughness_values = [roughness_pixels.getpixel(point)[1] for point in samples]
    assert all(value > 0 for value in roughness_values)
    low, high = round(0.4 * 255) - 2, round(0.7 * 255) + 2
    assert all(low <= value <= high for value in roughness_values)
    assert len(set(roughness_values)) > 1

    bands_normal = glb.normal_image("bands")
    normal_pixels = [bands_normal.getpixel(point) for point in samples]
    assert all(blue > 200 for _, _, blue in normal_pixels)
    red_values = [red for red, _, _ in normal_pixels]
    green_values = [green for _, green, _ in normal_pixels]
    assert max(red_values) - min(red_values) >= 2 or max(green_values) - min(green_values) >= 2

    # A uniform surface exports factors only: no texture, no bake, no UVs.
    uniform_primitive, uniform_material = glb.primitive("uniform")
    pbr = uniform_material["pbrMetallicRoughness"]
    assert _material_texture_keys(uniform_material) == set()
    assert pbr["baseColorFactor"] == pytest.approx(srgb_to_linear("#336699"))
    assert pbr["roughnessFactor"] == pytest.approx(0.25)
    assert pbr["metallicFactor"] == pytest.approx(0.0)
    assert "TEXCOORD_0" not in uniform_primitive["attributes"]


def test_baked_glb_arbitrary_uvs_and_object_ids(tmp_path: Path) -> None:
    assert BLENDER is not None
    glb_path = tmp_path / "ids.glb"
    long_name = "part_" + "y" * 300

    async def scenario():
        client = BlenderDaemonClient()
        await client.start_daemon(
            command=[BLENDER, "--background", "--factory-startup", "--python", str(DAEMON_SCRIPT)],
            startup_timeout=90,
        )
        try:
            await client.call("clear_scene", {}, timeout=30)
            arbitrary = await client.call("add_custom_mesh", {
                "name": "arbitrary_triangles",
                "vertices": ARBITRARY_VERTICES,
                "faces": ARBITRARY_FACES,
                "part_material": {
                    "base_color": "#774411",
                    "roughness": 0.5,
                    "metallic": 0.0,
                    "texture": {
                        "pattern": {"op": "bands", "axis": "z", "spacing_m": 0.03, "distortion": 0.2},
                        "color": "#ddaa77",
                        "roughness": 0.7,
                        "relief_m": 0.0,
                    },
                },
            }, timeout=30)
            long_object = await client.call("add_custom_mesh", {
                "name": long_name,
                "vertices": CUBE_VERTICES,
                "faces": CUBE_FACES,
                "part_material": {"base_color": "#102030", "roughness": 0.5, "metallic": 0.0},
            }, timeout=30)
            first_duplicate = await client.call("add_custom_mesh", {
                "name": "duplicate",
                "vertices": CUBE_VERTICES,
                "faces": CUBE_FACES,
                "part_material": {"base_color": "#203040", "roughness": 0.6, "metallic": 0.0},
            }, timeout=30)
            second_duplicate = await client.call("add_custom_mesh", {
                "name": "duplicate",
                "vertices": CUBE_VERTICES,
                "faces": CUBE_FACES,
                "part_material": {"base_color": "#304050", "roughness": 0.7, "metallic": 0.0},
            }, timeout=30)

            assert arbitrary["object_id"] == "arbitrary_triangles"
            assert long_object["object_id"] != long_name
            assert long_object["object_id"].startswith("part_")
            assert first_duplicate["object_id"] != second_duplicate["object_id"]

            result = await client.call("export_part_materials_glb", {
                "path": str(glb_path),
                "objects": [
                    arbitrary["object_id"],
                    long_object["object_id"],
                    first_duplicate["object_id"],
                    second_duplicate["object_id"],
                ],
            }, timeout=180)
            return result, long_object["object_id"], first_duplicate["object_id"], second_duplicate["object_id"]
        finally:
            await client.stop_daemon()

    result, long_id, first_duplicate_id, second_duplicate_id = asyncio.run(scenario())
    assert result["object_ids"] == ["arbitrary_triangles", long_id, first_duplicate_id, second_duplicate_id]
    by_id = {entry["object_id"]: entry for entry in result["objects"]}
    assert by_id["arbitrary_triangles"]["normal"] is False

    glb = Glb(glb_path)
    assert set(result["object_ids"]) <= set(glb.node_names())
    arbitrary_primitive, arbitrary_material = glb.primitive("arbitrary_triangles")
    assert "TEXCOORD_0" in arbitrary_primitive["attributes"]
    assert "normalTexture" not in _material_texture_keys(arbitrary_material)

    triangles = glb.uv_triangles("arbitrary_triangles")
    assert len(triangles) == len(ARBITRARY_FACES)
    assert sum(_triangle_area(triangle) for triangle in triangles) > 0.1
    for triangle in triangles:
        assert _triangle_area(triangle) > 1e-8
        for u, v in triangle:
            assert -1e-6 <= u <= 1.0 + 1e-6
            assert -1e-6 <= v <= 1.0 + 1e-6
    for first_index, first in enumerate(triangles):
        for second in triangles[first_index + 1 :]:
            assert not _triangles_overlap(first, second)


def test_part_material_rpc_rejects_bad_wire_and_export_arguments(tmp_path: Path) -> None:
    assert BLENDER is not None

    async def scenario():
        client = BlenderDaemonClient()
        await client.start_daemon(
            command=[BLENDER, "--background", "--factory-startup", "--python", str(DAEMON_SCRIPT)],
            startup_timeout=90,
        )
        try:
            await client.call("clear_scene", {}, timeout=30)
            plain = await client.call("add_custom_mesh", {
                "name": "plain",
                "vertices": CUBE_VERTICES,
                "faces": CUBE_FACES,
            }, timeout=30)
            assert "material" not in plain

            with pytest.raises(BlenderDaemonError, match="missing required field"):
                await client.call("add_custom_mesh", {
                    "name": "bad_missing",
                    "vertices": CUBE_VERTICES,
                    "faces": CUBE_FACES,
                    "part_material": {"base_color": "#112233"},
                }, timeout=30)
            with pytest.raises(BlenderDaemonError, match="unexpected field"):
                await client.call("add_custom_mesh", {
                    "name": "bad_extra",
                    "vertices": CUBE_VERTICES,
                    "faces": CUBE_FACES,
                    "part_material": {"base_color": "#112233", "roughness": 0.5, "metallic": 0.0, "shader": "wood"},
                }, timeout=30)
            with pytest.raises(BlenderDaemonError, match="between"):
                await client.call("add_custom_mesh", {
                    "name": "bad_scale",
                    "vertices": CUBE_VERTICES,
                    "faces": CUBE_FACES,
                    "part_material": {
                        "base_color": "#112233",
                        "roughness": 0.5,
                        "metallic": 0.0,
                        "texture": {
                            "pattern": {"op": "noise", "scale_m": [0.0, 0.1, 0.1]},
                            "color": "#223344",
                            "roughness": 0.5,
                            "relief_m": 0.0,
                        },
                    },
                }, timeout=30)
            with pytest.raises(BlenderDaemonError, match="object not found"):
                await client.call("get_mesh", {"name": "bad_missing"}, timeout=30)

            await client.call("set_lighting", {"rig": "THREE_POINT"}, timeout=30)
            target = tmp_path / "out.glb"
            with pytest.raises(BlenderDaemonError, match="absolute"):
                await client.call(
                    "export_part_materials_glb",
                    {"path": "relative.glb", "objects": ["plain"]},
                    timeout=30,
                )
            with pytest.raises(BlenderDaemonError, match="non-empty"):
                await client.call("export_part_materials_glb", {"path": str(target), "objects": []}, timeout=30)
            with pytest.raises(BlenderDaemonError, match="duplicates"):
                await client.call("export_part_materials_glb", {
                    "path": str(target), "objects": ["plain", "plain"],
                }, timeout=30)
            with pytest.raises(BlenderDaemonError, match="object not found"):
                await client.call("export_part_materials_glb", {
                    "path": str(target), "objects": ["missing"],
                }, timeout=30)
            with pytest.raises(BlenderDaemonError, match="not a mesh"):
                await client.call("export_part_materials_glb", {
                    "path": str(target), "objects": ["KeyLight"],
                }, timeout=30)
            with pytest.raises(BlenderDaemonError, match="output directory does not exist"):
                await client.call("export_part_materials_glb", {
                    "path": str(tmp_path / "absent" / "out.glb"), "objects": ["plain"],
                }, timeout=30)
            with pytest.raises(BlenderDaemonError, match="exactly one part material"):
                await client.call("export_part_materials_glb", {
                    "path": str(target), "objects": ["plain"],
                }, timeout=30)

            generic = await client.call("add_custom_mesh", {
                "name": "generic",
                "vertices": CUBE_VERTICES,
                "faces": CUBE_FACES,
            }, timeout=30)
            assert generic["object_id"] == "generic"
            await client.call("set_material", {
                "name": "generic",
                "material": {"name": "Generic", "base_color": [0.5, 0.5, 0.5], "roughness": 0.4},
            }, timeout=30)
            with pytest.raises(BlenderDaemonError, match="not a ShapeForge part material"):
                await client.call("export_part_materials_glb", {
                    "path": str(target), "objects": ["generic"],
                }, timeout=30)
            health = await client.call("health_check", {}, timeout=30)
            assert health["status"] == "healthy"
        finally:
            await client.stop_daemon()

    asyncio.run(scenario())
