"""Unit tests for PBR material management, color space conversions, and GLB binary verification."""

import json
import struct
from pathlib import Path
import pytest
from pydantic import ValidationError

from photo_to_3d.dsl.builder import SceneBuilder
from photo_to_3d.materials.color import ColorConverter
from photo_to_3d.materials.pbr import PBRMaterial
from photo_to_3d.materials.verifier import GLB_CHUNK_JSON, GLB_MAGIC, GLBVerifier


class TestColorConverter:
    def test_hex_to_srgb(self):
        assert ColorConverter.hex_to_srgb("#FFFFFF") == (1.0, 1.0, 1.0)
        assert ColorConverter.hex_to_srgb("000000") == (0.0, 0.0, 0.0)
        assert ColorConverter.hex_to_srgb("#FF0000") == (1.0, 0.0, 0.0)

        # Shorthand 3-digit
        assert ColorConverter.hex_to_srgb("#FFF") == (1.0, 1.0, 1.0)
        assert ColorConverter.hex_to_srgb("F00") == (1.0, 0.0, 0.0)

    def test_invalid_hex_raises(self):
        with pytest.raises(ValueError):
            ColorConverter.hex_to_srgb("invalid_hex")

        with pytest.raises(ValueError):
            ColorConverter.hex_to_srgb("#12345")  # 5 digits

    def test_srgb_to_linear_curve(self):
        # 0.0 and 1.0 remain unchanged
        assert ColorConverter.srgb_channel_to_linear(0.0) == 0.0
        assert ColorConverter.srgb_channel_to_linear(1.0) == 1.0

        # Mid-gray 0.5 in sRGB is ~0.214 in Linear RGB (gamma ~2.2)
        lin_mid = ColorConverter.srgb_channel_to_linear(0.5)
        assert pytest.approx(lin_mid, rel=1e-2) == 0.214

        # Roundtrip check
        roundtrip = ColorConverter.linear_channel_to_srgb(lin_mid)
        assert pytest.approx(roundtrip, rel=1e-4) == 0.5

    def test_hex_to_linear_rgba(self):
        # Pure red
        rgba = ColorConverter.hex_to_linear_rgba("#FF0000", alpha=0.8)
        assert rgba[0] == 1.0
        assert rgba[1] == 0.0
        assert rgba[2] == 0.0
        assert rgba[3] == 0.8

    def test_srgb_to_hex(self):
        assert ColorConverter.srgb_to_hex((1.0, 1.0, 1.0)) == "#FFFFFF"
        assert ColorConverter.srgb_to_hex((0.0, 0.0, 0.0)) == "#000000"
        assert ColorConverter.srgb_to_hex((1.0, 0.0, 0.0)) == "#FF0000"


class TestPBRMaterial:
    def test_pbr_material_valid(self):
        mat = PBRMaterial(
            name="oak_wood",
            base_color_hex="#8B4513",
            roughness=0.6,
            metallic=0.05,
            transmission=0.0,
        )
        assert mat.name == "oak_wood"
        assert mat.base_color_hex == "#8B4513"
        assert mat.roughness == 0.6
        assert mat.metallic == 0.05

        lin_rgba = mat.get_linear_base_color()
        assert len(lin_rgba) == 4
        assert lin_rgba[3] == 1.0  # default alpha

    def test_pbr_material_hex_normalization(self):
        mat = PBRMaterial(name="metal", base_color_hex="abc")
        assert mat.base_color_hex == "#AABBCC"

    def test_pbr_material_bounds(self):
        with pytest.raises(ValidationError):
            PBRMaterial(name="bad", roughness=-0.1)

        with pytest.raises(ValidationError):
            PBRMaterial(name="bad", metallic=1.5)


class TestGLBVerifier:
    def test_verify_nonexistent_file(self, tmp_path):
        res = GLBVerifier.verify(tmp_path / "missing.glb")
        assert res.valid is False
        assert "does not exist" in (res.error_message or "")

    def test_verify_too_small(self, tmp_path):
        corrupt = tmp_path / "tiny.glb"
        corrupt.write_bytes(b"GLTF")
        res = GLBVerifier.verify(corrupt)
        assert res.valid is False
        assert "too small" in (res.error_message or "")

    def test_verify_bad_magic(self, tmp_path):
        bad = tmp_path / "bad_magic.glb"
        # 12 bytes with bad magic
        bad.write_bytes(struct.pack("<III", 0x12345678, 2, 12))
        res = GLBVerifier.verify(bad)
        assert res.valid is False
        assert "magic" in (res.error_message or "")

    def test_verify_synthetic_valid_glb(self, tmp_path):
        valid_glb = tmp_path / "synthetic.glb"

        # Create valid glTF JSON payload
        json_meta = {
            "asset": {"version": "2.0", "generator": "PhotoTo3D-Test"},
            "scenes": [{"nodes": [0, 1]}],
            "nodes": [{"name": "tabletop"}, {"name": "leg"}],
            "meshes": [{"name": "cube_mesh"}],
            "materials": [{"name": "wood"}],
        }
        json_bytes = json.dumps(json_meta).encode("utf-8")
        # GLB chunk data must be 4-byte aligned (pad with spaces if needed)
        padding = (4 - (len(json_bytes) % 4)) % 4
        json_bytes += b" " * padding

        chunk0_len = len(json_bytes)
        total_len = 12 + 8 + chunk0_len

        header = struct.pack("<III", GLB_MAGIC, 2, total_len)
        chunk0_header = struct.pack("<II", chunk0_len, GLB_CHUNK_JSON)

        valid_glb.write_bytes(header + chunk0_header + json_bytes)

        res = GLBVerifier.verify(valid_glb)
        assert res.valid is True
        assert res.version == 2
        assert res.node_count == 2
        assert res.mesh_count == 1
        assert res.material_count == 1
        assert res.generator == "PhotoTo3D-Test"

    def test_verify_truncated_chunk(self, tmp_path):
        truncated = tmp_path / "trunc.glb"
        header = struct.pack("<III", GLB_MAGIC, 2, 100)
        chunk0_header = struct.pack("<II", 80, GLB_CHUNK_JSON)
        truncated.write_bytes(header + chunk0_header + b"short")

        res = GLBVerifier.verify(truncated)
        assert res.valid is False


class TestSceneBuilderMaterialAssignment:
    def test_set_material(self):
        builder = SceneBuilder()
        builder.add_box("cube", size=(1.0, 1.0, 1.0))
        mat = builder.set_material("cube", color_hex="#1E90FF", roughness=0.25, metallic=0.9)

        assert mat.base_color_hex == "#1E90FF"
        assert mat.roughness == 0.25
        assert mat.metallic == 0.9

        node = builder.get_object("cube")
        assert node.color == "#1E90FF"
        assert node.roughness == 0.25
        assert node.metallic == 0.9
