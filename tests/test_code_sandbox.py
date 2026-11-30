"""Tests for the safe code validator and isolated Blender executor."""

from __future__ import annotations

from pathlib import Path

import pytest

from shapeforge.cli import find_blender
from shapeforge.code_sandbox import CodeSandbox, CodeValidationError, SafeCodeValidator

BLENDER: str | None
try:
    BLENDER = find_blender()
except SystemExit:
    BLENDER = None

needs_blender = pytest.mark.skipif(BLENDER is None, reason="Blender not installed")


def test_validator_accepts_geometry_code():
    tree = SafeCodeValidator.validate(
        "bm = create_primitive('cube', size=1.0)\n"
        "bm = bevel(bm, offset=0.1)\n"
        "mesh = bm\n"
    )
    assert tree is not None


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("import os\nmesh = None\n", "Import"),
        ("f = open('/tmp/x')\n", "call to 'open'"),
        ("x = (1).__class__\n", "attribute '__class__'"),
        ("class X: pass\n", "ClassDef"),
        ("f = lambda x: x\n", "Lambda"),
    ],
)
def test_validator_rejects_forbidden_code(code, message):
    with pytest.raises(CodeValidationError, match=message):
        SafeCodeValidator.validate(code)


def test_validator_rejects_oversized_source():
    with pytest.raises(CodeValidationError, match="too large"):
        SafeCodeValidator.validate("x = 1\n" * 10_000)


@pytest.mark.blender
@needs_blender
def test_sandbox_executes_bmesh_code(tmp_path: Path):
    code = (
        "bm = create_primitive('cube', size=1.0)\n"
        "bm = bevel(bm, offset=0.05, segments=2)\n"
        "mesh = bm\n"
    )
    sandbox = CodeSandbox(blender_executable=BLENDER, timeout_seconds=60)
    result = sandbox.run(code, tmp_path / "sandbox", name="cube")

    assert result.success, result.error
    assert result.glb_path is not None and result.glb_path.is_file()
    assert result.blend_path is not None and result.blend_path.is_file()
    assert result.vertex_count > 0
    assert result.face_count > 0


@pytest.mark.blender
@needs_blender
def test_sandbox_enforces_vertex_limit(tmp_path: Path):
    sandbox = CodeSandbox(blender_executable=BLENDER, timeout_seconds=60, vertex_limit=1)
    result = sandbox.run("mesh = create_primitive('cube')\n", tmp_path / "limit")

    assert not result.success
    assert "vertex limit" in (result.error or "")


@pytest.mark.blender
@needs_blender
def test_sandbox_times_out(tmp_path: Path):
    sandbox = CodeSandbox(blender_executable=BLENDER, timeout_seconds=2)
    result = sandbox.run("while True:\n    pass\n", tmp_path / "timeout")

    assert not result.success
    assert "timed out" in (result.error or "")


@pytest.mark.blender
@needs_blender
def test_sandbox_boolean_and_curve_api(tmp_path: Path):
    code = (
        "left = create_primitive('cube', size=1.0)\n"
        "right = create_primitive('sphere', radius=0.3)\n"
        "bm = boolean_ops(left, right, 'DIFFERENCE')\n"
        "tube = curve_to_mesh([(0, 0, 0), (0, 0, 1), (0, 1, 2)], 0.05, 6)\n"
        "mesh = bm\n"
    )
    sandbox = CodeSandbox(blender_executable=BLENDER, timeout_seconds=60)
    result = sandbox.run(code, tmp_path / "api", name="boolean")

    assert result.success, result.error
    assert result.vertex_count > 0
    assert result.face_count > 0
