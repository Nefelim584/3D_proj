"""Integration tests that run inside a real Blender (skipped when Blender is not installed)."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from shapeforge.cli import find_blender

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
EXAMPLES = ROOT / "examples"

try:
    BLENDER = find_blender()
except SystemExit:
    BLENDER = None

pytestmark = [
    pytest.mark.blender,
    pytest.mark.skipif(BLENDER is None, reason="Blender not installed"),
]


def run_in_blender(script: str) -> str:
    code = f"import sys; sys.path.insert(0, {str(SRC)!r})\n" + textwrap.dedent(script)
    result = subprocess.run(
        [BLENDER, "--background", "--factory-startup", "--python-exit-code", "1", "--python-expr", code],
        capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    return result.stdout


def test_addon_operators_create_and_edit():
    out = run_in_blender(
        """
        import json, bpy
        from shapeforge.blender import addon
        addon.register()
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj)

        bpy.context.scene.cursor.location = (1, 2, 0)
        assert bpy.ops.shapeforge.add_table(width=2.0, depth=1.0) == {"FINISHED"}
        table = bpy.context.view_layer.objects.active
        assert tuple(table.location) == (1, 2, 0)
        assert len(table.children) == 5
        assert json.loads(table["shapeforge"])["width"] == 2.0

        # invalid measurements are reported, nothing is created
        before = len(bpy.data.objects)
        try:
            bpy.ops.shapeforge.add_table(leg_inset=1.0)
            raise AssertionError("expected an error report")
        except RuntimeError as exc:
            assert "legs do not fit" in str(exc)
        assert len(bpy.data.objects) == before

        # editing replaces the hierarchy in place and keeps non-UI params such as openings
        bpy.ops.shapeforge.add_room(width=4.0)
        room = bpy.context.view_layer.objects.active
        room.location = (10, 0, 0)
        extra = json.dumps({"openings": [{"kind": "door", "wall": "south", "width": 0.9}]})
        assert bpy.ops.shapeforge.add_room(replace_target=room.name, width=6.0, extra_params=extra) == {"FINISHED"}
        edited = bpy.context.view_layer.objects.active
        data = json.loads(edited["shapeforge"])
        assert data["width"] == 6.0 and len(data["openings"]) == 1
        assert tuple(edited.location) == (10, 0, 0)
        assert len([o for o in bpy.data.objects if o.name.startswith("Room")]) == 1
        print("ADDON_OK")
        """
    )
    assert "ADDON_OK" in out


def test_parent_preserves_child_world_position():
    out = run_in_blender(
        """
        import bpy
        from photo_to_3d.dsl import SceneBuilder

        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete(use_global=False)

        builder = SceneBuilder()
        builder.add_box("parent", size=(2, 2, 2), position=(3, 0, 0))
        builder.add_box("child", size=(1, 1, 1), position=(6, 2, 1), parent="parent")
        objects = builder.materialize_in_blender(clear_scene=True)

        child_world = tuple(round(v, 6) for v in objects["child"].matrix_world.translation)
        assert child_world == (6.0, 2.0, 1.0), child_world
        print("PARENT_WORLD_POSITION_OK")
        """
    )
    assert "PARENT_WORLD_POSITION_OK" in out


def test_build_command_writes_files(tmp_path):
    blend, glb = tmp_path / "scene.blend", tmp_path / "scene.glb"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    code = subprocess.call(
        [
            sys.executable, "-m", "shapeforge.cli", "build",
            str(EXAMPLES / "living_room.toml"), "-o", str(blend), "--glb", str(glb),
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        env=env,
    )
    assert code == 0
    assert blend.stat().st_size > 0 and glb.stat().st_size > 0
