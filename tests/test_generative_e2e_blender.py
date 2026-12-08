"""Verify that edited parameters reach the real Blender scene, GLB and preview."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageChops

from shapeforge.cli import find_blender
from shapeforge.generative import SceneSpec

try:
    BLENDER = find_blender()
except SystemExit:
    BLENDER = None

pytestmark = [pytest.mark.blender, pytest.mark.skipif(BLENDER is None, reason="Blender not installed")]


def _run(*args: str, cwd: Path) -> str:
    process = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=120)
    assert process.returncode == 0, process.stdout + process.stderr
    return process.stdout


# Read the saved scene and then actually import the GLB in a fresh scene. Use
# mesh vertices (not the empty roots' bounding boxes) in Blender world coordinates.
_INSPECT = """
import json
import sys
import bpy

for report_path in sys.argv[sys.argv.index('--') + 1:]:
    with open(report_path) as f:
        report = json.load(f)
    ids = {obj['object_id'] for obj in report['render']['objects']}
    bpy.ops.wm.open_mainfile(filepath=report['outputs']['blend'])
    preview = bpy.context.scene.render.filepath
    for kind in ('blend', 'glb'):
        if kind == 'glb':
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.import_scene.gltf(filepath=report['outputs']['glb'])
        roots = {
            obj.name: obj for obj in bpy.context.scene.objects
            if obj.parent is None and (obj.type == 'MESH' or any(
                child.type == 'MESH' for child in obj.children_recursive
            ))
        }
        assert set(roots) == ids, f'{kind} roots: {sorted(roots)}, expected {sorted(ids)}'
        meshes = {}
        for name, root in roots.items():
            geometry = [obj for obj in (root, *root.children_recursive) if obj.type == 'MESH']
            points = [obj.matrix_world @ vertex.co for obj in geometry for vertex in obj.data.vertices]
            meshes[name] = {
                'position': list(root.matrix_world.translation),
                'min': [min(p[axis] for p in points) for axis in range(3)],
                'max': [max(p[axis] for p in points) for axis in range(3)],
            }
        print('INSPECTION ' + json.dumps({'geometry': meshes, 'preview': preview}))
"""


def test_generative_rebuild_exports_edited_geometry(tmp_path: Path) -> None:
    assert BLENDER is not None
    cli = (sys.executable, "-m", "shapeforge.cli")
    constraints = tmp_path / "constraints.json"
    constraints.write_text(json.dumps({
        "counts": {"room": 1, "table": 1, "chair": 4},
        "params": {"table": {"width": "1.2m"}},
    }), encoding="utf-8")
    first, second = tmp_path / "original", tmp_path / "edited"
    _run(*cli, "generative", "a table with four chairs in a 5x4 room", "--deterministic",
         "--area", "5x4m", "--constraints", str(constraints), "--output", str(first),
         "--engine", "CYCLES", "--resolution", "320x240", "--samples", "2", "--no-denoiser",
         "--blender", BLENDER, cwd=tmp_path)
    spec = json.loads((first / "scene_spec.json").read_text(encoding="utf-8"))
    assert spec["schema_version"] == 1
    nodes = {node["family"]: node for node in spec["plan"]["nodes"]}
    assert nodes["table"]["params"]["width"] == pytest.approx(1.2)
    nodes["table"]["params"]["width"] = 1.5
    nodes["chair"]["count"] = 3
    edited = tmp_path / "scene_spec.edited.json"
    edited.write_text(json.dumps(spec), encoding="utf-8")
    _run(*cli, "rebuild", str(edited), "--output", str(second), "--blender", BLENDER, cwd=tmp_path)

    report_paths = [directory / "generative_report.json" for directory in (first, second)]
    script = tmp_path / "inspect_exports.py"
    script.write_text(_INSPECT, encoding="utf-8")
    inspected = _run(BLENDER, "--background", "--factory-startup", "--python-exit-code", "1",
                     "--python", str(script), "--", *(str(path) for path in report_paths), cwd=tmp_path)
    inspections = [json.loads(line.removeprefix("INSPECTION ")) for line in inspected.splitlines()
                   if line.startswith("INSPECTION ")]
    assert len(inspections) == 4, inspected

    previews = []
    for i, (path, width, count, mode) in enumerate(zip(
        report_paths, (1.2, 1.5), (4, 3), ("deterministic", "explicit"), strict=True,
    )):
        report: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        outputs = report["outputs"]
        assert report["status"] == "ok"
        assert report["planning"]["attempts"] == 0
        assert report["planning"]["mode"] == mode
        assert report["layout"]["validated"] is True
        assert Path(outputs["spec"]) == path.with_name("scene_spec.json")
        assert Path(outputs["report"]) == path
        artifact_dirs = {Path(outputs[file]).parent for file in ("glb", "blend", "render")}
        assert len(artifact_dirs) == 1
        attempt_dir = artifact_dirs.pop()
        assert attempt_dir.parent == path.parent / "attempts"
        assert attempt_dir.name.startswith("attempt-")
        expected = {"room", "table", *(f"chair_{j}" for j in range(1, count + 1))}
        scene = SceneSpec.from_dict(report["layout"]["scene_spec"])
        render_ids = {obj["id"]: obj["object_id"] for obj in report["render"]["objects"]}
        assert set(render_ids) == {obj.id for obj in scene.objects} == expected

        for export in inspections[2 * i:2 * i + 2]:
            assert Path(export["preview"]) == Path(outputs["render"])
            for obj in scene.objects:
                measured = export["geometry"][render_ids[obj.id]]
                lo, hi = obj.world_aabb()
                assert measured["position"] == pytest.approx(obj.position, abs=1e-4)
                assert measured["min"] == pytest.approx(lo, abs=1e-4)
                assert measured["max"] == pytest.approx(hi, abs=1e-4)
            table = export["geometry"][render_ids["table"]]
            assert table["max"][0] - table["min"][0] == pytest.approx(width, abs=1e-4)

        with Image.open(outputs["render"]) as preview:
            assert preview.format == "PNG"
            assert preview.size == (320, 240)
            previews.append(preview.convert("RGB"))
    assert ImageChops.difference(*previews).getbbox() is not None
