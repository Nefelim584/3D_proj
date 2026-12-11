"""Verify that edited parameters reach the real Blender scene, GLB and preview."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageChops

import shapeforge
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
from pathlib import Path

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
            if name == 'table':
                top = next(obj for obj in geometry if obj.name == 'top')
                legs = [obj for obj in geometry if obj.name.startswith('leg ')]
                meshes[name]['images'] = {}
                for part in (top, *legs):
                    material = part.active_material
                    images = [node.image for node in material.node_tree.nodes if node.type == 'TEX_IMAGE']
                    for image in images:
                        assert image.packed_file, (kind, image.filepath)
                        assert not Path(bpy.path.abspath(image.filepath)).is_file(), image.filepath
                        assert len(image.pixels) > 0, (kind, image.filepath)
                    meshes[name]['images'][part.name] = len(images)
                    if images:
                        shader = next(n for n in material.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
                        for socket in ('Base Color', 'Roughness', 'Normal'):
                            assert shader.inputs[socket].is_linked, (kind, part.name, socket)
                for part, face_axis, grain_axis in ((top, 2, 0), (legs[0], 1, 2)):
                    uv = part.data.uv_layers.active
                    if uv is None:
                        continue
                    face = max(part.data.polygons, key=lambda p: p.area if abs(p.normal[face_axis]) > .99 else 0)
                    pairs = [
                        (part.data.vertices[part.data.loops[j].vertex_index].co[grain_axis], uv.uv[j].vector.y)
                        for j in face.loop_indices
                    ]
                    lo, hi = min(pairs), max(pairs)
                    meshes[name][part.name + '_grain_density'] = abs((hi[1] - lo[1]) / (hi[0] - lo[0]))
                meshes[name]['top_vertices'] = len(top.data.vertices)
                meshes[name]['leg_metallic'] = [
                    next(n for n in leg.active_material.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
                    .inputs['Metallic'].default_value
                    for leg in legs
                ]
        print('INSPECTION ' + json.dumps({'geometry': meshes, 'preview': preview}))
"""


def test_generative_rebuild_exports_edited_geometry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert BLENDER is not None
    # Export with a private copy of the bundled textures, then take that copy offline.
    # Never rename the checkout's maps: other Blender tests may be using them.
    source = tmp_path / "source"
    package = source / "shapeforge"
    shutil.copytree(Path(shapeforge.__file__).resolve().parent, package, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setenv("PYTHONPATH", str(source), prepend=os.pathsep)
    cli = (sys.executable, "-m", "shapeforge.cli")
    constraints = tmp_path / "constraints.json"
    constraints.write_text(json.dumps({
        "counts": {"room": 1, "table": 1, "chair": 4},
        "params": {"table": {"width": "1.2m", "material": "oak_oiled_v1", "top_bevel": "2mm"}},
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
    assert nodes["table"]["params"]["material"] == "oak_oiled_v1"
    nodes["table"]["params"]["width"] = 1.5
    nodes["table"]["params"]["top_material"] = "oak_oiled_v1"
    nodes["table"]["params"]["leg_material"] = "steel"
    nodes["chair"]["count"] = 3
    edited = tmp_path / "scene_spec.edited.json"
    edited.write_text(json.dumps(spec), encoding="utf-8")
    _run(*cli, "rebuild", str(edited), "--output", str(second), "--blender", BLENDER, cwd=tmp_path)
    rebuilt = json.loads((second / "scene_spec.json").read_text(encoding="utf-8"))
    rebuilt_table = next(node for node in rebuilt["plan"]["nodes"] if node["family"] == "table")
    assert rebuilt_table["params"]["top_material"] == "oak_oiled_v1"
    assert rebuilt_table["params"]["leg_material"] == "steel"

    (package / "textures").rename(tmp_path / "offline-textures")
    failed = tmp_path / "missing-textures"
    process = subprocess.run(
        (*cli, "rebuild", str(edited), "--output", str(failed), "--blender", BLENDER),
        cwd=tmp_path, capture_output=True, text=True, timeout=120,
    )
    assert process.returncode == 1, process.stdout + process.stderr
    failure = json.loads((failed / "generative_report.json").read_text(encoding="utf-8"))
    assert failure["status"] == "failed"
    assert "Missing oak texture:" in failure["error"]
    assert str(package / "textures") in failure["error"]
    assert all(failure["outputs"][key] is None for key in ("blend", "glb", "render", "spec"))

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
        assert any("world/HDRI" in item for item in report["render"]["glb_limitations"])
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
            assert table["top_grain_density"] == pytest.approx(1 / 1.83, abs=1e-4)
            assert table["top_vertices"] > 8
            assert table["images"]["top"] == 3
            assert all(table["images"][f"leg {j}"] == (3 if i == 0 else 0) for j in range(1, 5))
            if i == 0:
                assert table["leg 1_grain_density"] == pytest.approx(1 / 1.83, abs=1e-4)
            else:
                assert table["leg_metallic"] == pytest.approx([1.0] * 4)

        with Image.open(outputs["render"]) as preview:
            assert preview.format == "PNG"
            assert preview.size == (320, 240)
            previews.append(preview.convert("RGB"))
    assert ImageChops.difference(*previews).getbbox() is not None
