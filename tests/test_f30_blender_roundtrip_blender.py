"""Real-Blender F30 round-trip tests: relocated BLEND/GLB clean-process verification, edit states & rebuild modes."""

from __future__ import annotations

import asyncio
import json
import subprocess
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from shapeforge.assembly import AssemblyDraft
from shapeforge.assembly_export import export_scene, parse_scene_document
from shapeforge.assembly_glb import inspect_glb, verify_glb_against_scene
from shapeforge.cli import find_blender, main
from shapeforge.composition import JointPlacement, compose
from shapeforge.export_contract import (
    BlendEditState,
    current_executor_versions,
    inspect_blend_clean_process,
    verify_round_trip_in_blender,
)

BLENDER: str | None
try:
    BLENDER = find_blender()
except SystemExit:
    BLENDER = None

pytestmark = [
    pytest.mark.blender,
    pytest.mark.skipif(BLENDER is None, reason="Blender not installed"),
]

_UNIT_BOX = [
    [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
]
_FACES = [
    [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
    [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
    [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
]


def _box(size: tuple[float, float, float]) -> dict[str, Any]:
    return {
        "method": "mesh",
        "vertices_m": [[x * size[0], y * size[1], z * size[2]] for x, y, z in _UNIT_BOX],
        "faces": _FACES,
    }


def _bench_with_cutout_document() -> dict[str, Any]:
    """Multi-instance textured assembly with a perforated panel opening + 2 shared tilted legs."""
    from tests.test_recipe_profiles import panel_recipe

    draft: dict[str, Any] = {
        "name": "perforated_bench",
        "size_m": [0.6, 0.4, 0.35],
        "root": "top",
        "parts": [
            {"id": "top", "purpose": "slotted tabletop", "size_m": [0.6, 0.4, 0.05], "up": "+z", "front": "-y"},
            {"id": "leg", "purpose": "support leg", "size_m": [0.06, 0.2, 0.3], "up": "+z", "front": "-y"},
        ],
        "instances": [
            {"id": "top", "part": "top"},
            {"id": "leg_l", "part": "leg"},
            {"id": "leg_r", "part": "leg"},
        ],
        "joints": [
            {
                "a": {"instance": "top", "uv": [0.55, 0.5], "normal": "-z"},
                "b": {"instance": "leg_l", "uv": [0.5, 0.5], "normal": "+z"},
            },
            {
                "a": {"instance": "top", "uv": [0.88, 0.5], "normal": "-z"},
                "b": {"instance": "leg_r", "uv": [0.5, 0.5], "normal": "+z"},
            },
        ],
    }
    plan = AssemblyDraft.model_validate(draft).to_plan()
    top_geom = {"method": "recipe", "recipe": panel_recipe()}
    leg_geom = _box((0.06, 0.2, 0.3))
    # Pre-compile recipe once to compute exact placement bounds.
    from shapeforge.geometry_recipe import build_recipe

    top_part_dict = next(p for p in plan.parts if p.id == "top").model_dump(mode="json")
    top_compiled = build_recipe(top_geom["recipe"], top_part_dict, require_solid=True)
    comp = compose(
        plan,
        (JointPlacement("leg_l", 10.0), JointPlacement("leg_r", -10.0)),
        {"top": top_compiled, "leg": leg_geom},
    ).to_dict()
    return {
        "schema_version": 1,
        "prompt": "textured slotted bench with two angled legs",
        "plan": plan.model_dump(mode="json"),
        "parts": [
            {
                "part_id": "top",
                "geometry": top_compiled,
                "material": {
                    "base_color": "#8b5a2b",
                    "roughness": 0.55,
                    "metallic": 0.0,
                    "texture": {
                        "pattern": {"op": "bands", "axis": "x", "spacing_m": 0.04, "distortion": 0.25},
                        "color": "#5c3a1a",
                        "roughness": 0.7,
                        "relief_m": 0.002,
                    },
                },
            },
            {
                "part_id": "leg",
                "geometry": leg_geom,
                "material": {"base_color": "#2f3542", "roughness": 0.45, "metallic": 0.8},
            },
        ],
        "instances": comp["instances"],
        "bounds": comp["bounds"],
        "size_m": comp["size_m"],
        "warnings": comp["warnings"],
        "render_settings": {
            "render": {"engine": "CYCLES", "resolution_x": 180, "resolution_y": 120, "samples": 2, "denoise": False},
            "camera": {"direction": [0.4, -0.7, 0.6], "focal_length": 50.0},
            "lighting": {"rig": "THREE_POINT", "params": {}},
        },
        "executors": current_executor_versions().to_dict(),
    }


def test_f30_relocated_clean_process_blend_and_glb_round_trip_and_edit_detection(tmp_path: Path) -> None:
    """Export BLEND+GLB, relocate without source dir, verify clean open, shared meshes, contacts, cutout & edits."""
    assert BLENDER is not None
    doc = _bench_with_cutout_document()
    scene = parse_scene_document(doc)
    export_dir = tmp_path / "original_export"

    result = asyncio.run(export_scene(scene, export_dir, BLENDER))
    blend_path = Path(result["blend"])
    glb_path = Path(result["glb"])

    # Deep GLB verification & compatibility report emitted automatically by export_scene!
    assert result["glb_verification"]["passed"] is True
    assert result["format_compatibility"]["status"] == "ok"
    assert result["format_compatibility"]["mandatory_losses"] == []

    # Deep GLB inspection verifies shared mesh, embedded baked maps (base_color + ORM + normal), & zero externals.
    insp = inspect_glb(glb_path)
    assert insp.passed and insp.self_contained
    assert set(insp.nodes_by_name) == {"inst_top", "inst_leg_l", "inst_leg_r"}
    match = verify_glb_against_scene(glb_path, scene, strict_materials=True, strict_normals=True, strict_indices=True)
    assert match.passed, match.errors

    # Relocate ONLY assembly.blend and assembly.glb into a brand-new folder, then DELETE original_export!
    relocated_dir = tmp_path / "moved_project"
    relocated_dir.mkdir()
    moved_blend = relocated_dir / "assembly.blend"
    moved_glb = relocated_dir / "assembly.glb"
    moved_blend.write_bytes(blend_path.read_bytes())
    moved_glb.write_bytes(glb_path.read_bytes())
    import shutil

    shutil.rmtree(export_dir)

    # Open relocated BLEND in clean process + import relocated GLB into independent empty scene!
    rt = verify_round_trip_in_blender(scene, moved_blend, moved_glb, BLENDER, test_relocation=False)
    assert rt.passed, rt.errors
    assert rt.blend_instance_count == rt.glb_instance_count == 3
    # Construction node collections & shared mesh datablock preserved in BLEND!
    assert "SF_Assembly" in rt.blend_collections
    assert "SF_Node_top" in rt.blend_collections
    assert "SF_Node_leg" in rt.blend_collections
    assert any(set(users) == {"inst_leg_l", "inst_leg_r"} for users in rt.blend_shared_mesh_groups.values())
    # Contact planes & visible through-hole cutout opening preserved in BOTH BLEND and imported GLB!
    assert len(rt.blend_contacts) == 2 and all(c.passed for c in rt.blend_contacts)
    assert len(rt.glb_contacts) == 2 and all(c.passed for c in rt.glb_contacts)
    assert len(rt.blend_openings) >= 1 and all(o.passed and o.ray_clear for o in rt.blend_openings)
    assert len(rt.glb_openings) >= 1 and all(o.passed and o.ray_clear for o in rt.glb_openings)
    assert all(p.passed for p in rt.pattern_checks)
    # Untouched BLEND objects classify as unmodified!
    assert all(st["state"] == BlendEditState.UNMODIFIED.value for st in rt.blend_edit_states.values())

    # Verify edit-mode distinction in real Blender:
    # 1) Edit sf_dsl_json on inst_top -> shapeforge_param_edit
    # 2) Edit mesh vertex directly on inst_leg_l (and shared mesh) -> manual_blender_mesh_edit
    mutate_blend = relocated_dir / "edited.blend"
    mutate_code = "\n".join([
        "import bpy, json",
        "top = bpy.data.objects['inst_top']",
        "dsl = json.loads(top['sf_dsl_json'])",
        "dsl['edited_param'] = 42",
        "top['sf_dsl_json'] = json.dumps(dsl, sort_keys=True, separators=(',', ':'))",
        "leg = bpy.data.objects['inst_leg_l']",
        "leg.data.vertices[0].co.x += 0.02",
        f"bpy.ops.wm.save_as_mainfile(filepath={str(mutate_blend)!r}, compress=False)",
    ])
    subprocess.run(
        [BLENDER, "--factory-startup", "--background", str(moved_blend), "--python-expr", mutate_code],
        check=True, capture_output=True, text=True, timeout=60,
    )
    edited_snap = inspect_blend_clean_process(mutate_blend, BLENDER)
    assert edited_snap.edit_states["inst_top"]["state"] == BlendEditState.SHAPEFORGE_PARAM_EDIT.value
    assert edited_snap.edit_states["inst_leg_l"]["state"] == BlendEditState.MANUAL_BLENDER_MESH_EDIT.value


def test_f30_cli_assembly_rebuild_snapshot_and_recipe_with_round_trip(tmp_path: Path) -> None:
    """Verify CLI assembly-rebuild --mode snapshot and --mode recipe --verify-round-trip end-to-end."""
    assert BLENDER is not None
    doc = _bench_with_cutout_document()
    scene_file = tmp_path / "scene.json"
    scene_file.write_text(json.dumps(doc), encoding="utf-8")

    snap_out = tmp_path / "rebuilt_snapshot"
    rc_snap = main([
        "assembly-rebuild", str(scene_file), "-o", str(snap_out),
        "--blender", BLENDER, "--mode", "snapshot", "--verify-round-trip",
    ])
    assert rc_snap == 0
    snap_rep = json.loads((snap_out / "assembly_rebuild_report.json").read_text(encoding="utf-8"))
    assert snap_rep["status"] == "ok"
    assert snap_rep["rebuild_mode"] == "snapshot"
    assert snap_rep["llm_invoked"] is False
    assert snap_rep["simulator_invoked"] is False
    assert snap_rep["round_trip"]["passed"] is True
    assert snap_rep["round_trip"]["relocated"] is True

    # Recipe mode with stripped cached arrays recomputes cleanly and passes relocated round-trip!
    recipe_doc = deepcopy(doc)
    recipe_doc["parts"][0]["geometry"] = {"method": "recipe", "recipe": doc["parts"][0]["geometry"]["recipe"]}
    recipe_file = tmp_path / "scene_recipe.json"
    recipe_file.write_text(json.dumps(recipe_doc), encoding="utf-8")
    rec_out = tmp_path / "rebuilt_recipe"
    rc_rec = main([
        "assembly-rebuild", str(recipe_file), "-o", str(rec_out),
        "--blender", BLENDER, "--mode", "recipe",
    ])
    assert rc_rec == 0
    rec_rep = json.loads((rec_out / "assembly_rebuild_report.json").read_text(encoding="utf-8"))
    assert rec_rep["status"] == "ok"
    assert rec_rep["rebuild_mode"] == "recipe"
    assert rec_rep["executors_check"]["compatible"] is True
