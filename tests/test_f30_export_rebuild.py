"""F30 tests: BLEND editability/DSL, autonomous GLB, deep inspector, rebuild modes, manifest & resilience."""

from __future__ import annotations

import asyncio
import errno
import json
import struct
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from shapeforge import cli
from shapeforge.assembly import AssemblyDraft
from shapeforge.assembly_export import AssemblySceneError, parse_scene_document
from shapeforge.assembly_glb import (
    inspect_glb,
    verify_glb_against_scene,
)
from shapeforge.assembly_publication import (
    COMPAT_REPORT_NAME,
    LICENSES_NAME,
    MANIFEST_NAME,
    MANIFEST_SCHEMA_VERSION,
    _publication_status,
    list_published_attempts,
    stage_assembly_attempt,
    verify_published_attempt,
)
from shapeforge.blender.profile import AssemblyProfile, ProfileError, validate_request
from shapeforge.composition import JointPlacement, compose
from shapeforge.export_contract import (
    BlendEditState,
    CoordinateFrame,
    ExecutorCompatibilityError,
    GlbExportMaterial,
    GlbExportObject,
    OpenedMeshSnapshot,
    OpenedSceneSnapshot,
    OperationEditability,
    RebuildMode,
    SceneObjectRole,
    SnapshotIsolationError,
    SnapshotIsolationGuard,
    UnitSystem,
    build_autonomous_glb,
    build_blend_hierarchy_plan,
    build_format_compatibility_report,
    classify_blend_edit_state,
    classify_object_role,
    classify_operation_editability,
    compare_round_trip_snapshots,
    compute_dsl_digest,
    compute_mesh_digest,
    convert_mesh_for_glb,
    current_executor_versions,
    load_scene_for_rebuild,
    should_export_to_glb,
)
from shapeforge.llm_clients import OpenAICompatibleClient

_UNIT_BOX = [
    [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
]
_BOX_FACES = [
    [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
    [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
    [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
]
_BOX_UVS = [
    [0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0],
    [0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0],
]
_BOX_TANGENTS = [[1.0, 0.0, 0.0, 1.0]] * 8


def _box_geom(size: tuple[float, float, float]) -> dict[str, Any]:
    return {
        "method": "mesh",
        "vertices_m": [[x * size[0], y * size[1], z * size[2]] for x, y, z in _UNIT_BOX],
        "faces": _BOX_FACES,
    }


def _png_bytes(color: tuple[int, int, int], size: tuple[int, int] = (16, 16), *, checker: bool = False) -> bytes:
    img = Image.new("RGB", size, color)
    if checker:
        px = img.load()
        assert px is not None
        for y in range(size[1]):
            for x in range(size[0]):
                if (x + y) % 2 == 0:
                    px[x, y] = (
                        min(255, color[0] + 40),
                        max(0, color[1] - 30),
                        min(255, color[2] + 20),
                    )
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _stool_document(
    *,
    textured_top: bool = False,
    relief_m: float = 0.0,
    top_roll_deg: float = 0.0,
    executors: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Two-part multi-instance assembly: 1 top + 2 shared legs (plus optional tilted roll & texture)."""
    draft: dict[str, Any] = {
        "name": "bench",
        "size_m": [0.8, 0.3, 0.45],
        "root": "top",
        "parts": [
            {"id": "top", "purpose": "seat board", "size_m": [0.8, 0.3, 0.05], "up": "+z", "front": "-y"},
            {"id": "leg", "purpose": "support leg", "size_m": [0.06, 0.24, 0.4], "up": "+z", "front": "-y"},
        ],
        "instances": [
            {"id": "top", "part": "top"},
            {"id": "leg_l", "part": "leg"},
            {"id": "leg_r", "part": "leg"},
        ],
        "joints": [
            {
                "a": {"instance": "top", "uv": [0.15, 0.5], "normal": "-z"},
                "b": {"instance": "leg_l", "uv": [0.5, 0.5], "normal": "+z"},
            },
            {
                "a": {"instance": "top", "uv": [0.85, 0.5], "normal": "-z"},
                "b": {"instance": "leg_r", "uv": [0.5, 0.5], "normal": "+z"},
            },
        ],
    }
    plan = AssemblyDraft.model_validate(draft).to_plan()
    meshes = {part.id: _box_geom(part.size_m) for part in plan.parts}
    placements = (
        JointPlacement("leg_l", top_roll_deg),
        JointPlacement("leg_r", 0.0),
    )
    comp = compose(plan, placements, meshes).to_dict()
    top_mat: dict[str, Any] = {"base_color": "#8b5a2b", "roughness": 0.55, "metallic": 0.0}
    if textured_top:
        top_mat["texture"] = {
            "pattern": {"op": "bands", "axis": "x", "spacing_m": 0.04, "distortion": 0.25},
            "color": "#5c3a1a",
            "roughness": 0.7,
            "relief_m": relief_m,
        }
    doc: dict[str, Any] = {
        "schema_version": 1,
        "prompt": "oak bench with two legs",
        "plan": plan.model_dump(mode="json"),
        "parts": [
            {"part_id": "top", "geometry": meshes["top"], "material": top_mat},
            {
                "part_id": "leg",
                "geometry": meshes["leg"],
                "material": {"base_color": "#333333", "roughness": 0.4, "metallic": 0.8},
            },
        ],
        "instances": comp["instances"],
        "bounds": comp["bounds"],
        "size_m": comp["size_m"],
        "warnings": comp["warnings"],
        "render_settings": {
            "render": {"engine": "CYCLES", "resolution_x": 160, "resolution_y": 120, "samples": 2, "denoise": False},
            "camera": {"direction": [0.4, -0.7, 0.6], "focal_length": 50.0},
            "lighting": {"rig": "THREE_POINT", "params": {}},
        },
    }
    if executors is not None:
        doc["executors"] = executors
    return doc


def _export_stool_glb(
    scene_doc: dict[str, Any],
    out_glb: Path,
    *,
    drop_instance: str | None = None,
    corrupt_rotation_on: str | None = None,
    drop_map_channel: str | None = None,
    include_leaked_cutter: bool = False,
) -> Path:
    scene = parse_scene_document(scene_doc)
    part_sizes = {p.id: p.size_m for p in scene.plan.parts}
    objs: list[GlbExportObject] = []
    for inst in scene.instances:
        if inst.id == drop_instance:
            continue
        part = scene.parts[inst.part]
        sz = part_sizes[inst.part]
        half = (sz[0] * 0.5, sz[1] * 0.5, sz[2] * 0.5)
        verts = [[v[0] - half[0], v[1] - half[1], v[2] - half[2]] for v in part.geometry["vertices_m"]]
        tex = part.material.get("texture")
        base_png = None
        orm_png = None
        norm_png = None
        if tex is not None:
            if drop_map_channel != "base_color":
                base_png = _png_bytes((140, 90, 45), checker=True)
            if drop_map_channel != "metallic_roughness":
                orm_png = _png_bytes((255, 140, 0))
            if float(tex.get("relief_m", 0.0) or 0.0) > 0.0 and drop_map_channel != "normal":
                norm_png = _png_bytes((128, 128, 255))
        mat = GlbExportMaterial(
            name=f"mat_{inst.part}",
            base_color_factor=(0.25, 0.1, 0.02, 1.0) if inst.part == "top" else (0.033, 0.033, 0.033, 1.0),
            roughness_factor=float(part.material["roughness"]),
            metallic_factor=float(part.material["metallic"]),
            base_color_png=base_png,
            metallic_roughness_png=orm_png,
            normal_png=norm_png,
        )
        rot = (0.0, 0.0, 0.0) if inst.id == corrupt_rotation_on else inst.rotation
        objs.append(GlbExportObject(
            name=f"inst_{inst.id}",
            vertices=verts,
            faces=part.geometry["faces"],
            mesh_key=f"sf_mesh_{inst.part}",
            uvs=_BOX_UVS if tex is not None else None,
            tangents=_BOX_TANGENTS if (tex is not None and float(tex.get("relief_m", 0.0) or 0.0) > 0.0) else None,
            location=inst.location,
            rotation_deg=rot,
            material=mat,
        ))
    if include_leaked_cutter:
        # Bypass role filter deliberately by giving a non-excluded role then renaming inside JSON.
        objs.append(GlbExportObject(
            name="visual_temp",
            vertices=[[v[0] * 0.05, v[1] * 0.05, v[2] * 0.05] for v in _UNIT_BOX],
            faces=_BOX_FACES,
            material=GlbExportMaterial(name="mat_cutter"),
        ))
    build_autonomous_glb(objs, out_glb)
    if include_leaked_cutter:
        # Rename node to cutter_hole in the written GLB to simulate a leaked boolean cutter!
        raw = out_glb.read_bytes()
        jlen, _ = struct.unpack_from("<II", raw, 12)
        doc = json.loads(raw[20 : 20 + jlen])
        doc["nodes"][-1]["name"] = "cutter_hole"
        bin_chunk = raw[20 + jlen :]
        new_json = json.dumps(doc, separators=(",", ":")).encode()
        new_json += b" " * (-len(new_json) % 4)
        total = 12 + 8 + len(new_json) + len(bin_chunk)
        out_glb.write_bytes(
            struct.pack("<4sII", b"glTF", 2, total)
            + struct.pack("<I4s", len(new_json), b"JSON")
            + new_json
            + bin_chunk
        )
    return out_glb


# ─── 1 & 2. BLEND collections, shared meshes, DSL provenance & edit detection ─


def test_blend_hierarchy_plan_organizes_collections_shares_meshes_and_attaches_dsl() -> None:
    scene = parse_scene_document(_stool_document(textured_top=True, relief_m=0.002))
    plan = build_blend_hierarchy_plan(scene)

    assert plan.root_collection == "SF_Assembly"
    assert plan.stage_collection == "SF_Assembly/SF_Stage"
    assert plan.controls_collection == "SF_Assembly/SF_Controls"
    assert set(plan.node_collections) == {"SF_Assembly/SF_Node_leg", "SF_Assembly/SF_Node_top"}
    # Both legs share one mesh datablock; unique top does not need sharing.
    assert plan.shared_parts == ("leg",)
    assert plan.instances["leg_l"].share_mesh is True
    assert plan.instances["leg_r"].share_mesh is True
    assert plan.instances["leg_l"].mesh_name == plan.instances["leg_r"].mesh_name == "sf_mesh_leg"
    assert plan.instances["top"].share_mesh is False

    # Local origin & DSL provenance digests recorded cleanly on every instance.
    top_meta = plan.instances["top"].sf_metadata
    assert top_meta["sf_role"] == "visual_part"
    assert top_meta["sf_part_id"] == "top"
    assert top_meta["sf_node_collection"] == "SF_Assembly/SF_Node_top"
    assert top_meta["sf_local_origin_m"] == [0.4, 0.15, 0.025]
    assert len(top_meta["sf_dsl_digest"]) == 64
    assert len(top_meta["sf_mesh_digest"]) == 64
    assert json.loads(top_meta["sf_dsl_json"])["part_id"] == "top"


def test_operation_editability_and_blend_edit_mode_classification() -> None:
    # Recipe with boolean/revolve + GN array -> GN/materials native editable, boolean baked with DSL.
    recipe_geom = {
        "method": "recipe",
        "instances": [[[[1, 0, 0], [0, 1, 0], [0, 0, 1]], [0, 0, 0]]],
        "recipe": {
            "operations": [
                {"id": "body", "op": "revolve", "params": {"profile": [[0.1, 0.0], [0.1, 0.2]]}},
                {"id": "cut", "op": "boolean", "params": {"op": "difference"}},
                {"id": "arr", "op": "geometry_nodes", "params": {"tree": {}}},
            ],
            "output": "arr",
        },
    }
    modes = classify_operation_editability(
        recipe_geom, material={"base_color": "#ffffff"}, material_graph={"nodes": []},
    )
    by_op = {m["operation"]: m["mode"] for m in modes}
    assert by_op["geometry_nodes_array"] == OperationEditability.NATIVE_EDITABLE.value
    assert by_op["arr:geometry_nodes"] == OperationEditability.NATIVE_EDITABLE.value
    assert by_op["material_graph"] == OperationEditability.NATIVE_EDITABLE.value
    assert by_op["body:revolve"] == OperationEditability.BAKED_WITH_DSL.value
    assert by_op["cut:boolean"] == OperationEditability.BAKED_WITH_DSL.value

    dsl_v1 = {"part_id": "leg", "size_m": [0.06, 0.24, 0.4]}
    dsl_v2 = {"part_id": "leg", "size_m": [0.08, 0.24, 0.4]}
    d1, d2 = compute_dsl_digest(dsl_v1), compute_dsl_digest(dsl_v2)
    m1 = compute_mesh_digest(_UNIT_BOX, _BOX_FACES)
    edited_verts = [[v[0] + (0.05 if i == 0 else 0.0), v[1], v[2]] for i, v in enumerate(_UNIT_BOX)]
    m2 = compute_mesh_digest(edited_verts, _BOX_FACES)

    assert classify_blend_edit_state(d1, d1, m1, m1).state == BlendEditState.UNMODIFIED
    assert classify_blend_edit_state(d1, d2, m1, m1).state == BlendEditState.SHAPEFORGE_PARAM_EDIT
    assert classify_blend_edit_state(d1, d1, m1, m1, gn_param_changed=True).state == (
        BlendEditState.SHAPEFORGE_PARAM_EDIT
    )
    assert classify_blend_edit_state(d1, d1, m1, m2).state == BlendEditState.MANUAL_BLENDER_MESH_EDIT
    assert classify_blend_edit_state(d1, d2, m1, m2).state == BlendEditState.MIXED_EDIT_CONFLICT
    assert classify_blend_edit_state(None, None, None, m1).state == BlendEditState.UNTRACKED_BLENDER_OBJECT


def test_blender_profile_validates_f30_custom_mesh_metadata_and_rejects_unsafe_fields(tmp_path: Path) -> None:
    profile = AssemblyProfile(root=tmp_path.resolve())
    valid = {
        "name": "inst_leg_l",
        "vertices": _UNIT_BOX,
        "faces": _BOX_FACES,
        "part_id": "leg",
        "collection": "SF_Assembly/SF_Node_leg",
        "share_mesh": True,
        "sf_metadata": {
            "sf_role": "visual_part",
            "sf_part_id": "leg",
            "sf_dsl_json": '{"part_id":"leg"}',
            "sf_dsl_digest": "a" * 64,
            "sf_mesh_digest": "b" * 64,
        },
        "curves": [{"name": "SF_Curve_leg", "kind": "POLY", "points": [[0, 0, 0], [0, 0, 1]], "closed": False}],
        "modifiers": [{"name": "Bevel", "type": "BEVEL", "params": {"width": 0.005, "segments": 2}}],
    }
    assert validate_request("add_custom_mesh", valid, assembly=profile) == 12

    bad_mod = deepcopy(valid)
    bad_mod["modifiers"] = [{"name": "Bad", "type": "SCRIPT", "params": {}}]
    with pytest.raises(ProfileError, match="modifiers\\[0\\]\\.type"):
        validate_request("add_custom_mesh", bad_mod, assembly=profile)

    bad_meta = deepcopy(valid)
    bad_meta["sf_metadata"]["evil_exec"] = "rm -rf /"
    with pytest.raises(ProfileError, match="unsupported field"):
        validate_request("add_custom_mesh", bad_meta, assembly=profile)


# ─── 3. GLB exclusion filtering & coordinate/unit/reflection/winding conversion ─


def test_glb_exclusions_and_reflection_unit_winding_conversion(tmp_path: Path) -> None:
    assert classify_object_role("cutter_window") == SceneObjectRole.CUTTER
    assert classify_object_role("SF_Curve_handle_spine", obj_type="CURVE") == SceneObjectRole.CONTROL_CURVE
    assert classify_object_role("collision_body") == SceneObjectRole.COLLISION
    assert classify_object_role("diag_anchor_1") == SceneObjectRole.DIAGNOSTIC
    assert classify_object_role("inst_top") == SceneObjectRole.VISUAL_PART

    assert should_export_to_glb("cutter_window")[0] is False
    assert should_export_to_glb("inst_top", custom_props={"sf_exclude_glb": True})[0] is False
    assert should_export_to_glb("inst_top")[0] is True

    # Test millimeter -> meter conversion + negative-X reflection winding & normal flip!
    # Reflection across X: det = -1 -> winding MUST flip so signed volume stays positive & normals point outward!
    refl_mat = (
        (-1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )
    mm_verts = [[x * 1000.0, y * 1000.0, z * 1000.0] for x, y, z in _UNIT_BOX]
    # Provide explicit outward normal (+1, 0, 0) on vertex 1 (x=1000) and tangent (0, 1, 0, +1).
    in_normals = [(-1.0, 0.0, 0.0) if v[0] == 0.0 else (1.0, 0.0, 0.0) for v in _UNIT_BOX]
    in_tangents = [(0.0, 1.0, 0.0, 1.0)] * 8
    conv = convert_mesh_for_glb(
        mm_verts,
        _BOX_FACES,
        normals=in_normals,
        tangents=in_tangents,
        transform_4x4=refl_mat,
        unit=UnitSystem.MILLIMETERS,
        source_frame=CoordinateFrame.BLENDER_Z_UP,
    )
    assert conv.unit_scale_applied == pytest.approx(0.001)
    assert conv.determinant == pytest.approx(-1.0)
    assert conv.winding_flipped is True
    # Vertex 1 was at x=+1m, now reflected to x=-1m; its outward normal must be (-1, 0, 0) in glTF too!
    assert conv.vertices_gltf[1][0] == pytest.approx(-1.0)
    assert conv.normals_gltf[1] == pytest.approx((-1.0, 0.0, 0.0))
    # Tangent handedness sign flipped to -1 under reflection!
    assert conv.tangents_gltf is not None and conv.tangents_gltf[1][3] == pytest.approx(-1.0)

    # Export autonomous GLB containing visual + reflected visual + cutters/controls/proxies/diagnostics.
    glb_path = tmp_path / "autonomous.glb"
    res = build_autonomous_glb(
        [
            GlbExportObject(
                name="inst_a",
                vertices=_UNIT_BOX,
                faces=_BOX_FACES,
                mesh_key="shared_box",
                uvs=_BOX_UVS,
                material=GlbExportMaterial(name="oak", base_color_png=_png_bytes((150, 100, 50), checker=True)),
            ),
            GlbExportObject(
                name="inst_mirrored",
                vertices=_UNIT_BOX,
                faces=_BOX_FACES,
                scale=(-1.0, 1.0, 1.0),
                location=(2.0, 0.0, 0.0),
                uvs=_BOX_UVS,
                material=GlbExportMaterial(name="oak", base_color_png=_png_bytes((150, 100, 50), checker=True)),
            ),
            GlbExportObject(name="cutter_bore", vertices=_UNIT_BOX, faces=_BOX_FACES),
            GlbExportObject(name="SF_Curve_spine", vertices=_UNIT_BOX, faces=_BOX_FACES, obj_type="CURVE"),
            GlbExportObject(name="collision_hull", vertices=_UNIT_BOX, faces=_BOX_FACES),
            GlbExportObject(name="diag_anchor_0", vertices=_UNIT_BOX, faces=_BOX_FACES),
        ],
        glb_path,
    )
    assert set(res.exported_objects) == {"inst_a", "inst_mirrored"}
    assert set(res.excluded_objects) == {"cutter_bore", "SF_Curve_spine", "collision_hull", "diag_anchor_0"}
    assert res.reflected_objects_corrected == ("inst_mirrored",)

    insp = inspect_glb(glb_path)
    assert insp.passed and insp.self_contained
    assert set(insp.nodes_by_name) == {"inst_a", "inst_mirrored"}
    # Both standard and reflected instances must have POSITIVE outward signed volume (+1.0 m^3) and non-reflected node!
    for node in insp.nodes:
        assert not node.is_reflected
        assert node.primitives[0].winding_signed_volume_m3 == pytest.approx(1.0, abs=1e-4)
        assert node.primitives[0].normal_face_agreement is not None
        assert node.primitives[0].normal_face_agreement > 0.5


# ─── 4. Deep GLB inspection & negative acceptance traps ──────────────────────


def test_deep_glb_verification_catches_lost_map_lost_rotation_lost_instance_and_externals(tmp_path: Path) -> None:
    doc = _stool_document(textured_top=True, relief_m=0.002, top_roll_deg=15.0)
    scene = parse_scene_document(doc)

    # 1. Clean export passes all checks strictly!
    clean_glb = _export_stool_glb(doc, tmp_path / "clean.glb")
    clean_match = verify_glb_against_scene(
        clean_glb, scene, strict_materials=True, strict_normals=True, strict_indices=True,
    )
    assert clean_match.passed, clean_match.errors
    assert clean_match.inspection.shared_mesh_groups  # leg_l and leg_r share one glTF mesh!

    # 2. Intentional loss of normal map -> rejected BEFORE accepted!
    no_norm = _export_stool_glb(doc, tmp_path / "no_norm.glb", drop_map_channel="normal")
    m_norm = verify_glb_against_scene(no_norm, scene, strict_materials=True)
    assert not m_norm.passed
    assert any("missing required material channel" in e and "normal" in e for e in m_norm.errors)

    # 3. Intentional loss of base_color map -> rejected!
    no_base = _export_stool_glb(doc, tmp_path / "no_base.glb", drop_map_channel="base_color")
    m_base = verify_glb_against_scene(no_base, scene, strict_materials=True)
    assert not m_base.passed
    assert any("base_color" in e for e in m_base.errors)

    # 4. Intentional loss of rotation on rotated leg_l -> rejected!
    no_rot = _export_stool_glb(doc, tmp_path / "no_rot.glb", corrupt_rotation_on="leg_l")
    m_rot = verify_glb_against_scene(no_rot, scene, strict_materials=True)
    assert not m_rot.passed
    assert any("rotation mismatch" in e and "inst_leg_l" in e for e in m_rot.errors)

    # 5. Intentional loss of an instance -> rejected!
    no_inst = _export_stool_glb(doc, tmp_path / "no_inst.glb", drop_instance="leg_r")
    m_inst = verify_glb_against_scene(no_inst, scene, strict_materials=True)
    assert not m_inst.passed
    assert any("missing instance" in e and "inst_leg_r" in e for e in m_inst.errors)

    # 6. Leaked boolean cutter -> rejected!
    leaked = _export_stool_glb(doc, tmp_path / "leaked.glb", include_leaked_cutter=True)
    m_leak = verify_glb_against_scene(leaked, scene, strict_materials=True)
    assert not m_leak.passed
    assert "cutter_hole" in m_leak.excluded_leaks

    # 7. External URI dependency & out-of-range bufferView -> rejected!
    raw = clean_glb.read_bytes()
    jlen, _ = struct.unpack_from("<II", raw, 12)
    jdoc = json.loads(raw[20 : 20 + jlen])
    bin_chunk = raw[20 + jlen :]
    jdoc_ext = deepcopy(jdoc)
    jdoc_ext["images"][0] = {"uri": "external_wood.png", "mimeType": "image/png"}
    ext_json = json.dumps(jdoc_ext, separators=(",", ":")).encode()
    ext_json += b" " * (-len(ext_json) % 4)
    ext_glb = tmp_path / "external_uri.glb"
    ext_glb.write_bytes(
        struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(ext_json) + len(bin_chunk))
        + struct.pack("<I4s", len(ext_json), b"JSON")
        + ext_json
        + bin_chunk
    )
    insp_ext = inspect_glb(ext_glb)
    assert not insp_ext.self_contained
    m_ext = verify_glb_against_scene(ext_glb, scene)
    assert not m_ext.passed
    assert any("external dependency" in e for e in m_ext.errors)

    # Out-of-range bufferView byteLength -> buffer audit fails!
    jdoc_oob = deepcopy(jdoc)
    jdoc_oob["bufferViews"][0]["byteLength"] = 999_999_999
    oob_json = json.dumps(jdoc_oob, separators=(",", ":")).encode()
    oob_json += b" " * (-len(oob_json) % 4)
    oob_glb = tmp_path / "oob.glb"
    oob_glb.write_bytes(
        struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(oob_json) + len(bin_chunk))
        + struct.pack("<I4s", len(oob_json), b"JSON")
        + oob_json
        + bin_chunk
    )
    insp_oob = inspect_glb(oob_glb)
    assert not insp_oob.buffer_audit.passed
    assert any("exceeds" in err for err in insp_oob.buffer_audit.errors)


# ─── 5. Round-trip snapshot comparison (contacts, openings, instances, pattern) ─


def test_round_trip_snapshot_comparison_verifies_contacts_openings_and_patterns() -> None:
    from tests.test_recipe_profiles import panel_recipe

    # Build a plaque scene whose base has a real through-hole cutout (hole:* surface)!
    draft: dict[str, Any] = {
        "name": "window_panel",
        "size_m": [0.6, 0.4, 0.15],
        "root": "base",
        "parts": [
            {"id": "base", "purpose": "panel with cutout", "size_m": [0.6, 0.4, 0.05], "up": "+z", "front": "-y"},
            {"id": "trim", "purpose": "top trim", "size_m": [0.4, 0.1, 0.1], "up": "+z", "front": "-y"},
        ],
        "instances": [{"id": "base", "part": "base"}, {"id": "trim", "part": "trim"}],
        "joints": [{
            "a": {"instance": "base", "uv": [0.5, 0.5], "normal": "+z"},
            "b": {"instance": "trim", "uv": [0.5, 0.5], "normal": "-z"},
        }],
    }
    plan = AssemblyDraft.model_validate(draft).to_plan()
    doc = {
        "schema_version": 1,
        "prompt": "window panel",
        "plan": plan.model_dump(mode="json"),
        "parts": [
            {
                "part_id": "base",
                "geometry": {"method": "recipe", "recipe": panel_recipe()},
                "material": {"base_color": "#8a6a44", "roughness": 0.6, "metallic": 0.0},
            },
            {
                "part_id": "trim",
                "geometry": _box_geom((0.4, 0.1, 0.1)),
                "material": {"base_color": "#b02030", "roughness": 0.7, "metallic": 0.0},
            },
        ],
        "instances": [
            {"id": "base", "part": "base", "location": [0.0, 0.0, 0.025], "rotation": [0.0, 0.0, 0.0]},
            {"id": "trim", "part": "trim", "location": [0.0, 0.0, 0.1], "rotation": [0.0, 0.0, 0.0]},
        ],
        "bounds": {"min": [-0.3, -0.2, 0.0], "max": [0.3, 0.2, 0.15]},
        "size_m": [0.6, 0.4, 0.15],
        "warnings": [],
        "render_settings": {
            "render": {"engine": "CYCLES", "resolution_x": 160, "resolution_y": 120, "samples": 2, "denoise": False},
            "camera": {"direction": [0.4, -0.7, 0.6], "focal_length": 50.0},
            "lighting": {"rig": "THREE_POINT", "params": {}},
        },
    }
    scene = parse_scene_document(doc)

    def _make_snap(fmt: str, *, seal_hole: bool = False, shift_trim_z: float = 0.0) -> OpenedSceneSnapshot:
        meshes: dict[str, OpenedMeshSnapshot] = {}
        for inst in scene.instances:
            part = scene.parts[inst.part]
            pspec = next(p for p in scene.plan.parts if p.id == inst.part)
            half = (pspec.size_m[0] * 0.5, pspec.size_m[1] * 0.5, pspec.size_m[2] * 0.5)
            dz = shift_trim_z if inst.id == "trim" else 0.0
            loc = (inst.location[0], inst.location[1], inst.location[2] + dz)
            if seal_hole and inst.id == "base":
                # Replace perforated panel with a solid box (closing the opening!).
                raw_v = [[x * 0.6, y * 0.4, z * 0.05] for x, y, z in _UNIT_BOX]
                raw_f = _BOX_FACES
            else:
                raw_v = part.geometry["vertices_m"]
                raw_f = part.geometry["faces"]
            wverts = tuple((v[0] - half[0] + loc[0], v[1] - half[1] + loc[1], v[2] - half[2] + loc[2]) for v in raw_v)
            wfaces = tuple((int(f[0]), int(f[1]), int(f[2])) for f in raw_f)
            bmin = (min(v[0] for v in wverts), min(v[1] for v in wverts), min(v[2] for v in wverts))
            bmax = (max(v[0] for v in wverts), max(v[1] for v in wverts), max(v[2] for v in wverts))
            color = (0.25, 0.14, 0.06, 1.0) if inst.part == "base" else (0.43, 0.015, 0.03, 1.0)
            meshes[f"inst_{inst.id}"] = OpenedMeshSnapshot(
                name=f"inst_{inst.id}",
                vertices_world=wverts,
                faces=wfaces,
                location=loc,
                rotation_euler_deg=inst.rotation,
                scale=(1.0, 1.0, 1.0),
                bounds_min=bmin,
                bounds_max=bmax,
                uv_layers=("UVMap",),
                has_normals=True,
                material_names=(f"mat_{inst.part}",),
                material_base_colors=(color,),
                embedded_images={},
                mesh_data_name=f"sf_mesh_{inst.part}",
                collection=f"SF_Node_{inst.part}",
            )
        return OpenedSceneSnapshot(
            fmt=fmt,  # type: ignore[arg-type]
            source_path=f"/relocated/assembly.{fmt}",
            relocated=True,
            collections=("SF_Assembly", "SF_Node_base", "SF_Node_trim"),
            meshes_by_name=meshes,
            excluded_present=(),
            external_missing_files=(),
            shared_mesh_groups={},
            edit_states={},
        )

    ok_rt = compare_round_trip_snapshots(scene, _make_snap("blend"), _make_snap("glb"))
    assert ok_rt.passed, ok_rt.errors
    assert len(ok_rt.glb_openings) >= 1 and all(o.ray_clear and o.passed for o in ok_rt.glb_openings)
    assert len(ok_rt.glb_contacts) == 1 and ok_rt.glb_contacts[0].passed

    # Closing the hole in GLB MUST fail opening verification!
    sealed_rt = compare_round_trip_snapshots(scene, _make_snap("blend"), _make_snap("glb", seal_hole=True))
    assert not sealed_rt.passed
    assert any("opening" in e and "ray_clear=False" in e for e in sealed_rt.errors)

    # Shifting trim upward creates a gap & breaks contact plane!
    gap_rt = compare_round_trip_snapshots(scene, _make_snap("blend"), _make_snap("glb", shift_trim_z=0.05))
    assert not gap_rt.passed
    assert any("contact" in e for e in gap_rt.errors)


# ─── 6. assembly-rebuild split: snapshot replay vs recipe recomputation ──────


def test_rebuild_snapshot_forbids_llm_simulator_and_recipe_compiler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.test_geometry_recipe import branched

    # Build a valid compiled recipe scene (with stored dense arrays).
    draft: dict[str, Any] = {
        "name": "plaque",
        "size_m": [0.6, 0.4, 0.15],
        "root": "top",
        "parts": [
            {"id": "top", "purpose": "base board", "size_m": [0.6, 0.4, 0.05], "up": "+z", "front": "-y"},
            {"id": "panel", "purpose": "top panel", "size_m": [0.4, 0.1, 0.1], "up": "+z", "front": "-y"},
        ],
        "instances": [{"id": "top", "part": "top"}, {"id": "panel", "part": "panel"}],
        "joints": [{
            "a": {"instance": "top", "uv": [0.5, 0.5], "normal": "+z"},
            "b": {"instance": "panel", "uv": [0.5, 0.5], "normal": "-z"},
        }],
    }
    plan = AssemblyDraft.model_validate(draft).to_plan()
    comp = compose(plan, (JointPlacement("panel", 0.0),), {p.id: _box_geom(p.size_m) for p in plan.parts}).to_dict()
    graph = branched()
    graph["regions"]["joint"] = "cap:end"
    recipe_doc: dict[str, Any] = {
        "schema_version": 1,
        "prompt": "plaque",
        "plan": plan.model_dump(mode="json"),
        "parts": [
            {
                "part_id": "top",
                "geometry": {"method": "recipe", "recipe": graph},
                "material": {"base_color": "#8b5a2b", "roughness": 0.55, "metallic": 0.0},
            },
            {
                "part_id": "panel",
                "geometry": _box_geom((0.4, 0.1, 0.1)),
                "material": {"base_color": "#333333", "roughness": 0.4, "metallic": 0.8},
            },
        ],
        "instances": comp["instances"],
        "bounds": comp["bounds"],
        "size_m": comp["size_m"],
        "warnings": comp["warnings"],
        "render_settings": _stool_document()["render_settings"],
    }
    compiled = parse_scene_document(recipe_doc).to_document()
    compiled["executors"] = current_executor_versions().to_dict()

    saved_snapshot = tmp_path / "compiled_snapshot.json"
    saved_snapshot.write_text(json.dumps(compiled), encoding="utf-8")

    # Monkeypatch build_recipe to explode if snapshot mode ever touches it!
    from shapeforge import geometry_recipe

    monkeypatch.setattr(geometry_recipe, "build_recipe", lambda *a, **k: pytest.fail("snapshot called build_recipe!"))
    prep = load_scene_for_rebuild(saved_snapshot, mode=RebuildMode.SNAPSHOT)
    assert prep.resolved_mode == "snapshot"
    assert prep.llm_invoked is False
    assert prep.simulator_invoked is False
    assert prep.generative_plugins_invoked is False

    # Inside SnapshotIsolationGuard, calling an LLM client MUST raise SnapshotIsolationError immediately!
    client = OpenAICompatibleClient(base_url="http://127.0.0.1:9", api_key="none", model="local")
    with SnapshotIsolationGuard():
        with pytest.raises(SnapshotIsolationError, match="llm"):
            asyncio.run(client.chat_with_functions([{"role": "user", "content": "hi"}], []))

    # Recipe-only scene (no stored arrays) MUST be rejected cleanly in snapshot mode.
    recipe_only = tmp_path / "recipe_only.json"
    recipe_only.write_text(json.dumps(recipe_doc), encoding="utf-8")
    with pytest.raises(AssemblySceneError, match="recipe-only"):
        load_scene_for_rebuild(recipe_only, mode=RebuildMode.SNAPSHOT)


def test_rebuild_recipe_checks_executor_versions_and_plugin_availability(tmp_path: Path) -> None:
    from tests.test_geometry_recipe import branched

    draft: dict[str, Any] = {
        "name": "plaque",
        "size_m": [0.6, 0.4, 0.15],
        "root": "top",
        "parts": [
            {"id": "top", "purpose": "base board", "size_m": [0.6, 0.4, 0.05], "up": "+z", "front": "-y"},
            {"id": "panel", "purpose": "top panel", "size_m": [0.4, 0.1, 0.1], "up": "+z", "front": "-y"},
        ],
        "instances": [{"id": "top", "part": "top"}, {"id": "panel", "part": "panel"}],
        "joints": [{
            "a": {"instance": "top", "uv": [0.5, 0.5], "normal": "+z"},
            "b": {"instance": "panel", "uv": [0.5, 0.5], "normal": "-z"},
        }],
    }
    plan = AssemblyDraft.model_validate(draft).to_plan()
    comp = compose(plan, (JointPlacement("panel", 0.0),), {p.id: _box_geom(p.size_m) for p in plan.parts}).to_dict()
    graph = branched()
    graph["regions"]["joint"] = "cap:end"
    doc: dict[str, Any] = {
        "schema_version": 1,
        "prompt": "plaque",
        "plan": plan.model_dump(mode="json"),
        "parts": [
            {
                "part_id": "top",
                "geometry": {"method": "recipe", "recipe": graph},
                "material": {"base_color": "#8b5a2b", "roughness": 0.55, "metallic": 0.0},
            },
            {
                "part_id": "panel",
                "geometry": _box_geom((0.4, 0.1, 0.1)),
                "material": {"base_color": "#333333", "roughness": 0.4, "metallic": 0.8},
            },
        ],
        "instances": comp["instances"],
        "bounds": comp["bounds"],
        "size_m": comp["size_m"],
        "warnings": comp["warnings"],
        "render_settings": _stool_document()["render_settings"],
    }

    # Matching executors -> passes recipe recomputation cleanly!
    doc["executors"] = current_executor_versions().to_dict()
    ok_file = tmp_path / "recipe_ok.json"
    ok_file.write_text(json.dumps(doc), encoding="utf-8")
    prep = load_scene_for_rebuild(ok_file, mode=RebuildMode.RECIPE)
    assert prep.resolved_mode == "recipe"
    assert prep.executors_check is not None and prep.executors_check.compatible

    # Incompatible recipe compiler major version -> blocked!
    bad_ver = deepcopy(doc)
    bad_ver["executors"]["recipe_compiler_version"] = "99.0"
    bad_file = tmp_path / "recipe_bad_ver.json"
    bad_file.write_text(json.dumps(bad_ver), encoding="utf-8")
    with pytest.raises(ExecutorCompatibilityError, match="recipe_compiler_version"):
        load_scene_for_rebuild(bad_file, mode=RebuildMode.RECIPE)

    # Missing required generative plugin -> blocked!
    bad_plugin = deepcopy(doc)
    bad_plugin["executors"]["generative_plugins"] = {"comfyui_sdxl": "1.0"}
    plug_file = tmp_path / "recipe_bad_plugin.json"
    plug_file.write_text(json.dumps(bad_plugin), encoding="utf-8")
    with pytest.raises(ExecutorCompatibilityError, match="comfyui_sdxl"):
        load_scene_for_rebuild(plug_file, mode=RebuildMode.RECIPE)

    # Explicit override allows recomputation while documenting mismatches!
    forced = load_scene_for_rebuild(bad_file, mode=RebuildMode.RECIPE, allow_executor_mismatch=True)
    assert forced.executors_check is not None and forced.executors_check.mismatches
    # CLI exit code 2 on incompatible executor without override.
    assert cli.main(["assembly-rebuild", str(bad_file), "-o", str(tmp_path / "out"), "--mode", "recipe"]) == 2


# ─── 7. Format compatibility report & strict publication gate ────────────────


def test_format_compatibility_report_blocks_strict_publication_on_mandatory_loss(tmp_path: Path) -> None:
    doc = _stool_document(textured_top=True, relief_m=0.002)
    scene = parse_scene_document(doc)
    clean_glb = _export_stool_glb(doc, tmp_path / "clean.glb")
    clean_match = verify_glb_against_scene(clean_glb, scene, strict_materials=True)

    compat_ok = build_format_compatibility_report(
        scene, glb_inspection=clean_match.inspection, glb_match=clean_match,
    )
    assert compat_ok.passed and compat_ok.status == "ok"
    assert compat_ok.editable_in_blend
    assert compat_ok.baked
    assert compat_ok.separate_maps
    assert compat_ok.not_transferred  # e.g., Blender stage lights/camera/ground & live shader graph
    assert not compat_ok.mandatory_losses

    # Dropping normal map creates a mandatory loss -> status == "rejected"!
    broken_glb = _export_stool_glb(doc, tmp_path / "broken.glb", drop_map_channel="normal")
    broken_match = verify_glb_against_scene(broken_glb, scene, strict_materials=True)
    compat_bad = build_format_compatibility_report(
        scene, glb_inspection=broken_match.inspection, glb_match=broken_match,
    )
    assert not compat_bad.passed and compat_bad.status == "rejected"
    assert len(compat_bad.mandatory_losses) >= 1

    # Publication status gate MUST reject when format_compatibility has mandatory losses!
    base_report = {
        "status": "ok",
        "acceptance": {"status": "ok"},
        "conformance": {"status": "ok", "source": "file"},
        "export": {"status": "ok", "format_compatibility": compat_ok.to_dict()},
    }
    assert _publication_status(base_report) == "accepted"
    rejected_report = deepcopy(base_report)
    rejected_report["export"]["format_compatibility"] = compat_bad.to_dict()
    assert _publication_status(rejected_report) == "rejected"


# ─── 8 & 9. Full revision manifest, atomic commit & resilience faults ────────


def _populate_staging_bundle(
    staging: Path,
    scene_doc: dict[str, Any],
    glb_source: Path,
    *,
    with_extras: bool = True,
) -> dict[str, Any]:
    (staging / "assembly_plan.json").write_text(json.dumps(scene_doc["plan"]), encoding="utf-8")
    (staging / "assembly_geometry.json").write_text(json.dumps({"parts": []}), encoding="utf-8")
    (staging / "assembly_materials.json").write_text(json.dumps({"materials": []}), encoding="utf-8")
    (staging / "assembly_scene.json").write_text(json.dumps(scene_doc), encoding="utf-8")
    (staging / "assembly.blend").write_bytes(b"BLENDER-v400" + b"\x00" * 32)
    (staging / "assembly.glb").write_bytes(glb_source.read_bytes())
    Image.new("RGB", (16, 16), (120, 130, 140)).save(staging / "assembly_render.png", format="PNG")

    if with_extras:
        (staging / "mesh_001.bin").write_bytes(b"\x01\x02\x03\x04" * 16)
        (staging / "lod").mkdir()
        (staging / "lod" / "lod0.glb").write_bytes(glb_source.read_bytes())
        (staging / "lod" / "lod_manifest.json").write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
        (staging / "maps").mkdir()
        (staging / "maps" / "top_basecolor.png").write_bytes(_png_bytes((140, 90, 45)))
        (staging / "review_bundle").mkdir()
        (staging / "review_bundle" / "hero.png").write_bytes(_png_bytes((200, 200, 200)))
        (staging / COMPAT_REPORT_NAME).write_text(json.dumps({"status": "ok"}), encoding="utf-8")
        (staging / LICENSES_NAME).write_text(
            json.dumps([{"asset_id": "oak_01", "license": "CC0-1.0", "source": "local_library"}]),
            encoding="utf-8",
        )

    return {
        "status": "ok",
        "prompt": scene_doc["prompt"],
        "acceptance": {"status": "ok"},
        "conformance": {"status": "ok", "source": "file"},
        "export": {
            "status": "ok",
            "blender_version": "4.2.0",
            "exported_glb": {"triangles": 36, "texels": 256, "parts": {"inst_top": [0.8, 0.3, 0.05]}},
        },
        "metrics": {"elapsed_s": 1.25, "model_calls": 4},
        "quality": {"profile": "standard"},
        "outputs": {
            "plan": str(staging / "assembly_plan.json"),
            "geometry": str(staging / "assembly_geometry.json"),
            "materials": str(staging / "assembly_materials.json"),
            "scene": str(staging / "assembly_scene.json"),
            "render": str(staging / "assembly_render.png"),
            "blend": str(staging / "assembly.blend"),
            "glb": str(staging / "assembly.glb"),
            "report": str(staging / "assembly_report.json"),
        },
    }


def test_full_revision_manifest_and_resilience_interrupt_enospc_corruption_and_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = _stool_document(textured_top=True, relief_m=0.002)
    glb_src = _export_stool_glb(doc, tmp_path / "src.glb")
    pub_root = tmp_path / "pub"

    # 1. Clean accepted publish creates full F30 revision manifest with all categories, licenses, metrics & hashes!
    with stage_assembly_attempt(pub_root) as attempt1:
        rep1 = _populate_staging_bundle(attempt1.staging, doc, glb_src, with_extras=True)
        published1, rep1_path = attempt1.publish(rep1, strict=True, secrets=())
    assert published1["publication"]["status"] == "accepted"
    acc1_dir = rep1_path.parent
    manifest1 = json.loads((acc1_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest1["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert manifest1["status"] == "accepted"
    assert len(manifest1["revision_sha256"]) == 64
    cats = manifest1["categories"]
    assert "assembly_scene.json" in cats["scene"]
    assert "mesh_001.bin" in cats["buffers"]
    assert "assembly.blend" in cats["blend"]
    assert "assembly.glb" in cats["glb"]
    assert "lod/lod0.glb" in cats["lod"] and "lod/lod_manifest.json" in cats["lod"]
    assert "maps/top_basecolor.png" in cats["maps"]
    assert "assembly_render.png" in cats["renders"] and "review_bundle/hero.png" in cats["renders"]
    assert len(manifest1["licenses"]) == 1 and manifest1["licenses"][0]["license"] == "CC0-1.0"
    assert manifest1["metrics"]["triangles"] == 36
    assert manifest1["executors"]["blender_version"] == "4.2.0"

    ver1 = verify_published_attempt(acc1_dir)
    assert ver1.valid, ver1.errors
    assert ver1.checked_files == len(manifest1["files"])

    # 2. Interrupted write mid-attempt leaves zero temp dirs and never touches accepted/<id1>!
    with pytest.raises(KeyboardInterrupt):
        with stage_assembly_attempt(pub_root) as attempt_int:
            _populate_staging_bundle(attempt_int.staging, doc, glb_src)
            raise KeyboardInterrupt("simulated Ctrl+C mid-write")
    assert not list(pub_root.glob(".attempt-*"))
    assert verify_published_attempt(acc1_dir).valid

    # 3. Simulated disk full (ENOSPC) while writing manifest rolls back atomically; accepted/<id1> untouched!
    from shapeforge import assembly_publication

    orig_write = assembly_publication._write_json

    def _enospc_on_manifest(path: Path, data: dict[str, Any]) -> None:
        if path.name == MANIFEST_NAME:
            raise OSError(errno.ENOSPC, "No space left on device")
        orig_write(path, data)

    monkeypatch.setattr(assembly_publication, "_write_json", _enospc_on_manifest)
    with pytest.raises(OSError) as exc_info:
        with stage_assembly_attempt(pub_root) as attempt_full:
            rep_full = _populate_staging_bundle(attempt_full.staging, doc, glb_src)
            attempt_full.publish(rep_full, strict=True, secrets=())
    assert exc_info.value.errno == errno.ENOSPC
    monkeypatch.setattr(assembly_publication, "_write_json", orig_write)
    assert not list(pub_root.glob(".attempt-*"))
    assert list_published_attempts(pub_root)["accepted"] == [acc1_dir]
    assert verify_published_attempt(acc1_dir).valid

    # 4. Retry in same directory with one corrupted resource (truncated GLB) -> lands in diagnostics/,
    #    previous accepted bundle remains available & cleanly distinguishable!
    with stage_assembly_attempt(pub_root) as attempt_bad:
        rep_bad = _populate_staging_bundle(attempt_bad.staging, doc, glb_src)
        (attempt_bad.staging / "assembly.glb").write_bytes(b"glTF" + b"\x00" * 16)
        pub_bad, bad_rep_path = attempt_bad.publish(rep_bad, strict=True, secrets=())
    assert pub_bad["publication"]["status"] == "failed"
    assert bad_rep_path.parent.parent.name == "diagnostics"

    attempts = list_published_attempts(pub_root)
    assert attempts["accepted"] == [acc1_dir]
    assert len(attempts["diagnostics"]) == 1 and attempts["diagnostics"][0] == bad_rep_path.parent
    assert verify_published_attempt(acc1_dir).valid

    # 5. Post-publish corruption of a single asset (1-byte flip in mesh_001.bin) detected immediately!
    buf_path = acc1_dir / "mesh_001.bin"
    orig_bytes = buf_path.read_bytes()
    buf_path.write_bytes(bytes([orig_bytes[0] ^ 0xFF]) + orig_bytes[1:])
    corrupt_ver = verify_published_attempt(acc1_dir)
    assert not corrupt_ver.valid
    assert any("mesh_001.bin" in e and "sha256 mismatch" in e for e in corrupt_ver.errors)
