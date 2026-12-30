"""A12: measurable shape, joint and exported-artifact checks.

These cover the acceptance criteria directly: a joint moved from the end to the
middle fails even at the correct angle, a requested central joint passes, a
round section turned into an ellipse fails roundness, and the offline artifact
keeps the measured sizes and joint planes.
"""

from __future__ import annotations

import json
import struct
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from shapeforge.assembly_agent import _validate_geometry
from shapeforge.assembly_brief import build_design_brief, design_record
from shapeforge.assembly_export import AssemblySceneError, build_scene_document, parse_scene_document
from shapeforge.assembly_glb import GlbError, measure_glb
from shapeforge.assembly_quality import AssemblyRequirements, evaluate_requirements
from shapeforge.part_operations import build_part_operations

_FACES = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
          [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]


def _box(size: list[float]) -> dict[str, Any]:
    sx, sy, sz = size
    return {
        "method": "mesh",
        "vertices_m": [[0, 0, 0], [sx, 0, 0], [sx, sy, 0], [0, sy, 0],
                       [0, 0, sz], [sx, 0, sz], [sx, sy, sz], [0, sy, sz]],
        "faces": _FACES,
    }


def _requirements(checks: list[dict[str, Any]]) -> AssemblyRequirements:
    return AssemblyRequirements.model_validate({"schema_version": 1, "checks": checks})


def _statuses(verdict: dict[str, Any]) -> dict[str, str]:
    return {check["id"]: check["status"] for check in verdict["checks"]}


def _two_board_scene(lower: float, upper: float) -> dict[str, Any]:
    """Two stacked boards; only the contact plane differs between calls."""
    heights = {"board1": lower, "board2": upper}
    parts = [
        {
            "id": name, "purpose": f"{name} of the panel", "size_m": [0.6, 0.04, height],
            "up": "+z", "front": "-y",
            "anchors": [
                {"id": "top", "position": [0.5, 0.5, 1.0], "normal": "+z"},
                {"id": "bottom", "position": [0.5, 0.5, 0.0], "normal": "-z"},
            ],
        }
        for name, height in heights.items()
    ]
    return {
        "schema_version": 1,
        "prompt": "A wall panel of two boards with a horizontal butt joint.",
        "plan": {
            "name": "wall_panel", "size_m": [0.6, 0.04, 1.2], "root": "board1", "parts": parts,
            "instances": [{"id": name, "part": name} for name in heights],
            "joints": [{"parent": {"instance": "board1", "anchor": "top"},
                        "child": {"instance": "board2", "anchor": "bottom"}}],
        },
        "parts": [
            {"part_id": name, "geometry": _box([0.6, 0.04, height]),
             "material": {"base_color": "#c8a46a", "roughness": 0.65, "metallic": 0.0}}
            for name, height in heights.items()
        ],
        "instances": [
            {"id": "board1", "part": "board1", "location": [0, 0, lower / 2], "rotation": [0, 0, 0]},
            {"id": "board2", "part": "board2",
             "location": [0, 0, lower + upper / 2], "rotation": [0, 0, 0]},
        ],
        "bounds": {"min": [-0.3, -0.02, 0.0], "max": [0.3, 0.02, 1.2]},
        "size_m": [0.6, 0.04, 1.2],
        "warnings": [],
    }


def test_relative_spans_use_placed_meshes_and_missing_ids_never_pass():
    document = _two_board_scene(.4, .8)
    rules = _requirements([
        {"id": "ratio", "kind": "relative", "part": "upper", "axis": "z",
         "terms": [{"part": "lower", "axis": "z", "factor": 2}]},
        {"id": "sum", "kind": "relative", "axis": "z",
         "terms": [{"part": "upper", "axis": "z"}, {"part": "lower", "axis": "z"}]},
        {"id": "finish", "kind": "forbidden", "part": "upper", "pattern": "bands"},
        {"id": "detail", "kind": "preference", "detail": "slightly curved"},
        {"id": "limit", "kind": "range", "axis": "z", "min_m": 1.1, "max_m": 1.2},
    ])
    roles = {"upper": "board2", "lower": "board1"}
    ok = evaluate_requirements(parse_scene_document(document), rules, role_map=roles)
    assert ok["status"] == "ok"
    assert _statuses(ok)["detail"] == "unverified"
    document["instances"][1]["location"][2] += .02
    changed = evaluate_requirements(parse_scene_document(document), rules, role_map=roles)
    assert _statuses(changed) == {"ratio": "ok", "sum": "failed", "finish": "ok",
                                  "detail": "unverified", "limit": "failed"}
    missing = evaluate_requirements(parse_scene_document(document), _requirements([
        {"id": "ghost", "kind": "count", "part": "typo", "count": 0},
        {"id": "finish", "kind": "forbidden", "part": "typo", "pattern": "noise"},
    ]))
    assert _statuses(missing) == {"ghost": "failed", "finish": "failed"}
    assert "typo" in missing["checks"][0]["detail"] and missing["available_designs"] == ["board1", "board2"]


def test_replacing_cylinder_with_loft_preserves_role_and_feature():
    doc = _round_part_scene([.06, .06, .5])
    brief = build_design_brief("Handle", {"schema_version": 1, "role_map": {"grip": "handle"}})
    rule = _requirements([{"id": "length", "kind": "exact", "part": "grip", "axis": "z", "meters": .5}])
    for recipe in ({"op": "revolve", "radii": [1, 1]},
                   {"op": "loft", "sections": [[0, 1, 1], [1, .85, .85]], "power": 2}):
        doc["parts"][0]["geometry"] = _validate_geometry(
            {"part": "handle", "method": "procedural", "base": {**recipe, "axis": "z", "segments": 24}},
            doc["plan"]["parts"][0],
        )
        scene = parse_scene_document(doc)
        verdict = evaluate_requirements(scene, rule, role_map=brief.project.role_map)
        assert verdict["status"] == "ok"
        record = design_record({"plan": doc["plan"], "part_geometries": doc["parts"],
                                "part_materials": doc["parts"]}, brief)
        assert record["designs"] == [{
            "role_id": "grip", "design_id": "handle", "material_id": "handle:surface",
            "features": [{"feature_id": "handle:base", "operation": recipe["op"]}],
        }]
        assert record["instances"] == [{"instance_id": "handle1", "design_id": "handle"}]


def _round_part_scene(size: list[float]) -> dict[str, Any]:
    """A lathed handle whose declared size is the only non-uniform transform."""
    unit, faces = build_part_operations(
        [{"op": "revolve", "axis": "z", "segments": 24, "profile": [[1, 0], [1, 1]]}],
    )
    part = {"id": "handle", "purpose": "round handle", "size_m": size, "up": "+z", "front": "-y",
            "anchors": [{"id": "base", "position": [0.5, 0.5, 0.0], "normal": "-z"}]}
    plan = {"name": "handle", "size_m": size, "root": "handle1", "parts": [part],
            "instances": [{"id": "handle1", "part": "handle"}], "joints": []}
    geometry = _validate_geometry(
        {"part": "handle", "method": "mesh", "vertices": [list(point) for point in unit],
         "faces": [list(face) for face in faces]},
        part,
    )
    return build_scene_document(
        "round handle", plan, [{"part_id": "handle", "geometry": geometry}],
        [{"part_id": "handle",
          "material": {"base_color": "#c49a6c", "roughness": 0.55, "metallic": 0.0}}],
        {
            "instances": [{"id": "handle1", "part": "handle",
                           "location": [0, 0, size[2] / 2], "rotation": [0, 0, 0]}],
            "bounds": {"min": [-size[0] / 2, -size[1] / 2, 0.0],
                       "max": [size[0] / 2, size[1] / 2, size[2]]},
            "size_m": size, "warnings": [],
        },
    )


# ─── joint position ─────────────────────────────────────────────────────────


def test_butt_joint_is_measured_where_the_boards_meet() -> None:
    requirements = _requirements([
        {"id": "joint", "kind": "joint", "a": "board1", "b": "board2", "axis": "z", "meters": 0.1},
    ])
    good = evaluate_requirements(parse_scene_document(_two_board_scene(0.1, 1.1)), requirements)
    assert _statuses(good) == {"joint": "ok"}
    assert good["checks"][0]["measurement"]["planes_m"] == [pytest.approx(0.1)]


def test_joint_moved_to_the_middle_fails_even_with_correct_sizes_and_angle() -> None:
    requirements = _requirements([
        {"id": "width", "kind": "size", "axis": "x", "meters": 0.6},
        {"id": "height", "kind": "size", "axis": "z", "meters": 1.2},
        {"id": "joint", "kind": "joint", "a": "board1", "b": "board2", "axis": "z", "meters": 0.1},
    ])
    verdict = evaluate_requirements(parse_scene_document(_two_board_scene(0.6, 0.6)), requirements)
    # Sizes and the zero roll are correct; only the contact plane moved.
    assert _statuses(verdict) == {"width": "ok", "height": "ok", "joint": "failed"}
    assert verdict["status"] == "failed"


def test_centred_joint_passes_when_no_other_requirement_pins_a_different_plane() -> None:
    requirements = _requirements([
        {"id": "joint", "kind": "joint", "a": "board1", "b": "board2", "axis": "z", "meters": 0.6},
    ])
    verdict = evaluate_requirements(parse_scene_document(_two_board_scene(0.6, 0.6)), requirements)
    assert _statuses(verdict) == {"joint": "ok"}


def test_joint_without_contact_fails_instead_of_reading_a_gap() -> None:
    document = _two_board_scene(0.1, 1.1)
    document["instances"][1]["location"][2] += 0.05  # Lift the upper board off the lower one.
    verdict = evaluate_requirements(
        parse_scene_document(document),
        _requirements([{"id": "joint", "kind": "joint", "a": "board1", "b": "board2",
                         "axis": "z", "meters": 0.1}]),
    )
    assert _statuses(verdict)["joint"] == "failed"
    assert "do not meet" in verdict["checks"][0]["detail"]


def test_joint_requires_every_instance_to_touch() -> None:
    document = _two_board_scene(0.1, 1.1)
    # A second copy of board2 must also meet board1; a gap on any instance
    # means the joint is not where the requirement says.
    document["plan"]["parts"].append(
        {"id": "board3", "purpose": "third board", "size_m": [0.6, 0.04, 0.1], "up": "+z", "front": "-y",
         "anchors": [{"id": "top", "position": [0.5, 0.5, 1.0], "normal": "+z"},
                     {"id": "bottom", "position": [0.5, 0.5, 0.0], "normal": "-z"}]},
    )
    document["plan"]["instances"].append({"id": "board3", "part": "board3"})
    document["plan"]["joints"].append(
        {"parent": {"instance": "board1", "anchor": "bottom"},
         "child": {"instance": "board3", "anchor": "top"}},
    )
    document["parts"].append({"part_id": "board3", "geometry": _box([0.6, 0.04, 0.1]),
                              "material": {"base_color": "#c8a46a", "roughness": 0.65, "metallic": 0.0}})
    document["instances"].append({"id": "board3", "part": "board3",
                                  "location": [0.0, -0.14, 0.05], "rotation": [0, 0, 0]})
    verdict = evaluate_requirements(
        parse_scene_document(document),
        _requirements([{"id": "joint", "kind": "joint", "a": "board1", "b": "board3",
                         "axis": "z", "meters": 0.1}]),
    )
    # board3 sits 5 cm below board1's underside: near in Z, but not in contact.
    assert _statuses(verdict)["joint"] == "failed"


# ─── roundness ──────────────────────────────────────────────────────────────


def test_round_section_passes_and_an_ellipse_from_the_same_mesh_fails() -> None:
    requirements = _requirements([
        {"id": "round", "kind": "round", "part": "handle", "axis": "z"},
    ])
    circular = evaluate_requirements(parse_scene_document(_round_part_scene([0.06, 0.06, 0.5])), requirements)
    assert _statuses(circular) == {"round": "ok"}

    squashed = evaluate_requirements(parse_scene_document(_round_part_scene([0.06, 0.03, 0.5])), requirements)
    assert _statuses(squashed) == {"round": "failed"}
    assert squashed["checks"][0]["measurement"]["ratios"][0] == pytest.approx(0.5, abs=0.02)


def test_square_section_does_not_pass_as_round() -> None:
    document = _round_part_scene([0.06, 0.06, 0.5])
    geometry = document["parts"][0]["geometry"]
    unit, faces = build_part_operations(
        [{"op": "extrude", "axis": "z", "outline": [[0, 0], [1, 0], [1, 1], [0, 1]]}],
    )
    geometry["vertices_m"] = [[x * 0.06, y * 0.06, z * 0.5] for x, y, z in unit]
    geometry["faces"] = [list(face) for face in faces]
    document["parts"][0].pop("fit", None)
    verdict = evaluate_requirements(
        parse_scene_document(document),
        _requirements([{"id": "round", "kind": "round", "part": "handle", "axis": "z"}]),
    )
    assert _statuses(verdict)["round"] == "failed"


# ─── authored-to-metre record ───────────────────────────────────────────────


def test_fit_record_is_checked_against_the_actual_mesh() -> None:
    document = _round_part_scene([0.06, 0.06, 0.5])
    fit = document["parts"][0]["geometry"]["fit"]
    assert fit["scale"] == pytest.approx([0.06, 0.06, 0.5])
    assert parse_scene_document(document).parts["handle"].geometry["fit"]["mode"] == "per_axis"

    tampered = deepcopy(document)
    tampered["parts"][0]["geometry"]["fit"]["scale"][0] = 0.03
    with pytest.raises(AssemblySceneError, match="but the mesh spans"):
        parse_scene_document(tampered)


def test_non_uniform_fit_is_forbidden_for_new_turns_but_legacy_evidence_survives() -> None:
    part = {"id": "handle", "purpose": "round handle", "size_m": [0.06, 0.03, 0.5],
            "up": "+z", "front": "-y",
            "anchors": [{"id": "base", "position": [0.5, 0.5, 0.0], "normal": "-z"}]}
    base = {"op": "revolve", "axis": "z", "segments": 16, "profile": [[1, 0], [1, 1]]}
    with pytest.raises(ValueError, match="ellipse"):
        _validate_geometry({"part": "handle", "method": "procedural", "base": base}, part)

    # Recreate an already saved v1 record independently of the new authoring validator.
    unit, faces = build_part_operations([base])
    geometry = {"method": "procedural", "operations": [base],
                "vertices_m": [[x * .06, y * .03, z * .5] for x, y, z in unit],
                "faces": [list(face) for face in faces],
                "fit": {"mode": "per_axis", "scale": part["size_m"], "authored_extent": [1., 1., 1.],
                        "distorts_section": True}}
    document = build_scene_document(
        "handle", {"name": "handle", "size_m": [0.06, 0.03, 0.5], "root": "h", "parts": [part],
                   "instances": [{"id": "h", "part": "handle"}], "joints": []},
        [{"part_id": "handle", "geometry": geometry}],
        [{"part_id": "handle", "material": {"base_color": "#c49a6c", "roughness": 0.5, "metallic": 0.0}}],
        {"instances": [{"id": "h", "part": "handle", "location": [0, 0, 0.25], "rotation": [0, 0, 0]}],
         "bounds": {"min": [-0.03, -0.015, 0.0], "max": [0.03, 0.015, 0.5]},
         "size_m": [0.06, 0.03, 0.5], "warnings": []},
    )
    assert parse_scene_document(document).parts["handle"].geometry["fit"]["distorts_section"] is True


# ─── exported artifact ──────────────────────────────────────────────────────


def _glb(nodes: list[tuple[str, list[list[float]], dict[str, Any]]], *, shared_image: bytes = b"") -> bytes:
    """One GLB whose nodes carry explicit translation/rotation/scale."""
    binary = bytearray()
    accessors, views, entries = [], [], []
    for index, (_name, points, transform) in enumerate(nodes):
        start = len(binary)
        for point in points:
            binary += struct.pack("<3f", *point)
        views.append({"buffer": 0, "byteOffset": start, "byteLength": 12 * len(points)})
        accessors.append({
            "bufferView": index, "componentType": 5126, "count": len(points), "type": "VEC3",
            "min": [min(point[axis] for point in points) for axis in range(3)],
            "max": [max(point[axis] for point in points) for axis in range(3)],
        })
        entries.append({"name": _name, "mesh": index, **transform})
    document = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": list(range(len(entries)))}],
        "nodes": entries, "buffers": [{"byteLength": len(binary)}],
        "bufferViews": views, "accessors": accessors,
        "meshes": [{"primitives": [{"attributes": {"POSITION": index}, "mode": 4}]}
                   for index in range(len(entries))],
    }
    if shared_image:
        document["images"] = [{"bufferView": len(views)}] * 2
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(shared_image)})
        binary.extend(shared_image)
        document["buffers"][0]["byteLength"] = len(binary)
    payload = json.dumps(document).encode()
    payload += b" " * (-len(payload) % 4)
    binary.extend(b"\x00" * (-len(binary) % 4))
    return (
        struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(payload) + 8 + len(binary))
        + struct.pack("<I4s", len(payload), b"JSON") + payload
        + struct.pack("<I4s", len(binary), b"BIN\x00") + bytes(binary)
    )


def test_exported_glb_is_measured_in_scene_space_including_rotation(tmp_path: Path) -> None:
    # A quarter turn about Z maps local +X to the scene's -Y.
    path = tmp_path / "rotated.glb"
    path.write_bytes(_glb([(
        "inst_panel",
        [[-0.1, -0.05, -0.02], [0.1, -0.05, -0.02], [0.1, 0.05, -0.02], [-0.1, 0.05, -0.02],
         [-0.1, -0.05, 0.02], [0.1, -0.05, 0.02], [0.1, 0.05, 0.02], [-0.1, 0.05, 0.02]],
        {"rotation": [0.0, 0.0, 0.7071067811865476, 0.7071067811865476]},
    )]))
    measured = measure_glb(path)
    assert measured.parts["inst_panel"] == pytest.approx((0.1, 0.2, 0.04), abs=1e-5)


def test_count_shared_image_once_and_refuse_invalid_embedded_image(tmp_path: Path) -> None:
    from io import BytesIO

    from PIL import Image

    pixels = BytesIO()
    Image.new("RGB", (37, 19)).save(pixels, format="PNG")
    path = tmp_path / "texture.glb"
    nodes = [("tile", [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], {})]
    path.write_bytes(_glb(nodes, shared_image=pixels.getvalue()))
    assert measure_glb(path).texels == 37 * 19
    path.write_bytes(_glb(nodes, shared_image=b"not an image"))
    with pytest.raises(GlbError, match="invalid embedded image"):
        measure_glb(path)


def test_glb_without_position_data_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "empty.glb"
    path.write_bytes(_glb([]))
    with pytest.raises(GlbError, match="between 1 and 4096 nodes"):
        measure_glb(path)


# ─── corpus wiring ──────────────────────────────────────────────────────────


def test_corpus_carries_the_a12_acceptance_cases() -> None:
    corpus = Path(__file__).resolve().parents[1] / "benchmarks" / "assembly_v1" / "corpus.json"
    cases = {case["id"]: case for case in json.loads(corpus.read_text())["cases"]}
    assert {"panel-joint-shift", "round-handle"} <= set(cases)

    shift = cases["panel-joint-shift"]
    requirements = AssemblyRequirements.model_validate(
        json.loads((corpus.parent / shift["requirements"]).read_text()),
    )
    kinds = {check.kind for check in requirements.checks}
    assert "joint" in kinds
    assert {check.id for check in requirements.checks if check.kind == "joint"} == {"joint-near-bottom"}

    handle = cases["round-handle"]
    handle_requirements = AssemblyRequirements.model_validate(
        json.loads((corpus.parent / handle["requirements"]).read_text()),
    )
    assert {check.axis for check in handle_requirements.checks if check.kind == "size"} == {"x", "y", "z"}
    assert any(check.kind == "round" for check in handle_requirements.checks)


def test_offline_rebuild_keeps_the_measured_joint_plane() -> None:
    document = _two_board_scene(0.1, 1.1)
    scene = parse_scene_document(document)
    rebuilt = parse_scene_document(json.loads(json.dumps(scene.to_document())))
    verdict = evaluate_requirements(
        rebuilt,
        _requirements([{"id": "joint", "kind": "joint", "a": "board1", "b": "board2",
                         "axis": "z", "meters": 0.1}]),
    )
    assert _statuses(verdict) == {"joint": "ok"}
    assert rebuilt.size_m == scene.size_m
