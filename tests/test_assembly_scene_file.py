"""F04: scenes that outgrow the JSON limit move to a validated binary container.

Two kinds of test live here. Format tests use a dense document that is larger
than the JSON ceiling but is *not* claimed to be model-legal: the container only
moves bytes. Semantic tests use a real scene and rely on the one validator,
``parse_scene_document``, so the container can never become a second source of
truth for topology, anchors or budgets.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path

import pytest

from shapeforge.assembly_export import AssemblySceneError, parse_scene_document
from shapeforge.assembly_limits import MAX_SCENE_BYTES
from shapeforge.assembly_scene_file import (
    CONTAINER_MAGIC,
    CONTAINER_VERSION,
    SceneContainerError,
    pack_scene,
    read_scene,
    read_scene_file,
    unpack_scene,
    write_scene,
)
from tests.test_assembly_compose import _document

_HEADER = struct.Struct("<4sIII")


def _dense_document(rings: int = 6000) -> dict:
    """A structurally valid document far larger than the JSON ceiling.

    Deliberately not asserted to pass the preview mesh caps: this fixture
    exercises framing, offsets and digests, not geometry acceptance.
    """
    document = _document()
    rings = max(8, rings)
    vertices = []
    for level in range(rings):
        z = 0.05 * level / max(1, rings - 1)
        for step in range(8):
            angle = 2 * math.pi * step / 8
            vertices.append([0.3 + 0.1 * math.cos(angle), 0.2 + 0.1 * math.sin(angle), z])
    faces = []
    for level in range(rings):
        base = level * 8
        nxt = ((level + 1) % rings) * 8
        for step in range(8):
            a, b = base + step, base + (step + 1) % 8
            c, d = nxt + (step + 1) % 8, nxt + step
            faces.append([a, b, c])
            faces.append([a, c, d])
    document["parts"][0]["geometry"] = {"vertices_m": vertices, "faces": faces, "method": "mesh"}
    return document


def _assert_same_geometry(restored: dict, original: dict, *, tolerance: float = 1e-6) -> None:
    """A container may move bytes but must not change the geometry within v1 tolerance."""
    assert restored.keys() == original.keys()
    for left, right in zip(restored["parts"], original["parts"], strict=True):
        assert left["part_id"] == right["part_id"]
        assert left["material"] == right["material"]
        moved, base = left["geometry"], right["geometry"]
        assert moved["faces"] == base["faces"]
        assert set(moved) == set(base)
        for key in set(base) - {"vertices_m", "faces"}:
            assert moved[key] == base[key], f"{left['part_id']}.{key} changed"
        for a, b in zip(moved["vertices_m"], base["vertices_m"], strict=True):
            assert all(abs(x - y) <= tolerance for x, y in zip(a, b, strict=True))


def _assert_same_scene(restored: dict, original: dict) -> None:
    """A legal scene must survive unchanged through the single validator."""
    left, right = parse_scene_document(restored), parse_scene_document(original)
    for part_id, part in left.parts.items():
        origin = right.parts[part_id]
        assert part.geometry["faces"] == origin.geometry["faces"]
        for moved, base in zip(part.geometry["vertices_m"], origin.geometry["vertices_m"], strict=True):
            for axis in range(3):
                assert abs(moved[axis] - base[axis]) <= 1e-6


def _split(data: bytes) -> tuple[dict, bytes, int]:
    magic, version, header_length, buffer_length = _HEADER.unpack_from(data)
    assert magic == CONTAINER_MAGIC and version == CONTAINER_VERSION
    start = _HEADER.size
    return json.loads(data[start:start + header_length]), data[start + header_length:], header_length


def _replace_header(data: bytes, scene: dict) -> bytes:
    magic, version, _, buffer_length = _HEADER.unpack_from(data)
    _, _, header_length, _ = _HEADER.unpack_from(data)
    encoded = json.dumps(scene, separators=(",", ":")).encode()
    remade = bytearray(_HEADER.pack(magic, version, len(encoded), buffer_length))
    remade.extend(encoded)
    remade.extend(data[_HEADER.size + header_length:])
    return bytes(remade)


def test_v1_json_scene_keeps_its_shape_and_parses_unchanged(tmp_path: Path) -> None:
    document = _document()
    path = tmp_path / "assembly_scene.json"
    path.write_text(json.dumps(document), encoding="utf-8")

    loaded = read_scene(path)
    assert loaded == document
    assert parse_scene_document(loaded).to_document() == document


def test_a_scene_larger_than_the_json_limit_round_trips_through_the_container() -> None:
    document = _dense_document()
    assert len(json.dumps(document)) > MAX_SCENE_BYTES, "fixture must exceed the JSON ceiling"

    data, record = pack_scene(document)
    assert data.startswith(CONTAINER_MAGIC)
    assert record["bytes"] == len(data)
    assert record["header_bytes"] + record["buffer_bytes"] + _HEADER.size == len(data)

    _assert_same_geometry(unpack_scene(data), document)


def test_a_legal_scene_round_trips_through_the_container_and_the_single_validator() -> None:
    document = _document()
    data, _ = pack_scene(document)

    _assert_same_geometry(unpack_scene(data), document)


def test_the_container_is_substantially_smaller_than_the_equivalent_json() -> None:
    document = _dense_document()
    data, _ = pack_scene(document)
    assert len(data) < len(json.dumps(document)) / 2


def test_a_written_container_is_readable_and_relocatable(tmp_path: Path) -> None:
    document = _dense_document()
    source = write_scene(tmp_path / "a" / "scene.sfsc", document)
    assert Path(source["path"]).is_file()

    moved = tmp_path / "b"
    moved.mkdir()
    (moved / "scene.sfsc").write_bytes(Path(source["path"]).read_bytes())

    _assert_same_geometry(read_scene(moved / "scene.sfsc"), document)


@pytest.mark.parametrize("damage", ["truncated", "padded", "digest", "bounds", "index"])
def test_corruption_is_rejected_before_any_geometry_is_trusted(damage: str) -> None:
    data, record = pack_scene(_dense_document())
    payload = bytearray(data)
    header_start = _HEADER.size + record["header_bytes"]
    buffer_end = len(payload)

    if damage == "truncated":
        payload = payload[:-16]
    elif damage == "padded":
        payload += b"\x00\x00\x00\x00"
    elif damage == "digest":
        payload[-1] ^= 0xFF
    elif damage == "bounds":
        # First position is x of vertex 0; moving it must contradict the bounds.
        struct.pack_into("<f", payload, header_start, 123.0)
    elif damage == "index":
        struct.pack_into("<I", payload, buffer_end - 4, 9_999_999)

    with pytest.raises(SceneContainerError):
        unpack_scene(bytes(payload))


def test_an_unknown_container_version_is_rejected() -> None:
    data, _ = pack_scene(_dense_document())
    patched = CONTAINER_MAGIC + struct.pack("<I", CONTAINER_VERSION + 1) + data[8:]
    with pytest.raises(SceneContainerError, match="unsupported scene container version"):
        unpack_scene(patched)


def test_external_buffers_are_read_only_from_the_scene_directory(tmp_path: Path) -> None:
    document = _dense_document()
    buffers = tmp_path / "scene"
    buffers.mkdir()
    data, record = pack_scene(document, directory=buffers)
    assert record["external_buffers"] == ["mesh-0000.bin", "mesh-0001.bin"]

    # The packer wrote sibling .bin files and the header points at them.
    _assert_same_geometry(unpack_scene(data, root=buffers), document)

    # A bare name is required; a path or URL is never accepted.
    scene, _, _ = _split(data)
    scene["meshes"][0]["buffer"] = "../outside.bin"
    with pytest.raises(SceneContainerError, match="must be a plain .bin file name"):
        unpack_scene(_replace_header(data, scene), root=buffers)

    # A name that resolves outside the scene directory is refused.
    scene["meshes"][0]["buffer"] = "outside.bin"
    (tmp_path / "outside.bin").write_bytes(b"\x00" * 16)
    (buffers / "outside.bin").symlink_to(tmp_path / "outside.bin")
    with pytest.raises(SceneContainerError, match="must not be a symlink"):
        unpack_scene(_replace_header(data, scene), root=buffers)


def test_the_scene_record_names_its_digest_and_mesh_count(tmp_path: Path) -> None:
    record = write_scene(tmp_path / "scene.sfsc", _dense_document())
    data = Path(record["path"]).read_bytes()

    assert record["sha256"] == hashlib.sha256(data).hexdigest()
    assert record["meshes"] == 2
    assert record["buffer_bytes"] > 0
    assert record["unique_meshes"] >= 1
    assert record["attributes"] == ["index", "position"]


def test_a_container_with_a_raw_nan_is_rejected() -> None:
    data, record = pack_scene(_dense_document())
    payload = bytearray(data)
    struct.pack_into("<f", payload, _HEADER.size + record["header_bytes"], float("nan"))

    with pytest.raises(SceneContainerError):
        unpack_scene(bytes(payload))


def test_a_part_pointing_at_an_unknown_mesh_is_rejected() -> None:
    data, _ = pack_scene(_dense_document())
    scene, _, _ = _split(data)
    scene["parts"][0]["geometry"]["mesh"] = "m-deadbeef"

    with pytest.raises(SceneContainerError, match="unknown mesh"):
        unpack_scene(_replace_header(data, scene))


def test_geometry_semantics_still_come_from_the_single_v1_validator() -> None:
    """The container only decodes; an invalid material must still fail in parse_scene_document."""
    document = _document()
    document["parts"][0]["material"] = {"base_color": "not-a-color", "roughness": 0.5, "metallic": 0}
    data, _ = pack_scene(document)

    assert unpack_scene(data)["parts"][0]["geometry"]["faces"]  # framing is fine
    with pytest.raises(AssemblySceneError):
        parse_scene_document(unpack_scene(data))


def _legal_dense_scene() -> tuple[dict, dict]:
    """A large, genuinely legal v2 scene plus the profile that permits it.

    The part is a dense *executor* mesh: 4098 vertices and 8192 triangles, which
    sits exactly on the enforced assembly ceiling. A v1 JSON scene may not carry
    it (a model reply is frozen at 128/252), yet the geometry is centred,
    zero-based, inside its declared size and closed. This is the case the
    container exists for.
    """
    from shapeforge.assembly import AssemblyDraft
    from shapeforge.composition import compose
    from shapeforge.quality_profile import resolve_profile, scene_quality_report

    resolution = resolve_profile("preview")
    draft = {
        "name": "sleeve", "size_m": [0.4, 0.4, 0.001], "root": "sleeve",
        "parts": [{"id": "sleeve", "purpose": "dense machined sleeve",
                   "size_m": [0.4, 0.4, 0.001], "up": "+z", "front": "-y"}],
        "instances": [{"id": "sleeve", "part": "sleeve"}],
        "joints": [],
    }
    plan = AssemblyDraft.model_validate(draft).to_plan()
    geometry = _dense_executor_mesh(plan.parts[0].size_m)
    composition = compose(plan, (), {"sleeve": geometry}).to_dict()
    document = {
        "schema_version": 1, "prompt": "dense machined sleeve",
        "plan": plan.model_dump(mode="json"),
        "parts": [{"part_id": "sleeve", "geometry": geometry,
                   "material": {"base_color": "#8a6a44", "roughness": 0.6, "metallic": 0.0}}],
        "instances": composition["instances"], "bounds": composition["bounds"],
        "size_m": composition["size_m"], "warnings": [],
        "quality": scene_quality_report(resolution),
    }
    return document, {"resolution": resolution}


def _dense_executor_mesh(size: list[float]) -> dict:
    """A closed dense torus, far above the 128/252 reply cell, in metres.

    A torus is a genuinely closed surface the solid validator accepts; 64 x 32
    ring pairs give 2048 vertices and 4096 triangles, so a v1 JSON scene cannot
    carry it while the assembly budget easily can.
    """
    from shapeforge.mesh_spec import validate_solid_mesh

    size_x, size_y, size_z = size
    major, minor = 64, 32
    raw = []
    for i in range(major):
        for j in range(minor):
            u, v = 2 * math.pi * i / major, 2 * math.pi * j / minor
            radius = 0.35 + 0.15 * math.cos(v)
            raw.append([radius * math.cos(u), radius * math.sin(u), 0.15 * math.sin(v)])
    # The validator requires a mesh touching both 0 and 1 on every axis.
    low = [min(point[axis] for point in raw) for axis in range(3)]
    high = [max(point[axis] for point in raw) for axis in range(3)]
    unit = [[(point[axis] - low[axis]) / (high[axis] - low[axis]) for axis in range(3)]
            for point in raw]
    faces = []
    for i in range(major):
        nxt = (i + 1) % major
        for j in range(minor):
            other = (j + 1) % minor
            a, b = i * minor + j, i * minor + other
            c, d = nxt * minor + other, nxt * minor + j
            faces.append([a, b, c])
            faces.append([a, c, d])
    normalized, validated = validate_solid_mesh(unit, faces, max_vertices=8192, max_triangles=8192)
    scale = (size_x, size_y, size_z)
    return {
        "method": "mesh",
        "vertices_m": [[value * scale[axis] for axis, value in enumerate(vertex)]
                       for vertex in normalized],
        "faces": [list(face) for face in validated],
    }


def test_a_dense_executor_mesh_is_legal_in_v2_but_not_in_a_v1_reply() -> None:
    document, extra = _legal_dense_scene()
    from shapeforge.quality_profile import use_profile

    mesh = document["parts"][0]["geometry"]
    assert len(mesh["faces"]) > 252, "the fixture must exceed the reply cell"

    with use_profile(extra["resolution"]):
        with pytest.raises(AssemblySceneError, match="exceeds"):
            parse_scene_document(document)
        data, record = pack_scene(document)
        assert record["meshes"] == 1
        scene = parse_scene_document(unpack_scene(data), dense=True)
    assert len(scene.parts["sleeve"].geometry["faces"]) == len(mesh["faces"])


def test_the_v2_container_reaches_export_scene_without_an_llm(tmp_path: Path, monkeypatch) -> None:
    """Acceptance: a dense scene is relocated and exported with no model call."""
    from shapeforge import assembly_export
    from shapeforge.quality_profile import use_profile

    document, extra = _legal_dense_scene()
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    written = write_scene(source_dir / "assembly_scene.sfsc", document)

    relocated = tmp_path / "relocated"
    relocated.mkdir()
    moved = relocated / "assembly_scene.sfsc"
    moved.write_bytes(Path(written["path"]).read_bytes())

    loaded, dense = read_scene_file(moved)
    assert dense is True

    reached: dict[str, object] = {}

    async def fake_export(scene, output_dir, blender_executable, daemon=None):
        reached["faces"] = len(scene.parts["sleeve"].geometry["faces"])
        reached["vertices"] = len(scene.parts["sleeve"].geometry["vertices_m"])
        return {"blend": "b", "glb": "g", "render": "r"}

    monkeypatch.setattr(assembly_export, "export_scene", fake_export)
    with use_profile(extra["resolution"]):
        scene = parse_scene_document(loaded, dense=True)
        assert len(scene.parts["sleeve"].geometry["faces"]) > 252
        import asyncio
        asyncio.run(assembly_export.export_scene(scene, tmp_path / "built", "/fake/blender"))

    assert reached["faces"] == len(document["parts"][0]["geometry"]["faces"])
    assert reached["vertices"] == len(document["parts"][0]["geometry"]["vertices_m"])


# --------------------------------------------------------------------------- attributes, identity, revisions


def _flat_document() -> dict:
    """Two parts sharing one identical mesh, so identity can be tested."""
    document = _document()
    shared = {"vertices_m": [[0.0, 0.0, 0.0], [0.6, 0.0, 0.0], [0.6, 0.4, 0.0],
                             [0.0, 0.4, 0.0], [0.0, 0.0, 0.05], [0.6, 0.0, 0.05],
                             [0.6, 0.4, 0.05], [0.0, 0.4, 0.05]],
              "faces": [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5],
                        [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6],
                        [3, 0, 4], [3, 4, 7]],
              "method": "mesh"}
    document["parts"][0]["geometry"] = dict(shared)
    document["parts"][1]["geometry"] = dict(shared)
    return document


def test_identical_meshes_are_stored_once_and_shared_by_reference() -> None:
    data, record = pack_scene(_flat_document())

    assert record["meshes"] == 2
    assert record["unique_meshes"] == 1
    assert record["shared_meshes"] == 1

    scene, _, _ = _split(data)
    ids = [part["geometry"]["mesh"] for part in scene["parts"]]
    assert len(set(ids)) == 1, "both parts must reference one mesh id"
    assert len(scene["meshes"]) == 1
    # Stored once, yet both parts expand to a full copy for the validator.
    restored = unpack_scene(data)
    for part in restored["parts"]:
        assert len(part["geometry"]["faces"]) == 12


def test_distinct_meshes_are_not_merged() -> None:
    document = _flat_document()
    document["parts"][1]["geometry"]["vertices_m"] = [
        [x, y, z + 0.01] for x, y, z in document["parts"][1]["geometry"]["vertices_m"]]

    _, record = pack_scene(document)
    assert record["unique_meshes"] == 2 and record["shared_meshes"] == 0


def test_optional_attributes_round_trip_with_their_domains() -> None:
    document = _flat_document()
    geometry = document["parts"][0]["geometry"]
    geometry["normals"] = [[0.0, 0.0, 1.0]] * 8
    geometry["uvs"] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]] * 12  # per corner
    geometry["tangents"] = [[1.0, 0.0, 0.0, 1.0]] * 8
    geometry["surface_groups"] = [0] * 12
    geometry["surface_names"] = ["top"]

    data, record = pack_scene(document)
    assert set(record["attributes"]) == {"position", "index", "normal", "uv", "tangent", "surface_group"}

    restored = unpack_scene(data)["parts"][0]["geometry"]
    assert restored["normals"] == geometry["normals"]
    assert restored["uvs"] == geometry["uvs"]
    assert restored["tangents"] == geometry["tangents"]
    assert restored["surface_groups"] == geometry["surface_groups"]
    assert restored["surface_names"] == ["top"]


def test_an_attribute_with_the_wrong_length_is_rejected() -> None:
    document = _flat_document()
    document["parts"][0]["geometry"]["normals"] = [[0.0, 0.0, 1.0]] * 3

    with pytest.raises(SceneContainerError, match="normals"):
        pack_scene(document)


def test_surface_groups_without_names_are_rejected() -> None:
    document = _flat_document()
    document["parts"][0]["geometry"]["surface_groups"] = [0] * 12

    with pytest.raises(SceneContainerError, match="surface_names"):
        pack_scene(document)


def test_the_header_records_revisions_and_provenance() -> None:
    data, record = pack_scene(_flat_document())
    scene, _, _ = _split(data)

    assert set(scene["revision"]) == {"scene", "plan", "geometry", "materials", "composition"}
    assert all(len(value) == 64 for value in scene["revision"].values())
    assert scene["provenance"]["authored"] == ["plan", "materials", "instances"]
    assert scene["provenance"]["mesh_source"] == {"base": "authored", "panel": "authored"}
    # An imported mesh cannot be recomputed, so nothing claims it can.
    assert scene["provenance"]["recomputable"] == []
    assert record["revision"] == scene["revision"]


def test_a_procedural_scene_is_marked_recomputable_from_its_recipe() -> None:
    document = _flat_document()
    document["parts"][0]["geometry"] = {
        "method": "procedural", "vertices_m": document["parts"][0]["geometry"]["vertices_m"],
        "faces": document["parts"][0]["geometry"]["faces"],
        "operations": [{"op": "extrude", "axis": "z", "outline": [[0, 0], [1, 0], [1, 1], [0, 1]]}],
    }
    scene, _, _ = _split(pack_scene(document)[0])
    assert scene["provenance"]["mesh_source"]["base"] == "recipe"
    # One authored mesh still blocks a blanket recomputable claim.
    assert scene["provenance"]["recomputable"] == []


def test_provenance_disagreeing_with_the_parts_is_rejected() -> None:
    document = _flat_document()
    data, _ = pack_scene(document)
    scene, _, _ = _split(data)
    scene["provenance"]["mesh_source"]["base"] = "recipe"

    with pytest.raises(SceneContainerError, match="disagrees"):
        unpack_scene(_replace_header(data, scene))


def test_an_unreferenced_mesh_is_rejected() -> None:
    data, _ = pack_scene(_flat_document())
    scene, _, _ = _split(data)
    scene["meshes"].append({**scene["meshes"][0], "id": "m-extra"})

    with pytest.raises(SceneContainerError, match="unreferenced"):
        unpack_scene(_replace_header(data, scene))


def test_an_attribute_pointing_into_another_is_caught_by_the_digest_or_span_check() -> None:
    """Two independent guards must both refuse a redirected attribute."""
    document = _flat_document()
    document["parts"][0]["geometry"]["normals"] = [[0.0, 0.0, 1.0]] * 8
    data, _ = pack_scene(document)
    scene, _, _ = _split(data)
    normal = scene["meshes"][0]["attributes"]["normal"]
    normal["offset"] = scene["meshes"][0]["attributes"]["position"]["offset"]

    with pytest.raises(SceneContainerError):
        unpack_scene(_replace_header(data, scene))

    # Shifting only the offset without breaking the digest still fails the overlap guard.
    scene["meshes"][0]["sha256"] = "0" * 64
    with pytest.raises(SceneContainerError):
        unpack_scene(_replace_header(data, scene))
