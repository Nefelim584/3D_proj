"""F10: a recipe part is reproduced offline, never trusted from cached arrays.

The scene keeps the compiler's output beside the recipe that produced it. A
reader therefore recompiles the recipe with the declared part and compares:
the record is accepted only when it is exactly what the recipe builds, and a
recipe-only record is regenerated with no cached arrays at all. Legacy mesh and
procedural geometry keeps its previous contract, which the round-trip test
pins against an ordinary saved scene.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from shapeforge.assembly_acceptance import verify_assembly_acceptance
from shapeforge.assembly_export import AssemblySceneError, parse_scene_document
from shapeforge.assembly_scene_file import (
    SceneContainerError,
    pack_scene,
    read_scene_file,
    unpack_scene,
)
from shapeforge.geometry_recipe import build_recipe
from tests.test_assembly_acceptance import _report

_FIXTURE = Path(__file__).with_name("fixtures") / "assembly_a6_bed_scene.json"
_PART = "mattress"


def _scene() -> dict[str, Any]:
    return json.loads(_FIXTURE.read_text(encoding="utf-8"))


def _declared(document: dict[str, Any], part_id: str = _PART) -> dict[str, Any]:
    return next(part for part in document["plan"]["parts"] if part["id"] == part_id)


def _plate_recipe(width: float, depth: float, height: float) -> dict[str, Any]:
    """The documented wire form: one inline extrusion with no implicit fit."""
    return {
        "version": 2,
        "basis": "xyz",
        "transform": "identity",
        "operations": [{
            "id": "plate",
            "op": "extrude",
            "inputs": {},
            "params": {
                "axis": "z",
                "outline": [[0, 0], [width, 0], [width, depth], [0, depth]],
                "depth_m": height,
            },
            "result": "body",
        }],
        "output": "plate",
    }


def _recipe_for(document: dict[str, Any], part_id: str = _PART) -> dict[str, Any]:
    return _plate_recipe(*_declared(document, part_id)["size_m"])


def _compiled(document: dict[str, Any], part_id: str = _PART) -> dict[str, Any]:
    return build_recipe(_recipe_for(document, part_id), _declared(document, part_id))


def _with_geometry(document: dict[str, Any], geometry: dict[str, Any], part_id: str = _PART) -> dict[str, Any]:
    document = deepcopy(document)
    next(part for part in document["parts"] if part["part_id"] == part_id)["geometry"] = geometry
    return document


def test_a_legacy_scene_is_unchanged_by_the_recipe_reader() -> None:
    document = _scene()

    parsed = parse_scene_document(document)

    assert parsed.parts["frame_leg"].geometry == document["parts"][0]["geometry"]
    assert parsed.to_document()["parts"] == document["parts"]


def test_a_recipe_part_round_trips_with_the_mesh_its_recipe_builds() -> None:
    document = _with_geometry(_scene(), _compiled(_scene()))
    regenerated = _compiled(document)

    parsed = parse_scene_document(document)

    assert parsed.parts[_PART].geometry == regenerated
    assert set(parsed.parts[_PART].geometry) == {
        "method", "recipe", "vertices_m", "faces", "surfaces", "costs",
    }
    assert parsed.parts[_PART].geometry["method"] == "recipe"
    assert parsed.to_document()["parts"] == document["parts"]


def test_a_recipe_only_document_regenerates_without_cached_arrays() -> None:
    document = _scene()
    part = _declared(document)
    document = _with_geometry(document, {"method": "recipe", "recipe": _recipe_for(document)})

    parsed = parse_scene_document(document)

    regenerated = build_recipe(_recipe_for(document), part)
    assert parsed.parts[_PART].geometry == regenerated
    # Nothing in the saved entry could have supplied the mesh: only the recipe did.
    assert set(parse_scene_document(deepcopy(document)).parts[_PART].geometry) == {
        "method", "recipe", "vertices_m", "faces", "surfaces", "costs",
    }


def test_a_recipe_only_json_scene_on_disk_regenerates_offline(tmp_path: Path) -> None:
    document = _scene()
    document = _with_geometry(document, {"method": "recipe", "recipe": _recipe_for(document)})
    path = tmp_path / "assembly_scene.json"
    path.write_text(json.dumps(document), encoding="utf-8")

    restored, dense = read_scene_file(path)
    parsed = parse_scene_document(restored, dense=dense)

    assert dense is False
    assert parsed.parts[_PART].geometry == _compiled(document)


@pytest.mark.parametrize("key", ["vertices_m", "faces"])
def test_a_cached_mesh_that_differs_from_the_recipe_is_stale(key: str) -> None:
    document = _scene()
    geometry = deepcopy(_compiled(document))
    if key == "faces":
        geometry["faces"][0] = [0, 1, 2]
    else:
        geometry["vertices_m"][0][0] += 1e-4
    document = _with_geometry(document, geometry)

    with pytest.raises(AssemblySceneError, match="stale"):
        parse_scene_document(document)


def test_a_cached_vertex_that_only_the_dense_path_rounds_is_still_stale_in_json() -> None:
    document = _scene()
    geometry = deepcopy(_compiled(document))
    geometry["vertices_m"][1][0] += 1e-7
    document = _with_geometry(document, geometry)

    # A JSON scene writes the compiler's metres verbatim; the float32 tolerance
    # exists only because the container stores positions as float32.
    with pytest.raises(AssemblySceneError, match="stale"):
        parse_scene_document(document)


@pytest.mark.parametrize("key", ["surfaces", "costs"])
def test_cached_provenance_that_disagrees_with_the_recipe_is_stale(key: str) -> None:
    document = _scene()
    geometry = deepcopy(_compiled(document))
    geometry[key] = {**geometry[key], "invented": {"created_by": "plate"}}
    document = _with_geometry(document, geometry)

    with pytest.raises(AssemblySceneError, match="stale"):
        parse_scene_document(document)


@pytest.mark.parametrize(
    "vertex",
    [["0.0", 0.0, 0.0], [True, 0.0, 0.0], [0.0, 0.0], [0.0, 0.0, float("inf")]],
)
def test_cached_vertices_are_never_coerced(vertex: Any) -> None:
    document = _scene()
    geometry = deepcopy(_compiled(document))
    geometry["vertices_m"][0] = vertex
    document = _with_geometry(document, geometry)

    with pytest.raises(AssemblySceneError, match="stale"):
        parse_scene_document(document)


@pytest.mark.parametrize("drop", ["faces", "surfaces"])
def test_a_partial_cached_recipe_entry_is_rejected(drop: str) -> None:
    document = _scene()
    geometry = {key: value for key, value in _compiled(document).items() if key != drop}
    document = _with_geometry(document, geometry)

    with pytest.raises(AssemblySceneError, match="method and recipe"):
        parse_scene_document(document)


def test_an_extra_field_on_a_cached_recipe_entry_is_rejected() -> None:
    document = _scene()
    geometry = {**_compiled(document), "fit": {"mode": "per_axis"}}
    document = _with_geometry(document, geometry)

    with pytest.raises(AssemblySceneError, match="method and recipe"):
        parse_scene_document(document)


def test_a_recipe_for_a_different_part_size_is_rejected() -> None:
    document = _scene()
    # A legal graph, compiled against a size the saved scene does not declare.
    other = {**_declared(document), "size_m": [0.2, 0.1, 0.03]}
    geometry = build_recipe(_plate_recipe(0.2, 0.1, 0.03), other)
    document = _with_geometry(document, geometry)

    with pytest.raises(AssemblySceneError, match=f"recipe for part {_PART!r} is invalid"):
        parse_scene_document(document)


def test_a_recipe_that_no_longer_compiles_is_rejected() -> None:
    document = _scene()
    recipe = _recipe_for(document)
    recipe["operations"][0]["params"]["depth_m"] = -1
    document = _with_geometry(document, {"method": "recipe", "recipe": recipe})

    with pytest.raises(AssemblySceneError, match=f"recipe for part {_PART!r} is invalid"):
        parse_scene_document(document)


def test_a_container_marks_a_recipe_part_recomputable_and_round_trips_it() -> None:
    document = _with_geometry(_scene(), _compiled(_scene()))
    regenerated = _compiled(document)

    data, _ = pack_scene(document)
    restored = unpack_scene(data)
    parsed = parse_scene_document(restored, dense=True)

    geometry = parsed.parts[_PART].geometry
    assert geometry["faces"] == regenerated["faces"]
    assert geometry["surfaces"] == regenerated["surfaces"]
    assert geometry["costs"] == regenerated["costs"]
    for saved, built in zip(geometry["vertices_m"], regenerated["vertices_m"], strict=True):
        assert all(abs(a - b) <= 1e-6 for a, b in zip(saved, built, strict=True))


def test_the_container_tolerance_is_reachable_but_only_on_the_dense_path() -> None:
    document = _scene()
    part = "frame_top"  # 1.55 m is not exactly representable in float32
    document = _with_geometry(document, _compiled(document, part), part)
    regenerated = _compiled(document, part)

    restored = unpack_scene(pack_scene(document)[0])
    cached = next(entry for entry in restored["parts"] if entry["part_id"] == part)["geometry"]
    drift = max(
        abs(a - b)
        for saved, built in zip(cached["vertices_m"], regenerated["vertices_m"], strict=True)
        for a, b in zip(saved, built, strict=True)
    )
    # The container really did round those metres, so the test is not vacuous.
    assert 0.0 < drift <= 1e-6

    assert parse_scene_document(restored, dense=True).parts[part].geometry["faces"] == regenerated["faces"]
    with pytest.raises(AssemblySceneError, match="stale"):
        parse_scene_document(restored)


def test_the_container_provenance_agrees_that_a_recipe_part_is_recomputable() -> None:
    document = _with_geometry(_scene(), _compiled(_scene()))
    data, _ = pack_scene(document)
    header = json.loads(
        data[16:16 + int.from_bytes(data[8:12], "little")].decode("utf-8"),
    )

    assert header["provenance"]["mesh_source"][_PART] == "recipe"
    # Every part in this scene can be rebuilt, so the whole geometry section is
    # recomputable rather than authored.
    assert set(header["provenance"]["mesh_source"].values()) == {"recipe"}
    assert header["provenance"]["recomputable"] == ["geometry"]


def test_a_recipe_only_part_cannot_enter_the_dense_container() -> None:
    document = _scene()
    document = _with_geometry(document, {"method": "recipe", "recipe": _recipe_for(document)})

    with pytest.raises(SceneContainerError, match="recipe-only"):
        pack_scene(document)


def test_acceptance_accepts_recipe_construction() -> None:
    report = _report()
    recipe = _plate_recipe(0.2, 0.1, 0.03)
    report["part_geometries"][0]["geometry"] = {"method": "recipe", "recipe": recipe}
    report["geometry"]["base"]["method"] = "recipe"

    verdict = verify_assembly_acceptance(report)

    assert verdict["status"] == "ok", verdict
    assert verdict["failed"] == []


def test_acceptance_rejects_recipe_geometry_without_a_recipe() -> None:
    report = _report()
    report["part_geometries"][0]["geometry"] = {"method": "recipe"}

    verdict = verify_assembly_acceptance(report)

    assert verdict["failed"] == ["model_chosen_construction"]
    detail = next(check["detail"] for check in verdict["checks"]
                  if check["id"] == "model_chosen_construction")
    assert "no recipe object" in detail
