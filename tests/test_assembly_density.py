"""F03 acceptance: the profile changes real density, and a bake is paid before it runs."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

import shapeforge.cli as cli
from shapeforge.assembly_agent import _validate_geometry
from shapeforge.composition import JointPlacement
from shapeforge.part_operations import densify_operations, tessellation_provenance
from shapeforge.quality_profile import (
    HIGH_TARGET,
    PREVIEW,
    BudgetCaps,
    RunBudget,
    Tessellation,
    resolve_profile,
    use_profile,
)
from tests.test_assembly_compose import (
    MATERIALS,
    PLAN,
    FakeDaemon,
    FakeOrchestrator,
    _execution,
    _published_report,
    install,
)

ROUND = {
    "op": "revolve", "axis": "z", "segments": 8,
    "profile": [[1, 0], [1, 0.5], [1, 1]],
}
TEXTURE = {
    "pattern": {"op": "noise", "scale_m": [0.01, 0.01, 0.01]},
    "color": "#ffffff", "roughness": 0.5, "relief_m": 0.002,
}


def test_same_recipe_grows_density_with_the_profile_at_equal_metre_bounds() -> None:
    """The resolved profile must change the build, not just a helper's output."""
    part = {**PLAN["parts"][1], "size_m": [0.06, 0.06, 0.5]}
    payload = {"part": part["id"], "method": "procedural", "base": dict(ROUND)}
    built = {}
    for name in ("preview", "standard", "high"):
        # The same original recipe is handed to the real build path; nothing is
        # pre-densified here, so only ``use_profile`` can change the ring count.
        with use_profile(resolve_profile(name)):
            built[name] = _validate_geometry(dict(payload), part)

    faces = {name: len(solid["faces"]) for name, solid in built.items()}
    assert faces["preview"] < faces["standard"] < faces["high"]

    # Equal metre bounds: only density may differ between the profiles.
    for solid in built.values():
        assert abs(max(vertex[0] for vertex in solid["vertices_m"]) - 0.06) < 1e-9
        assert abs(max(vertex[2] for vertex in solid["vertices_m"]) - 0.5) < 1e-9
        assert len({vertex[2] for vertex in solid["vertices_m"]}) == 3

    # The policy's choice is persisted, and preview adds no provenance record.
    assert built["preview"]["operations"][0]["segments"] == ROUND["segments"]
    assert "tessellation" not in built["preview"]
    for name in ("standard", "high"):
        assert built[name]["tessellation"]["segments"] == built[name]["operations"][0]["segments"]
        assert built[name]["operations"][0]["segments"] > ROUND["segments"]


def test_preview_keeps_the_authored_ring_count_byte_for_byte() -> None:
    assert densify_operations([dict(ROUND)], (0.06, 0.06, 0.5), PREVIEW.tessellation) == [ROUND]


def test_a_tolerance_too_fine_for_the_size_is_recorded_instead_of_hidden() -> None:
    # 2 m across needs more rings than any allowed profile carries.
    dense = densify_operations([dict(ROUND)], (2.0, 2.0, 0.5), HIGH_TARGET.tessellation)
    provenance = tessellation_provenance(dense, (2.0, 2.0, 0.5), HIGH_TARGET.tessellation)
    assert dense[0]["segments"] == max(HIGH_TARGET.tessellation.segments)
    assert provenance is not None and provenance["shortfall"] is True
    assert provenance["chord_error_m"] > provenance["target_chord_error_m"]


def test_an_inactive_policy_never_changes_the_recipe() -> None:
    plain = Tessellation(chord_error_m=0.001, min_segments=8)
    assert densify_operations([dict(ROUND)], (0.6, 0.6, 0.5), plain) == [ROUND]


class _TinyTexels(RunBudget):
    def __init__(self) -> None:
        super().__init__(BudgetCaps(texels=1))


def _textured_execution() -> Any:
    execution = _execution()
    execution.artifacts["s1_material_panel"]["material"] = {**MATERIALS["panel"], "texture": TEXTURE}
    return execution


def test_a_textured_scene_skipped_before_blender_pays_no_texels(tmp_path, monkeypatch) -> None:
    """--no-blender never allocates a map, so a tiny cap must not fail it."""
    daemon = FakeDaemon()
    install(monkeypatch, FakeOrchestrator(_textured_execution(), daemon))
    monkeypatch.setattr(cli, "RunBudget", lambda caps: _TinyTexels())

    assert cli.main(["assembly-compose", "plaque", "-o", str(tmp_path / "o"), "--no-blender"]) == 0
    report = _published_report(tmp_path / "o", "diagnostics")
    assert report["export"] == {"status": "skipped", "reason": "--no-blender"}
    assert report["budget"]["used"]["texels"] == 0
    assert report["budget"]["reserved"]["texels"] == 0
    assert report["outputs"]["scene"] is not None


def test_unaffordable_texels_stop_before_any_export_or_bake(tmp_path, monkeypatch) -> None:
    """On a path that would export, the cap is checked before Blender is reached."""
    daemon = FakeDaemon()
    install(monkeypatch, FakeOrchestrator(_textured_execution(), daemon))
    monkeypatch.setattr(cli, "RunBudget", lambda caps: _TinyTexels())
    monkeypatch.setattr(cli, "find_blender", lambda: "/fake/blender")

    assert cli.main(["assembly-compose", "plaque", "-o", str(tmp_path / "o")]) == 1
    report = _published_report(tmp_path / "o", "diagnostics")
    assert report["budget_exceeded"]["resource"] == "texels"
    assert report["export"] == {"status": "skipped", "reason": "budget exceeded"}
    assert report["status"] == "failed"
    assert report["failed_step"] == "Assembly export"
    # The scene is parseable but no Blender work was attempted.
    assert report["outputs"]["render"] is None and report["outputs"]["glb"] is None
    assert report["budget"]["used"]["texels"] == 0
    assert report["budget"]["reserved"]["texels"] == 0
    assert daemon.calls == []


def test_loft_recipe_keeps_the_densified_ring_count_in_the_saved_artifact() -> None:
    part = {**PLAN["parts"][1], "size_m": [0.06, 0.06, 0.5]}
    from shapeforge.quality_profile import resolve_profile, use_profile

    base = {"op": "loft", "axis": "z", "segments": 8, "power": 2,
            "sections": [[0, 1, 1], [1, 0.6, 0.6]]}
    with use_profile(resolve_profile("standard")) as active:
        dense = densify_operations([dict(base)], part["size_m"], active.tessellation)
        solid = _validate_geometry({"part": part["id"], "method": "procedural", "base": dict(base)}, part)
    assert dense[0]["segments"] > base["segments"]
    # The artifact must describe the mesh beside it, not the pre-policy recipe.
    assert solid["operations"][0]["segments"] == dense[0]["segments"]
    assert solid["tessellation"]["segments"] == dense[0]["segments"]


@pytest.mark.parametrize("op", ["revolve", "loft"])
def test_densified_recipe_round_trips_through_the_scene_document(op) -> None:
    """A saved artifact must rebuild to the mesh it describes, for both op types."""
    from shapeforge.assembly import AssemblyDraft
    from shapeforge.assembly_export import parse_scene_document
    from shapeforge.composition import compose
    from shapeforge.quality_profile import resolve_profile, scene_quality_report, use_profile

    base = (
        {"op": "revolve", "axis": "z", "segments": 8,
         "profile": [[1, 0], [1, 0.5], [1, 1]]}
        if op == "revolve" else
        {"op": "loft", "axis": "z", "segments": 8, "power": 2,
         "sections": [[0, 1, 1], [1, 0.7, 0.7]]}
    )
    draft = {
        "name": "round", "size_m": [0.06, 0.06, 0.5], "root": "part_1",
        "parts": [{"id": "part_1", "purpose": "round handle", "size_m": [0.06, 0.06, 0.5],
                   "up": "+z", "front": "-y"}],
        "instances": [{"id": "part_1", "part": "part_1"}],
        "joints": [],
    }
    part = AssemblyDraft.model_validate(draft).to_plan().parts[0].model_dump(mode="json")
    resolution = resolve_profile("standard")
    with use_profile(resolution):
        solid = _validate_geometry({"part": "part_1", "method": "procedural", "base": dict(base)}, part)
    assert solid["operations"][0]["segments"] > base["segments"], "the policy must densify this op"
    assert solid["tessellation"]["segments"] == solid["operations"][0]["segments"]

    plan = AssemblyDraft.model_validate(draft).to_plan()
    composition = compose(plan, (), {"part_1": solid}).to_dict()
    document = {
        "schema_version": 1, "prompt": "round", "plan": plan.model_dump(mode="json"),
        "parts": [{"part_id": "part_1", "geometry": solid, "material": MATERIALS["panel"]}],
        "instances": composition["instances"], "bounds": composition["bounds"],
        "size_m": composition["size_m"], "warnings": [],
        "quality": scene_quality_report(resolution),
    }
    rebuilt = parse_scene_document(document)
    stored = rebuilt.parts["part_1"].geometry
    assert stored["operations"][0]["segments"] == solid["operations"][0]["segments"]
    assert stored["faces"] == solid["faces"]
    assert stored["vertices_m"] == solid["vertices_m"]


def test_a_real_bake_consumes_its_reserved_texels(tmp_path, monkeypatch) -> None:
    """The charge must follow the bake, not the mere existence of a scene."""
    from shapeforge.assembly import AssemblyDraft
    from shapeforge.assembly_export import parse_scene_document
    from shapeforge.composition import compose
    from shapeforge.quality_profile import scene_quality_report
    from tests.test_assembly_compose import DRAFT, _box

    resolution = resolve_profile("preview")
    plan = AssemblyDraft.model_validate(DRAFT).to_plan()
    meshes = {part.id: _box(part.size_m) for part in plan.parts}
    composition = compose(plan, (JointPlacement("panel", 0),), meshes).to_dict()
    materials = {**MATERIALS, "panel": {**MATERIALS["panel"], "texture": TEXTURE}}
    document = {
        "schema_version": 1, "prompt": "plaque", "plan": plan.model_dump(mode="json"),
        "parts": [{"part_id": key, "geometry": meshes[key], "material": materials[key]} for key in meshes],
        "instances": composition["instances"], "bounds": composition["bounds"],
        "size_m": composition["size_m"], "warnings": [],
        "quality": scene_quality_report(resolution),
    }
    scene = parse_scene_document(document)

    budget = RunBudget(BudgetCaps(texels=10_000_000))
    args = SimpleNamespace(no_blender=False, budget=budget, blender="/fake/blender")
    report = {
        "prompt": "plaque", "plan": plan.model_dump(mode="json"),
        "part_geometries": [{"part_id": key, "geometry": meshes[key]} for key in meshes],
        "part_materials": [{"part_id": key, "material": materials[key]} for key in meshes],
        "composition": {"composition": composition}, "quality": scene_quality_report(resolution),
        "outputs": {}, "export": {}, "status": "ok",
    }

    daemon = FakeDaemon()
    monkeypatch.setattr(cli, "export_scene", _fake_export(len(scene.parts)))
    async def run():
        return await cli._export_assembly_composition(
            args, report, tmp_path, SimpleNamespace(daemon_client=daemon))
    asyncio.run(run())

    baked = sum(1 for item in report["part_materials"] if item["material"].get("texture"))
    assert baked == 1
    assert budget.snapshot().used["texels"] == resolution.effective.bake.texels()
    assert budget.snapshot().reserved["texels"] == 0


def _fake_export(_parts: int):
    async def export(scene, output_dir, blender, daemon=None):
        return {"render": "r.png", "blend": "b.blend", "glb": "g.glb", "blender_version": "5.2",
                "isolation": {"mode": "assembly"}, "exported_glb": {"texels": 1},
                "camera": {"location": [1, 1, 1], "rotation": [0, 0, 0], "focal_length": 50}}
    return export


def test_missing_blender_keeps_the_scene_but_pays_no_texels(tmp_path, monkeypatch) -> None:
    """The scene is written, but no map is baked, so the cap must not be charged."""
    daemon = FakeDaemon()
    install(monkeypatch, FakeOrchestrator(_textured_execution(), daemon))

    def _missing():
        raise SystemExit("Blender was not found")

    monkeypatch.setattr(cli, "find_blender", _missing)
    assert cli.main(["assembly-compose", "plaque", "-o", str(tmp_path / "o")]) == 0
    report = _published_report(tmp_path / "o", "diagnostics")
    assert report["export"] == {"status": "skipped", "reason": "Blender not found"}
    assert report["budget"]["used"]["texels"] == 0
    assert report["budget"]["reserved"]["texels"] == 0
    assert report["outputs"]["scene"] is not None
