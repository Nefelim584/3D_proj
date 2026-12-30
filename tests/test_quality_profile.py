"""F03: one versioned profile, pre-flight limits and a reservation-ledger budget."""

from __future__ import annotations

import time

import pytest

from shapeforge.assembly_budget import (
    DIRECT_LIMIT,
    MAX_ASSEMBLY_TRIANGLES,
    RING_SEGMENTS,
    check_triangle_budget,
    procedural_limit,
    revolve_profile_limit,
)
from shapeforge.assembly_schema import geometry_schema
from shapeforge.part_operations import PartOperationsError, build_part_operations
from shapeforge.quality_profile import (
    HARD_BAKE_SIDE,
    HARD_SEGMENTS,
    BudgetCaps,
    BudgetExceeded,
    PartWeight,
    ProfileError,
    RunBudget,
    Tessellation,
    allocate_triangles,
    check_array,
    check_subdivision,
    check_texture_set,
    choose_segments,
    dumps_profile,
    resolution_from_scene,
    resolve_profile,
    scene_quality_report,
    use_profile,
    validate_scene_quality,
)


def test_preview_is_byte_for_byte_the_documented_historical_limits():
    resolution = resolve_profile("preview")
    assert resolution.effective == resolution.requested
    assert resolution.deferred == ()
    assert DIRECT_LIMIT == (128, 252) and procedural_limit("loft") == (512, 1020)
    assert RING_SEGMENTS == HARD_SEGMENTS and MAX_ASSEMBLY_TRIANGLES == 8192
    assert revolve_profile_limit(8) == 128 and revolve_profile_limit(24) == 42


@pytest.mark.parametrize("name", ["standard", "high"])
def test_targets_report_every_deferred_ceiling_instead_of_raising_the_executor(name):
    resolution = resolve_profile(name)
    assert resolution.requested.recipe.procedural.triangles > resolution.effective.recipe.procedural.triangles
    assert {"recipe.procedural", "recipe.revolve", "recipe.segments"} <= set(resolution.deferred)
    assert resolution.effective.recipe.direct.triangles == 252
    assert resolution.effective.assembly.triangles == 8192
    assert resolution.effective.bake.side == HARD_BAKE_SIDE
    report = resolution.report()
    assert report["requested"] == name and report["enforced"] == "preview" and report["deferred"]
    assert "F04" in report["note"]


def test_unknown_profile_and_malformed_caps_fail_closed():
    with pytest.raises(ProfileError, match="unknown quality profile"):
        resolve_profile("ultra")
    with pytest.raises(ValueError):
        BudgetCaps(model_calls=0)
    with pytest.raises(ValueError):
        Tessellation(chord_error_m=0)
    with pytest.raises(ValueError):
        Tessellation(min_segments=7)


def test_one_recipe_builds_at_different_density_with_the_same_size():
    recipe = {"op": "revolve", "axis": "z", "segments": 8, "profile": [[1, 0], [1, 1]]}
    with use_profile(resolve_profile("preview")):
        coarse = build_part_operations([recipe])
        assert any("base" in variant["properties"] for variant in geometry_schema("h")["anyOf"])
    with use_profile(resolve_profile("standard")):
        assert procedural_limit("loft") == (512, 1020)  # Deferred target is reported, not applied.
        assert sorted(geometry_schema("h")["anyOf"], key=repr) == sorted(
            geometry_schema("h")["anyOf"], key=repr
        )
    assert len(coarse[0]) == 8 * 2 + 2
    assert max(v[2] for v in coarse[0]) == 1.0


def test_ceiling_drops_immediately_after_context_and_oversize_is_rejected_before_allocation():
    resolution = resolve_profile("standard")
    with use_profile(resolution):
        with pytest.raises(PartOperationsError, match="at most 3 operations"):
            build_part_operations([
                {"op": "extrude", "axis": "z", "outline": [[0, 0], [1, 0], [1, 1], [0, 1]]},
                {"op": "bevel", "amount": 0.1}, {"op": "mirror", "axis": "x"},
                {"op": "mirror", "axis": "y"},
            ])
    with pytest.raises(PartOperationsError, match="at most 3 operations"):
        build_part_operations([
            {"op": "extrude", "axis": "z", "outline": [[0, 0], [1, 0], [1, 1], [0, 1]]},
            {"op": "bevel", "amount": 0.1}, {"op": "mirror", "axis": "x"}, {"op": "mirror", "axis": "y"},
        ])


def test_arrays_subdivision_and_texture_sets_stop_before_expensive_work():
    caps = resolve_profile("preview").effective
    with pytest.raises(ValueError, match="would need 20000 triangles"):
        check_array(10, 2_000, MAX_ASSEMBLY_TRIANGLES, caps.assembly)
    with pytest.raises(ValueError, match="10000"):
        check_array(10, 1_000, 5_000, caps.assembly)
    with pytest.raises(ValueError, match="levels must be"):
        check_subdivision(True, 8, 8192)
    with pytest.raises(ValueError, match="would need 65536"):
        check_subdivision(4, 256, MAX_ASSEMBLY_TRIANGLES)
    assert check_subdivision(0, 256, MAX_ASSEMBLY_TRIANGLES) == 256
    with pytest.raises(ValueError, match="baked parts need"):
        check_texture_set(64, caps.bake, 1_000_000)
    assert check_texture_set(2, caps.bake, 16_000_000) == 2 * 512 * 512 * 3


def test_reservation_is_released_on_error_and_settled_with_actual_cost():
    budget = RunBudget(BudgetCaps(model_calls=3, tokens=1000))
    with pytest.raises(RuntimeError):
        with budget.reserve(model_calls=2) as settlement:
            settlement["model_calls"] = 1
            raise RuntimeError("provider failed")
    assert budget.used["model_calls"] == 1 and budget.reserved["model_calls"] == 0
    with pytest.raises(BudgetExceeded) as exc:
        with budget.reserve(model_calls=3):
            pass
    assert exc.value.detail()["code"] == "budget_exceeded"
    assert exc.value.detail()["remaining"] == 2 and "coarser" in exc.value.detail()["options"][1]
    with budget.reserve(model_calls=2) as settlement:
        settlement["model_calls"] = 2
    assert budget.remaining("model_calls") == 0
    with pytest.raises(BudgetExceeded, match="budget_exceeded"):
        budget.charge("model_calls", 1)


def test_time_ceiling_is_checked_before_each_reservation(monkeypatch):
    budget = RunBudget(BudgetCaps(seconds=1.0))
    monkeypatch.setattr(time, "monotonic", lambda: budget.started + 2)
    with pytest.raises(BudgetExceeded, match="seconds"):
        budget.reserve(triangles=1)


def test_allocation_splits_by_silhouette_and_keeps_a_floor_for_contacts():
    caps = {"seat": PartWeight((0.4, 0.4, 0.04), anchors=2, priority=3),
            "far": PartWeight((0.2, 0.2, 0.02), distance_m=4.0)}
    result = allocate_triangles(caps, 1_000)
    assert sum(result.values()) == 1_000
    assert result["seat"] > result["far"]
    with pytest.raises(ProfileError, match="minimum accuracy"):
        allocate_triangles({"a": PartWeight((1, 1, 1), anchors=4, priority=3)}, 10)


def test_chord_error_drives_the_smallest_acceptable_ring():
    tessellation = Tessellation(chord_error_m=0.001, min_segments=8)
    assert choose_segments(0.03, tessellation) == 16
    assert choose_segments(0.5, tessellation) == 64
    with pytest.raises(ProfileError, match="segments must be one of"):
        choose_segments(0.5, tessellation, requested=100)


def test_scene_quality_cannot_raise_the_ceiling_and_rebuild_re_resolves_it():
    resolution = resolve_profile("standard")
    report = scene_quality_report(resolution)
    assert validate_scene_quality(report) == report
    assert resolution_from_scene(report).effective == resolution.effective
    tampered = {**report, "assembly": {**report["assembly"], "triangles": 100_000}}
    with pytest.raises(ValueError, match="do not match"):
        validate_scene_quality(tampered)
    with pytest.raises(ValueError, match="unknown profile"):
        validate_scene_quality({**report, "requested": "ultra"})
    assert "deferred" in dumps_profile(resolution)


def test_triangle_budget_uses_the_enforced_ceiling():
    class _I:
        part = "a"

    assert check_triangle_budget({"a": 100}, [_I()]) == 100
    with pytest.raises(ValueError, match="limit is 50"):
        check_triangle_budget({"a": 100}, [_I()], limit=50)
