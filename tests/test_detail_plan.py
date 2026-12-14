"""F17: details are planned per region, ordered, proven and recorded."""

from dataclasses import dataclass

import pytest

from shapeforge.detail_plan import (
    DetailLedger,
    DetailPlan,
    FeatureRegion,
    apply_plan,
    conflicts,
    effect_measured,
    intact,
    order_plans,
    plan_details,
)


def plan(identifier, *, surface="wall:outer", priority="requested", method="inset",
         impact="mesh_edit", origin=(0., 0., 0.), radius=.01, size=.002, keepout=0.,
         count=1, depends=(), effect="detail_depth"):
    return DetailPlan(
        id=identifier, purpose=f"apply {identifier}", method=method, priority=priority,
        impact=impact, effect=effect, count=count, depends_on=list(depends), size_m=size,
        region=FeatureRegion(surface=surface, origin_m=list(origin), tool_radius_m=radius,
                             keepout_m=keepout),
    )


def test_requested_comes_first_then_necessary_then_optional():
    plans = [plan("decor", priority="optional", method="tag", impact="color"),
             plan("rim", priority="necessary", method="edge_bevel"),
             plan("slot", priority="requested", method="extrude_faces")]
    assert [p.id for p in order_plans(plans)] == ["slot", "rim", "decor"]


def test_dependency_run_order_overrides_priority_and_cycles_are_refused():
    plans = [plan("rim", priority="requested", method="edge_bevel", depends=("slot",)),
             plan("slot", priority="optional", method="extrude_faces")]
    assert [p.id for p in order_plans(plans)] == ["slot", "rim"]
    with pytest.raises(ValueError, match="cyclic"):
        order_plans([plan("a", depends=("b",)), plan("b", depends=("a",))])
    with pytest.raises(ValueError, match="unknown plan"):
        order_plans([plan("a", depends=("ghost",))])


def test_two_independent_details_may_not_claim_one_patch():
    overlap = conflicts([plan("a", origin=(0, 0, 0)), plan("b", origin=(0.005, 0, 0))])
    assert [(c.a, c.b) for c in overlap] == [("a", "b")]
    assert "keep-out" in overlap[0].reason
    assert conflicts([plan("a", origin=(0, 0, 0)), plan("b", origin=(0.2, 0, 0))]) == []
    # A declared dependency subordinates one to the other: no conflict.
    assert conflicts([plan("a", origin=(0, 0, 0)),
                      plan("b", origin=(0.005, 0, 0), depends=("a",))]) == []


def test_empty_plan_is_legal_for_a_minimal_object():
    ledger = plan_details([], {"wall:outer"})
    assert ledger.report()["planned"] == 0 and ledger.geometry == []


def test_micro_relief_and_colour_go_to_the_map_pass_not_geometry():
    ledger = plan_details([plan("grain", method="tag", impact="micro"),
                           plan("tint", method="tag", impact="color"),
                           plan("slot", method="extrude_faces")], {"wall:outer"})
    assert not ledger.geometry and "slot" in ledger.planned
    assert set(ledger.deferred) == {"grain", "tint"}
    assert ledger.report()["duplicated"] == []


def test_optional_silhouette_is_rejected_without_claiming_unbuilt_geometry():
    ledger = plan_details([plan("bump", priority="optional", impact="silhouette"),
                           plan("groove", impact="silhouette")], {"wall:outer"})
    assert ledger.geometry == [] and set(ledger.skipped) == {"bump"}


def test_missing_surface_and_narrow_contact_are_reported_not_silently_built():
    ledger = plan_details([plan("ghost", surface="cap:top")], {"wall:outer"})
    assert "does not exist" in ledger.skipped["ghost"]
    # 8 mm detail with a 40 mm keep-out cannot clear a 45 mm contact band.
    ledger = plan_details([plan("rim", keepout=.040, size=.008)], {"wall:outer"},
                          {"wall:outer": .045})
    assert "less than" in ledger.skipped["rim"]
    ok = plan_details([plan("rim", keepout=.004, size=.008)], {"wall:outer"}, {"wall:outer": .045})
    assert not ok.skipped and not ok.geometry


def test_feature_region_requires_the_whole_tool_inside_the_bounds():
    region = FeatureRegion(surface="cap:end", origin_m=[.05, .05, .05], tool_radius_m=.01,
                           bounds_m=[[0., 0., 0.], [.1, .1, .1]])
    assert region.contains((.05, .05, .05))
    assert not region.contains((.002, .05, .05))  # centre inside, tool would poke out
    with pytest.raises(ValueError, match="low < high"):
        FeatureRegion(surface="s", tool_radius_m=.01, bounds_m=[[.1, 0, 0], [0, .1, .1]])


def test_effect_must_be_measurable_and_a_pattern_counts_elements():
    before = {"detail_depth": 0.0, "surface_area": .24}
    assert effect_measured(before, {"detail_depth": .002}, plan("a", size=.002))[0]
    assert not effect_measured(before, {"detail_depth": .0001}, plan("a", size=.002))[0]
    counted = plan("studs", impact="pattern", count=12, effect="detail_count")
    assert effect_measured({}, {"detail_count": 12}, counted)[0]
    assert not effect_measured({}, {"detail_count": 11}, counted)[0]
    assert not effect_measured({}, {}, plan("a"))[0]


def test_patch_must_not_break_other_named_regions():
    before = {"opening_area": .012, "seat_height": .05, "cap_area": .24}
    assert intact(before, {"opening_area": .012, "seat_height": .05, "cap_area": .24}, .001) == []
    assert "opening_area disappeared" in " ".join(
        intact(before, {"seat_height": .05, "cap_area": .24}, .001))
    moved = intact(before, {"opening_area": .012, "seat_height": .06, "cap_area": .24}, .001)
    assert any("seat_height moved" in item for item in moved)


def test_ledger_flags_a_relief_planned_in_both_geometry_and_maps():
    ledger = DetailLedger(planned=["grain"], geometry=["grain"], deferred={"grain": "maps"})
    assert ledger.report()["duplicated"] == ["grain"]


@pytest.mark.parametrize(("method", "impact", "ok"), [
    ("tag", "micro", True), ("tag", "color", True), ("tag", "mesh_edit", False),
    ("inset", "micro", False), ("inset", "mesh_edit", True),
])
def test_method_and_impact_must_agree(method, impact, ok):
    def build():
        return DetailPlan(id="x", purpose="p", method=method, priority="requested", impact=impact,
                          effect="detail_depth", size_m=.002,
                          region=FeatureRegion(surface="s", tool_radius_m=.01))

    if ok:
        assert build().method == method
    else:
        with pytest.raises(ValueError):
            build()


@dataclass(frozen=True)
class _Part:
    metrics: dict


def _executor(delta, *, drop=(), raise_on=None):
    def run(part, detail):
        if raise_on == detail.id:
            raise ValueError("inset is limited by the surface")
        updated = {key: value for key, value in part.metrics.items() if key not in drop}
        updated[detail.effect] = updated.get(detail.effect, 0.0) + delta
        return _Part(updated)

    return run


def test_ledger_only_claims_what_the_executor_actually_applied():
    base = _Part({"detail_depth": 0.0, "opening_area": .012})
    applied, ledger = apply_plan(base, [plan("groove", size=.002)], _executor(.002))
    assert ledger.geometry == ["groove"] and ledger.skipped == {}
    assert applied.metrics["detail_depth"] == pytest.approx(.002)


def test_rejected_patch_is_reported_skipped_and_the_part_is_untouched():
    base = _Part({"detail_depth": 0.0, "opening_area": .012})
    result, ledger = apply_plan(base, [plan("groove")], _executor(.002, raise_on="groove"))
    assert ledger.geometry == [] and "inset is limited" in ledger.skipped["groove"]
    assert result == base


def test_patch_that_does_not_change_the_measurement_is_not_reported_as_built():
    base = _Part({"detail_depth": 0.0})
    _, ledger = apply_plan(base, [plan("groove", size=.002)], _executor(0.0))
    assert ledger.geometry == [] and "changed by 0" in ledger.skipped["groove"]


def test_patch_that_breaks_another_region_rolls_back_only_itself():
    base = _Part({"detail_depth": 0.0, "opening_area": .012})
    _, ledger = apply_plan(base, [plan("groove")], _executor(.002, drop=("opening_area",)))
    assert ledger.geometry == [] and "opening_area disappeared" in ledger.skipped["groove"]


def test_one_failed_optional_patch_does_not_stop_the_next_required_one():
    base = _Part({"detail_depth": 0.0, "detail_count": 0})
    plans = [plan("bad", priority="optional", effect="detail_count"),
             plan("good", effect="detail_count")]
    calls = []

    def run(part, detail):
        calls.append(detail.id)
        if detail.id == "bad":
            raise ValueError("no room")
        return _Part({**part.metrics, "detail_count": 1})

    _, ledger = apply_plan(base, plans, run)
    # Requested runs before optional; the failed optional patch does not stop it.
    assert calls == ["good", "bad"]
    assert ledger.geometry == ["good"]
    assert "no room" in ledger.skipped["bad"]


def test_a_failing_patch_cannot_corrupt_the_state_the_next_patch_sees():
    base = _Part({"detail_depth": 0.0, "opening_area": .012})
    seen: list[float] = []

    def careless(part, detail):
        if detail.id == "first":
            part.metrics["opening_area"] = 0.0  # writes in place, then fails
            raise ValueError("no room")
        seen.append(part.metrics["opening_area"])
        return _Part({**part.metrics, "detail_depth": detail.size_m})

    plans = [plan("first", priority="requested"), plan("second", size=.002)]
    _, ledger = apply_plan(base, plans, careless)
    assert base.metrics["opening_area"] == .012           # accepted mesh untouched
    assert seen == [.012]                                  # next patch saw clean state
    assert ledger.geometry == ["second"] and "no room" in ledger.skipped["first"]


def test_failed_required_feature_is_recorded_apart_from_optional_decor():
    base = _Part({"detail_depth": 0.0, "detail_count": 0})

    def run(part, detail):
        raise ValueError("no room on the surface")

    required = plan("groove", priority="necessary", effect="detail_depth")
    _, ledger = apply_plan(base, [required, plan("trim", priority="optional")], run)
    assert set(ledger.required_failed) == {"groove"}
    assert set(ledger.skipped) == {"groove", "trim"}
    assert ledger.report()["required_failed"] == {"groove": "ValueError: no room on the surface"}


def test_a_patch_that_trips_the_primary_lock_is_rolled_back():
    base = _Part({"detail_depth": 0.0, "opening_area": .012})
    _, ledger = apply_plan(base, [plan("groove")], _executor(.002),
                           lock_check=lambda candidate: "opening area changed")
    assert ledger.geometry == [] and "primary lock" in ledger.skipped["groove"]


def test_nothing_applied_returns_the_accepted_mesh_unchanged():
    base = _Part({"detail_depth": 0.0})
    result, ledger = apply_plan(base, [plan("groove")], _executor(0.0))
    assert result == base and ledger.geometry == []
