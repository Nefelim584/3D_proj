"""F17: details are planned per region, ordered, proven and recorded."""

import pytest

from shapeforge.detail_plan import (
    DetailLedger,
    DetailPlan,
    FeatureRegion,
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
    assert ledger.geometry == ["slot"]
    assert set(ledger.deferred) == {"grain", "tint"}
    assert ledger.report()["duplicated"] == []


def test_optional_silhouette_change_is_deferred_but_requested_is_built():
    ledger = plan_details([plan("bump", priority="optional", impact="silhouette"),
                           plan("groove", impact="silhouette")], {"wall:outer"})
    assert ledger.geometry == ["groove"] and "bump" in ledger.deferred


def test_missing_surface_and_narrow_contact_are_reported_not_silently_built():
    ledger = plan_details([plan("ghost", surface="cap:top")], {"wall:outer"})
    assert "does not exist" in ledger.skipped["ghost"]
    # 8 mm detail with a 40 mm keep-out cannot clear a 45 mm contact band.
    ledger = plan_details([plan("rim", keepout=.040, size=.008)], {"wall:outer"},
                          {"wall:outer": .045})
    assert "less than" in ledger.skipped["rim"]
    ok = plan_details([plan("rim", keepout=.004, size=.008)], {"wall:outer"}, {"wall:outer": .045})
    assert ok.geometry == ["rim"]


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
