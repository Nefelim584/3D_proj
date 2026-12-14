"""F02: typed design inputs cannot turn estimates or preferences into evidence."""

from __future__ import annotations

import pytest

from shapeforge.assembly_brief import build_design_brief
from shapeforge.units import default_unit


@pytest.mark.parametrize("value", ["400 mm", "40 cm", "0.4 m", "400 мм", "40 см", "0,4 м"])
def test_equivalent_lengths_keep_their_source_in_both_channels(value):
    with default_unit("cm"):
        brief = build_design_brief(f"Панель, общая ширина {value}.", {
            "schema_version": 1, "view_distance_m": "1 м 20 см",
            "constraints": [{"id": "width", "kind": "exact", "axis": "x", "meters": value}],
        })
    assert brief.language == "ru"
    assert brief.project.view_distance_m == pytest.approx(1.2)
    project, prompt = brief.constraints
    assert project.model_dump(exclude={"id"}) == prompt.model_dump(exclude={"id"}) == {
        "kind": "exact", "meters": 0.4, "axis": "x", "part": None, "tolerance_m": 0,
    }
    assert brief.provenance["constraints.0.meters"].original == value
    assert value in brief.provenance["constraints.1.meters"].original
    assert brief.provenance["constraints.0.meters"].source == "unit_parse"
    assert brief.planner_prompt().startswith(brief.prompt)


def test_english_and_russian_triples_normalize_in_the_same_axis_order():
    a = build_design_brief("Box, overall dimensions 400 x 250 x 30 mm")
    b = build_design_brief("Коробка, габариты 40 × 25 × 3 см")
    assert a.constraints == b.constraints
    assert [(item.axis, item.meters) for item in a.constraints] == [("x", .4), ("y", .25), ("z", .03)]


@pytest.mark.parametrize("prompt", [
    "Панель, примерно общая ширина 20 см", "Примерно 3 детали, слегка выгнутая поверхность",
    "A bench, about 40 cm wide overall", "overall width 20 cm or overall width 40 cm", "four legs or six legs",
])
def test_no_invented_tolerance_or_choice_for_uncertain_requests(prompt):
    brief = build_design_brief(prompt)
    assert brief.planner_prompt() == prompt
    assert not [item for item in brief.constraints if item.kind != "preference"]


@pytest.mark.parametrize(("prompt", "problem"), [
    ("A bench overall width 1.2 m wide and overall width 1.4 m.", "assembly.x"),
    ("Общая ширина 1 м, общая ширина 120 см", "assembly.x"),
    ("Табурет, 4 ножки, 3 ножки", "ножки"), ("four legs, six legs", "legs"),
    ("3 parts, 5 pieces", "counts"),
])
def test_prompt_contradictions_name_the_field(prompt, problem):
    with pytest.raises(ValueError, match=problem):
        build_design_brief(prompt)


def test_chain_propagates_through_reversed_relations_and_includes_resolution():
    project = {"schema_version": 1, "constraints": [
        {"id": "assembly", "kind": "relative", "axis": "z",
         "terms": [{"part": "base", "axis": "z"}, {"part": "top", "axis": "z"}]},
        {"id": "panel", "kind": "relative", "part": "top", "axis": "z",
         "terms": [{"part": "base", "axis": "z", "factor": 2}]},
        {"id": "foot", "kind": "range", "part": "base", "axis": "z", "min_m": "9 cm", "max_m": "10 cm"},
    ]}
    with pytest.raises(ValueError, match="conflicting dimensions.*foot.*correct"):
        build_design_brief("Overall height 40 cm", project)
    assert build_design_brief("Overall height 30 cm", project).project.constraints[2].max_m == .1


@pytest.mark.parametrize(("fields", "error"), [
    ({"constraints": [{"id": "pieces", "kind": "count", "count": 3},
                      {"id": "copies", "kind": "count", "count": 4, "part": "leg"}]}, "counts"),
    ({"constraints": [{"id": "width", "kind": "range", "axis": "x", "min_m": "2m", "max_m": "1m"}]}, "width"),
    ({"constraints": [{"id": "span", "kind": "relative", "axis": "x", "terms": [{"axis": "y", "factor": 2}]},
                      {"id": "depth", "kind": "relative", "axis": "y", "terms": [{"axis": "x"}]}]}, "span"),
    ({"constraints": [{"id": "span", "kind": "relative", "axis": "x", "terms": [{"axis": "y", "factor": .5}]},
                      {"id": "depth", "kind": "relative", "axis": "y", "terms": [{"axis": "x", "factor": .5}]}]},
     "span"),
    ({"role_map": {"seat": "slab", "back": "slab"}}, "ambiguous.*seat.*slab"),
    ({"view_distance_m": True}, "view_distance_m"), ({"view_distance_m": "2 kg"}, "kg"),
    ({"expected_verdict": "ok"}, "expected_verdict"),
])
def test_invalid_user_files_fail_closed(fields, error):
    with pytest.raises(ValueError, match=error):
        build_design_brief("A stool", {"schema_version": 1, **fields})
