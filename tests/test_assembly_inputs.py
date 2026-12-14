"""Strict acceptance inputs: requirements files, prompt extraction and corpus."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from shapeforge.assembly_export import parse_scene_document
from shapeforge.assembly_inputs import (
    MAX_REQUIREMENTS_BYTES,
    load_corpus,
    read_requirements,
    requirements_from_prompt,
)
from shapeforge.assembly_quality import AssemblyRequirements, evaluate_requirements

_CORPUS = Path(__file__).resolve().parents[1] / "benchmarks" / "assembly_v1" / "corpus.json"
_REQUIREMENTS = {
    "schema_version": 1,
    "checks": [{"id": "width", "kind": "size", "axis": "x", "meters": 1.2}],
}


def _write(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _statuses(verdict: dict[str, Any]) -> dict[str, str]:
    return {check["id"]: check["status"] for check in verdict["checks"]}


def _evaluate(scene: dict[str, Any], requirements: AssemblyRequirements) -> dict[str, Any]:
    return evaluate_requirements(parse_scene_document(scene), requirements)


# ─── read_requirements ──────────────────────────────────────────────────────


def test_strict_without_a_file_stops_before_any_model_call() -> None:
    with pytest.raises(ValueError, match="strict acceptance requires"):
        read_requirements(None, strict=True)


def test_research_mode_without_a_file_is_unverified_not_accepted() -> None:
    assert read_requirements(None, strict=False) is None
    assert evaluate_requirements(None, None)["status"] == "unverified"


def test_requirements_file_is_loaded_and_validated(tmp_path: Path) -> None:
    requirements = read_requirements(_write(tmp_path / "req.json", _REQUIREMENTS), strict=True)
    assert requirements is not None
    assert requirements.checks[0].id == "width"
    assert read_requirements(_write(tmp_path / "req.json", _REQUIREMENTS), strict=False) == requirements


@pytest.mark.parametrize("payload", [
    {"schema_version": 1, "checks": []},
    {"schema_version": 2, "checks": _REQUIREMENTS["checks"]},
    {"schema_version": 1, "checks": _REQUIREMENTS["checks"], "extra": True},
    {"schema_version": 1, "checks": [{"id": "width", "kind": "size", "axis": "x", "meters": "1.2"}]},
])
def test_invalid_requirements_files_are_rejected(tmp_path: Path, payload: object) -> None:
    with pytest.raises(ValueError, match="invalid requirements file"):
        read_requirements(_write(tmp_path / "req.json", payload), strict=True)


def test_malformed_requirements_json_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "req.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError):
        read_requirements(path, strict=True)


def test_oversized_requirements_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "req.json"
    path.write_text("{" + " " * MAX_REQUIREMENTS_BYTES + "}", encoding="utf-8")
    with pytest.raises(ValueError, match="exceeds"):
        read_requirements(path, strict=True)


def test_missing_requirements_file_raises_os_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_requirements(tmp_path / "absent.json", strict=True)


def test_requirements_path_must_be_a_regular_file(tmp_path: Path) -> None:
    with pytest.raises(OSError):
        read_requirements(tmp_path, strict=True)


# ─── requirements_from_prompt ───────────────────────────────────────────────


def _sizes(requirements: AssemblyRequirements | None) -> dict[str, float]:
    return {check.id: check.meters for check in (requirements.checks if requirements else []) if check.kind == "size"}


def _kinds(requirements: AssemblyRequirements | None) -> dict[str, str]:
    return {check.id: check.kind for check in (requirements.checks if requirements else [])}


def test_explicit_overall_dimensions_become_advisory_whole_assembly_checks() -> None:
    requirements = requirements_from_prompt(
        "A dining table, overall width 1.2 m, overall depth 0.7 m and overall height 0.75 m."
    )
    assert _sizes(requirements) == {"prompt-size-x": 1.2, "prompt-size-y": 0.7, "prompt-size-z": 0.75}
    assert requirements is not None
    assert all(check.part is None for check in requirements.checks if check.kind == "size")


def test_units_and_separate_sentences_are_converted_to_meters() -> None:
    requirements = requirements_from_prompt(
        "A cabinet. Overall width 900 mm. Overall height 1.8 m. Overall depth 40 cm."
    )
    assert _sizes(requirements) == {"prompt-size-x": 0.9, "prompt-size-z": 1.8, "prompt-size-y": 0.4}


@pytest.mark.parametrize("prompt", [
    "A bench approximately 1.2 m wide overall.",
    "A bench about 1.2 m wide overall.",
    "A bench at least 1.2 m wide overall.",
    "A bench between 1.1 and 1.2 m wide overall.",
])
def test_hedged_or_ranged_sizes_never_become_checks(prompt: str) -> None:
    requirements = requirements_from_prompt(prompt)
    assert _sizes(requirements) == {}
    assert _kinds(requirements) == {"prompt-dimensions": "unverified"}


def test_negated_sizes_never_become_checks() -> None:
    requirements = requirements_from_prompt("A shelf overall width 1.0 m, but not 2.0 m wide overall.")
    assert _sizes(requirements) == {"prompt-size-x": 1.0}


def test_conflicting_overall_sizes_are_unverified() -> None:
    requirements = requirements_from_prompt("A bench overall width 1.2 m wide and overall width 1.4 m.")
    assert _sizes(requirements) == {}
    assert _kinds(requirements) == {"prompt-dimensions": "unverified"}


def test_part_scoped_sizes_are_not_whole_object_checks() -> None:
    requirements = requirements_from_prompt("A bench. Each leg 4 cm wide. The seat is 0.5 m wide overall.")
    assert _sizes(requirements) == {"prompt-size-x": 0.5}


def test_repeated_parts_stated_without_ids_are_unverified() -> None:
    requirements = requirements_from_prompt(
        "A dining table, overall width 1.2 m, with four legs."
    )
    assert _sizes(requirements) == {"prompt-size-x": 1.2}
    assert _kinds(requirements)["prompt-repeats"] == "unverified"


def test_finish_shape_joint_and_profile_are_unverified_never_ok() -> None:
    requirements = requirements_from_prompt(
        "A round asymmetric pedestal, overall height 1 m, with a glossy black finish and a butt joint "
        "in the middle of a 30 mm diameter column."
    )
    assert requirements is not None
    kinds = _kinds(requirements)
    assert kinds["prompt-shape"] == "unverified"
    assert kinds["prompt-finish"] == "unverified"
    assert kinds["prompt-joint"] == "unverified"
    assert kinds["prompt-profile"] == "unverified"


def test_prompt_alone_never_satisfies_strict_acceptance() -> None:
    """The parser is advisory: only a file can satisfy strict mode."""
    requirements = requirements_from_prompt("A table, overall width 1.2 m, overall depth 0.7 m.")
    assert requirements is not None
    with pytest.raises(ValueError, match="strict acceptance requires"):
        read_requirements(None, strict=True)


def test_ambiguous_prompt_yields_no_requirements() -> None:
    assert requirements_from_prompt("Make something nice.") is None


def test_bare_dimensions_are_not_silently_promoted_to_overall_checks() -> None:
    requirements = requirements_from_prompt("A table 1.2 m wide, 0.7 m deep and 0.75 m high.")
    assert _sizes(requirements) == {}
    assert _kinds(requirements) == {"prompt-dimensions": "unverified"}


def test_non_english_prompt_never_guesses_requirements() -> None:
    assert requirements_from_prompt("Небольшая дубовая плашка 20 × 10 см и толщиной 3 см.") is None


def test_part_dimensions_triple_is_not_treated_as_the_overall_size() -> None:
    requirements = requirements_from_prompt("A stool with a seat size 35 x 35 x 3 cm and four legs.")
    assert _sizes(requirements) == {}
    marked = requirements_from_prompt("A cabinet with total dimensions 900 mm x 400 mm x 1800 mm.")
    assert _sizes(marked) == {"prompt-size-x": 0.9, "prompt-size-y": 0.4, "prompt-size-z": 1.8}


def test_extraction_is_deterministic() -> None:
    prompt = "A stool, overall height 45 cm, with four legs and an oiled oak finish."
    first = requirements_from_prompt(prompt)
    for _ in range(3):
        assert requirements_from_prompt(prompt) == first


def test_extraction_rejects_non_string_and_oversized_prompts() -> None:
    with pytest.raises(ValueError):
        requirements_from_prompt(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="exceeds"):
        requirements_from_prompt("overall width 1 m " + "x" * 20_000)


# ─── Corpus ────────────────────────────────────────────────────────────────


def test_corpus_has_the_versioned_size_and_shape() -> None:
    corpus = load_corpus(_CORPUS)
    assert corpus.schema_version == 1
    assert {"tee-finish", "open-bore", "organic-neck", "cushion-seam", "relief-pattern", "inverted-support"} <= {
        case.id for case in corpus.cases
    }
    for case in corpus.cases:
        assert case.prompt.strip()
        assert case.expected_verdict in {"ok", "failed", "unverified"}
        assert set(case.candidates or {}) == {"conforming", "known_negative"}


def test_every_conforming_candidate_reproduces_its_expected_verdict() -> None:
    for case in load_corpus(_CORPUS).cases:
        assert case.candidates is not None
        candidate = case.candidates["conforming"]
        verdict = _evaluate(candidate.scene, case.requirements)
        assert verdict["status"] == candidate.expected.status, case.id
        assert _statuses(verdict) == candidate.expected.checks, case.id
        assert verdict["status"] == case.expected_verdict, case.id


def test_known_counterexamples_are_never_approved() -> None:
    for case in load_corpus(_CORPUS).cases:
        assert case.candidates is not None
        candidate = case.candidates["known_negative"]
        verdict = _evaluate(candidate.scene, case.requirements)
        assert verdict["status"] == "failed", case.id
        assert candidate.expected.status == "failed", case.id
        assert verdict["status"] == candidate.expected.status, case.id
        assert _statuses(verdict) == candidate.expected.checks, case.id


def test_a12_gaps_are_explicitly_unverified_not_silently_passed() -> None:
    unverified = {
        case.id: {item.id for item in case.requirements.checks if item.kind == "unverified"}
        for case in load_corpus(_CORPUS).cases
    }
    assert unverified["bench-asymmetry"] == {"asymmetric-backrest"}
    # A12 closed the joint gap: the plane is measured, so no advisory note remains.
    assert unverified["panel-joint-middle"] == set()
    assert unverified["panel-joint-end"] == set()
    assert unverified["stool-four-legs"] == {"oiled-oak"}
    assert unverified["table-glossy-white"] == {"glossy-sheen"}
    for case in load_corpus(_CORPUS).cases:
        for item in case.requirements.checks:
            if item.kind == "unverified":
                assert item.detail.strip(), case.id


def test_prompt_extraction_never_rejects_a_conforming_candidate() -> None:
    for case in load_corpus(_CORPUS).cases:
        advisory = requirements_from_prompt(case.prompt)
        if advisory is None:
            continue
        assert case.candidates is not None
        verdict = _evaluate(case.candidates["conforming"].scene, advisory)
        assert "failed" not in _statuses(verdict).values(), (case.id, _statuses(verdict))


def test_corpus_prompts_state_the_overall_dimensions_they_are_checked_against() -> None:
    corpus = load_corpus(_CORPUS)
    for case in corpus.cases:
        assert case.candidates is not None
        world = parse_scene_document(case.candidates["conforming"].scene).size_m
        for item in case.requirements.checks:
            if item.kind == "size" and item.part is None:
                assert item.meters == pytest.approx(world["xyz".index(item.axis)], abs=0.01), case.id


def test_corpus_rejects_paths_outside_its_directory(tmp_path: Path) -> None:
    base = tmp_path / "corpus"
    base.mkdir()
    _write(tmp_path / "outside.json", _REQUIREMENTS)
    corpus = {
        "schema_version": 1,
        "cases": [{"id": "a", "prompt": "x", "requirements": "../outside.json"}],
    }
    with pytest.raises(ValueError, match="must stay inside"):
        load_corpus(_write(base / "corpus.json", corpus))


@pytest.mark.parametrize("mutate", [
    lambda case: case.update(extra=True),
    lambda case: case.update(id="Bad ID"),
    lambda case: case.update(expected_verdict="approved"),
    lambda case: case.update(candidates={"conforming": "requirements/a.json"}),
    lambda case: case.update(requirements="requirements/absent.json"),
])
def test_corpus_rejects_invalid_cases(tmp_path: Path, mutate) -> None:
    (tmp_path / "requirements").mkdir()
    _write(tmp_path / "requirements" / "a.json", _REQUIREMENTS)
    case: dict[str, Any] = {"id": "a", "prompt": "x", "requirements": "requirements/a.json"}
    mutate(case)
    with pytest.raises(ValueError):
        load_corpus(_write(tmp_path / "corpus.json", {"schema_version": 1, "cases": [case]}))


def test_corpus_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    (tmp_path / "requirements").mkdir()
    _write(tmp_path / "requirements" / "a.json", _REQUIREMENTS)
    case = {"id": "a", "prompt": "x", "requirements": "requirements/a.json"}
    with pytest.raises(ValueError, match="duplicated"):
        load_corpus(_write(tmp_path / "corpus.json", {"schema_version": 1, "cases": [case, case]}))


def test_candidate_fixture_must_match_its_case_and_prompt(tmp_path: Path) -> None:
    (tmp_path / "requirements").mkdir()
    _write(tmp_path / "requirements" / "a.json", _REQUIREMENTS)
    scene: dict[str, Any] = {
        "schema_version": 1,
        "prompt": "x",
        "plan": {
            "name": "plaque", "size_m": [0.4, 0.03, 0.3], "root": "plaque",
            "instances": [{"id": "plaque", "part": "plaque"}],
            "parts": [{"id": "plaque", "purpose": "plaque", "size_m": [0.4, 0.03, 0.3], "up": "+z",
                       "front": "-y", "anchors": []}],
            "joints": [],
        },
        "parts": [{
            "part_id": "plaque",
            "geometry": {
                "vertices_m": [[0.4, 0.0, 0.0], [0.4, 0.03, 0.0], [0.0, 0.03, 0.0], [0.0, 0.0, 0.0],
                               [0.4, 0.0, 0.3], [0.4, 0.03, 0.3], [0.0, 0.03, 0.3], [0.0, 0.0, 0.3]],
                "faces": [[3, 2, 1], [3, 1, 0], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                          [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]],
                "method": "mesh",
            },
            "material": {"base_color": "#141414", "roughness": 0.6, "metallic": 0.0},
        }],
        "instances": [{"id": "plaque", "part": "plaque", "location": [0.0, 0.0, 0.15],
                       "rotation": [0.0, 0.0, 0.0]}],
        "bounds": {"min": [-0.2, -0.015, 0.0], "max": [0.2, 0.015, 0.3]},
        "size_m": [0.4, 0.03, 0.3],
        "warnings": [],
    }
    fixture: dict[str, Any] = {
        "schema_version": 1, "case_id": "a", "kind": "conforming", "source": "authored",
        "scene": scene, "expected": {"status": "ok", "checks": {"width": "ok"}},
    }
    _write(tmp_path / "candidate.json", fixture)
    corpus = {
        "schema_version": 1,
        "cases": [{
            "id": "a", "prompt": "x", "requirements": "requirements/a.json",
            "candidates": {"conforming": "candidate.json"},
        }],
    }
    assert load_corpus(_write(tmp_path / "corpus.json", corpus)).cases[0].candidates is not None

    fixture["scene"]["prompt"] = "different"
    _write(tmp_path / "candidate.json", fixture)
    with pytest.raises(ValueError, match="prompt must equal"):
        load_corpus(_write(tmp_path / "corpus.json", corpus))

    fixture["scene"]["prompt"] = "x"
    fixture["expected"]["status"] = "approved"
    _write(tmp_path / "candidate.json", fixture)
    with pytest.raises(ValueError, match="expected.status"):
        load_corpus(_write(tmp_path / "corpus.json", corpus))


def test_requirements_used_by_the_corpus_are_valid_assembly_requirements() -> None:
    for case in load_corpus(_CORPUS).cases:
        assert isinstance(case.requirements, AssemblyRequirements)
        with pytest.raises(ValidationError):
            AssemblyRequirements.model_validate({"schema_version": 1, "checks": []})


def test_corpus_covers_every_required_scenario_shape() -> None:
    """A11 asks for single parts, repeats, asymmetry, end/middle joints, sizes and finish."""
    cases = {case.id: case for case in load_corpus(_CORPUS).cases}
    assert {"plaque-single", "column-single"} <= set(cases)  # Single instance, assembly-level checks.
    assert {"shelves-five", "stool-four-legs", "table-four-legs"} <= set(cases)  # Repeated parts.
    assert "bench-asymmetry" in cases  # Asymmetry.
    assert {"panel-joint-middle", "panel-joint-end"} <= set(cases)  # Middle and end joints.
    assert {"console-dimensions", "table-four-legs"} <= set(cases)  # Absolute dimensions.
    finish = [
        check for case in cases.values() for check in case.requirements.checks if check.kind == "surface"
    ]
    assert finish  # Explicit finish, not only an unverified note.
    assert cases["table-glossy-white"].expected_verdict == "unverified"  # A12 gloss check unavailable.
