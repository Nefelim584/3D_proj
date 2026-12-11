"""Wire format and graph invariants for the model-facing assembly plan."""

from typing import Any

import pytest
from pydantic import ValidationError

from shapeforge.assembly import MAX_PARTS, AssemblyDraft, AssemblyPlan


def _plan() -> dict[str, Any]:
    return {
        "name": "fixture", "size_m": [1, 0.6, 0.8], "root": "base",
        "parts": [
            {"id": "plate", "purpose": "support", "size_m": [0.2, 0.2, 0.04], "up": "+z", "front": "-y",
             "anchors": [{"id": "top", "position": [0.5, 0.5, 1], "normal": "+z"},
                         {"id": "bottom", "position": [0.5, 0.5, 0], "normal": "-z"}]},
        ],
        "instances": [{"id": i, "part": "plate"} for i in ("base", "left", "right")],
        "joints": [_joint("base", "left"), _joint("base", "right")],
    }


def _joint(parent: str, child: str, *, anchor: str = "top") -> dict[str, Any]:
    return {"parent": {"instance": parent, "anchor": anchor}, "child": {"instance": child, "anchor": "bottom"}}


def test_assembly_accepts_repeated_designs_parallel_joints_and_multiple_parents() -> None:
    payload = _plan()
    payload["joints"] += [_joint("left", "right"), _joint("left", "right", anchor="bottom")]
    assert AssemblyPlan.model_validate(payload).model_dump(mode="json") == payload


def test_draft_keeps_every_joint_of_a_physical_loop() -> None:
    payload = _plan()
    payload["parts"][0].pop("anchors")
    payload["joints"] = [
        {"a": {"instance": a, "position": [0.5, 0.5, 0], "normal": "-z"},
         "b": {"instance": b, "position": [0.5, 0.5, 1], "normal": "+z"}}
        for a, b in (("left", "base"), ("right", "base"), ("right", "left"))
    ]
    plan = AssemblyDraft.model_validate(payload).to_plan()
    assert {(j.parent.instance, j.child.instance) for j in plan.joints} == {
        ("base", "left"), ("base", "right"), ("left", "right"),
    }


def test_single_part_needs_no_anchor() -> None:
    payload = _plan()
    payload["instances"] = [payload["instances"][0]]
    payload["parts"][0]["anchors"] = []
    payload["joints"] = []
    assert AssemblyPlan.model_validate(payload).model_dump(mode="json") == payload


@pytest.mark.parametrize(("path", "value"), [
    (("size_m",), [0, 0.6, 0.8]),
    (("size_m",), [1, 0.6]),
    (("size_m",), ["1", 0.6, 0.8]),
    (("parts", 0, "size_m"), [1, True, 0.8]),
    (("parts", 0, "size_m"), [1, float("nan"), 0.8]),
    (("parts", 0, "size_m"), [1, 0.6, float("inf")]),
    (("parts", 0, "id"), "not/an/id"),
    (("parts", 0, "front"), "-z"),
    (("parts", 0, "geometry"), {"vertices": []}),
    (("parts", 0, "anchors", 0, "normal"), "up"),
    (("parts", 0, "anchors", 0, "position"), [0, -0.01, 1]),
    (("parts", 0, "anchors", 1, "id"), "top"),
    (("instances", 1, "id"), "left" * 11),
])
def test_invalid_part_and_frame_payloads_are_rejected(path: tuple[str | int, ...], value: object) -> None:
    target = payload = _plan()
    for key in path[:-1]:
        target = target[key]  # type: ignore[index]
    target[path[-1]] = value  # type: ignore[index]
    with pytest.raises(ValidationError):
        AssemblyPlan.model_validate(payload)


@pytest.mark.parametrize(("mutation", "message"), [
    ("duplicate_parts", "duplicate part"), ("duplicate_instance", "duplicate instance"),
    ("unused_part", "not instantiated"), ("unknown_part", "unknown part"),
    ("unknown_instance", "unknown instance"), ("root", "not an instance"),
    ("unknown_anchor", "unknown anchor"), ("unreachable", "not reachable"),
    ("cycle", "contains a cycle"), ("disconnected_cycle", "contains a cycle"),
    ("duplicate_joint", "duplicate joint"), ("self_link", "connect an instance to itself"),
    ("over_budget", "at most"),
])
def test_invalid_assembly_references(mutation: str, message: str) -> None:
    payload = _plan()
    if mutation == "duplicate_parts":
        payload["parts"] *= 2
    elif mutation == "duplicate_instance":
        payload["instances"].append(payload["instances"][1])
    elif mutation == "unused_part":
        payload["parts"].append({**payload["parts"][0], "id": "unused"})
    elif mutation == "unknown_part":
        payload["instances"][1]["part"] = "missing"
    elif mutation == "root":
        payload["root"] = "missing"
    elif mutation == "unknown_anchor":
        payload["joints"][0]["child"]["anchor"] = "missing"
    elif mutation == "unknown_instance":
        payload["joints"][0]["child"]["instance"] = "missing"
    elif mutation == "unreachable":
        payload["joints"].pop()
    elif mutation == "cycle":
        payload["joints"].append(_joint("left", "base"))
    elif mutation == "disconnected_cycle":
        payload["joints"] = [_joint("left", "right"), _joint("right", "left")]
    elif mutation == "duplicate_joint":
        payload["joints"].append(payload["joints"][0])
    elif mutation == "self_link":
        payload["joints"].append(_joint("base", "base"))
    elif mutation == "over_budget":
        payload["parts"] *= MAX_PARTS + 1
    with pytest.raises(ValidationError, match=message):
        AssemblyPlan.model_validate(payload)
