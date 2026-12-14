"""F16: primary acceptance on real placed meshes, before any decorative pass."""

import hashlib
import math

import pytest

from shapeforge.primary_acceptance import (
    Mask,
    Placed,
    PrimaryBrief,
    PrimaryLock,
    Seat,
    SurfaceNeed,
    accept_primary,
    circularity,
    contact_kind,
    free_of_masks,
    measure_cost,
    projection_area,
    seat_area,
    silhouette_mismatch,
    taper_profile,
)


def ring_mesh(radius, height, segments=48, taper=0.0, name="pin"):
    vertices, faces = [], []
    for level, z in enumerate((0.0, height)):
        r = radius * (1 - taper * level)
        for i in range(segments):
            angle = math.tau * i / segments
            vertices.append((r * math.cos(angle), r * math.sin(angle), z))
    for i in range(segments):
        j = (i + 1) % segments
        faces.extend(((i, j, segments + i), (j, segments + j, segments + i)))
    return Placed(name, vertices, faces, ["wall:outer"] * len(faces))


def box(lx=.1, ly=.1, lz=.1, origin=(0, 0, 0), name="block", labels=None):
    x, y, z = origin
    vertices = [(x, y, z), (x + lx, y, z), (x + lx, y + ly, z), (x, y + ly, z),
                (x, y, z + lz), (x + lx, y, z + lz), (x + lx, y + ly, z + lz), (x, y + ly, z + lz)]
    faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
             (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    return Placed(name, vertices, faces, labels or ["wall:outer"] * 12)


def brief(**overrides):
    data = {"part": "pin", "available": ["revolve", "loft"], "chosen": "revolve",
            "rejected": {"loft": "round section, no varying profile needed"}}
    data.update(overrides)
    return PrimaryBrief(**data)


def test_tapered_round_shaft_passes_and_square_fails():
    shaft = ring_mesh(.05, .2, taper=.5)
    round_brief = brief(silhouette=[SurfaceNeed(name="shaft", kind="round", axis="z")])
    assert accept_primary(shaft, round_brief) == []
    assert circularity(shaft, 2, .5) == pytest.approx(1.0, abs=.01)
    square = box(.1, .1, .2, name="pin")
    failures = accept_primary(square, round_brief)
    assert {v.rule for v in failures} == {"round"} and len(failures) == 3
    assert circularity(square, 2, .5) < .8


@pytest.mark.parametrize("taper", [0.0, 0.5])
def test_stretched_circle_is_not_a_round_section(taper):
    stretched = ring_mesh(.05, .2, taper=taper)
    stretched = Placed(stretched.part, [(x * 2, y, z) for x, y, z in stretched.vertices],
                       stretched.faces, stretched.labels)
    round_brief = brief(silhouette=[SurfaceNeed(name="shaft", kind="round", axis="z")])
    assert any(item.rule == "round" for item in accept_primary(stretched, round_brief))


def test_taper_is_judged_per_slice_not_by_averaging_different_heights():
    cone = ring_mesh(.05, .2, taper=.5)
    # A chord across a tessellated circle is slightly shorter than the radius.
    assert taper_profile(cone, 2) == pytest.approx([.0475, .0425, .0375, .0325, .0275], abs=2e-4)
    # A barrel needs several levels: two flat rings would be indistinguishable.
    levels, segments = 9, 32
    vertices, faces = [], []
    for level in range(levels):
        z = .2 * level / (levels - 1)
        r = .05 * (0.7 + 0.6 * math.sin(math.pi * z / .2))
        for i in range(segments):
            angle = math.tau * i / segments
            vertices.append((r * math.cos(angle), r * math.sin(angle), z))
    for level in range(levels - 1):
        for i in range(segments):
            a, b = level * segments + i, level * segments + (i + 1) % segments
            faces.extend(((a, b, b + segments), (a, b + segments, a + segments)))
    barrel = Placed("pin", vertices, faces)
    means = taper_profile(barrel, 2)
    assert max(means) > means[0] and max(means) > means[-1]  # bulges in the middle
    assert any(item.rule == "taper" for item in accept_primary(
        barrel, brief(silhouette=[SurfaceNeed(name="shaft", kind="taper", axis="z")])))
    assert not any(item.rule == "taper" for item in accept_primary(
        cone, brief(silhouette=[SurfaceNeed(name="shaft", kind="taper", axis="z")])))


def test_brief_records_why_the_alternative_was_rejected():
    plan = brief()
    assert plan.chosen == "revolve" and "loft" in plan.rejected
    assert plan.report()["rejected"]["loft"]
    with pytest.raises(ValueError, match="not in available"):
        PrimaryBrief(part="p", available=["mesh"], chosen="revolve")
    with pytest.raises(ValueError, match="cannot also be chosen"):
        PrimaryBrief(part="p", available=["revolve"], chosen="revolve", rejected={"revolve": "no"})


def test_seating_plane_is_lost_when_the_surface_disappears():
    lock = PrimaryLock(design="pin", reference_sha256="a" * 64, check_sha256="b" * 64,
                       surfaces=("wall:outer", "inner"), bounds_m=((0, 0, 0), (.1, .1, .2)),
                       max_deviation_m=.001)
    # The shaft's side wall and its bottom cap exist; the lock names both.
    lock = lock.model_copy(update={"surfaces": ("wall:outer",)})
    assert accept_primary(ring_mesh(.05, .2), brief(), lock) == []
    lossy = Placed("pin", [(0, 0, 0), (.1, 0, 0), (0, .1, 0)], [(0, 1, 2)], ["inner"])
    assert any(v.rule == "surfaces" for v in accept_primary(lossy, brief(), lock))


@pytest.mark.parametrize(("left", "right", "expected"), [
    (box(), box(.1, .1, .1, (0, 0, .1)), "area"),
    (box(), box(.1, .1, .1, (0, 0, .15)), "gap"),
    (box(), box(.1, .1, .1, (0, 0, .05)), "overlap"),
    (box(), box(.1, .1, .1, (.1, 0, 0)), "area"),
])
def test_joint_kind_comes_from_real_triangles(left, right, expected):
    assert contact_kind(left, right) == expected


def test_notch_under_a_joint_is_found_even_with_equal_bounds():
    solid = box()
    # Remove the top cap triangles over a corner, leaving a depression whose
    # world bounds are unchanged.
    hollow = Placed(solid.part, solid.vertices, solid.faces[:2] + solid.faces[4:], solid.labels[:6])
    assert hollow.bounds() == solid.bounds()
    assert projection_area(hollow, 2) < projection_area(solid, 2)
    assert silhouette_mismatch(solid, hollow, 1e-6)


def test_protected_void_must_stay_free_and_seat_area_is_measured():
    solid = box(labels=["cap:bottom"] * 2 + ["cap:top"] * 2 + ["wall:outer"] * 8)
    inside = Mask(name="bore", center_m=[.05, .05, .001], radius_m=.003)
    outside = Mask(name="clear", center_m=[.05, .05, .2], radius_m=.02)
    assert free_of_masks(solid, (inside,)) == ["bore"]
    assert free_of_masks(solid, (outside,)) == []
    assert seat_area(solid, "cap:top") == pytest.approx(.01)  # two top triangles
    assert projection_area(solid, 0) == pytest.approx(.01)


def test_lock_reports_a_changed_extent_and_cost_is_separate_from_build():
    lock = PrimaryLock(design="block", reference_sha256="a" * 64, check_sha256="b" * 64,
                       surfaces=("wall:outer",), bounds_m=((0, 0, 0), (.1, .1, .1)),
                       max_deviation_m=.001,
                       seats=(Seat(part="block", surface="cap:top", center_m=(0.05, 0.05, 0.1),
                                   normal=(0, 0, 1), area_m2=.01),))
    assert accept_primary(box(), brief(), lock) == []
    grown = box(.12, .1, .1)
    assert any(v.rule == "bounds" for v in accept_primary(grown, brief(), lock))
    cost = measure_cost(box(), 0.42, build_seconds=3.1)
    assert cost["check_seconds"] == 0.42 and cost["build_seconds"] == 3.1
    assert cost["triangles"] == 12


def test_lock_references_are_stable_identifiers():
    digest = hashlib.sha256(b"mesh").hexdigest()
    lock = PrimaryLock(design="pin", reference_sha256=digest, check_sha256=digest,
                       surfaces=("wall:outer",), bounds_m=((0, 0, 0), (1, 1, 1)), max_deviation_m=0)
    assert lock.reference_sha256 == lock.check_sha256 == digest
    assert lock.report()["seats"] == 0


def test_no_decorative_pass_starts_before_the_primary_shape_is_accepted():
    from shapeforge.assembly_passes import Pass, gate_blocks

    accepted = {"silhouette": "ok", "solid": "ok"}
    missing = {"silhouette": "ok", "solid": "ok"}
    assert gate_blocks(Pass.DETAIL, checks=missing, strict=True) == "primary was not accepted"
    assert gate_blocks(Pass.DETAIL, checks={**accepted, "primary": "failed"}, strict=True)
    assert gate_blocks(Pass.DETAIL, checks={**accepted, "primary": "ok"}, strict=True) is None
    # The legacy untracked order is unchanged: no gate was declared at all.
    assert gate_blocks(Pass.DETAIL, checks={}, strict=True) is None


def _cylinder(radius=.05, height=.2, segments=32):
    vertices, faces = [], []
    for level in range(2):
        for i in range(segments):
            angle = math.tau * i / segments
            vertices.append((radius * math.cos(angle), radius * math.sin(angle), height * level))
    for i in range(segments):
        j = (i + 1) % segments
        faces.extend(((i, j, segments + i), (j, segments + j, segments + i)))
    return {"vertices_m": vertices, "faces": faces,
            "surfaces": {"wall:outer": {"face_ranges": [[0, len(faces)]]}}}


def _scene(part="pin"):
    from shapeforge.composition import Composition, PlacedInstance

    return Composition((PlacedInstance("a", part, (0, 0, 0), (0, 0, 0),
                                       ((1, 0, 0), (0, 1, 0), (0, 0, 1))),),
                       (0, 0, 0), (.1, .1, .2), (.1, .1, .2), ())


def test_composition_gate_publishes_a_verdict_from_placed_meshes():
    from shapeforge.primary_acceptance import accept_composition

    round_brief = brief(silhouette=[SurfaceNeed(name="shaft", kind="round", axis="z")])
    accepted = accept_composition(_scene(), {"pin": _cylinder()}, {"pin": round_brief})
    assert accepted["verdict"] == "ok" and accepted["violations"] == []
    assert accepted["locks"]["a"]["surfaces"] == ["wall:outer"]
    square = {**_cylinder(), "vertices_m": [
        (-.05, -.05, 0), (.05, -.05, 0), (.05, .05, 0), (-.05, .05, 0),
        (-.05, -.05, .2), (.05, -.05, .2), (.05, .05, .2), (-.05, .05, .2)]}
    square["faces"] = box().faces
    square["surfaces"] = {"wall:outer": {"face_ranges": [[0, 12]]}}
    rejected = accept_composition(_scene(), {"pin": square}, {"pin": round_brief})
    assert rejected["verdict"] == "rejected"
    assert {v["rule"] for v in rejected["violations"]} == {"round"}
    # A missing brief is "unverified", never a silent pass: otherwise a planner
    # that forgets to emit one would disable shape acceptance entirely.
    missing = accept_composition(_scene(), {"pin": _cylinder()}, {})
    assert missing["verdict"] == "unverified" and missing["unverified"] == ["pin"]
    assert missing["checked"] == 0
    assert accept_composition(_scene(), {}, {})["verdict"] == "rejected"


def test_gate_verdict_controls_whether_detail_may_start():
    from shapeforge.assembly_passes import Pass, gate_blocks

    accepted = {"silhouette": "ok", "solid": "ok", "primary": "ok"}
    rejected = {**accepted, "primary": "rejected"}
    assert gate_blocks(Pass.DETAIL, checks=accepted, strict=True) is None
    assert gate_blocks(Pass.DETAIL, checks=rejected, strict=True) == "primary is rejected"


def test_orchestrator_publishes_the_primary_gate_from_a_real_composition(monkeypatch):
    """The gate has a producer: composition writes the verdict DETAIL reads."""
    import asyncio

    import shapeforge.orchestrator as module
    from shapeforge.assembly_passes import Pass, gate_blocks
    from shapeforge.orchestrator import GenerativeAgent
    from shapeforge.types import ExecutionContext, PipelineBranch

    composition = {"composition": _scene().to_dict(), "settings": {"joints": []}}
    monkeypatch.setattr(module, "compose_assembly", lambda *a, **k: _async(composition))
    agent = object.__new__(GenerativeAgent)
    agent.llm_client = None
    context = ExecutionContext(session_id="s", user_prompt="p", branch=PipelineBranch.ASSEMBLY)
    context.metadata["gates"] = {"silhouette": "ok", "solid": "ok"}
    # No explicit briefs: the orchestrator derives them from the planner text.
    context.metadata["assembly_planning"] = {"axis_constraints": []}
    context.set_artifact("plan", {"assembly_plan": {
        "name": "x", "size_m": [.1, .1, .2], "root": "a",
        "instances": [{"id": "a", "part": "pin"}], "joints": [],
        "parts": [{"id": "pin", "purpose": "Round wooden handle", "size_m": [.1, .1, .2],
                   "revolve_axes": ["z"]}]}})
    context.set_artifact("geo", {"part_id": "pin", "geometry": _cylinder()})
    asyncio.run(agent._assembly_compose({"planner": "plan"}, context))
    assert context.metadata["gates"]["primary"] == "ok"
    assert context.metadata["primary_acceptance"]["checked"] == 1
    assert gate_blocks(Pass.DETAIL, checks=context.metadata["gates"], strict=True) is None


async def _async(value):
    return value


def test_orchestrator_stops_detail_on_a_rejected_shape():
    from shapeforge.assembly_passes import Pass, gate_blocks
    from shapeforge.primary_acceptance import accept_composition

    square = {"vertices_m": [(-.05, -.05, 0), (.05, -.05, 0), (.05, .05, 0), (-.05, .05, 0),
                             (-.05, -.05, .2), (.05, -.05, .2), (.05, .05, .2), (-.05, .05, .2)],
              "faces": box().faces,
              "surfaces": {"wall:outer": {"face_ranges": [[0, 12]]}}}
    verdict = accept_composition(_scene(), {"pin": square},
                                 {"pin": brief(silhouette=[
                                     SurfaceNeed(name="shaft", kind="round", axis="z")])})
    gates = {"silhouette": "ok", "solid": "ok", "primary": verdict["verdict"]}
    assert gate_blocks(Pass.DETAIL, checks=gates, strict=True) == "primary is rejected"


def test_derived_briefs_only_demand_what_the_planner_wrote():
    from shapeforge.primary_acceptance import briefs_from_plan

    round_part = briefs_from_plan({"parts": [{"id": "pin", "purpose": "Round wooden handle",
                                              "size_m": [.05, .05, .2], "revolve_axes": ["z"]}]})
    assert [need.kind for need in round_part["pin"].silhouette] == ["round"]
    assert round_part["pin"].chosen == "recipe"
    plain = briefs_from_plan({"parts": [{"id": "plate", "purpose": "Rectangular mounting plate",
                                         "size_m": [.3, .2, .01]}]})
    assert plain["plate"].silhouette == [] and plain["plate"].chosen == "mesh"
    tapered = briefs_from_plan({"parts": [{"id": "leg", "purpose": "Tapered round leg",
                                           "size_m": [.04, .04, .4]}]})
    assert {need.kind for need in tapered["leg"].silhouette} == {"round", "taper"}
    assert tapered["leg"].silhouette[0].axis == "z"


def test_orchestrator_records_unverified_when_a_design_has_no_brief(monkeypatch):
    import asyncio

    import shapeforge.orchestrator as module
    from shapeforge.orchestrator import GenerativeAgent
    from shapeforge.types import ExecutionContext, PipelineBranch

    composition = {"composition": _scene().to_dict(), "settings": {"joints": []}}
    monkeypatch.setattr(module, "compose_assembly", lambda *a, **k: _async(composition))
    agent = object.__new__(GenerativeAgent)
    agent.llm_client = None
    context = ExecutionContext(session_id="s", user_prompt="p", branch=PipelineBranch.ASSEMBLY)
    context.metadata["gates"] = {"silhouette": "ok", "solid": "ok"}
    context.metadata["assembly_planning"] = {"axis_constraints": []}
    # The plan names no part, so no brief can be derived for the placed design.
    context.set_artifact("plan", {"assembly_plan": {"name": "x", "size_m": [.1, .1, .2],
                                                    "root": "a", "instances": [{"id": "a", "part": "pin"}],
                                                    "parts": [], "joints": []}})
    context.set_artifact("geo", {"part_id": "pin", "geometry": _cylinder()})
    asyncio.run(agent._assembly_compose({"planner": "plan"}, context))
    assert context.metadata["gates"]["primary"] == "unverified"
    assert context.metadata["primary_acceptance"]["unverified"] == ["pin"]


def test_gate_reads_the_serialized_composition_the_orchestrator_actually_has():
    """compose_assembly publishes a dict; the gate must not assume a dataclass."""
    from shapeforge.primary_acceptance import accept_composition

    serialized = _scene().to_dict()
    round_brief = brief(silhouette=[SurfaceNeed(name="shaft", kind="round", axis="z")])
    verdict = accept_composition(serialized, {"pin": _cylinder()}, {"pin": round_brief})
    assert verdict["verdict"] == "ok" and verdict["checked"] == 1
    square = {**_cylinder(), "faces": box().faces, "surfaces": {"wall:outer": {"face_ranges": [[0, 12]]}}}
    square["vertices_m"] = [(-.05, -.05, 0), (.05, -.05, 0), (.05, .05, 0), (-.05, .05, 0),
                            (-.05, -.05, .2), (.05, -.05, .2), (.05, .05, .2), (-.05, .05, .2)]
    rejected = accept_composition(serialized, {"pin": square}, {"pin": round_brief})
    assert rejected["verdict"] == "rejected"


@pytest.mark.parametrize(("verdict", "runs"), [("ok", True), ("rejected", False), ("unverified", False)])
def test_detail_step_actually_runs_or_is_blocked_by_the_primary_verdict(verdict, runs):
    """The gate is exercised through the real executor, not just gate_blocks."""
    import asyncio
    from datetime import datetime

    from shapeforge.assembly_passes import Outcome
    from shapeforge.orchestrator import Orchestrator
    from shapeforge.types import ExecutionContext, ExecutionPlan, PipelineBranch, PipelineStep, StepStatus

    calls: list[str] = []

    async def detail_work(*args, **kwargs):
        calls.append("ran")
        return {"patched": True}

    orchestrator = Orchestrator(session_store=_store())
    # Functions are registered on the agent that owns the step, not on the router.
    orchestrator.agents["generative"].register_function("subdivide_part", detail_work)
    plan = ExecutionPlan(
        session_id="s", user_prompt="p", branch=PipelineBranch.ASSEMBLY, created_at=datetime.now(),
        steps=[PipelineStep(id="detail", name="Detail", agent="generative",
                            function="subdivide_part", params={},
                            pass_name="detail")],
    )
    context = ExecutionContext(session_id="s", user_prompt="p", branch=PipelineBranch.ASSEMBLY)
    context.metadata["gates"] = {"silhouette": "ok", "solid": "ok", "primary": verdict}
    asyncio.run(orchestrator._execute_steps(plan, context))
    step = plan.steps[0]
    if runs:
        assert calls == ["ran"] and step.status is StepStatus.COMPLETED
    else:
        assert calls == []
        assert step.status is StepStatus.SKIPPED
        assert step.outcome == Outcome.BLOCKED.value
        assert "primary" in (step.error or "")


def _store():
    import tempfile
    from pathlib import Path

    from shapeforge.session import SessionStore

    return SessionStore(Path(tempfile.mkdtemp()))
