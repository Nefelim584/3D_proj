"""F05 acceptance: pass-based DAG, shared design geometry and hard pass gates."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta

import pytest

from shapeforge.assembly_passes import (
    EXPENSIVE_PASSES,
    DagError,
    Executor,
    GateBlocked,
    NodeSpec,
    Outcome,
    Pass,
    StepKey,
    design_reuse,
    execution_summary,
    gate_blocks,
    instance_placements,
    require_pass_boundary,
    validate_dag,
)
from shapeforge.orchestrator import Orchestrator
from shapeforge.types import ExecutionPlan, PipelineBranch, PipelineStep, StepStatus

FOUR_SUPPORTS = {
    "name": "table",
    "size_m": [1.0, 0.6, 0.75],
    "root": "top",
    "parts": [
        {"id": "top", "purpose": "table top", "size_m": [1.0, 0.6, 0.04], "up": "+z", "front": "-y"},
        {"id": "leg", "purpose": "one turned leg", "size_m": [0.06, 0.06, 0.71], "up": "+z", "front": "-y"},
    ],
    "instances": [
        {"id": "top", "part": "top"},
        *({"id": f"leg_{index}", "part": "leg"} for index in range(1, 5)),
    ],
    "joints": [
        *({"a": {"instance": "top", "uv": [0.1 * index, 0.1], "normal": "+z"},
           "b": {"instance": f"leg_{index}", "uv": [0.5, 1.0], "normal": "+z"}} for index in range(1, 5)),
    ],
}


def _planner_step(session: str = "s1") -> PipelineStep:
    return PipelineStep(
        id=f"{session}_planner", name="Assembly Planning", agent="generative",
        function="assembly_plan", result={"assembly_plan": FOUR_SUPPORTS},
    )


def _plan() -> ExecutionPlan:
    plan = ExecutionPlan(session_id="s1", user_prompt="table with four legs", branch=PipelineBranch.ASSEMBLY)
    plan.steps.append(_planner_step())
    return plan


# --------------------------------------------------------------------------- stable keys


def test_a_key_is_stable_across_attempts_and_distinct_per_operation() -> None:
    first = StepKey(Pass.BUILD_PRIMARY, "leg", "geometry", "revolve")
    second = StepKey(Pass.BUILD_PRIMARY, "leg", "geometry", "revolve")

    assert str(first) == str(second) == "build_primary/leg/geometry/revolve"
    # The attempt identifier is not part of the key; only the work is.
    assert "s1" not in str(first)
    assert str(StepKey(Pass.BUILD_PRIMARY, "leg", "geometry", "loft")) != str(first)
    assert str(StepKey(Pass.SURFACE, "leg", "material")) != str(first)


@pytest.mark.parametrize("bad", ["", "with/slash", "with\x00nul"])
def test_a_key_rejects_ambiguous_scopes(bad: str) -> None:
    with pytest.raises(ValueError):
        StepKey(Pass.PLAN, bad, "geometry")


# --------------------------------------------------------------------------- shared designs


def test_four_identical_supports_are_one_design_and_four_placements() -> None:
    reuse = design_reuse(FOUR_SUPPORTS)
    placements = instance_placements(FOUR_SUPPORTS)

    assert reuse == {"top": 1, "leg": 4}
    assert len(placements) == 5
    assert sum(1 for item in placements if item["design"] == "leg") == 4


def test_the_dag_builds_geometry_once_per_design_and_checks_every_placement() -> None:
    plan = _plan()
    planner = plan.steps[0]
    planner.pass_name = Pass.PLAN.value
    planner.key = "plan/assembly/decompose"
    planner.executor = Executor.LLM.value
    Orchestrator._add_assembly_steps(plan, planner, geometry=True, materials=True, composition=True)

    by_function: dict[str, list[PipelineStep]] = {}
    for step in plan.steps:
        by_function.setdefault(step.function, []).append(step)

    assert len(by_function["assembly_part_geometry"]) == 2, "one geometry node per design"
    assert len(by_function["assembly_placement_check"]) == 5, "one placement check per instance"
    assert len(by_function["assembly_part_material"]) == 2
    leg_geometry = [step for step in by_function["assembly_part_geometry"] if step.params["part"] == "leg"]
    assert len(leg_geometry) == 1
    # Every leg placement reuses that single geometry node.
    leg_placements = [step for step in by_function["assembly_placement_check"]
                      if step.params["design"] == "leg"]
    assert {step.params["geometry"] for step in leg_placements} == {leg_geometry[0].id}
    assert {step.params["reuse_count"] for step in leg_placements} == {4}


def test_every_node_carries_its_pass_key_and_executor() -> None:
    plan = _plan()
    planner = plan.steps[0]
    planner.pass_name = Pass.PLAN.value
    planner.key = "plan/assembly/decompose"
    planner.executor = Executor.LLM.value
    Orchestrator._add_assembly_steps(plan, planner, geometry=True, materials=True, composition=True)

    for step in plan.steps[1:]:
        assert step.pass_name in {item.value for item in Pass}
        assert step.key and step.key.startswith(step.pass_name)
        assert step.executor in {item.value for item in Executor}
    composition = next(step for step in plan.steps if step.function == "assembly_compose")
    assert composition.pass_name == Pass.EXPORT.value


# --------------------------------------------------------------------------- gates


def test_a_clean_gate_set_lets_expensive_passes_start() -> None:
    checks = {"silhouette": "ok", "solid": "ok", "layout": "ok"}
    for pass_name in EXPENSIVE_PASSES:
        assert gate_blocks(pass_name, checks=checks) is None


def test_a_rejected_silhouette_blocks_bake_review_and_export() -> None:
    checks = {"silhouette": "rejected", "solid": "ok", "layout": "ok"}
    for pass_name in (Pass.BAKE, Pass.REVIEW, Pass.EXPORT):
        assert gate_blocks(pass_name, checks=checks) is not None
    # A surface may still proceed: it does not need the silhouette.
    assert gate_blocks(Pass.SURFACE, checks=checks) is None


def test_an_open_solid_blocks_surface_and_everything_after_it() -> None:
    checks = {"silhouette": "ok", "solid": "rejected", "layout": "ok"}
    for pass_name in EXPENSIVE_PASSES:
        assert gate_blocks(pass_name, checks=checks) is not None


def test_a_tracked_run_cannot_skip_acceptance_by_omission() -> None:
    tracked = {"solid": "ok"}
    assert gate_blocks(Pass.BAKE, checks=tracked, strict=True) is not None
    # An untracked legacy run keeps its historical order.
    assert gate_blocks(Pass.BAKE, checks={}) is None
    with pytest.raises(GateBlocked, match="blocked"):
        require_pass_boundary(Pass.BAKE, checks=tracked, strict=True)


def test_a_blocked_pass_never_executes_its_step() -> None:
    orch = Orchestrator.__new__(Orchestrator)
    step = PipelineStep(
        id="s1_material_leg", name="Part Material: leg", agent="generative",
        function="assembly_part_material", pass_name=Pass.BAKE.value, key="bake/leg/material",
    )
    context = _Context()
    context.metadata["gates"] = {"silhouette": "rejected", "solid": "ok", "layout": "ok"}

    asyncio.run(orch._execute_step(step, context))

    assert step.status is StepStatus.SKIPPED
    assert step.outcome == Outcome.BLOCKED.value
    assert "silhouette is rejected" in (step.error or "")


def _Context():  # noqa: N802 - tiny local stand-in for ExecutionContext
    from shapeforge.types import ExecutionContext

    return ExecutionContext(session_id="s1", user_prompt="table", branch=PipelineBranch.ASSEMBLY)


# --------------------------------------------------------------------------- graph validity


def _spec(key: StepKey, *depends: StepKey) -> NodeSpec:
    return NodeSpec(key=key, name=str(key), executor=Executor.LLM, depends_on=tuple(map(str, depends)))


def test_a_valid_graph_is_accepted_and_ordered() -> None:
    plan_key = StepKey(Pass.PLAN, "table", "decompose")
    geometry = StepKey(Pass.BUILD_PRIMARY, "leg", "geometry")
    nodes = validate_dag([_spec(plan_key), _spec(geometry, plan_key)])
    assert [node.id for node in nodes] == [str(plan_key), str(geometry)]


def test_a_duplicate_key_is_rejected() -> None:
    key = StepKey(Pass.PLAN, "table", "decompose")
    with pytest.raises(DagError, match="duplicate"):
        validate_dag([_spec(key), _spec(key)])


def test_a_missing_dependency_is_rejected() -> None:
    missing = StepKey(Pass.PLAN, "table", "decompose")
    with pytest.raises(DagError, match="unknown"):
        validate_dag([_spec(StepKey(Pass.BUILD_PRIMARY, "leg", "geometry"), missing)])


def test_a_cycle_is_rejected() -> None:
    left = StepKey(Pass.PLAN, "a", "x")
    right = StepKey(Pass.PLAN, "b", "y")
    with pytest.raises(DagError, match="cycle"):
        validate_dag([_spec(left, right), _spec(right, left)])


def test_a_backward_edge_is_rejected_as_a_repair_edge() -> None:
    """A repair must be a new revision of the subgraph, never a backward edge."""
    later = StepKey(Pass.EXPORT, "table", "compose")
    earlier = StepKey(Pass.PLAN, "table", "decompose")
    with pytest.raises(DagError, match="later pass|backward"):
        validate_dag([_spec(earlier, later), _spec(later)])


def test_the_expansion_limit_is_enforced() -> None:
    nodes = [_spec(StepKey(Pass.PLAN, f"part{i}", "decompose")) for i in range(4)]
    assert len(validate_dag(nodes, limit=4)) == 4
    with pytest.raises(DagError, match="limit"):
        validate_dag(nodes, limit=3)


# --------------------------------------------------------------------------- evidence


def test_the_report_recovers_the_real_execution_order() -> None:
    base = datetime(2026, 1, 1, 12, 0, 0)
    steps = [
        PipelineStep(id="c", name="Compose", agent="g", function="f", status=StepStatus.COMPLETED,
                     pass_name=Pass.EXPORT.value, key="export/t/compose",
                     started_at=base + timedelta(seconds=3), completed_at=base + timedelta(seconds=4)),
        PipelineStep(id="a", name="Plan", agent="g", function="f", status=StepStatus.COMPLETED,
                     pass_name=Pass.PLAN.value, key="plan/t/decompose",
                     started_at=base, completed_at=base + timedelta(seconds=1)),
        PipelineStep(id="b", name="Geometry", agent="g", function="f", status=StepStatus.SKIPPED,
                     pass_name=Pass.BAKE.value, key="bake/t/bake", outcome=Outcome.BLOCKED.value),
    ]
    summary = execution_summary(steps)

    assert summary["executed"] == ["a", "c"], "order follows real timestamps, not declaration"
    assert summary["blocked"] == ["b"]
    assert summary["by_pass"] == {"bake": 1, "export": 1, "plan": 1}
    first = summary["order"][0]
    assert first["duration_s"] == 1.0 and first["key"] == "plan/t/decompose"


def test_the_real_assembled_graph_is_valid_and_has_no_backward_edges() -> None:
    """The graph the orchestrator builds must satisfy its own validator."""
    plan = _plan()
    planner = plan.steps[0]
    planner.pass_name = Pass.PLAN.value
    planner.key = "plan/assembly/decompose"
    planner.executor = Executor.LLM.value
    Orchestrator._add_assembly_steps(plan, planner, geometry=True, materials=True, composition=True)

    # The validator works on step ids; rebuild the graph from the real steps.
    from shapeforge.assembly_passes import _reject_cycles

    ids = {step.id: step for step in plan.steps}
    for step in plan.steps:
        for dependency in step.depends_on:
            assert dependency in ids, f"{step.id} depends on unknown {dependency}"
            upstream = ids[dependency]
            assert Pass(upstream.pass_name).order <= Pass(step.pass_name).order, (
                f"{step.id} depends on later pass {dependency}")
    _reject_cycles({step.id: NodeSpec(
        key=StepKey(Pass(step.pass_name), "x", "y"), name=step.name,
        executor=Executor(step.executor), depends_on=tuple(step.depends_on)) for step in plan.steps})

    # Declarations also follow pass order, so a reader sees build_primary first.
    positions = [Pass(step.pass_name).order for step in plan.steps]
    assert positions == sorted(positions)


def test_a_failed_blockout_skips_subdivision_before_it_allocates() -> None:
    """The most expensive pass, detail, must not start on a rejected blockout."""
    checks = {"silhouette": "rejected", "solid": "ok", "layout": "ok"}
    assert gate_blocks(Pass.DETAIL, checks=checks) is not None
    assert Pass.DETAIL in EXPENSIVE_PASSES

    orch = Orchestrator.__new__(Orchestrator)
    step = PipelineStep(
        id="s1_detail_top", name="Refine top", agent="generative",
        function="assembly_part_detail", pass_name=Pass.DETAIL.value, key="detail/top/subdivide",
    )
    context = _Context()
    context.metadata["gates"] = checks

    asyncio.run(orch._execute_step(step, context))

    assert step.status is StepStatus.SKIPPED
    assert step.outcome == Outcome.BLOCKED.value
    assert "silhouette is rejected" in (step.error or "")


def test_an_open_solid_stops_subdivision_and_uv_too() -> None:
    open_solid = {"silhouette": "ok", "solid": "rejected", "layout": "ok"}
    for pass_name in (Pass.DETAIL, Pass.SURFACE):
        assert gate_blocks(pass_name, checks=open_solid) is not None
    # A detail step needs no layout verdict, so an unverified layout alone is not a stop.
    assert gate_blocks(Pass.DETAIL, checks={"silhouette": "ok", "solid": "ok"}) is None


def test_the_trace_names_causal_parents_not_just_timestamps() -> None:
    parent = PipelineStep(id="p", name="Plan", agent="g", function="f", status=StepStatus.COMPLETED,
                          pass_name=Pass.PLAN.value, key="plan/t/decompose",
                          started_at=datetime(2026, 1, 1), completed_at=datetime(2026, 1, 1, 0, 0, 1))
    child = PipelineStep(id="c", name="Geometry", agent="g", function="f", status=StepStatus.COMPLETED,
                         pass_name=Pass.BUILD_PRIMARY.value, key="build_primary/leg/geometry",
                         depends_on=["p"],
                         started_at=datetime(2026, 1, 1, 0, 0, 2),
                         completed_at=datetime(2026, 1, 1, 0, 0, 3))

    summary = execution_summary([child, parent])
    geometry = next(item for item in summary["order"] if item["id"] == "c")
    assert geometry["depends_on"] == ["p"]
    assert geometry["parents"] == ["plan/t/decompose"]


# --------------------------------------------------------------------------- live graph enforcement


def _live_plan():
    plan = ExecutionPlan(session_id="s1", user_prompt="table", branch=PipelineBranch.ASSEMBLY)
    planner = _planner_step()
    planner.pass_name = Pass.PLAN.value
    planner.key = "plan/assembly/decompose"
    planner.executor = Executor.LLM.value
    plan.steps.append(planner)
    Orchestrator._add_assembly_steps(plan, planner, geometry=True, materials=True, composition=True)
    return plan, planner


def test_the_orchestrator_graph_passes_its_own_validator() -> None:
    from shapeforge.assembly_passes import validate_steps

    plan, _ = _live_plan()
    validate_steps(plan.steps)  # must not raise


@pytest.mark.parametrize("mutation", ["duplicate", "unknown", "backward"])
def test_actual_graph_mutations_are_rejected(mutation: str) -> None:
    from shapeforge.assembly_passes import DagError, validate_steps

    plan, _ = _live_plan()
    if mutation == "duplicate":
        plan.steps[3].key = plan.steps[2].key
    elif mutation == "unknown":
        plan.steps[3].depends_on = ["does-not-exist"]
    else:
        plan.steps[3].depends_on = [f"{plan.session_id}_compose"]

    with pytest.raises(DagError):
        validate_steps(plan.steps)


def test_a_blockout_node_precedes_designs_and_records_its_gates() -> None:
    plan, planner = _live_plan()
    blockout = next(step for step in plan.steps if step.function == "assembly_blockout")
    assert blockout.pass_name == Pass.BLOCKOUT.value
    assert blockout.depends_on == [planner.id]
    designs = [step for step in plan.steps if step.function == "assembly_part_geometry"]
    assert all(step.depends_on == [blockout.id] for step in designs)


def test_a_detail_node_is_skipped_when_the_silhouette_is_rejected() -> None:
    orch = Orchestrator.__new__(Orchestrator)
    step = PipelineStep(id="d", name="Detail", agent="generative", function="assembly_part_detail",
                        pass_name=Pass.DETAIL.value, key="detail/leg/detail")
    context = _Context()
    context.metadata["gates"] = {"silhouette": "rejected", "solid": "ok"}
    asyncio.run(orch._execute_step(step, context))
    assert step.status is StepStatus.SKIPPED and step.outcome == Outcome.BLOCKED.value


def test_executors_declare_a_time_ceiling_and_inputs() -> None:
    for executor in Executor:
        assert executor.max_seconds > 0
        assert executor.inputs
        assert executor.resource and executor.stops


def test_the_four_outcomes_are_distinguishable() -> None:
    assert {item.value for item in Outcome} == {
        "not_needed", "cached", "blocked", "cancelled", "refused",
    }
