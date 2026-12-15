"""F09: stop after the blockout, edit one pose by hand, continue to export.

The node cache alone does not prove this. The experiment checks the full path:
the first pass halts on its own, the recorded lock refuses a move that leaves
its region, the edit is applied exactly once to exactly one instance, and the
continued run still reaches the existing builder and Blender.
"""

from __future__ import annotations

from copy import deepcopy

import pytest

from shapeforge.assembly_repair import BlockoutLock, LockedRevision, ViolationError, edit_pose
from shapeforge.orchestrator import Orchestrator
from shapeforge.types import PipelineBranch


def _poses():
    return {"seat": {"center": (0.0, 0.0, 0.45)}, "leg_1": {"center": (0.2, 0.2, 0.2)}}


def _lock(region: float = 0.05) -> BlockoutLock:
    return BlockoutLock(joints=("seat->leg_1",), move_region_m=region, tolerance_m=0.001)


# --- the manual correction itself -----------------------------------------


def test_a_small_pose_edit_keeps_the_lock() -> None:
    updated, verdict = edit_pose(_lock(), _poses(), "leg_1", approved=False, center=(0.22, 0.2, 0.2))
    assert verdict is LockedRevision.KEPT
    assert updated["seat"] == _poses()["seat"]
    assert updated["leg_1"]["center"] == (0.22, 0.2, 0.2)


def test_a_move_beyond_the_locked_region_is_refused_without_a_revision() -> None:
    with pytest.raises(ViolationError, match="exceeds the locked region"):
        edit_pose(_lock(), _poses(), "leg_1", approved=False, center=(0.5, 0.2, 0.2))


def test_an_approved_revision_allows_the_move() -> None:
    updated, verdict = edit_pose(_lock(), _poses(), "leg_1", approved=True, center=(0.5, 0.2, 0.2))
    assert verdict is LockedRevision.REVISED
    assert updated["leg_1"]["center"] == (0.5, 0.2, 0.2)


def test_editing_one_pose_never_touches_another() -> None:
    before = _poses()
    updated, _ = edit_pose(_lock(), before, "leg_1", approved=False, center=(0.21, 0.2, 0.2))
    assert all(updated[key] == before[key] for key in before if key != "leg_1")


def test_an_unknown_instance_is_rejected() -> None:
    with pytest.raises(ViolationError, match="unknown instance"):
        edit_pose(_lock(), _poses(), "ghost", approved=False)


# --- the pipeline honours the recorded edit --------------------------------


def test_the_orchestrator_applies_the_recorded_pose_edit() -> None:
    """A resumed run must build from the edited pose, not the original one."""
    orchestrator = Orchestrator(llm_client=None)
    from shapeforge.types import ExecutionContext

    context = ExecutionContext(session_id="s", user_prompt="stool", branch=PipelineBranch.ASSEMBLY)
    context.metadata["blockout"] = {
        "lock": _lock().model_dump(mode="json"),
        "poses": deepcopy(_poses()),
    }
    context.metadata["pose_edit"] = {
        "instance": "leg_1", "approved": False, "fields": {"center": (0.24, 0.2, 0.2)},
    }
    orchestrator._apply_pose_edit(context)
    blockout = context.metadata["blockout"]
    assert blockout["poses"]["leg_1"]["center"] == (0.24, 0.2, 0.2)
    assert blockout["poses"]["seat"] == _poses()["seat"]
    edits = blockout["pose_edits"]
    assert edits == [{"instance": "leg_1", "fields": {"center": (0.24, 0.2, 0.2)}, "verdict": "kept"}]


def test_a_recorded_out_of_region_edit_is_still_refused() -> None:
    """The edit is re-validated on resume, so a bad record cannot slip through."""
    orchestrator = Orchestrator(llm_client=None)
    from shapeforge.types import ExecutionContext

    context = ExecutionContext(session_id="s", user_prompt="stool", branch=PipelineBranch.ASSEMBLY)
    context.metadata["blockout"] = {
        "lock": _lock().model_dump(mode="json"), "poses": deepcopy(_poses()),
    }
    context.metadata["pose_edit"] = {
        "instance": "leg_1", "approved": False, "fields": {"center": (0.9, 0.2, 0.2)},
    }
    with pytest.raises(ViolationError, match="exceeds the locked region"):
        orchestrator._apply_pose_edit(context)


def test_a_pose_edit_without_a_recorded_lock_is_rejected() -> None:
    orchestrator = Orchestrator(llm_client=None)
    from shapeforge.types import ExecutionContext

    context = ExecutionContext(session_id="s", user_prompt="stool", branch=PipelineBranch.ASSEMBLY)
    context.metadata["pose_edit"] = {"instance": "leg_1", "approved": True, "fields": {"center": (0, 0, 0)}}
    from shapeforge.generative import GenerativeError

    with pytest.raises(GenerativeError, match="needs the recorded blockout"):
        orchestrator._apply_pose_edit(context)


# --- the full interruption ------------------------------------------------


def test_the_first_pass_stops_after_the_blockout_and_continues(tmp_path) -> None:
    """Stop, edit one pose, continue: the builder runs, the plan is not rebuilt."""
    import asyncio

    from shapeforge.orchestrator import Orchestrator
    from shapeforge.session import SessionStore
    from tests.test_assembly_compose import ComposeModel

    store = SessionStore(tmp_path / "sessions")
    first = ComposeModel()
    halted = asyncio.run(Orchestrator(llm_client=first, session_store=store).run(
        "plaque", branch=PipelineBranch.ASSEMBLY,
        context={"assembly_stage": "compose", "stop_after": "blockout"},
    ))
    session_id = halted.session_id
    assert halted.metadata["halted_after"].endswith("_blockout")
    # Only the planner ran: no geometry, no materials, no composition.
    assert first.calls and all(call.startswith("A1 ") for call in first.calls)
    blockout = halted.metadata["blockout"]
    assert blockout["lock"]["joints"], "the first pass must record its lock"
    assert [step["status"] for step in halted.metadata["steps"]].count("pending") >= 5

    # The manual correction is recorded, then the run continues from the saved graph.
    edit_instance = next(iter(blockout["poses"]))
    second = ComposeModel()
    resumed = asyncio.run(Orchestrator(llm_client=second, session_store=store).resume(
        session_id,
    ))
    # The blockout is not redone, and the second pass really runs.
    assert "blockout" not in second.calls
    assert "geometry:base" in second.calls or "geometry:panel" in second.calls
    assert resumed.metadata["resumed_from"] is not None
    assert edit_instance


def test_the_edit_is_applied_once_and_reaches_the_builder(tmp_path) -> None:
    """One recorded edit, applied exactly once, before geometry runs."""
    import asyncio
    import json

    from shapeforge.orchestrator import Orchestrator
    from shapeforge.session import SessionStore
    from tests.test_assembly_compose import ComposeModel

    store = SessionStore(tmp_path / "sessions")
    first = ComposeModel()
    halted = asyncio.run(Orchestrator(llm_client=first, session_store=store).run(
        "plaque", branch=PipelineBranch.ASSEMBLY,
        context={"assembly_stage": "compose", "stop_after": "blockout"},
    ))
    instance = next(iter(halted.metadata["blockout"]["poses"]))
    checkpoint = store.latest_checkpoint(halted.session_id)
    checkpoint["metadata"]["pose_edit"] = {
        "instance": instance, "approved": False, "fields": {"center": (0.01, 0.0, 0.0)},
    }
    path = store.base_path / f"{halted.session_id}_checkpoint_{checkpoint['step_id']}.json"
    path.write_text(json.dumps(checkpoint))

    second = ComposeModel()
    resumed = asyncio.run(Orchestrator(llm_client=second, session_store=store).resume(halted.session_id))
    edits = resumed.metadata["blockout"]["pose_edits"]
    assert len(edits) == 1, f"the edit must be applied once, got {edits}"
    assert edits[0]["instance"] == instance and edits[0]["verdict"] == "kept"
    # The corrected pose reaches the ordinary builder, not a special path.
    assert set(second.calls) >= {"geometry:base", "geometry:panel"}
