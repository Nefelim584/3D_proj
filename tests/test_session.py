"""Tests for the JSON session/context store and checkpoints."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path

from shapeforge.session import SessionStore
from shapeforge.types import (
    ExecutionContext,
    ExecutionPlan,
    PipelineBranch,
    PipelineStep,
    StepStatus,
)


def make_plan(session_id: str = "session-a") -> ExecutionPlan:
    return ExecutionPlan(
        session_id=session_id,
        user_prompt="build a table",
        branch=PipelineBranch.GENERATIVE,
        steps=[
            PipelineStep(
                id=f"{session_id}_planner",
                name="Plan",
                agent="generative",
                function="planner_plan",
                params={"prompt": "table"},
                status=StepStatus.COMPLETED,
                result={"plan": {"nodes": []}},
                started_at=datetime(2026, 11, 30, 10, 0),
                completed_at=datetime(2026, 11, 30, 10, 1),
            ),
            PipelineStep(
                id=f"{session_id}_render",
                name="Render",
                agent="generative",
                function="render_scene",
                depends_on=[f"{session_id}_planner"],
            ),
        ],
        metadata={"output_dir": "out"},
    )


def make_context(session_id: str = "session-a") -> ExecutionContext:
    return ExecutionContext(
        session_id=session_id,
        user_prompt="build a table",
        branch=PipelineBranch.KITBASH,
        variables={"limit": 10},
        artifacts={"planner": {"plan": {"nodes": []}}},
        metadata={"note": "test"},
    )


def test_plan_round_trip(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    plan = make_plan()

    store.save_plan(plan)
    loaded = store.load_plan(plan.session_id)

    assert loaded is not None
    assert loaded.user_prompt == "build a table"
    assert loaded.branch == PipelineBranch.GENERATIVE
    assert loaded.metadata == {"output_dir": "out"}
    assert [step.id for step in loaded.steps] == [step.id for step in plan.steps]
    assert loaded.steps[0].status == StepStatus.COMPLETED
    assert loaded.steps[0].result == {"plan": {"nodes": []}}
    assert loaded.steps[0].started_at == datetime(2026, 11, 30, 10, 0)
    assert loaded.steps[1].depends_on == [plan.steps[0].id]
    assert store.load("missing") is None


def test_context_round_trip_and_cache_eviction(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions", cache_size=2)
    for session_id in ("one", "two", "three"):
        store.save_context(make_context(session_id))

    loaded = store.load_context("one")
    assert loaded is not None
    assert loaded.branch == PipelineBranch.KITBASH
    assert loaded.variables == {"limit": 10}
    assert loaded.artifacts["planner"]["plan"] == {"nodes": []}
    assert store.load_context("missing") is None


def test_checkpoints_round_trip_and_malformed(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    context = make_context()
    context.metadata["step"] = "layout"

    store.checkpoint(context, "layout")
    checkpoints = store.list_checkpoints(context.session_id)
    assert len(checkpoints) == 1
    assert checkpoints[0]["step_id"] == "layout"
    assert checkpoints[0]["file"].endswith("_checkpoint_layout.json")

    loaded = store.load_checkpoint(context.session_id, "layout")
    assert loaded is not None
    assert loaded.metadata["step"] == "layout"
    assert loaded.artifacts == context.artifacts
    assert store.load_checkpoint(context.session_id, "missing") is None

    broken = tmp_path / "sessions" / f"{context.session_id}_checkpoint_broken.json"
    broken.write_text("{not json", encoding="utf-8")
    assert len(store.list_checkpoints(context.session_id)) == 1
    assert store.load_checkpoint(context.session_id, "broken") is None


def test_session_listing_info_delete_and_cleanup(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    for session_id in ("old", "new"):
        plan = make_plan(session_id)
        store.save_plan(plan)
        store.save_context(make_context(session_id))

    assert store.list_sessions() == ["new", "old"]
    info = store.get_session_info("new")
    assert info is not None
    assert info["type"] in {"plan", "context"}
    assert info["step_count"] in {0, 2}
    assert store.get_session_info("missing") is None

    old_file = tmp_path / "sessions" / "old.json"
    ancient = (datetime.now() - timedelta(days=60)).timestamp()
    os.utime(old_file, (ancient, ancient))
    store.checkpoint(make_context("new"), "step")
    assert store.delete_session("old") is True
    assert store.delete_session("old") is False
    assert store.list_sessions() == ["new"]

    for index in range(3):
        store.save_context(make_context(f"extra-{index}"))
    deleted = store.cleanup_old_sessions(max_age_days=3650, max_sessions=1)
    assert deleted >= 1
    assert len(store.list_sessions()) <= 1


def test_corrupt_session_file_is_ignored(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    path = tmp_path / "sessions" / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    assert store.load("broken") is None
    assert store.load_plan("broken") is None
    assert store.get_session_info("broken") is None


def test_direct_store_writes_atomic_json(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    store.save_context(make_context("atomic"))
    payload = json.loads((tmp_path / "sessions" / "atomic.json").read_text())
    assert payload["type"] == "context"
    assert payload["branch"] == "kitbash"
    assert not list((tmp_path / "sessions").glob("*.tmp"))
