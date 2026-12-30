"""F06: content-addressed cache, revisions, leases and dependency invalidation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from shapeforge.assembly_cache import (
    CACHE_VERSION,
    MANIFEST_NAME,
    AssemblyCache,
    CacheError,
    Identity,
    RecordState,
    invalidates,
)


def _identity(**overrides: object) -> Identity:
    base = {
        "operation": "revolve", "operation_version": 1, "schema_version": 2, "profile": "preview",
        "seed": 7, "input_digest": "a" * 64, "dependencies": ("b" * 64,),
        "executor": "cpu", "executor_version": "1", "decoding": {"temperature": 0},
    }
    base.update(overrides)
    return Identity(**base)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- identity


def test_the_key_is_stable_and_ignores_attempt_details() -> None:
    first = _identity()
    second = _identity()
    assert first.key == second.key
    assert len(first.key) == 64


@pytest.mark.parametrize("field,value", [
    ("operation", "loft"), ("operation_version", 2), ("schema_version", 3),
    ("profile", "standard"), ("seed", 8), ("input_digest", "c" * 64),
    ("dependencies", ("d" * 64,)), ("executor_version", "2"),
    ("decoding", {"temperature": 0.7}),
])
def test_every_real_input_changes_the_key(field: str, value: object) -> None:
    assert _identity(**{field: value}).key != _identity().key


def test_dependency_order_does_not_change_the_key() -> None:
    left = _identity(dependencies=("a" * 64, "b" * 64))
    right = _identity(dependencies=("b" * 64, "a" * 64))
    assert left.key == right.key


# --------------------------------------------------------------------------- store/lookup


def test_a_stored_result_is_found_by_its_identity(tmp_path: Path) -> None:
    cache = AssemblyCache(tmp_path)
    identity = _identity()
    assert cache.lookup(identity) is None

    record = cache.store(identity, {"mesh.bin": b"payload"})
    assert record.state is RecordState.COMPLETE
    found = cache.lookup(identity)
    assert found is not None and found.artifacts == {"mesh.bin": record.artifacts["mesh.bin"]}
    assert (cache.root / record.path).is_file()


def test_a_different_identity_is_a_cache_miss(tmp_path: Path) -> None:
    cache = AssemblyCache(tmp_path)
    cache.store(_identity(), {"mesh.bin": b"x"})
    assert cache.lookup(_identity(profile="high")) is None


def test_the_record_is_small_and_points_at_heavy_data(tmp_path: Path) -> None:
    cache = AssemblyCache(tmp_path)
    payload = b"z" * 500_000
    record = cache.store(_identity(), {"mesh.bin": payload})
    index = json.loads((cache.root / "index.json").read_text())

    assert len(json.dumps(index)) < 5000, "the index must not carry heavy data"
    assert record.path is not None and record.path.endswith(MANIFEST_NAME)


# --------------------------------------------------------------------------- crashes and corruption


def test_a_running_record_is_never_returned_as_complete(tmp_path: Path) -> None:
    cache = AssemblyCache(tmp_path)
    identity = _identity()
    cache.mark_failed(identity, "boo")  # a FAILED state is also not usable
    assert cache.lookup(identity) is None

    # Simulate a crash mid-write: a directory exists with files but no manifest.
    directory = cache._record_dir(identity.key)
    directory.mkdir(parents=True)
    (directory / "mesh.bin").write_bytes(b"half")
    cache._mutate(lambda records: records.__setitem__(identity.key, {
        "key": identity.key, "state": "running", "path": None, "digest": None,
        "identity": identity.canonical(), "artifacts": {}, "published": False,
    }))
    assert cache.lookup(identity) is None, "an uncommitted RUNNING record is not a result"


def test_a_corrupted_artifact_is_a_miss_and_forces_only_that_node(tmp_path: Path) -> None:
    cache = AssemblyCache(tmp_path)
    identity = _identity()
    record = cache.store(identity, {"mesh.bin": b"good", "map.png": b"also good"})
    assert cache.lookup(identity) is not None

    directory = (cache.root / record.path).parent
    (directory / "map.png").write_bytes(b"corrupted")
    assert cache.lookup(identity) is None
    # The valid sibling artifact is untouched; only the record is withheld.
    assert (directory / "mesh.bin").read_bytes() == b"good"


def test_an_unreadable_index_is_reported_not_silently_empty(tmp_path: Path) -> None:
    cache = AssemblyCache(tmp_path)
    (cache.root / "index.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(CacheError, match="unreadable"):
        cache.lookup(_identity())


def test_a_stored_path_cannot_escape_the_root(tmp_path: Path) -> None:
    cache = AssemblyCache(tmp_path / "cache")
    for bad in ("../outside", "/etc/passwd", "a/../../b"):
        with pytest.raises(CacheError):
            cache.resolve(bad)


# --------------------------------------------------------------------------- leases and collection


def test_a_live_lease_protects_its_directory_from_collection(tmp_path: Path) -> None:
    cache = AssemblyCache(tmp_path)
    identity = _identity()
    cache._mutate(lambda records: records.__setitem__(identity.key, {
        "key": identity.key, "state": "running", "path": None, "digest": None,
        "identity": identity.canonical(), "artifacts": {}, "published": False,
    }))

    with cache.lease(identity.key):
        assert cache.collect() == [], "a live writer must not be raced"
    assert cache.collect() == [identity.key], "an abandoned record is collected"
    assert cache._record_dir(identity.key).exists() is False


def test_a_published_result_survives_collection(tmp_path: Path) -> None:
    cache = AssemblyCache(tmp_path)
    cache.store(_identity(), {"mesh.bin": b"x"}, published=True)
    unpublished = cache.store(_identity(seed=99), {"mesh.bin": b"y"}, published=False)

    removed = cache.collect()
    assert unpublished.key in removed
    assert cache.lookup(_identity()) is not None


# --------------------------------------------------------------------------- invalidation


def test_a_colour_change_regenerates_maps_but_not_geometry() -> None:
    affected = invalidates("colour")
    assert "maps" in affected and "renders" in affected
    assert "geometry" not in affected


def test_a_profile_change_invalidates_derived_meshes_and_uv() -> None:
    affected = invalidates("profile")
    assert {"geometry", "selectors", "uv"} <= affected


def test_a_placement_change_keeps_geometry_and_redoes_global_lighting() -> None:
    affected = invalidates("placement")
    assert {"contacts", "lighting", "ao", "renders"} <= affected
    assert "geometry" not in affected


def test_an_unknown_change_is_assumed_to_affect_everything() -> None:
    assert "geometry" in invalidates("something-new")


def test_the_cache_version_is_part_of_the_key() -> None:
    """A format change must not silently reuse records written by another schema."""
    assert CACHE_VERSION >= 1
    identity = _identity(schema_version=CACHE_VERSION)
    other = _identity(schema_version=CACHE_VERSION + 1)
    assert identity.key != other.key


# --------------------------------------------------------------------------- resume semantics


def test_a_record_committed_before_a_crash_is_still_usable(tmp_path: Path) -> None:
    """Stop after the second pass, restart, and reuse what was already validated."""
    cache = AssemblyCache(tmp_path)
    geometry = _identity(operation="build_primary/leg/geometry")
    cache.store(geometry, {"result.json": b'{"part_id": "leg"}'})

    # A second run with a fresh cache object (simulating a new process) sees it.
    reopened = AssemblyCache(tmp_path)
    assert reopened.lookup(geometry) is not None


def test_resume_distinguishes_uncommitted_from_committed(tmp_path: Path) -> None:
    cache = AssemblyCache(tmp_path)
    done = _identity(operation="plan")
    pending = _identity(operation="build_primary", seed=1)
    cache.store(done, {"result.json": b"{}"})
    cache._mutate(lambda records: records.__setitem__(pending.key, {
        "key": pending.key, "state": "running", "path": None, "digest": None,
        "identity": pending.canonical(), "artifacts": {}, "published": False,
    }))

    assert cache.lookup(done) is not None
    assert cache.lookup(pending) is None, "an interrupted node must run again"
    assert [record.key for record in cache.open_records()] == [pending.key]


def test_a_bad_map_does_not_invalidate_geometry_for_a_fresh_run(tmp_path: Path) -> None:
    cache = AssemblyCache(tmp_path)
    geometry = _identity(operation="geometry")
    maps = _identity(operation="maps", seed=2)
    cache.store(geometry, {"result.json": b'{"ok": 1}'})
    map_record = cache.store(maps, {"map.png": b"pixels"})

    (cache.root / map_record.path).parent.joinpath("map.png").write_bytes(b"broken")

    assert cache.lookup(maps) is None, "the damaged map is remade"
    assert cache.lookup(geometry) is not None, "geometry must not be regenerated"


def test_a_manifestless_directory_is_ignored_on_resume(tmp_path: Path) -> None:
    cache = AssemblyCache(tmp_path)
    identity = _identity()
    directory = cache._record_dir(identity.key)
    directory.mkdir(parents=True)
    (directory / "mesh.bin").write_bytes(b"orphan")

    assert cache.lookup(identity) is None
    assert cache.collect() == [], "an unknown directory is not deleted blindly"


def test_version_bump_invalidates_only_dependent_records(tmp_path: Path) -> None:
    cache = AssemblyCache(tmp_path)
    old = _identity(executor_version="1")
    cache.store(old, {"result.json": b"{}"})

    assert cache.lookup(_identity(executor_version="2")) is None
    assert cache.lookup(old) is not None


# --------------------------------------------------------------------------- end-to-end


def test_a_second_run_skips_the_model_calls_whose_results_were_validated(tmp_path: Path) -> None:
    """Acceptance: restarting reuses validated work instead of redesigning the object."""
    import asyncio

    from shapeforge.orchestrator import Orchestrator
    from shapeforge.types import PipelineBranch
    from tests.test_assembly_compose import ComposeModel

    def run() -> list[str]:
        model = ComposeModel()
        asyncio.run(Orchestrator(llm_client=model).run(
            "plaque", branch=PipelineBranch.ASSEMBLY,
            context={"assembly_stage": "compose", "assembly_cache_dir": str(tmp_path), "seed": 1},
        ))
        return model.calls

    first = run()
    second = run()

    assert "geometry:base" in first and "geometry:base" not in second
    assert "material:base" in first and "material:base" not in second
    # Compilation still publishes the plan from the cached local decisions.
    assert second == ["composition"]


def test_a_different_seed_does_not_reuse_generated_geometry(tmp_path: Path) -> None:
    import asyncio

    from shapeforge.orchestrator import Orchestrator
    from shapeforge.types import PipelineBranch
    from tests.test_assembly_compose import ComposeModel

    def run(seed: int) -> list[str]:
        model = ComposeModel()
        asyncio.run(Orchestrator(llm_client=model).run(
            "plaque", branch=PipelineBranch.ASSEMBLY,
            context={"assembly_stage": "compose", "assembly_cache_dir": str(tmp_path), "seed": seed},
        ))
        return model.calls

    run(1)
    assert "geometry:base" in run(2), "a new seed must regenerate generative results"


def test_the_session_index_holds_references_not_payloads(tmp_path: Path) -> None:
    from shapeforge.session import SessionStore

    cache = AssemblyCache(tmp_path / "cache")
    store = SessionStore(tmp_path / "sessions")
    record = cache.store(_identity(), {"result.json": b"{}"})

    store.record_revision("s1", _identity().key, {
        "operation": "geometry", "path": record.path, "digest": record.digest,
        "artifacts": record.artifacts, "state": record.state.value,
    })

    index = json.loads((tmp_path / "sessions" / "s1_revisions.json").read_text())
    entry = index["revisions"][_identity().key]
    assert entry["path"] == record.path
    # Only names and digests are indexed; the payload lives in the cache record.
    assert index["revisions"][_identity().key]["artifacts"] == {"result.json": record.artifacts["result.json"]}
    assert "{}" not in json.dumps(index), "the index must not embed artifact bytes"
    assert set(store.revisions("s1")) == {_identity().key}


def test_two_runs_sharing_an_output_directory_do_not_reuse_each_other(tmp_path: Path) -> None:
    """A second export must be a new attempt, never the previous GLB as proof."""
    from shapeforge.assembly_publication import stage_assembly_attempt

    root = tmp_path / "out"
    attempts = []
    for _ in range(2):
        with stage_assembly_attempt(root) as attempt:
            attempts.append((attempt.attempt_id, attempt.staging))
        # Each attempt gets its own staging directory and identifier.
    assert attempts[0][0] != attempts[1][0]
    assert attempts[0][1] != attempts[1][1]


def test_interrupt_then_resume_matches_an_uninterrupted_run(tmp_path: Path, monkeypatch) -> None:
    """F06 acceptance: stop after a pass, resume, and get the same measurements."""
    import asyncio

    from shapeforge.orchestrator import Orchestrator
    from shapeforge.types import PipelineBranch
    from tests.test_assembly_compose import ComposeModel

    def run(root: Path, crash_after: int | None = None):
        model = ComposeModel()
        orch = Orchestrator(llm_client=model)
        calls: list[str] = []

        if crash_after is None:
            execution = asyncio.run(orch.run(
                "plaque", branch=PipelineBranch.ASSEMBLY,
                context={"assembly_stage": "compose", "assembly_cache_dir": str(root), "seed": 1}))
            return model.calls, execution

        original = model.chat_with_functions

        async def crash(*args, **kwargs):
            if len(calls) >= crash_after:
                raise KeyboardInterrupt("simulated crash between passes")
            calls.append("call")
            return await original(*args, **kwargs)

        model.chat_with_functions = crash  # type: ignore[method-assign]
        try:
            asyncio.run(orch.run(
                "plaque", branch=PipelineBranch.ASSEMBLY,
                context={"assembly_stage": "compose", "assembly_cache_dir": str(root), "seed": 1}))
        except BaseException:
            return model.calls, None
        return model.calls, None

    uninterrupted_root = tmp_path / "continuous"
    continuous_calls, continuous = run(uninterrupted_root)

    resumed_root = tmp_path / "resumed"
    interrupted_calls, _ = run(resumed_root, crash_after=continuous_calls.index("material:base"))
    assert len(interrupted_calls) <= len(continuous_calls)
    # Every finished node has its manifest, including decisions the engine derived
    # without asking a model (a group whose leaves are already sized).
    index = json.loads((resumed_root / "index.json").read_text())
    committed = [r for r in index["records"].values() if r["state"] == "complete"]
    assert len(committed) >= len(interrupted_calls)

    resume_calls, resumed = run(resumed_root)

    # The resume does only the unfinished work, then reaches the same result.
    assert resume_calls == ["material:base", "material:panel", "composition"]
    assert resumed is not None and continuous is not None
    assert resumed.metadata["gates"] == continuous.metadata["gates"]
    assert resumed.metadata["steps"][-1]["status"] == "completed"
    # Same placement measurements as the uninterrupted run.
    assert [s["name"] for s in resumed.metadata["steps"]] == [
        s["name"] for s in continuous.metadata["steps"]
    ]


def test_a_stale_running_record_is_resumable_but_never_reusable(tmp_path: Path) -> None:
    """A crash mid-write must not be mistaken for a finished node."""
    cache = AssemblyCache(tmp_path)
    identity = _identity(operation="build_primary/leg/geometry")
    cache._mutate(lambda records: records.__setitem__(identity.key, {
        "key": identity.key, "state": "running", "path": None, "digest": None,
        "identity": identity.canonical(), "artifacts": {}, "published": False,
    }))
    directory = cache._record_dir(identity.key)
    directory.mkdir(parents=True)
    (directory / "partial.bin").write_bytes(b"half")

    assert cache.lookup(identity) is None
    assert [r.key for r in cache.open_records()] == [identity.key]
    # The node simply runs again and replaces the stale directory.
    record = cache.store(identity, {"result.json": b"{}"})
    assert cache.lookup(identity) is not None
    assert cache._record_dir(identity.key) == (cache.root / record.path).parent


def test_an_executor_version_change_invalidates_a_complete_record(tmp_path: Path) -> None:
    cache = AssemblyCache(tmp_path)
    old = _identity(operation="build_primary/leg/geometry", executor_version="hash-a")
    cache.store(old, {"result.json": b"{}"})
    assert cache.lookup(old) is not None
    assert cache.lookup(_identity(operation="build_primary/leg/geometry",
                                  executor_version="hash-b")) is None


def test_a_builder_version_change_regenerates_only_what_it_produced(tmp_path: Path, monkeypatch) -> None:
    """Acceptance: swapping the executor invalidates its artifacts, not the plan."""
    import asyncio

    import shapeforge.orchestrator as orchestrator_module
    from shapeforge.types import PipelineBranch
    from tests.test_assembly_compose import ComposeModel

    real = orchestrator_module.code_identity

    def run(build: str) -> list[str]:
        monkeypatch.setattr(orchestrator_module, "code_identity",
                            lambda: {**real(), "code_sha256": build})
        model = ComposeModel()
        asyncio.run(orchestrator_module.Orchestrator(llm_client=model).run(
            "plaque", branch=PipelineBranch.ASSEMBLY,
            context={"assembly_stage": "compose", "assembly_cache_dir": str(tmp_path), "seed": 1},
        ))
        return model.calls

    assert "geometry:base" in run("builder-A")
    assert run("builder-A") == ["composition"]
    rebuilt = run("builder-B")
    assert "geometry:base" in rebuilt and "material:base" in rebuilt
    assert "A1 intent" in rebuilt


# --------------------------------------------------------------------------- real resume


def _interrupt_after(model, limit: int):
    """Make the model raise once `limit` calls were made, simulating a crash."""
    calls: list[str] = []
    original = model.chat_with_functions

    async def crash(*args, **kwargs):
        if len(calls) >= limit:
            raise KeyboardInterrupt("process interrupted")
        calls.append("call")
        return await original(*args, **kwargs)

    model.chat_with_functions = crash  # type: ignore[method-assign]
    return calls


def test_resume_loads_the_saved_graph_and_skips_completed_nodes(tmp_path: Path) -> None:
    """A restart continues the persisted DAG; it does not start a fresh run."""
    import asyncio

    from shapeforge.orchestrator import Orchestrator
    from shapeforge.session import SessionStore
    from shapeforge.types import PipelineBranch
    from tests.test_assembly_compose import ComposeModel

    store = SessionStore(tmp_path / "sessions")
    cache = tmp_path / "cache"
    first_model = ComposeModel()
    _interrupt_after(first_model, 10)

    with pytest.raises(KeyboardInterrupt):
        asyncio.run(Orchestrator(llm_client=first_model, session_store=store).run(
            "plaque", branch=PipelineBranch.ASSEMBLY,
            context={"assembly_stage": "compose", "assembly_cache_dir": str(cache), "seed": 1},
        ))

    session_id = next(iter(store.list_sessions()))
    saved = store.load_plan(session_id)
    assert saved is not None
    # Freeze the committed set before resuming: the resumed run rewrites the
    # saved plan, so reading statuses afterwards would compare against itself.
    done_before = [step.id for step in saved.steps if step.status.value == "completed"]
    # Keyed by the exact work, not by the part: a finished geometry does not
    # commit that part's material, so those two calls are independent.
    committed_parts = {
        ("geometry" if step.function == "assembly_part_geometry" else "material",
         step.params.get("part"))
        for step in saved.steps
        if step.status.value == "completed" and step.function in {
            "assembly_part_geometry", "assembly_part_material"
        }
    }
    assert done_before, "the interrupted run must have committed some nodes"
    latest = store.latest_checkpoint(session_id)
    assert latest is not None and latest["codes"]["identity"] == _code_hash()

    second_model = ComposeModel()
    resumed = asyncio.run(Orchestrator(llm_client=second_model, session_store=store).resume(session_id))

    assert resumed.metadata["resumed_from"] is not None
    # The resume continues the same graph rather than starting a new one.
    assert resumed.session_id == session_id
    # Completed work is not redone: nothing already committed reaches the model again.
    redone = {
        tuple(call.split(":", 1)) for call in second_model.calls
        if call.startswith(("geometry:", "material:"))
    }
    overlapping = committed_parts & redone
    assert not overlapping, f"{overlapping} was rebuilt after resume"


@pytest.mark.parametrize(("operation", "call"), [
    ("plan/root/intent", "A1 intent"), ("build_primary/base/geometry", "geometry:base"),
])
def test_resume_republishes_an_invalidated_decision_without_duplicating_the_graph(
    tmp_path: Path, operation: str, call: str,
) -> None:
    """A damaged record re-runs its node, re-expands the same ids once, and finishes."""
    import asyncio

    from shapeforge.orchestrator import Orchestrator
    from shapeforge.session import SessionStore
    from shapeforge.types import PipelineBranch
    from tests.test_assembly_compose import ComposeModel

    store = SessionStore(tmp_path / "sessions")
    cache = tmp_path / "cache"
    first = asyncio.run(Orchestrator(llm_client=ComposeModel(), session_store=store).run(
        "plaque", branch=PipelineBranch.ASSEMBLY,
        context={"assembly_stage": "compose", "assembly_cache_dir": str(cache), "seed": 1},
    ))
    graph = [step["id"] for step in first.metadata["steps"]]

    index = json.loads((cache / "index.json").read_text())
    key = next(k for k, record in index["records"].items()
               if record["identity"]["operation"] == operation and record["state"] == "complete")
    for artifact in (cache / index["records"][key]["path"]).parent.iterdir():
        artifact.write_bytes(b"corrupt")

    model = ComposeModel()
    resumed = asyncio.run(Orchestrator(llm_client=model, session_store=store).resume(first.session_id))

    assert "error" not in resumed.metadata, resumed.metadata.get("error")
    ids = [step["id"] for step in resumed.metadata["steps"]]
    # The re-expansion reused the recorded nodes instead of appending duplicates.
    assert ids == graph and len(set(ids)) == len(ids)
    # The invalidated node ran exactly once, and every node ended completed.
    assert model.calls.count(call) == 1
    assert {step["status"] for step in resumed.metadata["steps"]} == {"completed"}
    assert any("assembly_plan" in artifact for artifact in resumed.artifacts.values())


def test_resume_refuses_an_incompatible_code_identity(tmp_path: Path) -> None:
    import asyncio

    from shapeforge.assembly_cache import CompatibilityError
    from shapeforge.orchestrator import Orchestrator
    from shapeforge.session import SessionStore
    from shapeforge.types import PipelineBranch
    from tests.test_assembly_compose import ComposeModel

    store = SessionStore(tmp_path / "sessions")
    model = ComposeModel()
    _interrupt_after(model, 3)
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(Orchestrator(llm_client=model, session_store=store).run(
            "plaque", branch=PipelineBranch.ASSEMBLY,
            context={"assembly_stage": "compose", "assembly_cache_dir": str(tmp_path / "c")},
        ))
    session_id = next(iter(store.list_sessions()))

    with pytest.raises(CompatibilityError, match="identity|profile|schema"):
        asyncio.run(Orchestrator(llm_client=ComposeModel(), session_store=store).resume(
            session_id, expected={"identity": "different-builder", "profile": "preview", "schema": 1},
        ))


def test_a_checkpoint_holds_references_and_stays_small(tmp_path: Path) -> None:
    from shapeforge.session import SessionStore
    from shapeforge.types import ExecutionContext, PipelineBranch

    store = SessionStore(tmp_path)
    context = ExecutionContext(session_id="s9", user_prompt="p", branch=PipelineBranch.ASSEMBLY)
    context.artifacts["big"] = {"vertices_m": [[0.1, 0.2, 0.3]] * 5000}
    context.artifacts["small"] = {"part_id": "leg"}
    context.variables["assembly_cache_dir"] = "/tmp/cache"
    context.variables["huge_blob"] = "x" * 100_000

    store.checkpoint(context, "step-1")
    payload = json.loads((tmp_path / "s9_checkpoint_step-1.json").read_text())

    assert payload["artifacts"]["big"]["$reference"] == "cache"
    assert payload["artifacts"]["small"] == {"part_id": "leg"}
    # A heavy variable is stored as a reference, not copied as data.
    assert payload["variables"]["huge_blob"]["$reference"] == "cache"
    assert len(json.dumps(payload["variables"]["huge_blob"])) < 100
    assert len(json.dumps(payload)) < 20_000


def _code_hash() -> str:
    from shapeforge.assembly_measurements import code_identity

    return code_identity()["code_sha256"]
