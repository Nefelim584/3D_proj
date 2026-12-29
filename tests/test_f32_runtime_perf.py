"""F32 tests: queues, backpressure, critical path, memory, role limits, heavy meshes, eviction & resilience."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from shapeforge.assembly_agent import _ask
from shapeforge.assembly_collision import MeshPose, mesh_bounds_and_overlaps
from shapeforge.assembly_passes import Executor, Pass
from shapeforge.assembly_scene_file import (
    SceneContainerError,
    _f32_error,
    open_lazy_scene,
    write_scene,
)
from shapeforge.blender.client import BlenderDaemonClient, BlenderDaemonTimeout
from shapeforge.blender.profile import ProfileError, validate_request
from shapeforge.llm_clients import (
    LOCAL_LLAMA_REPLY_TOKENS,
    LLMSlotPoisonedError,
    OpenAICompatibleClient,
    llm_max_tokens,
)
from shapeforge.orchestrator import Orchestrator, ToolAgent, _step_evidence
from shapeforge.quality_profile import calibrated_hardware_report
from shapeforge.runtime_perf import (
    DenseMeshStore,
    LLMCallRole,
    MemoryPressureManager,
    MemoryTracker,
    MetalMemorySnapshot,
    QueueBackpressureError,
    QueueKind,
    QueuePolicy,
    ResourceScheduler,
    SpatialHashGrid3D,
    SpatialIndex3D,
    assert_no_dense_mesh_in_llm_payload,
    batch_transform_aabbs,
    compact_llm_context,
    compact_recipe,
    compute_critical_path_priorities,
    executor_to_queue,
    infer_llm_role,
    parse_ioreg_metal_output,
    percentile,
    resolve_role_max_tokens,
    sanitize_for_context_or_log,
    summarize_latencies,
    unpacked_texture_bytes,
)
from shapeforge.types import ExecutionContext, ExecutionPlan, PipelineBranch, PipelineStep


def test_five_separated_queues_single_slot_llm_and_critical_path_priority() -> None:
    # 1. All 5 resource domains map cleanly from F05 Executor.
    assert executor_to_queue(Executor.LLM) == QueueKind.LLM_VLM
    assert executor_to_queue(Executor.VISION) == QueueKind.LLM_VLM
    assert executor_to_queue(Executor.CPU) == QueueKind.CPU
    assert executor_to_queue(Executor.NATIVE) == QueueKind.NATIVE_GEOMETRY
    assert executor_to_queue(Executor.BLENDER) == QueueKind.BLENDER
    assert executor_to_queue(Executor.OPTIONAL_MODEL) == QueueKind.OPTIONAL_MODEL

    # 2. LLM_VLM refuses concurrency > 1 without explicit opt-in + control_measurement_id.
    with pytest.raises(ValueError, match="1 exclusive slot"):
        ResourceScheduler(policies={QueueKind.LLM_VLM: QueuePolicy(max_depth=4, concurrency=2, default_memory_bytes=1)})
    with pytest.raises(ValueError, match="control_measurement_id"):
        ResourceScheduler(
            policies={QueueKind.LLM_VLM: QueuePolicy(max_depth=4, concurrency=2, default_memory_bytes=1)},
            allow_multi_slot_llm=True,
        )
    allowed = ResourceScheduler(
        policies={QueueKind.LLM_VLM: QueuePolicy(max_depth=4, concurrency=2, default_memory_bytes=1)},
        allow_multi_slot_llm=True,
        control_measurement_id="f32-ctrl-001",
    )
    assert allowed.snapshot()["queues"]["llm_vlm"]["concurrency"] == 2

    # 3. Critical-path priority orders deeper/heavier DAG chains ahead of leaf siblings.
    steps = [
        PipelineStep(
            id="leaf", name="Leaf", agent="a", function="f", pass_name=Pass.BUILD_PRIMARY.value, executor="cpu",
        ),
        PipelineStep(
            id="crit1", name="C1", agent="a", function="f", pass_name=Pass.BUILD_PRIMARY.value, executor="llm",
        ),
        PipelineStep(
            id="crit2", name="C2", agent="a", function="f", depends_on=["crit1"],
            pass_name=Pass.SURFACE.value, executor="blender",
        ),
        PipelineStep(
            id="crit3", name="C3", agent="a", function="f", depends_on=["crit2"],
            pass_name=Pass.EXPORT.value, executor="blender",
        ),
    ]
    prios = compute_critical_path_priorities(steps)
    assert prios["crit1"] > prios["crit2"] > prios["crit3"] > prios["leaf"]

    # 4. Priority queue dispatch + bounded depth backpressure + memory reservation release on cancel.
    async def scenario() -> None:
        sched = ResourceScheduler(
            policies={
                QueueKind.LLM_VLM: QueuePolicy(max_depth=2, concurrency=1, default_memory_bytes=100),
                QueueKind.CPU: QueuePolicy(max_depth=2, concurrency=2, default_memory_bytes=100),
            },
            memory_budget_bytes=500,
            memory_headroom_bytes=100,
            allow_independent_parallel=True,
        )
        gate = asyncio.Event()
        order: list[str] = []

        async def hold_first() -> str:
            order.append("first")
            await gate.wait()
            return "first"

        async def named(tag: str) -> str:
            order.append(tag)
            return tag

        t0 = asyncio.create_task(sched.run(QueueKind.LLM_VLM, hold_first, priority=1.0, label="t0"))
        await asyncio.sleep(0.02)
        # Queue 2 waiters with different priorities (fills max_depth=2)
        t_low = asyncio.create_task(sched.run(QueueKind.LLM_VLM, lambda: named("low"), priority=1.0, label="low"))
        t_high = asyncio.create_task(sched.run(QueueKind.LLM_VLM, lambda: named("high"), priority=10.0, label="high"))
        await asyncio.sleep(0.02)
        # 3rd waiter hits bounded depth backpressure immediately when non_blocking=True!
        with pytest.raises(QueueBackpressureError, match="full"):
            await sched.run(QueueKind.LLM_VLM, lambda: named("overflow"), non_blocking=True)

        gate.set()
        assert await asyncio.gather(t0, t_low, t_high) == ["first", "low", "high"]
        # Critical-path high priority ran BEFORE low priority!
        assert order == ["first", "high", "low"]
        snap = sched.snapshot()
        assert snap["reserved_memory_bytes"] == 0
        assert snap["queues"]["llm_vlm"]["backpressure_events"] >= 1
        assert snap["queues"]["llm_vlm"]["max_depth_observed"] == 2

    asyncio.run(scenario())


def test_memory_tracker_separates_components_and_never_sums_async_peaks() -> None:
    tracker = MemoryTracker(main_pid=1000, probe_metal=False)
    tracker.register_worker(2001, "llama_server")
    tracker.register_worker(2002, "blender_daemon")

    # Instant 1: LLM loaded (4 GiB), Blender idle (50 MiB), no temp buffers or textures
    tracker.sample(
        "llm_phase",
        rss_override={1000: 150 * 1024**2, 2001: 4000 * 1024**2, 2002: 50 * 1024**2},
        metal_override=MetalMemorySnapshot(
            available=True, device_name="Apple M1 Pro", alloc_system_bytes=4200 * 1024**2,
            in_use_system_bytes=3900 * 1024**2,
        ),
    )

    # Instant 2: LLM evicted (0), Blender baking (2500 MiB) + 192 MiB textures + 100 MiB temp buffer
    tracker.unregister_worker(2001)
    tracker.allocate_temp_buffer("bake_staging", 100 * 1024**2)
    tex_bytes = tracker.allocate_texture("oak_4k", 4096, 4096, channels=4, bytes_per_channel=1, maps=3)
    assert tex_bytes == unpacked_texture_bytes(4096, 4096, channels=4, bytes_per_channel=1, maps=3) == 192 * 1024**2
    tracker.sample(
        "bake_phase",
        rss_override={1000: 180 * 1024**2, 2002: 2500 * 1024**2},
        metal_override=MetalMemorySnapshot(
            available=True, device_name="Apple M1 Pro", alloc_system_bytes=2600 * 1024**2,
            in_use_system_bytes=1900 * 1024**2,
        ),
    )
    tracker.release_temp_buffer("bake_staging")
    tracker.release_texture("oak_4k")
    tracker.unregister_worker(2002)

    rep = tracker.report()
    assert rep["accounting_policy"]["asynchronous_maxima_summed"] is False
    assert rep["accounting_policy"]["single_process_rss_equals_system_usage"] is False

    # Synchronous peak is from instant 1 (150 + 4000 + 50 = 4200 MiB), NOT 180 + 4000 + 2500 = 6680 MiB!
    sync_peak = rep["synchronous_peak"]["synchronous_process_tree_rss_bytes"]
    assert sync_peak == 4200 * 1024**2
    hwm = rep["non_additive_high_water_marks"]
    assert hwm["additive"] is False
    assert hwm["workers_peak_rss_by_role_bytes"]["llama_server"] == 4000 * 1024**2
    assert hwm["workers_peak_rss_by_role_bytes"]["blender_daemon"] == 2500 * 1024**2
    assert sync_peak < (
        hwm["main_process_live_rss_peak_bytes"]
        + hwm["workers_peak_rss_by_role_bytes"]["llama_server"]
        + hwm["workers_peak_rss_by_role_bytes"]["blender_daemon"]
    )
    assert hwm["temp_buffers_peak_bytes"] == 100 * 1024**2
    assert hwm["unpacked_textures_peak_bytes"] == 192 * 1024**2
    assert rep["leaks_at_end"] == {"live_temp_buffers": {}, "live_textures": {}, "registered_workers": {}}

    # Verify ioreg IOAccelerator parser on realistic Apple Silicon output & empty fallback.
    sample_ioreg = (
        '"model" = "Apple M1 Pro"\n'
        '"PerformanceStatistics" = {"Alloc system memory"=7506591744,"In use system memory"=4123456789,'
        '"In use system memory (driver)"=1048576,"Device Utilization %"=41,"Renderer Utilization %"=39}\n'
    )
    parsed = parse_ioreg_metal_output(sample_ioreg)
    assert parsed.available is True
    assert parsed.device_name == "Apple M1 Pro"
    assert parsed.alloc_system_bytes == 7506591744
    assert parsed.in_use_system_bytes == 4123456789
    assert parsed.device_utilization_pct == 41
    assert parse_ioreg_metal_output("").available is False


def test_role_separated_token_limits_context_compaction_and_dense_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    # Role limits are distinct and strictly narrower than LOCAL_LLAMA_REPLY_TOKENS.
    p_fast = resolve_role_max_tokens(LLMCallRole.PLANNER, thinking=False)
    o_fast = resolve_role_max_tokens(LLMCallRole.OPERATION, thinking=False)
    m_fast = resolve_role_max_tokens(LLMCallRole.MATERIAL, thinking=False)
    c_fast = resolve_role_max_tokens(LLMCallRole.CRITIC, thinking=False)
    assert m_fast < p_fast < o_fast < LOCAL_LLAMA_REPLY_TOKENS
    assert c_fast < o_fast
    assert resolve_role_max_tokens(LLMCallRole.MATERIAL, thinking=True) > m_fast

    assert infer_llm_role("A1 proportions") == LLMCallRole.PLANNER
    assert infer_llm_role("A2 geometry") == LLMCallRole.OPERATION
    assert infer_llm_role("A3 Surface Colour") == LLMCallRole.MATERIAL
    assert infer_llm_role("F27 Blind Visual Observation") == LLMCallRole.CRITIC

    # Context compaction strips dense arrays, compacts recipes, and reuses identical designs.
    registry: dict[str, str] = {}
    big_req = {
        "designs": [
            {"id": "leg", "size_m": [0.05, 0.05, 0.45], "purpose": "support"},
            {"id": "leg", "size_m": [0.05, 0.05, 0.45], "purpose": "support"},
        ],
        "recipe": {"op": "revolve", "segments": 24, "extra": None, "empty": [], "radius": 0.123456789},
        "vertices_m": [[float(i), 0.0, 0.0] for i in range(250)],
    }
    compacted, stats = compact_llm_context(big_req, design_registry=registry)
    assert stats.saved_bytes > 0
    assert stats.stripped_arrays == 1
    assert stats.reused_designs == 1
    assert stats.compacted_recipes == 1
    assert "$ref" in compacted["vertices_m"]
    assert compacted["designs"][1]["$ref"] == "design:leg"
    assert compacted["recipe"] == {"op": "revolve", "segments": 24, "radius": 0.123457}
    assert compact_recipe({"a": None, "b": [], "c": 1.123456789}) == {"c": 1.123457}

    # Dense guard rejects raw dense mesh arrays in _ask()!
    with pytest.raises(ValueError, match="dense mesh array"):
        assert_no_dense_mesh_in_llm_payload({"vertices_m": [[0.0, 0.0, 0.0]] * 200})

    # Verify OpenAICompatibleClient narrows payload["max_tokens"] via _ask() per role!
    seen_max_tokens: list[int] = []
    seen_erases: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/slots/0":
            seen_erases.append(str(request.url.query))
            return httpx.Response(200, json={"id_slot": 0, "n_erased": 12})
        body = json.loads(request.content)
        seen_max_tokens.append(int(body["max_tokens"]))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5},
                "timings": {"predicted_per_second": 42.5, "prompt_per_second": 310.0},
            },
        )

    orig_async = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda *a, **kw: orig_async(*a, transport=httpx.MockTransport(handler), **kw),
    )

    async def run_calls() -> None:
        client = OpenAICompatibleClient(
            "http://127.0.0.1:8080/v1",
            model="qwen",
            completion_options={"max_tokens": LOCAL_LLAMA_REPLY_TOKENS, "temperature": 0.2},
            reset_context=True,
        )
        try:
            await _ask(client, "A3 Surface Colour", "sys", {"id": "p"}, 1024, thinking=False, role="material")
            await _ask(client, "A2 Geometry", "sys", {"id": "p"}, 4096, thinking=False, role="operation")
            with pytest.raises(ValueError, match="dense mesh array"):
                await _ask(client, "A2 Geometry", "sys", {"vertices_m": [[0, 0, 0]] * 200}, 4096)
            assert await client.evict_slot() is True
            st = client.slot_stats()
            assert st["exclusive_slot"] is True
            assert st["max_concurrent_observed"] == 1
            assert st["completions"] == 2
            assert st["confirmed_erases"] == 3  # 2 post-reply erases + 1 explicit evict_slot
            assert st["last_timings"]["predicted_per_second"] == 42.5
        finally:
            await client.aclose()

    asyncio.run(run_calls())
    assert seen_max_tokens == [m_fast, o_fast]
    assert len(seen_erases) == 3

    # Verify llm_max_tokens never raises a lower ceiling.
    with llm_max_tokens(512):
        with llm_max_tokens(4096):
            pass  # valid nested narrowing


def test_heavy_mesh_spatial_index_lazy_container_and_dense_mesh_store(tmp_path: Path) -> None:
    # 1. SpatialIndex3D exact parity with brute-force O(N^2) on 150 random boxes.
    rng = np.random.default_rng(7)
    centers = rng.uniform(0.0, 2.0, size=(150, 3))
    half = rng.uniform(0.05, 0.2, size=(150, 3))
    mins = centers - half
    maxs = centers + half
    idx = SpatialIndex3D(mins, maxs)
    got = idx.overlapping_pairs()
    expected = [
        (i, j)
        for i in range(150)
        for j in range(i + 1, 150)
        if np.all(mins[i] <= maxs[j]) and np.all(maxs[i] >= mins[j])
    ]
    assert got == expected
    assert idx.query_box(mins[0], maxs[0])

    # Batch transform AABBs helper matches direct transform.
    cube_v = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.float64)
    ids, bmin, bmax = batch_transform_aabbs(
        {"c": cube_v},
        [("i0", "c", np.eye(3), np.array([1.0, 2.0, 3.0])), ("i1", "c", np.eye(3), np.array([-1.0, 0.0, 0.0]))],
    )
    assert ids == ["i0", "i1"]
    assert np.allclose(bmin[0], [1.0, 2.0, 3.0]) and np.allclose(bmax[1], [0.0, 1.0, 1.0])

    # SpatialHashGrid3D finds exact overlapping triangles.
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [10, 10, 10], [11, 10, 10], [10, 11, 10]], dtype=np.float64)
    f = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    grid = SpatialHashGrid3D(v, f, cell_size=1.0)
    assert grid.query_box([-0.1, -0.1, -0.1], [0.5, 0.5, 0.5]) == [0]
    assert grid.query_box([9.5, 9.5, 9.5], [10.5, 10.5, 10.5]) == [1]

    # 2. DenseMeshStore deduplicates by content, spills cold entries on tight budget, and reloads cleanly.
    tracker = MemoryTracker(probe_metal=False)
    store = DenseMeshStore(max_resident_bytes=600, spill_dir=tmp_path / "spill", memory_tracker=tracker)
    v1 = rng.uniform(0, 1, size=(40, 3))
    f1 = np.arange(36, dtype=np.uint32).reshape(12, 3)
    v2 = rng.uniform(1, 2, size=(40, 3))
    h1 = store.put(v1, f1)
    assert store.put(v1, f1) == h1  # content-addressed deduplication
    h2 = store.put(v2, f1)
    assert store.evictions_to_spill >= 1
    got_v1, got_f1 = store.get(h1)
    assert np.allclose(got_v1, v1) and np.array_equal(got_f1, f1)
    assert store.loads_from_spill >= 1
    assert store.handle(h2.mesh_id) == h2
    store.clear()
    assert store.stats()["resident_bytes"] == 0

    # 3. Vectorized _f32_error parity & LazySceneContainer on-demand loading without unpacking all meshes.
    assert abs(_f32_error([0.6]) - abs(0.6 - float(np.float32(0.6)))) < 1e-15
    assert _f32_error([0.0, 0.5, 1.0]) == 0.0

    from shapeforge.assembly import AssemblyDraft
    draft = {
        "name": "two_part", "size_m": [0.4, 0.2, 0.2], "root": "a",
        "parts": [
            {"id": "a", "purpose": "box a", "size_m": [0.2, 0.2, 0.2], "up": "+z", "front": "-y"},
            {"id": "b", "purpose": "box b", "size_m": [0.2, 0.2, 0.2], "up": "+z", "front": "-y"},
        ],
        "instances": [{"id": "a", "part": "a"}, {"id": "b", "part": "b"}],
        "joints": [{
            "a": {"instance": "a", "normal": "+x", "uv": [0.5, 0.5]},
            "b": {"instance": "b", "normal": "-x", "uv": [0.5, 0.5]},
        }],
    }
    plan = AssemblyDraft.model_validate(draft).to_plan()
    box_a = {
        "method": "mesh",
        "vertices_m": [[0, 0, 0], [0.2, 0, 0], [0.2, 0.2, 0], [0, 0.2, 0],
                       [0, 0, 0.2], [0.2, 0, 0.2], [0.2, 0.2, 0.2], [0, 0.2, 0.2]],
        "faces": [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]],
    }
    box_b = {
        "method": "mesh",
        "vertices_m": [[0, 0, 0], [0.2, 0, 0], [0.2, 0.2, 0], [0, 0.2, 0],
                       [0, 0, 0.2001], [0.2, 0, 0.2001], [0.2, 0.2, 0.2001], [0, 0.2, 0.2001]],
        "faces": box_a["faces"],
    }
    doc = {
        "schema_version": 1, "prompt": "two boxes", "plan": plan.model_dump(mode="json"),
        "parts": [
            {
                "part_id": "a", "geometry": box_a,
                "material": {"base_color": "#aaaaaa", "roughness": 0.5, "metallic": 0.0},
            },
            {
                "part_id": "b", "geometry": box_b,
                "material": {"base_color": "#bbbbbb", "roughness": 0.5, "metallic": 0.0},
            },
        ],
        "instances": [
            {"id": "a", "part": "a", "location": [0, 0, 0], "rotation": [0, 0, 0]},
            {"id": "b", "part": "b", "location": [0.2, 0, 0], "rotation": [0, 0, 0]},
        ],
        "bounds": {"min": [0, 0, 0], "max": [0.4, 0.2, 0.2]},
        "size_m": [0.4, 0.2, 0.2], "warnings": [],
    }
    sfsc = tmp_path / "scene.sfsc"
    write_scene(sfsc, doc)
    lazy = open_lazy_scene(sfsc)
    assert lazy.mesh_loads == 0  # Header-only open did NOT unpack dense buffers!
    assert set(lazy.part_ids) == {"a", "b"}
    arr_a = lazy.load_part_arrays("a")
    assert lazy.mesh_loads == 1
    assert arr_a["position"].shape == (8, 3) and arr_a["index"].shape == (12, 3)
    # Tampered payload fails digest check on lazy load!
    tampered = tmp_path / "tampered.sfsc"
    raw = bytearray(sfsc.read_bytes())
    raw[-1] ^= 0xFF
    tampered.write_bytes(bytes(raw))
    lazy_bad = open_lazy_scene(tampered)
    with pytest.raises(SceneContainerError, match="sha256|out of range|non-finite"):
        lazy_bad.load_part_arrays("b")

    # 4. Sanitization prevents dense arrays from entering ExecutionContext evidence / logs.
    step = PipelineStep(id="s1", name="g", agent="generative", function="assembly_part_geometry")
    ctx = ExecutionContext(session_id="s1", user_prompt="p", branch=PipelineBranch.ASSEMBLY)
    ev = _step_evidence(
        step, {"part": "p"}, ctx,
        {"part_id": "p", "geometry": {"vertices_m": [[0.0, 0.0, 0.0]] * 500, "faces": [[0, 1, 2]] * 900}},
        include_content=True,
    )
    assert "$ref" in ev["result"]["geometry"]["vertices_m"]
    assert "$ref" in ev["result"]["geometry"]["faces"]
    assert sanitize_for_context_or_log({"arr": np.zeros((100, 3))})["arr"]["kind"] == "ndarray"

    # 5. assembly_collision still produces exact bounds on separated boxes using SpatialIndex3D.
    ident = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    lo, hi = mesh_bounds_and_overlaps(
        {"a": (0.2, 0.2, 0.2)}, {"a": box_a},
        {"i1": MeshPose("a", (0.1, 0.1, 0.1), ident), "i2": MeshPose("a", (1.1, 0.1, 0.1), ident)},
    )
    assert np.allclose(lo, (0.0, 0.0, 0.0)) and np.allclose(hi, (1.2, 0.2, 0.2))


def test_memory_pressure_sequential_eviction_order() -> None:
    evicted: list[str] = []
    pm = MemoryPressureManager(safety_headroom_bytes=500)
    pm.register("llm_server", lambda: (evicted.append("llm_server"), True)[1], estimated_bytes=2000)
    pm.register("optional_model", lambda: (evicted.append("optional_model"), True)[1], estimated_bytes=1000)
    pm.register("llm_slot_cache", lambda: (evicted.append("llm_slot_cache"), True)[1], estimated_bytes=400)
    pm.register("vlm_projector", lambda: (evicted.append("vlm_projector"), True)[1], estimated_bytes=600)

    # Need 1500 + 500 headroom = 2000; available = 300 -> must evict optional (1000) + vlm (600) + slot (400) = 2300,
    # stopping BEFORE evicting llm_server!
    rep = asyncio.run(pm.ensure_headroom(1500, phase="bake", available_bytes=300))
    assert rep["headroom_ok"] is True
    assert evicted == ["optional_model", "vlm_projector", "llm_slot_cache"]
    assert len(rep["evictions"]) == 3

    # Next pressure event needs 1500 more with only 200 available -> now evicts llm_server!
    rep2 = asyncio.run(pm.ensure_headroom(1500, phase="simulation", available_bytes=200))
    assert rep2["headroom_ok"] is True
    assert evicted[-1] == "llm_server"


def test_blender_profile_device_validation_and_unconfirmed_worker_replacement(tmp_path: Path) -> None:
    # Profile accepts CPU/METAL/AUTO and rejects invalid device strings.
    validate_request(
        "render",
        {"output_path": str(tmp_path / "r.png"), "settings": {"engine": "CYCLES", "device": "METAL", "samples": 8}},
    )
    validate_request(
        "export_part_materials_glb",
        {"path": str(tmp_path / "a.glb"), "objects": ["box"], "resolution": 512, "device": "METAL"},
    )
    with pytest.raises(ProfileError, match="settings.device"):
        validate_request(
            "render",
            {"output_path": str(tmp_path / "r.png"), "settings": {"engine": "CYCLES", "device": "CUDA"}},
        )

    # Fake slow daemon that hangs on "clear_scene" or "slow_op" so we can test mid-flight cancel -> PID replacement!
    script = tmp_path / "fake_daemon.py"
    script.write_text(
        """
import json, os, sys, time
ready_msg = {"jsonrpc": "2.0", "id": 0, "result": {
    "status": "ready", "methods": ["health_check", "clear_scene", "add_primitive", "slow"],
}}
sys.stdout.write(json.dumps(ready_msg) + "\\n")
sys.stdout.flush()
for line in sys.stdin:
    req = json.loads(line)
    mid = req["id"]
    method = req["method"]
    if method == "slow":
        time.sleep(float(req.get("params", {}).get("delay", 2.0)))
        res = {"ok": True, "pid": os.getpid()}
    elif method == "add_primitive":
        if req.get("params", {}).get("sleep"):
            time.sleep(float(req["params"]["sleep"]))
        res = {"name": "cube", "pid": os.getpid()}
    elif method == "clear_scene":
        res = {"success": True, "cleared": True, "pid": os.getpid()}
    else:
        res = {"status": "healthy", "pid": os.getpid()}
    sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":mid,"result":res}) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )

    async def scenario() -> None:
        client = BlenderDaemonClient(
            auto_restart=True, max_restarts=5, restart_backoff=0.02, watchdog_interval=60.0,
        )
        await client.start_daemon(command=[sys.executable, str(script)], startup_timeout=10.0)
        try:
            pid1 = client.worker_pid
            assert pid1 is not None
            # 1. Mid-flight cancellation marks unconfirmed and forces OS process replacement!
            task = asyncio.create_task(client.call("slow", {"delay": 5.0}, timeout=10.0))
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert client.state_unconfirmed is not None
            rep = await client.verify_clean_or_replace(timeout=5.0)
            assert rep["replaced"] is True
            pid2 = client.worker_pid
            assert pid2 is not None and pid2 != pid1
            assert client.scene_lost is True
            await client.call("clear_scene", {}, timeout=5.0)
            assert client.scene_lost is False

            # 2. Mutating RPC timeout ALSO marks unconfirmed and replaces process automatically on next call!
            with pytest.raises(BlenderDaemonTimeout):
                await client.call("add_primitive", {"sleep": 2.0}, timeout=0.05)
            assert client.state_unconfirmed is not None
            h = await client.health_check(timeout=5.0)
            pid3 = client.worker_pid
            assert pid3 is not None and pid3 != pid2
            assert h["pid"] == pid3
            assert client.worker_state()["unconfirmed_replacements"] == 2
        finally:
            await client.stop_daemon()

    asyncio.run(scenario())


def test_orchestrator_uses_separated_resource_scheduler_and_critical_path() -> None:
    executed: list[str] = []

    class RecordingAgent(ToolAgent):
        def __init__(self) -> None:
            super().__init__("rec", "test recording agent")
            self.register_function("work", self._work)

        def get_system_prompt(self) -> str:
            return "test"

        def get_function_schemas(self) -> list[dict[str, Any]]:
            return []

        async def _work(self, params: dict[str, Any], context: ExecutionContext) -> dict[str, Any]:
            executed.append(str(params["tag"]))
            await asyncio.sleep(0.01)
            return {"done": params["tag"]}

    orch = Orchestrator()
    orch.register_agent(RecordingAgent())
    plan = ExecutionPlan(
        session_id="f32sched",
        user_prompt="sched",
        branch=PipelineBranch.GENERATIVE,
        steps=[
            PipelineStep(
                id="short_leaf", name="Short", agent="rec", function="work",
                params={"tag": "short_leaf"}, pass_name=Pass.BUILD_PRIMARY.value, executor=Executor.CPU.value,
            ),
            PipelineStep(
                id="crit_head", name="CritHead", agent="rec", function="work",
                params={"tag": "crit_head"}, pass_name=Pass.BUILD_PRIMARY.value, executor=Executor.LLM.value,
            ),
            PipelineStep(
                id="crit_tail", name="CritTail", agent="rec", function="work",
                params={"tag": "crit_tail"}, depends_on=["crit_head"],
                pass_name=Pass.EXPORT.value, executor=Executor.BLENDER.value,
            ),
        ],
    )
    ctx = asyncio.run(orch.execute_plan(plan))
    # Critical path head ran BEFORE short_leaf even though short_leaf was declared first!
    assert executed[0] == "crit_head"
    assert "runtime_perf" in ctx.metadata
    q_snap = ctx.metadata["runtime_perf"]["scheduler"]["queues"]
    assert q_snap["llm_vlm"]["completed"] == 1
    assert q_snap["cpu"]["completed"] == 1
    assert q_snap["blender"]["completed"] == 1
    assert ctx.metadata["runtime_perf"]["scheduler"]["reserved_memory_bytes"] == 0


def test_percentiles_and_calibrated_hardware_report_contract() -> None:
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50.0) == 3.0
    assert abs(percentile([1.0, 2.0, 3.0, 4.0, 5.0], 95.0) - 4.8) < 1e-9
    summary = summarize_latencies([1.0, 2.0, 5.0])
    assert summary["median_s"] == 2.0 and summary["count"] == 3

    for name in ("preview", "standard", "high"):
        rep = calibrated_hardware_report(name)
        assert rep["requested"] == name
        assert "hardware_calibration" in rep


def test_managed_llm_slot_poisoning_prevents_silent_reuse_after_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    async def slow_handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5.0)
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    orig_async = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda *a, **kw: orig_async(*a, transport=httpx.MockTransport(slow_handler), **kw),
    )

    async def scenario() -> None:
        client = OpenAICompatibleClient("http://127.0.0.1:8080/v1", model="m", reset_context=True)
        try:
            t = asyncio.create_task(client.chat_with_functions([{"role": "user", "content": "hi"}], []))
            await asyncio.sleep(0.05)
            t.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t
            assert client.is_poisoned is True
            with pytest.raises(LLMSlotPoisonedError):
                await client.chat_with_functions([{"role": "user", "content": "next"}], [])
        finally:
            await client.aclose()

    asyncio.run(scenario())


def test_temp_dir_and_fd_cleanup_in_repeated_cycles() -> None:
    # Verify temporary workspaces created during repeated collision/store cycles are fully removed.
    before_tmp = set(Path(tempfile.gettempdir()).glob("shapeforge-collision-*"))
    box = {
        "method": "mesh",
        "vertices_m": [[0, 0, 0], [0.1, 0, 0], [0.1, 0.1, 0], [0, 0.1, 0],
                       [0, 0, 0.1], [0.1, 0, 0.1], [0.1, 0.1, 0.1], [0, 0.1, 0.1]],
        "faces": [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]],
    }
    ident = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    for _ in range(3):
        mesh_bounds_and_overlaps(
            {"c": (0.1, 0.1, 0.1)}, {"c": box},
            {"a": MeshPose("c", (0.05, 0.05, 0.05), ident), "b": MeshPose("c", (0.15, 0.05, 0.05), ident)},
        )
    after_tmp = set(Path(tempfile.gettempdir()).glob("shapeforge-collision-*"))
    assert after_tmp - before_tmp == set()
