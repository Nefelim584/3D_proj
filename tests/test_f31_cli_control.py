"""F31 tests: pass control, precedence, revisions, edit scopes, dry-run, progress, exit codes, report & safe paths."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import urllib.parse
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

import shapeforge.cli as cli
from shapeforge import assembly_export
from shapeforge.assembly import AssemblyDraft
from shapeforge.cli_control import (
    USER_REPORT_HTML_NAME,
    EditScope,
    ExitCode,
    TerminalProgressReporter,
    apply_budget_overrides,
    apply_local_scene_edit,
    build_failure_continuations,
    compute_revision_diff,
    extract_four_verdicts,
    format_user_error,
    generate_offline_user_report,
    parse_set_assignments,
    preview_edit_impact,
    resolve_exit_code,
    resolve_run_config,
    run_dry_run,
)
from shapeforge.composition import JointPlacement, compose
from shapeforge.quality_profile import resolve_profile
from tests.test_assembly_compose import (
    FakeDaemon,
    FakeOrchestrator,
    _execution,
    _size_requirements,
    install,
)

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("t3d_launcher_f31", ROOT / "scripts" / "t3d.py")
assert _SPEC is not None and _SPEC.loader is not None
launcher = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = launcher
_SPEC.loader.exec_module(launcher)

_UNIT_BOX = [
    [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
]
_BOX_FACES = [
    [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
    [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
    [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
]


def _box(size: tuple[float, float, float]) -> dict[str, Any]:
    return {
        "method": "mesh",
        "vertices_m": [[x * size[0], y * size[1], z * size[2]] for x, y, z in _UNIT_BOX],
        "faces": _BOX_FACES,
    }


def _bench_scene_doc() -> dict[str, Any]:
    draft: dict[str, Any] = {
        "name": "bench",
        "size_m": [0.8, 0.3, 0.45],
        "root": "top",
        "parts": [
            {"id": "top", "purpose": "seat board", "size_m": [0.8, 0.3, 0.05], "up": "+z", "front": "-y"},
            {"id": "leg", "purpose": "support leg", "size_m": [0.06, 0.24, 0.4], "up": "+z", "front": "-y"},
        ],
        "instances": [
            {"id": "top", "part": "top"},
            {"id": "leg_l", "part": "leg"},
            {"id": "leg_r", "part": "leg"},
        ],
        "joints": [
            {
                "a": {"instance": "top", "uv": [0.15, 0.5], "normal": "-z"},
                "b": {"instance": "leg_l", "uv": [0.5, 0.5], "normal": "+z"},
            },
            {
                "a": {"instance": "top", "uv": [0.85, 0.5], "normal": "-z"},
                "b": {"instance": "leg_r", "uv": [0.5, 0.5], "normal": "+z"},
            },
        ],
    }
    plan = AssemblyDraft.model_validate(draft).to_plan()
    meshes = {p.id: _box(p.size_m) for p in plan.parts}
    comp = compose(plan, (JointPlacement("leg_l", 0.0), JointPlacement("leg_r", 0.0)), meshes).to_dict()
    return {
        "schema_version": 1,
        "prompt": "дубовая скамья с двумя опорами",
        "plan": plan.model_dump(mode="json"),
        "parts": [
            {
                "part_id": "top",
                "geometry": meshes["top"],
                "material": {"base_color": "#8b5a2b", "roughness": 0.55, "metallic": 0.0},
            },
            {
                "part_id": "leg",
                "geometry": meshes["leg"],
                "material": {"base_color": "#333333", "roughness": 0.4, "metallic": 0.8},
            },
        ],
        "instances": comp["instances"],
        "bounds": comp["bounds"],
        "size_m": comp["size_m"],
        "warnings": [],
        "render_settings": {
            "render": {"engine": "CYCLES", "resolution_x": 160, "resolution_y": 120, "samples": 2, "denoise": False},
            "camera": {"direction": [0.4, -0.7, 0.6], "focal_length": 50.0},
            "lighting": {"rig": "THREE_POINT", "params": {}},
        },
    }


# ─── 1 & 2. Precedence CLI > ENV > SAVED > DEFAULT + budget overrides ────────


def test_config_precedence_cli_over_env_over_saved_over_default() -> None:
    saved = {"quality": "standard", "seed": 11, "max_seconds": 300.0, "max_triangles": 4000, "max_map_size": 256}
    env = {"SHAPEFORGE_QUALITY": "high", "SHAPEFORGE_SEED": "77", "SHAPEFORGE_MAX_TRIANGLES": "3000"}
    cli_vals = {"quality": "preview", "stop_after": "primary", "max_map_size": 128}

    cfg = resolve_run_config(cli_values=cli_vals, env=env, saved=saved, default_seed=42)
    # CLI wins over env & saved
    assert cfg.quality == "preview" and cfg.sources["quality"] == "cli"
    assert cfg.stop_after == "primary" and cfg.sources["stop_after"] == "cli"
    assert cfg.max_map_size == 128 and cfg.sources["max_map_size"] == "cli"
    # ENV wins over saved & default
    assert cfg.seed == 77 and cfg.sources["seed"] == "env"
    assert cfg.max_triangles == 3000 and cfg.sources["max_triangles"] == "env"
    # SAVED wins over default
    assert cfg.max_seconds == pytest.approx(300.0) and cfg.sources["max_seconds"] == "saved"
    # DEFAULT fills unset
    assert cfg.max_texels is None and cfg.sources["max_texels"] == "default"

    res, caps = apply_budget_overrides(resolve_profile(cfg.quality), cfg)
    assert caps.seconds == pytest.approx(300.0)
    assert caps.triangles == 3000
    assert res.effective.bake.side == 128

    # Invalid stop_after / quality rejected cleanly.
    with pytest.raises(ValueError, match="stop-after"):
        resolve_run_config(cli_values={"stop_after": "nonexistent"}, env={})
    with pytest.raises(ValueError, match="quality"):
        resolve_run_config(cli_values={"quality": "ultra"}, env={})


# ─── 3. Revision browser, stable-ID target selection & 4 edit scopes ─────────


def test_edit_scopes_distinguish_all_copies_this_instance_preserve_shape_and_material_only() -> None:
    doc = _bench_scene_doc()

    # 1) all-copies: editing `leg` updates both leg_l and leg_r and scales height.
    all_doc, all_impact = apply_local_scene_edit(
        doc, ["leg"], EditScope.ALL_COPIES, parse_set_assignments(["height=0.5"]),
    )
    assert all_impact.requires_fork is False
    assert all_impact.llm_calls_needed == 0
    assert "primary" in all_impact.invoked_stages
    assert all_doc["size_m"][2] == pytest.approx(0.55, abs=1e-6)

    # 2) this-instance: editing `leg_l` forks a new part design, leaving `leg_r` untouched!
    inst_doc, inst_impact = apply_local_scene_edit(
        doc, ["leg_l"], EditScope.THIS_INSTANCE, parse_set_assignments(["base_color=#2b4c7e"]),
    )
    assert inst_impact.requires_fork is True
    assert "leg_r" in inst_impact.untouched_siblings
    assert inst_impact.invoked_stages == ("micro", "export")
    assert "blockout" in inst_impact.skipped_stages and "primary" in inst_impact.skipped_stages
    parts_by_id = {p["part_id"]: p for p in inst_doc["parts"]}
    insts_by_id = {i["id"]: i for i in inst_doc["instances"]}
    assert insts_by_id["leg_r"]["part"] == "leg"
    assert parts_by_id["leg"]["material"]["base_color"] == "#333333"
    forked_pid = insts_by_id["leg_l"]["part"]
    assert forked_pid != "leg"
    assert parts_by_id[forked_pid]["material"]["base_color"] == "#2b4c7e"

    # 3) preserve-shape: allows finish change, strictly forbids shape change!
    with pytest.raises(ValueError, match="freezes shape"):
        preview_edit_impact(doc, ["top"], EditScope.PRESERVE_SHAPE, {"width": 1.2})
    ps_doc, ps_impact = apply_local_scene_edit(
        doc, ["top"], EditScope.PRESERVE_SHAPE, {"roughness": 0.25},
    )
    assert ps_doc["parts"][0]["geometry"] == doc["parts"][0]["geometry"]
    assert ps_doc["parts"][0]["material"]["roughness"] == pytest.approx(0.25)
    assert "primary" in ps_impact.skipped_stages

    # 4) material-only: strictly micro-only, geometry bit-for-bit identical, zero LLM calls!
    with pytest.raises(ValueError, match="freezes shape"):
        preview_edit_impact(doc, ["top"], EditScope.MATERIAL_ONLY, {"height": 0.1})
    mat_doc, mat_impact = apply_local_scene_edit(
        doc, ["top"], EditScope.MATERIAL_ONLY, {"base_color": "#a0522d", "roughness": 0.35},
    )
    assert mat_doc["parts"][0]["geometry"] == doc["parts"][0]["geometry"]
    assert mat_doc["parts"][0]["material"]["base_color"] == "#a0522d"
    assert mat_impact.llm_calls_needed == 0

    diff = compute_revision_diff(doc, mat_doc)
    assert diff["has_previous"] is True
    assert any(c["kind"] == "material_changed" and c["part_id"] == "top" for c in diff["changes"])
    assert not any(c["kind"] == "geometry_changed" for c in diff["changes"])

    # Unknown stable ID rejected clearly!
    with pytest.raises(ValueError, match="Unknown target ID"):
        preview_edit_impact(doc, ["nonexistent_part"], EditScope.MATERIAL_ONLY, {"roughness": 0.5})


# ─── 4. --dry-run for known plan vs new prompt uncertainty ───────────────────


def test_dry_run_reports_uncertainty_for_new_prompt_and_exact_nodes_for_known_plan(tmp_path: Path) -> None:
    cfg_new = resolve_run_config(cli_values={"quality": "standard", "stop_after": "primary"}, env={})
    new_plan = run_dry_run(
        prompt="oak armchair",
        config=cfg_new,
        no_blender=True,
        requirements_path=tmp_path / "missing_req.json",
    )
    assert new_plan.plan_known is False
    assert new_plan.uncertainty_notice is not None and "planner" in new_plan.uncertainty_notice.lower()
    assert new_plan.cost_range["certainty"] == "unplanned_upper_bound"
    assert any("missing_req.json" in m for m in new_plan.missing_resources)
    assert any(n.pass_name == "micro" and n.status == "skipped_by_stop_after" for n in new_plan.nodes)

    # Known plan with material-only edit: plan & geometry are cached, 0 LLM calls needed!
    doc = _bench_scene_doc()
    impact = preview_edit_impact(doc, ["top"], EditScope.MATERIAL_ONLY, {"roughness": 0.3})
    cfg_known = resolve_run_config(cli_values={"quality": "high"}, env={})
    known_plan = run_dry_run(
        prompt=doc["prompt"],
        config=cfg_known,
        resume_state={"plan": doc["plan"], "scene": doc, "completed_steps": ["plan", "materials"]},
        no_blender=True,
        edit_impact=impact,
    )
    assert known_plan.plan_known is True
    assert known_plan.uncertainty_notice is None
    assert known_plan.cache_hits >= 4  # plan, blockout, geom:top, geom:leg, mat:leg
    assert known_plan.cost_range["llm_calls_min"] == 0
    assert known_plan.cost_range["llm_calls_max"] == 0
    assert "Edit scope: material-only" in known_plan.format_terminal()


# ─── 5. Structured terminal progress & Blender/user error separation ─────────


def test_terminal_progress_and_blender_log_separation(tmp_path: Path) -> None:
    blog = tmp_path / "blender.log"
    reporter = TerminalProgressReporter(retry_limit=3, blender_log_path=blog)
    reporter.record_blender_output("Blender 5.3.0 (hash 02f0899)")
    reporter.record_blender_output("Fra:1 Mem:42.0M | Rendering 1 / 2 samples")

    line1 = reporter.update(
        current_pass="primary",
        part_name="leg",
        completed_branches=1,
        total_branches=2,
        retries_used=1,
        model_calls=3,
        elapsed_seconds=12.4,
        triangles_used=256,
        failure_reason="anchor off surface",
    )
    assert "[pass=primary]" in line1
    assert "part=leg" in line1
    assert "branches=1/2" in line1
    assert "retries=1/3" in line1
    assert "cost=3 calls, 12.4s, 256 tris" in line1
    assert "first_failure=anchor off surface" in line1

    # Subsequent update preserves FIRST failure reason!
    line2 = reporter.update(
        current_pass="micro",
        part_name="top",
        completed_branches=2,
        total_branches=2,
        retries_used=2,
        model_calls=5,
        elapsed_seconds=20.0,
        failure_reason="later secondary warning",
    )
    assert "first_failure=anchor off surface" in line2
    assert "Blender 5.3.0" not in line1 and "Blender 5.3.0" not in line2

    # User error points to blender.log without dumping raw Blender lines inline.
    err = format_user_error("GLB export failed\nTraceback raw line", stage="export", blender_log=blog)
    assert err.startswith("[Error:export] GLB export failed")
    assert "Traceback raw line" not in err
    assert str(blog) in err
    assert "Blender 5.3.0" in blog.read_text(encoding="utf-8")


# ─── 6. Distinct exit codes & interrupt checkpointing + daemon shutdown ──────


def test_distinct_exit_codes_stop_after_and_interrupt_checkpointing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    # 1) Stop cleanly after pass -> ExitCode.STOPPED_AT_PASS (4) + resumable checkpoint + progress line!
    daemon = FakeDaemon()
    install(monkeypatch, FakeOrchestrator(_execution(), daemon))
    out = tmp_path / "run"
    rc_stop = cli.main([
        "assembly-compose", "plaque", "-o", str(out), "--stop-after", "primary", "--no-blender",
    ])
    stop_cap = capsys.readouterr()
    assert rc_stop == int(ExitCode.STOPPED_AT_PASS) == 4
    assert "[pass=primary]" in stop_cap.err
    assert "branches=" in stop_cap.err and "retries=" in stop_cap.err and "cost=" in stop_cap.err
    ckpts = list((out / "checkpoints").glob("checkpoint_*.json"))
    assert len(ckpts) == 1
    ckpt_data = json.loads(ckpts[0].read_text(encoding="utf-8"))
    assert ckpt_data["stopped_stage"] == "primary"
    assert "--resume" in ckpt_data["resume_command"]

    # 2) Unaccepted scene under --strict-acceptance -> ExitCode.SCENE_REJECTED (3) + first_failure in progress!
    install(monkeypatch, FakeOrchestrator(_execution(), FakeDaemon()))
    rc_rej = cli.main([
        "assembly-compose", "plaque", "-o", str(tmp_path / "strict_rej"),
        "--blender", "/fake/blender", "--strict-acceptance",
        "--requirements", str(_size_requirements(tmp_path / "req_mismatch.json", 0.99)),
    ])
    rej_cap = capsys.readouterr()
    assert rc_rej == int(ExitCode.SCENE_REJECTED) == 3
    assert "first_failure=" in rej_cap.err

    # 3) Invalid input -> ExitCode.INVALID_INPUT (2)!
    rc_inv = cli.main(["assembly-compose", "--target", "ghost", "-o", str(tmp_path / "inv")])
    assert rc_inv == int(ExitCode.INVALID_INPUT) == 2

    # 4) Interrupt during orchestrator run saves checkpoint & stops running Blender daemon cleanly!
    class InterruptingOrchestrator(FakeOrchestrator):
        async def run(self, prompt, branch=None, context=None):
            self.daemon_client.is_running = True
            raise KeyboardInterrupt("user Ctrl+C")

    int_daemon = FakeDaemon()
    int_orch = InterruptingOrchestrator(_execution(), int_daemon)
    install(monkeypatch, int_orch)
    int_out = tmp_path / "interrupted"
    with pytest.raises(KeyboardInterrupt):
        cli.main(["assembly-compose", "plaque", "-o", str(int_out), "--no-blender"])
    assert int_daemon.stopped is True
    assert int_orch.closed is True
    assert list((int_out / "checkpoints").glob("checkpoint_*.json"))
    assert not list(int_out.glob(".attempt-*"))

    # resolve_exit_code unit matrix.
    assert resolve_exit_code({"status": "ok", "stopped_after_pass": "blockout"}) == ExitCode.STOPPED_AT_PASS
    assert resolve_exit_code({"status": "failed", "failed_step": "Invalid input"}) == ExitCode.INVALID_INPUT
    assert resolve_exit_code({"status": "failed", "failed_step": "Setup"}) == ExitCode.TECHNICAL_FAILURE
    assert resolve_exit_code({"status": "failed", "failed_step": "Assembly export"}) == ExitCode.TECHNICAL_FAILURE
    assert resolve_exit_code(
        {"status": "failed", "failed_step": "Assembly acceptance", "publication": {"status": "rejected"}},
        strict=True,
    ) == ExitCode.SCENE_REJECTED


# ─── 7 & 8. Autonomous offline HTML report, 4 separate verdicts & continuations ─


def test_offline_html_report_has_zero_network_deps_four_verdicts_and_failure_continuations(tmp_path: Path) -> None:
    report_dir = tmp_path / "проект отчёт (тест #1)"
    report_dir.mkdir(parents=True)
    # Create 4 stage renders, a closeup, and a baked map.
    stage_renders: dict[str, Path] = {}
    for st in ("blockout", "primary", "secondary", "micro"):
        p = report_dir / f"{st}_view.png"
        Image.new("RGB", (32, 24), (80, 120, 160)).save(p, format="PNG")
        stage_renders[st] = p
    closeup = report_dir / "closeup_joint.png"
    Image.new("RGB", (32, 24), (160, 100, 80)).save(closeup, format="PNG")
    albedo = report_dir / "albedo_map.png"
    Image.new("RGB", (16, 16), (140, 90, 45)).save(albedo, format="PNG")
    scene_file = report_dir / "assembly_scene.json"
    scene_file.write_text(json.dumps(_bench_scene_doc()), encoding="utf-8")

    fake_report: dict[str, Any] = {
        "status": "ok",
        "prompt": "дубовая скамья 80 см",
        "assembly": {"status": "ok"},
        "export": {"status": "ok", "camera": {"location": [1.0, -1.2, 0.9], "focal_length": 50.0}},
        "conformance": {
            "status": "failed",
            "checks": [
                {
                    "id": "top-width",
                    "status": "failed",
                    "part": "top",
                    "measured": "0.80 m",
                    "expected": "0.90 m",
                    "detail": "width 0.80 m != 0.90 m",
                }
            ],
        },
        "brief_validation": {"status": "ok", "checks": []},
        "verdicts": {"technical": "ok", "independent": "failed", "visual": "unverified"},
        "publication": {"status": "rejected", "attempt_id": "rev001"},
        "quality": {"requested": "standard"},
        "design_brief": {"assumptions": ["seat height 45 cm", "flat oak top"]},
        "warnings": ["UV seam placed on underside"],
        "outputs": {
            "scene": str(scene_file),
            "render": str(stage_renders["micro"]),
            "report": str(report_dir / "assembly_report.json"),
        },
    }

    four = extract_four_verdicts(fake_report)
    assert four == {
        "built": "ok",
        "exported": "ok",
        "requirements_verified": "failed",
        "visually_evaluated": "unverified",
    }
    conts = build_failure_continuations(fake_report, report_dir=report_dir)
    assert len(conts) == 1
    assert conts[0].part_id == "top"
    assert conts[0].measured == "0.80 m" and conts[0].target == "0.90 m"
    assert "--resume" in conts[0].continue_command and "--target top" in conts[0].continue_command

    offline = generate_offline_user_report(
        fake_report,
        report_dir,
        stage_renders=stage_renders,
        closeups=[{"label": "Joint Closeup", "path": closeup}],
        baked_maps=[{"channel": "base_color", "path": albedo}],
        revision_diff={"has_previous": True, "changes": [{"kind": "material_changed", "part_id": "top"}]},
        write_json_sidecar=True,
    )
    html_text = Path(offline.html_path).read_text(encoding="utf-8")
    # Zero external network / CDN dependencies!
    assert "http://" not in html_text and "https://" not in html_text
    assert "<script" not in html_text
    # All 4 separate verdict labels, 4 stages, failure details & continuation command present!
    assert "Собрано (Built)" in html_text
    assert "Экспортировано (Exported)" in html_text
    assert "Проверено по требованиям (Requirements)" in html_text
    assert "Визуально оценено (Visual)" in html_text
    for st in ("Blockout", "Primary", "Secondary", "Micro"):
        assert st in html_text
    assert "top-width" in html_text and "0.80 m" in html_text and "0.90 m" in html_text
    assert "Joint Closeup" in html_text and "base_color" in html_text
    assert "seat height 45 cm" in html_text and "UV seam placed on underside" in html_text
    # Every relative href resolves back to a real existing file on disk!
    for link in offline.file_links:
        decoded = urllib.parse.unquote(link["href"])
        if link["label"] != "report":
            assert (report_dir / decoded).is_file()


# ─── 9 & Acceptance: Full workflow + clean dir with spaces, Cyrillic & literals ─


def test_acceptance_workflow_and_special_character_paths_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Stop after first build -> edit proportions -> upgrade to high -> material-only -> rebuild, zero extra LLM calls,
    all inside a clean directory with spaces, Cyrillic, and literal shell characters!
    """
    special_root = tmp_path / "проект 3D (тест #1) $literal 'ok'"
    special_root.mkdir(parents=True)
    monkeypatch.chdir(special_root)

    # Step 1: Initial compose run (writes accepted bundle + user_report.html).
    fake_daemon = FakeDaemon()
    monkeypatch.setattr(assembly_export, "BlenderDaemonClient", lambda: fake_daemon)
    # Use our bench scene directly as the initial saved revision (as if stopped after first build).
    rev1_dir = special_root / "accepted" / "rev001"
    rev1_dir.mkdir(parents=True)
    scene1 = _bench_scene_doc()
    scene1_path = rev1_dir / "assembly_scene.json"
    scene1_path.write_text(json.dumps(scene1), encoding="utf-8")
    (rev1_dir / "assembly_report.json").write_text(json.dumps({
        "status": "ok",
        "prompt": scene1["prompt"],
        "plan": scene1["plan"],
        "publication": {"status": "accepted", "attempt_id": "rev001"},
        "quality": {"requested": "preview"},
        "outputs": {"scene": str(scene1_path), "report": str(rev1_dir / "assembly_report.json")},
    }), encoding="utf-8")
    (rev1_dir / "assembly_manifest.json").write_text(json.dumps({
        "schema_version": 2, "attempt_id": "rev001", "status": "accepted", "files": [],
    }), encoding="utf-8")

    # Browse revisions in special-char path!
    assert cli.main(["assembly-compose", "--list-revisions", "-o", str(special_root)]) == 0
    out_revs = capsys.readouterr().out
    assert "rev001" in out_revs and "leg_l->leg" in out_revs

    # Forbid ANY LLM call for all subsequent edit/upgrade/material/rebuild steps!
    monkeypatch.setattr(cli, "_build_assembly_orchestrator", lambda args: pytest.fail("LLM must not be invoked"))

    # Dry-run before editing proportions:
    assert cli.main([
        "assembly-compose", "--resume", str(scene1_path),
        "--target", "top", "--edit-scope", "all-copies", "--set", "width=0.95",
        "--quality", "high", "--dry-run", "--json", "--no-blender",
    ]) == 0
    dry_json = json.loads(capsys.readouterr().out)
    assert dry_json["plan_known"] is True
    assert dry_json["edit_impact"]["llm_calls_needed"] == 0

    # Step 2: Edit proportions of `top` (width 0.8 -> 0.95) and continue to `high` with ZERO LLM calls!
    rev2_dir = special_root / "ревизия 2 (high)"
    assert cli.main([
        "assembly-compose", "--resume", str(scene1_path),
        "--target", "top", "--edit-scope", "all-copies", "--set", "width=0.95",
        "--quality", "high", "--blender", "/fake/blender", "-o", str(rev2_dir),
    ]) == 0
    scene2 = json.loads((rev2_dir / "assembly_scene.json").read_text(encoding="utf-8"))
    assert scene2["size_m"][0] == pytest.approx(0.95, abs=1e-6)
    assert scene2["quality"]["requested"] == "high"
    assert (rev2_dir / USER_REPORT_HTML_NAME).is_file()

    # Step 3: Change ONLY material on `top` via assembly-rebuild (shape frozen, ZERO LLM calls)!
    rev3_dir = special_root / "ревизия 3 $material"
    monkeypatch.setattr(assembly_export, "BlenderDaemonClient", lambda: FakeDaemon())
    assert cli.main([
        "assembly-rebuild", str(rev2_dir / "assembly_scene.json"),
        "--target", "top", "--edit-scope", "material-only",
        "--set", "base_color=#1e3a5f", "--set", "roughness=0.25",
        "--mode", "snapshot", "--blender", "/fake/blender", "-o", str(rev3_dir),
    ]) == 0
    scene3 = json.loads((rev3_dir / "assembly_scene.json").read_text(encoding="utf-8"))
    assert scene3["size_m"][0] == pytest.approx(0.95, abs=1e-6)  # shape strictly preserved!
    assert scene3["parts"][0]["geometry"] == scene2["parts"][0]["geometry"]
    assert scene3["parts"][0]["material"]["base_color"] == "#1e3a5f"
    assert (rev3_dir / USER_REPORT_HTML_NAME).is_file()
    html3 = (rev3_dir / USER_REPORT_HTML_NAME).read_text(encoding="utf-8")
    assert "http://" not in html3 and "https://" not in html3
    assert "material_changed" in html3


def test_t3d_launcher_and_makefile_forward_f31_flags_and_literal_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Verify scripts/t3d.py env + CLI parsing & forwarding for F31 flags.
    monkeypatch.setenv("T3D_STOP_AFTER", "secondary")
    monkeypatch.setenv("T3D_MAX_SECONDS", "450")
    monkeypatch.setenv("T3D_MAX_TRIANGLES", "4096")
    monkeypatch.setenv("T3D_MAX_MAP_SIZE", "256")
    monkeypatch.setenv("T3D_DRY_RUN", "1")
    monkeypatch.setenv("T3D_TARGET", "top,leg_l")
    monkeypatch.setenv("T3D_EDIT_SCOPE", "material-only")
    monkeypatch.setenv("T3D_SET", "base_color=#112233;roughness=0.4")
    _, opts = launcher.parse_launcher_args(["a4"])
    assert opts.stop_after == "secondary"
    assert opts.max_seconds == pytest.approx(450.0)
    assert opts.max_triangles == 4096
    assert opts.max_map_size == 256
    assert opts.dry_run is True
    assert opts.targets == ["top", "leg_l"]
    assert opts.edit_scope == "material-only"
    assert opts.set_values == ["base_color=#112233", "roughness=0.4"]

    captured: dict[str, Any] = {}
    with monkeypatch.context() as mp:
        mp.setattr(launcher.subprocess, "run", lambda cmd, **kw: captured.update(command=cmd))
        launcher.run_command(
            "a4", "bench", tmp_path, "http://127.0.0.1:9/v1", "m",
            quality="high",
            stop_after="primary",
            resume=tmp_path / "ckpt.json",
            max_seconds=300.0,
            max_triangles=2048,
            max_map_size=256,
            dry_run=True,
            targets=["top"],
            edit_scope="material-only",
            set_values=["roughness=0.3"],
        )
    cmd = captured["command"]
    assert "--stop-after" in cmd and cmd[cmd.index("--stop-after") + 1] == "primary"
    assert "--resume" in cmd
    assert "--max-seconds" in cmd and "--max-triangles" in cmd and "--max-map-size" in cmd
    assert "--dry-run" in cmd
    assert "--target" in cmd and "--edit-scope" in cmd and "--set" in cmd

    # Verify Makefile a4-rebuild dry-run works safely with spaces, Cyrillic, and literal $(...) in path!
    weird_dir = tmp_path / "папка $(touch pwned) тест"
    weird_dir.mkdir(parents=True)
    scene_p = weird_dir / "assembly_scene.json"
    scene_p.write_text(json.dumps(_bench_scene_doc()), encoding="utf-8")
    proc = subprocess.run(
        [
            "make", "-f", str(ROOT / "Makefile"), "a4-rebuild",
            f"SCENE={scene_p}",
            "MODE=snapshot",
            "DRY_RUN=1",
            "TARGET=top",
            "EDIT_SCOPE=material-only",
            "SET=roughness=0.35",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "Dry-run (known plan):" in proc.stdout
    assert "Edit scope: material-only" in proc.stdout
    assert not (ROOT / "pwned").exists() and not (weird_dir / "pwned").exists()
