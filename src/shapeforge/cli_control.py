"""F31: CLI pass control, config precedence, revision browser, edit scopes, dry-run, progress & offline HTML report.

Provides:
- Distinct semantic exit codes (``ExitCode``) separating OK, technical failure, invalid input,
  unaccepted scene, deliberate stop at pass, and user interrupt.
- Strict configuration precedence: ``CLI > ENV > SAVED > DEFAULTS`` for quality profile, stop-after
  pass, resume target, seed, and time/triangle/map-size budget overrides.
- Revision discovery, stable-ID target resolution, 4 user edit scopes (``all-copies``,
  ``this-instance``, ``preserve-shape``, ``material-only``), affected-artifact impact preview,
  and deterministic local scene edits (zero unnecessary LLM calls).
- ``--dry-run`` preflight for known plans (upcoming nodes, cache hits, cost range, missing models
  and resources) and explicit uncertainty reporting for fresh prompts before planning.
- Structured terminal progress formatting and strict separation of Blender stdout/stderr from
  user-facing error messages.
- Interrupt checkpointing that preserves confirmed steps cleanly without touching accepted bundles.
- Autonomous local offline HTML + JSON user report (zero CDN/network dependencies, relative
  URL-encoded paths, 4 separate verdicts, failure diagnostics with measurements/targets/part IDs
  and safe continuation commands, 4 stage views with locked camera metadata, close-ups, baked maps,
  revision diffs, warnings, and file links).
"""

from __future__ import annotations

import copy
import html
import json
import math
import os
import shlex
import shutil
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Any

from .assembly import AssemblyPlan
from .assembly_cache import AssemblyCache
from .assembly_export import ASSEMBLY_BLEND_FILENAME, ASSEMBLY_GLB_FILENAME, ASSEMBLY_RENDER_FILENAME
from .assembly_passes import Pass
from .assembly_publication import (
    MANIFEST_NAME,
    REPORT_NAME,
    list_published_attempts,
    verify_published_attempt,
)
from .assembly_scene_file import CONTAINER_SCENE_FILENAME, read_scene_file
from .composition import JointPlacement, compose
from .local_repair import (
    AffectedSubgraph,
    RepairTarget,
    compute_affected_subgraph,
    fork_instance_design,
)
from .part_materials import parse_part_material
from .quality_profile import (
    HARD_ASSEMBLY_TRIANGLES,
    HARD_BAKE_SIDE,
    PROFILE_NAMES,
    BudgetCaps,
    ProfileResolution,
    resolve_profile,
)

__all__ = [
    "EDIT_SCOPES",
    "STOP_AFTER_PASSES",
    "USER_REPORT_HTML_NAME",
    "USER_REPORT_JSON_NAME",
    "DryRunNode",
    "DryRunPlan",
    "EditImpactPreview",
    "EditScope",
    "ExitCode",
    "FailureContinuation",
    "InterruptCheckpoint",
    "OfflineUserReport",
    "ProgressSnapshot",
    "ResolvedRunConfig",
    "RevisionSummary",
    "StopPass",
    "TerminalProgressReporter",
    "apply_budget_overrides",
    "apply_local_scene_edit",
    "build_failure_continuations",
    "compute_revision_diff",
    "discover_revisions",
    "extract_four_verdicts",
    "format_edit_impact_preview",
    "format_progress_line",
    "format_revisions_table",
    "format_user_error",
    "generate_offline_user_report",
    "load_resume_state",
    "parse_set_assignments",
    "preview_edit_impact",
    "resolve_exit_code",
    "resolve_run_config",
    "run_dry_run",
    "save_interrupt_checkpoint",
    "stop_pass_to_dag_pass",
]

USER_REPORT_HTML_NAME = "user_report.html"
USER_REPORT_JSON_NAME = "user_report.json"

STOP_AFTER_PASSES = ("blockout", "primary", "secondary", "micro")
EDIT_SCOPES = ("all-copies", "this-instance", "preserve-shape", "material-only")

_SHAPE_KEYS = frozenset({"size_m", "width", "depth", "height", "scale", "proportion", "roll", "offset_m"})
_FINISH_KEYS = frozenset({"base_color", "color", "roughness", "metallic", "relief_m", "map_size", "texture_scale"})


class ExitCode(IntEnum):
    """Distinct process exit codes for F31 CLI and launcher contracts."""

    OK = 0
    TECHNICAL_FAILURE = 1
    INVALID_INPUT = 2
    SCENE_REJECTED = 3
    STOPPED_AT_PASS = 4
    INTERRUPTED = 130


class StopPass(StrEnum):
    BLOCKOUT = "blockout"
    PRIMARY = "primary"
    SECONDARY = "secondary"
    MICRO = "micro"


class EditScope(StrEnum):
    ALL_COPIES = "all-copies"
    THIS_INSTANCE = "this-instance"
    PRESERVE_SHAPE = "preserve-shape"
    MATERIAL_ONLY = "material-only"


def stop_pass_to_dag_pass(stop_after: str | StopPass) -> str:
    """Map user-facing ``--stop-after`` pass name to the internal ``Pass`` stage name."""
    val = StopPass(stop_after)
    return {
        StopPass.BLOCKOUT: Pass.BLOCKOUT.value,
        StopPass.PRIMARY: Pass.BUILD_PRIMARY.value,
        StopPass.SECONDARY: Pass.DETAIL.value,
        StopPass.MICRO: Pass.SURFACE.value,
    }[val]


def resolve_exit_code(report: Mapping[str, Any], *, strict: bool = False) -> ExitCode:
    """Determine semantic exit code from an assembly report.

    Separates:
    - ``STOPPED_AT_PASS`` (4): deliberate stop at ``--stop-after`` pass with no technical fault.
    - ``SCENE_REJECTED`` (3): technical pipeline succeeded, but scene was rejected/unverified under strict checks.
    - ``TECHNICAL_FAILURE`` (1): technical failure (planner/geometry/export/budget/runtime error).
    - ``OK`` (0): completed cleanly (and accepted when strict).
    """
    if report.get("stopped_after_pass") or report.get("halted_after"):
        if report.get("status") == "ok" or not report.get("error"):
            return ExitCode.STOPPED_AT_PASS

    pub = report.get("publication") or {}
    pub_status = pub.get("status") if isinstance(pub, Mapping) else None
    failed_step = str(report.get("failed_step") or "")

    if report.get("status") != "ok":
        if report.get("invalid_input") or failed_step == "Invalid input":
            return ExitCode.INVALID_INPUT
        if failed_step == "Assembly acceptance" and pub_status in ("rejected", "unverified"):
            return ExitCode.SCENE_REJECTED
        return ExitCode.TECHNICAL_FAILURE

    if strict and pub_status in ("rejected", "unverified"):
        return ExitCode.SCENE_REJECTED
    return ExitCode.OK


# ─── 1. Config Precedence: CLI > ENV > SAVED > DEFAULTS ──────────────────────


@dataclass(frozen=True, slots=True)
class ResolvedRunConfig:
    quality: str
    stop_after: str | None
    resume: str | None
    seed: int
    max_seconds: float | None
    max_triangles: int | None
    max_map_size: int | None
    max_texels: int | None
    sources: dict[str, str]  # field -> "cli" | "env" | "saved" | "default"

    def to_dict(self) -> dict[str, Any]:
        return {
            "quality": self.quality,
            "stop_after": self.stop_after,
            "resume": self.resume,
            "seed": self.seed,
            "max_seconds": self.max_seconds,
            "max_triangles": self.max_triangles,
            "max_map_size": self.max_map_size,
            "max_texels": self.max_texels,
            "sources": dict(self.sources),
            "precedence": ["cli", "env", "saved", "default"],
        }


def _env_first(env: Mapping[str, str], *names: str) -> str | None:
    for name in names:
        raw = env.get(name)
        if raw is not None and raw.strip() != "":
            return raw.strip()
    return None


def _parse_pos_float(raw: Any, label: str) -> float:
    if isinstance(raw, bool):
        raise ValueError(f"{label} must be a positive number")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a positive number") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{label} must be finite and positive")
    return val


def _parse_pos_int(raw: Any, label: str, *, maximum: int | None = None) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"{label} must be a positive integer")
    try:
        val = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a positive integer") from exc
    if val <= 0:
        raise ValueError(f"{label} must be a positive integer")
    if maximum is not None and val > maximum:
        raise ValueError(f"{label} must be at most {maximum}")
    return val


def _parse_seed(raw: Any, label: str) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"{label} must be an integer")
    try:
        val = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be an integer") from exc
    if not 0 <= val <= 2**31 - 1:
        raise ValueError(f"{label} must be between 0 and 2147483647")
    return val


def resolve_run_config(
    *,
    cli_values: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
    saved: Mapping[str, Any] | None = None,
    default_seed: int = 42,
) -> ResolvedRunConfig:
    """Resolve run parameters with strict ``CLI > ENV > SAVED > DEFAULT`` precedence."""
    cli_map = cli_values or {}
    env_map = env if env is not None else os.environ
    saved_map = saved or {}
    sources: dict[str, str] = {}

    def _pick(
        field_name: str,
        env_names: tuple[str, ...],
        default: Any,
        *,
        allow_saved: bool = True,
    ) -> Any:
        if cli_map.get(field_name) is not None:
            sources[field_name] = "cli"
            return cli_map[field_name]
        env_val = _env_first(env_map, *env_names)
        if env_val is not None:
            sources[field_name] = "env"
            return env_val
        if allow_saved and saved_map.get(field_name) is not None:
            sources[field_name] = "saved"
            return saved_map[field_name]
        sources[field_name] = "default"
        return default

    quality_raw = str(_pick("quality", ("SHAPEFORGE_QUALITY", "T3D_QUALITY", "QUALITY"), "preview")).lower()
    if quality_raw not in PROFILE_NAMES:
        raise ValueError(f"quality must be one of {', '.join(PROFILE_NAMES)}, got {quality_raw!r}")

    stop_raw = _pick("stop_after", ("SHAPEFORGE_STOP_AFTER", "T3D_STOP_AFTER", "STOP_AFTER"), None, allow_saved=False)
    stop_after: str | None = None
    if stop_raw is not None:
        stop_text = str(stop_raw).strip().lower()
        if stop_text not in STOP_AFTER_PASSES:
            raise ValueError(f"stop-after must be one of {', '.join(STOP_AFTER_PASSES)}, got {stop_raw!r}")
        stop_after = stop_text

    resume_raw = _pick("resume", ("SHAPEFORGE_RESUME", "T3D_RESUME", "RESUME"), None, allow_saved=False)
    resume = str(resume_raw) if resume_raw is not None else None

    seed_raw = _pick("seed", ("SHAPEFORGE_SEED", "T3D_SEED", "SEED"), default_seed)
    seed = _parse_seed(seed_raw, "seed")

    max_sec_raw = _pick("max_seconds", ("SHAPEFORGE_MAX_SECONDS", "T3D_MAX_SECONDS", "MAX_SECONDS"), None)
    max_seconds = _parse_pos_float(max_sec_raw, "max_seconds") if max_sec_raw is not None else None

    max_tri_raw = _pick("max_triangles", ("SHAPEFORGE_MAX_TRIANGLES", "T3D_MAX_TRIANGLES", "MAX_TRIANGLES"), None)
    max_triangles = _parse_pos_int(max_tri_raw, "max_triangles") if max_tri_raw is not None else None

    max_map_raw = _pick("max_map_size", ("SHAPEFORGE_MAX_MAP_SIZE", "T3D_MAX_MAP_SIZE", "MAX_MAP_SIZE"), None)
    max_map_size = _parse_pos_int(max_map_raw, "max_map_size", maximum=8192) if max_map_raw is not None else None

    max_tex_raw = _pick("max_texels", ("SHAPEFORGE_MAX_TEXELS", "T3D_MAX_TEXELS", "MAX_TEXELS"), None)
    max_texels = _parse_pos_int(max_tex_raw, "max_texels") if max_tex_raw is not None else None

    return ResolvedRunConfig(
        quality=quality_raw,
        stop_after=stop_after,
        resume=resume,
        seed=seed,
        max_seconds=max_seconds,
        max_triangles=max_triangles,
        max_map_size=max_map_size,
        max_texels=max_texels,
        sources=sources,
    )


def apply_budget_overrides(
    resolution: ProfileResolution,
    config: ResolvedRunConfig,
) -> tuple[ProfileResolution, BudgetCaps]:
    """Clamp effective budget/map/triangle caps according to user overrides (never raising hard ceilings)."""
    eff = resolution.effective
    budget = eff.budget
    bake = eff.bake
    assembly = eff.assembly

    if config.max_seconds is not None:
        budget = replace(budget, seconds=min(budget.seconds, config.max_seconds))
    if config.max_triangles is not None:
        capped_tris = min(budget.triangles, config.max_triangles, HARD_ASSEMBLY_TRIANGLES)
        budget = replace(budget, triangles=capped_tris)
        assembly = replace(assembly, triangles=min(assembly.triangles, capped_tris))
    if config.max_map_size is not None:
        capped_side = min(bake.side, config.max_map_size, HARD_BAKE_SIDE)
        bake = replace(bake, side=capped_side)
    if config.max_texels is not None:
        budget = replace(budget, texels=min(budget.texels, config.max_texels))

    updated_eff = replace(eff, budget=budget, bake=bake, assembly=assembly)
    updated_res = replace(resolution, effective=updated_eff)
    return updated_res, budget


# ─── 2. Resume State Loading & Interrupt Checkpointing ───────────────────────


@dataclass(frozen=True, slots=True)
class InterruptCheckpoint:
    checkpoint_path: str
    session_id: str | None
    prompt: str
    completed_steps: tuple[str, ...]
    stopped_stage: str
    reason: str
    saved_settings: dict[str, Any]
    plan: dict[str, Any] | None
    scene_path: str | None
    resume_command: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "kind": "interrupt_checkpoint",
            "checkpoint_path": self.checkpoint_path,
            "session_id": self.session_id,
            "prompt": self.prompt,
            "completed_steps": list(self.completed_steps),
            "stopped_stage": self.stopped_stage,
            "reason": self.reason,
            "saved_settings": dict(self.saved_settings),
            "plan": self.plan,
            "scene_path": self.scene_path,
            "resume_command": self.resume_command,
        }


def save_interrupt_checkpoint(
    output_dir: Path,
    *,
    prompt: str,
    session_id: str | None = None,
    completed_steps: Sequence[str] = (),
    stopped_stage: str = "compose",
    reason: str = "interrupted",
    saved_settings: Mapping[str, Any] | None = None,
    plan: Mapping[str, Any] | None = None,
    scene_path: str | None = None,
) -> InterruptCheckpoint:
    """Persist confirmed steps on interrupt/stop outside ``accepted/`` so resume can continue safely."""
    ckpt_dir = Path(output_dir).resolve() / "checkpoints"
    ckpt_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    name = f"checkpoint_{session_id or 'run'}.json"
    ckpt_path = ckpt_dir / name
    resume_cmd = (
        f"shapeforge assembly-compose --resume {shlex.quote(str(ckpt_path))} "
        f"-o {shlex.quote(str(Path(output_dir).resolve()))}"
    )
    ckpt = InterruptCheckpoint(
        checkpoint_path=str(ckpt_path),
        session_id=session_id,
        prompt=prompt,
        completed_steps=tuple(completed_steps),
        stopped_stage=stopped_stage,
        reason=reason,
        saved_settings=dict(saved_settings or {}),
        plan=dict(plan) if plan is not None else None,
        scene_path=scene_path,
        resume_command=resume_cmd,
    )
    tmp = ckpt_path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(ckpt.to_dict(), stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, ckpt_path)
    return ckpt


def load_resume_state(target: str | Path) -> dict[str, Any]:
    """Load saved settings, prompt, plan, and scene from an attempt dir, report, scene, or checkpoint."""
    path = Path(target)
    if not path.exists():
        raise FileNotFoundError(f"Resume source does not exist: {target}")

    if path.is_dir():
        # Attempt directory or publication root?
        if (path / REPORT_NAME).is_file():
            return load_resume_state(path / REPORT_NAME)
        if (path / "assembly_scene.json").is_file():
            return load_resume_state(path / "assembly_scene.json")
        if (path / CONTAINER_SCENE_FILENAME).is_file():
            return load_resume_state(path / CONTAINER_SCENE_FILENAME)
        attempts = list_published_attempts(path)
        ordered = attempts["accepted"] or attempts["diagnostics"]
        if ordered:
            return load_resume_state(ordered[-1] / REPORT_NAME)
        ckpt_dir = path / "checkpoints"
        if ckpt_dir.is_dir():
            ckpts = sorted(ckpt_dir.glob("checkpoint_*.json"), key=lambda p: p.stat().st_mtime_ns)
            if ckpts:
                return load_resume_state(ckpts[-1])
        raise ValueError(f"Directory {path} contains no resumable report, scene, or checkpoint")

    # Binary v2 scene container or JSON file.
    if path.suffix == ".sfsc":
        doc, dense = read_scene_file(path)
        saved_settings = _settings_from_scene(doc)
        return {
            "kind": "scene",
            "source_path": str(path.resolve()),
            "prompt": doc.get("prompt"),
            "plan": doc.get("plan"),
            "scene": doc,
            "scene_path": str(path.resolve()),
            "dense": dense,
            "saved_settings": saved_settings,
            "completed_steps": ["plan", "blockout", "primary", "materials", "compose"],
        }

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Resume file {path} must contain a JSON object")

    if data.get("kind") == "interrupt_checkpoint":
        scene_doc = None
        scene_path = data.get("scene_path")
        if isinstance(scene_path, str) and Path(scene_path).is_file():
            scene_doc, _ = read_scene_file(Path(scene_path))
        return {
            "kind": "checkpoint",
            "source_path": str(path.resolve()),
            "session_id": data.get("session_id"),
            "prompt": data.get("prompt"),
            "plan": data.get("plan"),
            "scene": scene_doc,
            "scene_path": scene_path,
            "dense": False,
            "saved_settings": dict(data.get("saved_settings") or {}),
            "completed_steps": list(data.get("completed_steps") or []),
        }

    if "schema_version" in data and "parts" in data and "instances" in data and "plan" in data:
        return {
            "kind": "scene",
            "source_path": str(path.resolve()),
            "prompt": data.get("prompt"),
            "plan": data.get("plan"),
            "scene": data,
            "scene_path": str(path.resolve()),
            "dense": False,
            "saved_settings": _settings_from_scene(data),
            "completed_steps": ["plan", "blockout", "primary", "materials", "compose"],
        }

    if "outputs" in data and "prompt" in data:
        # assembly_report.json
        scene_doc = None
        scene_path = (data.get("outputs") or {}).get("scene")
        if isinstance(scene_path, str) and Path(scene_path).is_file():
            scene_doc, _ = read_scene_file(Path(scene_path))
        else:
            for cand in (path.parent / "assembly_scene.json", path.parent / CONTAINER_SCENE_FILENAME):
                if cand.is_file():
                    scene_doc, _ = read_scene_file(cand)
                    scene_path = str(cand.resolve())
                    break
        saved_settings = _settings_from_report(data, scene_doc)
        completed = [
            str(s.get("id") or s.get("name"))
            for s in (data.get("steps") or [])
            if isinstance(s, Mapping) and s.get("status") == "completed"
        ]
        return {
            "kind": "report",
            "source_path": str(path.resolve()),
            "session_id": data.get("session_id"),
            "prompt": data.get("prompt"),
            "plan": data.get("plan") or (scene_doc.get("plan") if isinstance(scene_doc, Mapping) else None),
            "scene": scene_doc,
            "scene_path": scene_path,
            "report": data,
            "dense": bool(isinstance(scene_path, str) and scene_path.endswith(".sfsc")),
            "saved_settings": saved_settings,
            "completed_steps": completed,
        }

    if "parts" in data and "instances" in data and "joints" in data:
        # assembly_plan.json
        return {
            "kind": "plan",
            "source_path": str(path.resolve()),
            "prompt": data.get("name") or "",
            "plan": data,
            "scene": None,
            "scene_path": None,
            "dense": False,
            "saved_settings": {},
            "completed_steps": ["plan"],
        }

    raise ValueError(f"Unrecognized resume file format: {path}")


def _settings_from_scene(doc: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    q = doc.get("quality")
    if isinstance(q, Mapping):
        req = q.get("requested") or q.get("profile")
        if isinstance(req, str) and req in PROFILE_NAMES:
            out["quality"] = req
        bake = q.get("bake")
        if isinstance(bake, Mapping) and isinstance(bake.get("side"), int):
            out["max_map_size"] = bake["side"]
    return out


def _settings_from_report(report: Mapping[str, Any], scene_doc: Mapping[str, Any] | None) -> dict[str, Any]:
    out = _settings_from_scene(scene_doc) if scene_doc is not None else {}
    rc = report.get("run_config")
    if isinstance(rc, Mapping):
        for k in ("quality", "seed", "max_seconds", "max_triangles", "max_map_size", "max_texels"):
            if rc.get(k) is not None:
                out[k] = rc[k]
    q = report.get("quality")
    if "quality" not in out and isinstance(q, Mapping):
        req = q.get("requested") or q.get("profile")
        if isinstance(req, str) and req in PROFILE_NAMES:
            out["quality"] = req
    cfg = report.get("configuration")
    if "seed" not in out and isinstance(cfg, Mapping):
        dec = cfg.get("decoding")
        if isinstance(dec, Mapping) and isinstance(dec.get("seed"), int):
            out["seed"] = dec["seed"]
    return out


# ─── 3. Revision Browser, Diffs, Stable-ID Targets & Edit Scopes ─────────────


@dataclass(frozen=True, slots=True)
class RevisionSummary:
    revision_id: str
    bucket: str  # "accepted" | "diagnostics" | "standalone"
    directory: str
    status: str
    prompt: str
    quality: str | None
    part_ids: tuple[str, ...]
    instance_ids: tuple[str, ...]
    instance_to_part: dict[str, str]
    manifest_valid: bool | None
    scene_path: str | None
    report_path: str | None
    blend_path: str | None
    glb_path: str | None
    render_path: str | None
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "revision_id": self.revision_id,
            "bucket": self.bucket,
            "directory": self.directory,
            "status": self.status,
            "prompt": self.prompt,
            "quality": self.quality,
            "part_ids": list(self.part_ids),
            "instance_ids": list(self.instance_ids),
            "instance_to_part": dict(self.instance_to_part),
            "manifest_valid": self.manifest_valid,
            "scene_path": self.scene_path,
            "report_path": self.report_path,
            "blend_path": self.blend_path,
            "glb_path": self.glb_path,
            "render_path": self.render_path,
            "metrics": dict(self.metrics),
        }


def _summarize_attempt_dir(attempt_dir: Path, bucket: str) -> RevisionSummary:
    report_path = attempt_dir / REPORT_NAME
    report: dict[str, Any] = {}
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            report = {}
    manifest_valid: bool | None = None
    if (attempt_dir / MANIFEST_NAME).is_file():
        manifest_valid = verify_published_attempt(attempt_dir).valid

    scene_path: str | None = None
    for cand in (attempt_dir / "assembly_scene.json", attempt_dir / CONTAINER_SCENE_FILENAME):
        if cand.is_file():
            scene_path = str(cand)
            break
    plan = report.get("plan") if isinstance(report.get("plan"), Mapping) else None
    if plan is None and scene_path is not None:
        try:
            sc, _ = read_scene_file(Path(scene_path))
            plan = sc.get("plan") if isinstance(sc.get("plan"), Mapping) else None
        except Exception:
            plan = None

    part_ids: list[str] = []
    inst_ids: list[str] = []
    inst_map: dict[str, str] = {}
    if isinstance(plan, Mapping):
        for p in plan.get("parts") or ():
            if isinstance(p, Mapping) and isinstance(p.get("id"), str):
                part_ids.append(p["id"])
        for i in plan.get("instances") or ():
            if isinstance(i, Mapping) and isinstance(i.get("id"), str):
                inst_ids.append(i["id"])
                if isinstance(i.get("part"), str):
                    inst_map[i["id"]] = i["part"]

    pub = report.get("publication") or {}
    status = str(pub.get("status") or report.get("status") or "unknown")
    q = report.get("quality") or {}
    q_val = q.get("requested") or q.get("profile") if isinstance(q, Mapping) else None
    q_name = str(q_val) if q_val else None
    blend_p = attempt_dir / ASSEMBLY_BLEND_FILENAME
    glb_p = attempt_dir / ASSEMBLY_GLB_FILENAME
    render_p = attempt_dir / ASSEMBLY_RENDER_FILENAME

    return RevisionSummary(
        revision_id=str(pub.get("attempt_id") or attempt_dir.name),
        bucket=bucket,
        directory=str(attempt_dir),
        status=status,
        prompt=str(report.get("prompt") or ""),
        quality=q_name,
        part_ids=tuple(part_ids),
        instance_ids=tuple(inst_ids),
        instance_to_part=inst_map,
        manifest_valid=manifest_valid,
        scene_path=scene_path,
        report_path=str(report_path) if report_path.is_file() else None,
        blend_path=str(blend_p) if blend_p.is_file() else None,
        glb_path=str(glb_p) if glb_p.is_file() else None,
        render_path=str(render_p) if render_p.is_file() else None,
        metrics=dict(report.get("metrics") or {}),
    )


def discover_revisions(root_or_dir: Path) -> list[RevisionSummary]:
    """Discover all published revisions under ``root_or_dir`` (accepted + diagnostics) in chronological order."""
    base = Path(root_or_dir).resolve()
    if not base.exists():
        return []
    revisions: list[tuple[int, RevisionSummary]] = []
    if (base / REPORT_NAME).is_file() or (base / MANIFEST_NAME).is_file():
        bucket = base.parent.name if base.parent.name in ("accepted", "diagnostics") else "standalone"
        revisions.append((base.stat().st_mtime_ns, _summarize_attempt_dir(base, bucket)))
    else:
        buckets = list_published_attempts(base)
        for bucket_name, dirs in buckets.items():
            for d in dirs:
                revisions.append((d.stat().st_mtime_ns, _summarize_attempt_dir(d, bucket_name)))
    revisions.sort(key=lambda item: (item[0], item[1].revision_id))
    return [item[1] for item in revisions]


def format_revisions_table(revisions: Sequence[RevisionSummary]) -> str:
    """Format a readable terminal listing of discovered revisions and their stable IDs."""
    if not revisions:
        return "No revisions found."
    lines = ["Revisions:"]
    for idx, rev in enumerate(revisions, start=1):
        valid_tag = "" if rev.manifest_valid is None else (" [manifest OK]" if rev.manifest_valid else " [CORRUPT]")
        parts_str = ", ".join(rev.part_ids) or "-"
        insts_str = ", ".join(f"{iid}->{rev.instance_to_part.get(iid, '?')}" for iid in rev.instance_ids) or "-"
        lines.append(
            f"  {idx}. [{rev.bucket}/{rev.status}]{valid_tag} id={rev.revision_id} "
            f"quality={rev.quality or '?'} parts=[{parts_str}] instances=[{insts_str}]"
        )
        lines.append(f"     dir: {rev.directory}")
    return "\n".join(lines)


def compute_revision_diff(
    prev_scene: Mapping[str, Any] | None,
    curr_scene: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Compute a concise structural diff between two scene revisions (sizes, parts, instances, materials)."""
    if prev_scene is None or curr_scene is None:
        return {"has_previous": False, "changes": []}
    changes: list[dict[str, Any]] = []
    prev_size = prev_scene.get("size_m")
    curr_size = curr_scene.get("size_m")
    if prev_size != curr_size:
        changes.append({"kind": "assembly_size", "before": prev_size, "after": curr_size})

    prev_parts = {p["part_id"]: p for p in (prev_scene.get("parts") or []) if isinstance(p, Mapping)}
    curr_parts = {p["part_id"]: p for p in (curr_scene.get("parts") or []) if isinstance(p, Mapping)}
    for pid in sorted(set(curr_parts) - set(prev_parts)):
        changes.append({"kind": "part_added", "part_id": pid})
    for pid in sorted(set(prev_parts) - set(curr_parts)):
        changes.append({"kind": "part_removed", "part_id": pid})
    for pid in sorted(set(prev_parts) & set(curr_parts)):
        pp, cp = prev_parts[pid], curr_parts[pid]
        if pp.get("material") != cp.get("material"):
            changes.append({
                "kind": "material_changed",
                "part_id": pid,
                "before": pp.get("material"),
                "after": cp.get("material"),
            })
        p_verts = (pp.get("geometry") or {}).get("vertices_m")
        c_verts = (cp.get("geometry") or {}).get("vertices_m")
        if p_verts != c_verts:
            changes.append({"kind": "geometry_changed", "part_id": pid})

    prev_insts = {i["id"]: i for i in (prev_scene.get("instances") or []) if isinstance(i, Mapping)}
    curr_insts = {i["id"]: i for i in (curr_scene.get("instances") or []) if isinstance(i, Mapping)}
    for iid in sorted(set(prev_insts) | set(curr_insts)):
        if iid not in prev_insts:
            changes.append({"kind": "instance_added", "instance_id": iid, "part_id": curr_insts[iid].get("part")})
        elif iid not in curr_insts:
            changes.append({"kind": "instance_removed", "instance_id": iid})
        elif prev_insts[iid] != curr_insts[iid]:
            changes.append({
                "kind": "instance_changed",
                "instance_id": iid,
                "before": prev_insts[iid],
                "after": curr_insts[iid],
            })
    return {"has_previous": True, "change_count": len(changes), "changes": changes}


def parse_set_assignments(raw_items: Sequence[str] | None) -> dict[str, Any]:
    """Parse repeatable ``--set key=value`` CLI assignments into typed Python values."""
    updates: dict[str, Any] = {}
    for raw in raw_items or ():
        if "=" not in raw:
            raise ValueError(f"--set argument must have key=value form, got {raw!r}")
        key, val_text = raw.split("=", 1)
        key = key.strip()
        val_text = val_text.strip()
        if not key:
            raise ValueError(f"--set key cannot be empty in {raw!r}")
        if key == "size_m":
            parts = [p.strip() for p in val_text.replace("x", ",").split(",") if p.strip()]
            if len(parts) != 3:
                raise ValueError(f"size_m expects 3 metre values (e.g. 0.8,0.4,0.05), got {val_text!r}")
            updates[key] = [float(p) for p in parts]
        elif key in ("width", "depth", "height", "scale", "roughness", "metallic", "relief_m", "roll", "texture_scale"):
            updates[key] = float(val_text)
        elif key in ("map_size",):
            updates[key] = int(val_text)
        elif key in ("base_color", "color"):
            updates["base_color"] = val_text
        else:
            updates[key] = val_text
    return updates


@dataclass(frozen=True, slots=True)
class EditImpactPreview:
    scope: EditScope
    target_ids: tuple[str, ...]
    target_parts: tuple[str, ...]
    target_instances: tuple[str, ...]
    updates: dict[str, Any]
    requires_fork: bool
    fork_plan: dict[str, str]
    untouched_siblings: tuple[str, ...]
    invoked_stages: tuple[str, ...]
    skipped_stages: tuple[str, ...]
    affected_artifacts: tuple[str, ...]
    preserved_artifacts: tuple[str, ...]
    llm_calls_needed: int
    subgraph: AffectedSubgraph

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope.value,
            "target_ids": list(self.target_ids),
            "target_parts": list(self.target_parts),
            "target_instances": list(self.target_instances),
            "updates": dict(self.updates),
            "requires_fork": self.requires_fork,
            "fork_plan": dict(self.fork_plan),
            "untouched_siblings": list(self.untouched_siblings),
            "invoked_stages": list(self.invoked_stages),
            "skipped_stages": list(self.skipped_stages),
            "affected_artifacts": list(self.affected_artifacts),
            "preserved_artifacts": list(self.preserved_artifacts),
            "llm_calls_needed": self.llm_calls_needed,
            "affected_contacts": list(self.subgraph.affected_contacts),
            "affected_maps": list(self.subgraph.affected_maps),
            "affected_cameras": list(self.subgraph.affected_cameras),
        }


def _normalize_scene_for_subgraph(scene_doc: Mapping[str, Any]) -> dict[str, Any]:
    """Adapt standard ``assembly_scene.json`` into the dict view expected by ``compute_affected_subgraph``."""
    parts_list = scene_doc.get("parts") or []
    parts_map: dict[str, Any] = {}
    if isinstance(parts_list, list):
        for item in parts_list:
            if isinstance(item, Mapping) and isinstance(item.get("part_id"), str):
                parts_map[item["part_id"]] = dict(item)
    elif isinstance(parts_list, Mapping):
        parts_map = dict(parts_list)
    insts = list(scene_doc.get("instances") or [])
    joints = list((scene_doc.get("plan") or {}).get("joints") or [])
    contacts = []
    for idx, j in enumerate(joints):
        if isinstance(j, Mapping) and isinstance(j.get("parent"), Mapping) and isinstance(j.get("child"), Mapping):
            contacts.append({
                "id": f"joint_{idx}",
                "a": j["parent"].get("instance"),
                "b": j["child"].get("instance"),
            })
    maps = [
        {"id": f"map:{pid}", "part": pid, "channel": "base_color"}
        for pid, pdata in parts_map.items()
        if isinstance(pdata, Mapping) and (pdata.get("material") or {}).get("texture") is not None
    ]
    return {
        "parts": parts_map,
        "instances": insts,
        "contacts": contacts,
        "maps": maps,
        "exports": {"blend": ASSEMBLY_BLEND_FILENAME, "glb": ASSEMBLY_GLB_FILENAME, "render": ASSEMBLY_RENDER_FILENAME},
    }


def preview_edit_impact(
    scene_doc: Mapping[str, Any],
    target_ids: Sequence[str],
    scope: EditScope | str,
    updates: Mapping[str, Any] | None = None,
) -> EditImpactPreview:
    """Resolve stable part/instance IDs, validate edit scope, and list every affected & preserved artifact."""
    eff_scope = EditScope(scope)
    upd = dict(updates or {})
    plan_raw = scene_doc.get("plan")
    plan: Mapping[str, Any] = plan_raw if isinstance(plan_raw, Mapping) else {}
    known_parts = {
        str(p["id"]) for p in (plan.get("parts") or []) if isinstance(p, Mapping) and isinstance(p.get("id"), str)
    }
    inst_to_part = {
        str(i["id"]): str(i["part"])
        for i in (scene_doc.get("instances") or [])
        if isinstance(i, Mapping) and isinstance(i.get("id"), str) and isinstance(i.get("part"), str)
    }

    if not target_ids:
        raise ValueError("At least one stable --target part or instance ID is required")

    target_parts: list[str] = []
    target_instances: list[str] = []
    for raw_id in target_ids:
        tid = raw_id.strip()
        if tid in known_parts and tid not in inst_to_part:
            if tid not in target_parts:
                target_parts.append(tid)
        elif tid in inst_to_part:
            if eff_scope == EditScope.THIS_INSTANCE:
                if tid not in target_instances:
                    target_instances.append(tid)
            else:
                pid = inst_to_part[tid]
                if pid not in target_parts:
                    target_parts.append(pid)
                if tid not in target_instances:
                    target_instances.append(tid)
        else:
            known = sorted(known_parts | set(inst_to_part))
            raise ValueError(f"Unknown target ID {tid!r}; known stable IDs: {', '.join(known)}")

    # Enforce edit-scope invariants!
    if eff_scope == EditScope.THIS_INSTANCE:
        if not target_instances:
            raise ValueError(
                f"edit-scope 'this-instance' requires an instance ID (e.g. {sorted(inst_to_part)}), "
                f"got part ID(s) {target_parts}"
            )
    if eff_scope in (EditScope.PRESERVE_SHAPE, EditScope.MATERIAL_ONLY):
        bad_shape = sorted(set(upd) & _SHAPE_KEYS)
        if bad_shape:
            raise ValueError(
                f"edit-scope {eff_scope.value!r} freezes shape and forbids modifying geometry field(s): "
                f"{', '.join(bad_shape)}"
            )

    has_shape_edit = bool(set(upd) & _SHAPE_KEYS)
    if eff_scope in (EditScope.PRESERVE_SHAPE, EditScope.MATERIAL_ONLY):
        repair_stage = "micro"
    elif has_shape_edit:
        repair_stage = "primary"
    else:
        repair_stage = "micro"

    norm_scene = _normalize_scene_for_subgraph(scene_doc)
    r_target = RepairTarget(
        stage=repair_stage,  # type: ignore[arg-type]
        part_ids=tuple(target_parts),
        instance_ids=tuple(target_instances),
        isolate_instance=(eff_scope == EditScope.THIS_INSTANCE),
    )
    subgraph = compute_affected_subgraph(norm_scene, r_target)

    affected_arts: list[str] = []
    preserved_arts: list[str] = []
    if repair_stage == "micro":
        affected_arts.extend(["assembly_materials.json", "assembly_scene.json", ASSEMBLY_BLEND_FILENAME,
                              ASSEMBLY_GLB_FILENAME, ASSEMBLY_RENDER_FILENAME, USER_REPORT_HTML_NAME])
        preserved_arts.extend(["assembly_plan.json", "assembly_geometry.json (all meshes frozen)"])
    else:
        affected_arts.extend(["assembly_geometry.json (target parts only)", "assembly_scene.json",
                              ASSEMBLY_BLEND_FILENAME, ASSEMBLY_GLB_FILENAME, ASSEMBLY_RENDER_FILENAME,
                              USER_REPORT_HTML_NAME])
        preserved_arts.append("assembly_plan.json (structure & non-target parts)")

    flat_siblings = tuple(
        sorted(sib for sibs in subgraph.untouched_sibling_copies.values() for sib in sibs)
    )
    for sib in flat_siblings:
        preserved_arts.append(f"instance:{sib} (untouched sibling copy)")
    unaffected_parts = sorted(known_parts - set(subgraph.affected_parts))
    for up in unaffected_parts:
        preserved_arts.append(f"part:{up} (geometry & material cached)")

    return EditImpactPreview(
        scope=eff_scope,
        target_ids=tuple(target_ids),
        target_parts=subgraph.affected_parts,
        target_instances=subgraph.affected_instances,
        updates=upd,
        requires_fork=subgraph.requires_fork,
        fork_plan=dict(subgraph.fork_plan),
        untouched_siblings=flat_siblings,
        invoked_stages=subgraph.invoked_stages,
        skipped_stages=subgraph.skipped_stages,
        affected_artifacts=tuple(affected_arts),
        preserved_artifacts=tuple(preserved_arts),
        llm_calls_needed=0,  # Deterministic local edit requires zero LLM calls!
        subgraph=subgraph,
    )


def format_edit_impact_preview(preview: EditImpactPreview) -> str:
    """Format a human-readable impact preview before applying a targeted edit."""
    lines = [
        f"Edit scope: {preview.scope.value}",
        f"  Targets: parts={list(preview.target_parts)}, instances={list(preview.target_instances)}",
        f"  Stages invoked: {list(preview.invoked_stages)} | skipped: {list(preview.skipped_stages)}",
        f"  LLM calls required: {preview.llm_calls_needed}",
    ]
    if preview.requires_fork:
        lines.append(f"  Instance fork plan: {preview.fork_plan}")
        lines.append(f"  Untouched sibling copies: {list(preview.untouched_siblings)}")
    lines.append("  Affected outputs: " + ", ".join(preview.affected_artifacts))
    lines.append("  Preserved outputs: " + ", ".join(preview.preserved_artifacts))
    return "\n".join(lines)


def _scale_geometry_to_size(
    geometry: dict[str, Any], old_size: Sequence[float], new_size: Sequence[float],
) -> dict[str, Any]:
    """Scale stored metre vertices cleanly when user edits box/part proportions."""
    updated = copy.deepcopy(geometry)
    factors = [
        float(new_size[i]) / float(old_size[i]) if float(old_size[i]) > 1e-9 else 1.0
        for i in range(3)
    ]
    verts = updated.get("vertices_m")
    if isinstance(verts, list):
        updated["vertices_m"] = [
            [float(v[0]) * factors[0], float(v[1]) * factors[1], float(v[2]) * factors[2]]
            for v in verts
        ]
    # Scaled manual mesh drops stale recipe/fit metadata if it no longer matches the recipe verbatim.
    if updated.get("method") == "recipe":
        updated = {"method": "mesh", "vertices_m": updated["vertices_m"], "faces": updated["faces"]}
    elif "fit" in updated:
        updated.pop("fit", None)
    return updated


def apply_local_scene_edit(
    scene_doc: Mapping[str, Any],
    target_ids: Sequence[str],
    scope: EditScope | str,
    updates: Mapping[str, Any],
) -> tuple[dict[str, Any], EditImpactPreview]:
    """Apply a deterministic targeted edit (proportions, instance fork, or material-only) with zero LLM calls."""
    preview = preview_edit_impact(scene_doc, target_ids, scope, updates)
    doc = copy.deepcopy(dict(scene_doc))
    eff_scope = preview.scope

    # Handle single-instance fork when editing ``this-instance`` on a shared part!
    active_part_ids = list(preview.target_parts)
    if eff_scope == EditScope.THIS_INSTANCE and preview.requires_fork:
        norm = _normalize_scene_for_subgraph(doc)
        new_part_ids: list[str] = []
        for inst_id, forked_pid in preview.fork_plan.items():
            norm, orig_pid, created_pid = fork_instance_design(norm, inst_id, new_part_id=forked_pid)
            # Mirror fork into plan.parts, doc.parts, and doc.instances + plan.instances.
            orig_plan_part = next(p for p in doc["plan"]["parts"] if p["id"] == orig_pid)
            forked_plan_part = copy.deepcopy(orig_plan_part)
            forked_plan_part["id"] = created_pid
            doc["plan"]["parts"].append(forked_plan_part)
            orig_scene_part = next(p for p in doc["parts"] if p["part_id"] == orig_pid)
            forked_scene_part = copy.deepcopy(orig_scene_part)
            forked_scene_part["part_id"] = created_pid
            doc["parts"].append(forked_scene_part)
            for inst_entry in doc["plan"]["instances"]:
                if inst_entry["id"] == inst_id:
                    inst_entry["part"] = created_pid
            for inst_entry in doc["instances"]:
                if inst_entry["id"] == inst_id:
                    inst_entry["part"] = created_pid
            new_part_ids.append(created_pid)
        active_part_ids = new_part_ids
    elif eff_scope == EditScope.THIS_INSTANCE:
        inst_to_part = {i["id"]: i["part"] for i in doc["instances"]}
        active_part_ids = list(dict.fromkeys(inst_to_part[iid] for iid in preview.target_instances))

    # Apply material/finish updates (allowed in all 4 scopes).
    for part_entry in doc["parts"]:
        if part_entry["part_id"] not in active_part_ids:
            continue
        mat = dict(part_entry["material"])
        if "base_color" in updates:
            mat["base_color"] = str(updates["base_color"])
        if "roughness" in updates:
            mat["roughness"] = float(updates["roughness"])
        if "metallic" in updates:
            mat["metallic"] = float(updates["metallic"])
        if "relief_m" in updates and isinstance(mat.get("texture"), dict):
            mat["texture"] = {**mat["texture"], "relief_m": float(updates["relief_m"])}
        part_entry["material"] = parse_part_material(mat).to_dict()

    # Apply shape/proportion updates (only when allowed by scope) and re-solve joint placements deterministically!
    shape_changed = False
    if eff_scope not in (EditScope.PRESERVE_SHAPE, EditScope.MATERIAL_ONLY) and (set(updates) & _SHAPE_KEYS):
        plan_parts_by_id = {p["id"]: p for p in doc["plan"]["parts"]}
        scene_parts_by_id = {p["part_id"]: p for p in doc["parts"]}
        for pid in active_part_ids:
            p_spec = plan_parts_by_id[pid]
            old_size = list(p_spec["size_m"])
            new_size = list(old_size)
            if "size_m" in updates:
                new_size = [float(v) for v in updates["size_m"]]
            else:
                if "scale" in updates:
                    f = float(updates["scale"])
                    new_size = [v * f for v in new_size]
                if "width" in updates:
                    new_size[0] = float(updates["width"])
                if "depth" in updates:
                    new_size[1] = float(updates["depth"])
                if "height" in updates:
                    new_size[2] = float(updates["height"])
            if new_size != old_size:
                p_spec["size_m"] = new_size
                scene_parts_by_id[pid]["geometry"] = _scale_geometry_to_size(
                    scene_parts_by_id[pid]["geometry"], old_size, new_size,
                )
                shape_changed = True

        if shape_changed:
            plan_obj = AssemblyPlan.model_validate(doc["plan"])
            meshes = {p["part_id"]: p["geometry"] for p in doc["parts"]}
            # Preserve zero roll or existing joint structure cleanly through compose().
            placements = tuple(
                JointPlacement(j.child.instance, 0.0)
                for j in plan_obj.joints
            )
            comp = compose(plan_obj, placements, meshes).to_dict()
            doc["instances"] = comp["instances"]
            doc["bounds"] = comp["bounds"]
            doc["size_m"] = comp["size_m"]
            doc["plan"]["size_m"] = comp["size_m"]

    # Optional map resolution update inside scene quality block.
    if "map_size" in updates and isinstance(doc.get("quality"), dict):
        bake_blk = dict(doc["quality"].get("bake") or {})
        bake_blk["side"] = min(int(updates["map_size"]), HARD_BAKE_SIDE)
        doc["quality"] = {**doc["quality"], "bake": bake_blk}

    return doc, preview


# ─── 4. --dry-run Preflight ──────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class DryRunNode:
    node_id: str
    pass_name: str
    part_id: str | None
    status: str  # "cached" | "pending" | "skipped_by_stop_after" | "skipped_by_scope"
    executor: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "pass_name": self.pass_name,
            "part_id": self.part_id,
            "status": self.status,
            "executor": self.executor,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class DryRunPlan:
    plan_known: bool
    uncertainty_notice: str | None
    config: ResolvedRunConfig
    nodes: tuple[DryRunNode, ...]
    cache_hits: int
    pending_count: int
    skipped_count: int
    cost_range: dict[str, Any]
    missing_resources: tuple[str, ...]
    edit_impact: EditImpactPreview | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_known": self.plan_known,
            "uncertainty_notice": self.uncertainty_notice,
            "config": self.config.to_dict(),
            "nodes": [n.to_dict() for n in self.nodes],
            "cache_hits": self.cache_hits,
            "pending_count": self.pending_count,
            "skipped_count": self.skipped_count,
            "cost_range": dict(self.cost_range),
            "missing_resources": list(self.missing_resources),
            "edit_impact": self.edit_impact.to_dict() if self.edit_impact is not None else None,
        }

    def format_terminal(self) -> str:
        lines = [
            f"Dry-run ({'known plan' if self.plan_known else 'new prompt — plan unknown'}):",
            f"  Quality: {self.config.quality} (source={self.config.sources.get('quality')}), "
            f"seed={self.config.seed} (source={self.config.sources.get('seed')}), "
            f"stop_after={self.config.stop_after or 'none'}",
        ]
        if self.uncertainty_notice:
            lines.append(f"  Uncertainty: {self.uncertainty_notice}")
        lines.append(
            f"  Nodes: {len(self.nodes)} total "
            f"(cached={self.cache_hits}, pending={self.pending_count}, skipped={self.skipped_count})"
        )
        for node in self.nodes:
            part_label = f" part={node.part_id}" if node.part_id else ""
            lines.append(
                f"    - [{node.status}] {node.pass_name}/{node.node_id}{part_label} "
                f"({node.executor}): {node.reason}"
            )
        cr = self.cost_range
        lines.append(
            f"  Estimated cost range: LLM calls={cr.get('llm_calls_min')}..{cr.get('llm_calls_max')}, "
            f"time={cr.get('seconds_min')}..{cr.get('seconds_max')}s, "
            f"triangles<={cr.get('triangles_max')}, map_side<={cr.get('map_side_max')}"
        )
        if self.edit_impact is not None:
            lines.append(format_edit_impact_preview(self.edit_impact))
        if self.missing_resources:
            lines.append("  Missing models/resources:")
            for item in self.missing_resources:
                lines.append(f"    ! {item}")
        else:
            lines.append("  Missing models/resources: none")
        return "\n".join(lines)


def run_dry_run(
    *,
    prompt: str | None,
    config: ResolvedRunConfig,
    resume_state: Mapping[str, Any] | None = None,
    cache_dir: Path | None = None,
    blender_executable: str | None = None,
    no_blender: bool = False,
    provider: str = "llamacpp",
    model: str | None = None,
    base_url: str | None = None,
    brief_path: Path | None = None,
    requirements_path: Path | None = None,
    replay_path: Path | None = None,
    edit_impact: EditImpactPreview | None = None,
    rebuild_mode: str | None = None,
) -> DryRunPlan:
    """Inspect upcoming nodes, cache hits, cost range, and missing models/resources without executing."""
    res = resolve_profile(config.quality)
    res, budget_caps = apply_budget_overrides(res, config)
    missing: list[str] = []

    if brief_path is not None and not Path(brief_path).is_file():
        missing.append(f"brief file not found: {brief_path}")
    if requirements_path is not None and not Path(requirements_path).is_file():
        missing.append(f"requirements file not found: {requirements_path}")
    if replay_path is not None and not Path(replay_path).is_file():
        missing.append(f"replay file not found: {replay_path}")

    if not no_blender:
        if blender_executable:
            if not Path(blender_executable).is_file() and shutil.which(blender_executable) is None:
                missing.append(f"Blender executable not found: {blender_executable}")
        elif shutil.which("blender") is None and not Path("/opt/homebrew/bin/blender").is_file():
            missing.append("Blender executable not found in PATH (pass --blender or --no-blender)")

    plan = (resume_state or {}).get("plan")
    scene = (resume_state or {}).get("scene")
    completed_set = set((resume_state or {}).get("completed_steps") or ())

    # Inspect cache directory if supplied.
    cache_complete_count = 0
    if cache_dir is not None and Path(cache_dir).is_dir():
        try:
            cache = AssemblyCache(Path(cache_dir))
            states = cache.summary().get("states")
            cache_complete_count = int(states.get("complete", 0)) if isinstance(states, Mapping) else 0
        except Exception:
            cache_complete_count = 0

    stop_order_map = {"blockout": 0, "primary": 1, "secondary": 2, "micro": 3}
    stop_idx = stop_order_map[config.stop_after] if config.stop_after in stop_order_map else 99

    if not isinstance(plan, Mapping):
        # Unknown new prompt: explicitly report uncertainty before planner responds!
        if rebuild_mode is None and replay_path is None:
            if provider == "llamacpp" and not base_url and shutil.which("llm") is None:
                missing.append("local LLM endpoint (--base-url) or `llm` launcher not detected")
            if not model and provider in ("openai", "gemini"):
                missing.append(f"model ID required for provider {provider!r} (--model)")
        uncertainty = (
            "Plan is not built yet for this new prompt: exact part count, per-node cache hits, "
            "and precise cost will be determined only after the A1 planner responds."
        )
        nodes = (
            DryRunNode("a1_plan", "blockout", None, "pending", "llm", "new prompt requires planning"),
            DryRunNode(
                "blockout_check", "blockout", None,
                "pending", "cpu", "verify envelope and joints after plan",
            ),
            DryRunNode(
                "primary_geometry", "primary", None,
                "skipped_by_stop_after" if stop_idx < 1 else "pending",
                "llm",
                "stopped after blockout" if stop_idx < 1 else "per-part geometry (count unknown until plan)",
            ),
            DryRunNode(
                "secondary_details", "secondary", None,
                "skipped_by_stop_after" if stop_idx < 2 else "pending",
                "native",
                "stopped before secondary" if stop_idx < 2 else "detail pass (depends on primary)",
            ),
            DryRunNode(
                "micro_materials", "micro", None,
                "skipped_by_stop_after" if stop_idx < 3 else "pending",
                "llm",
                "stopped before micro" if stop_idx < 3 else "PBR materials & UV bake",
            ),
            DryRunNode(
                "export_blend_glb",
                "export",
                None,
                (
                    "skipped_by_stop_after"
                    if config.stop_after is not None
                    else ("skipped_by_scope" if no_blender else "pending")
                ),
                "blender",
                "export skipped" if (config.stop_after is not None or no_blender) else "export BLEND + GLB + render",
            ),
        )
        pending_n = sum(1 for n in nodes if n.status == "pending")
        skipped_n = len(nodes) - pending_n
        return DryRunPlan(
            plan_known=False,
            uncertainty_notice=uncertainty,
            config=config,
            nodes=nodes,
            cache_hits=cache_complete_count,
            pending_count=pending_n,
            skipped_count=skipped_n,
            cost_range={
                "certainty": "unplanned_upper_bound",
                "llm_calls_min": 1,
                "llm_calls_max": budget_caps.model_calls,
                "seconds_min": 5.0,
                "seconds_max": budget_caps.seconds,
                "triangles_max": budget_caps.triangles,
                "map_side_max": res.effective.bake.side,
                "texels_max": budget_caps.texels,
            },
            missing_resources=tuple(missing),
            edit_impact=edit_impact,
        )

    # Known plan: compute exact per-node status, cache hits, and cost range!
    parts = [p for p in (plan.get("parts") or []) if isinstance(p, Mapping) and isinstance(p.get("id"), str)]
    scene_parts = {
        p["part_id"]: p for p in ((scene or {}).get("parts") or []) if isinstance(p, Mapping)
    }
    nodes_list: list[DryRunNode] = []

    def _add(node_id: str, pass_name: str, part_id: str | None, status: str, executor: str, reason: str) -> None:
        nodes_list.append(DryRunNode(node_id, pass_name, part_id, status, executor, reason))

    # Plan & blockout already present.
    _add("a1_plan", "blockout", None, "cached", "llm", "plan loaded from saved revision")
    _add("blockout_check", "blockout", None, "cached", "cpu", "envelope & joints already verified")

    affected_parts = set(edit_impact.target_parts) if edit_impact is not None else None
    invoked_stages = set(edit_impact.invoked_stages) if edit_impact is not None else None

    for p in parts:
        pid = str(p["id"])
        has_geom = pid in scene_parts and bool((scene_parts[pid].get("geometry") or {}).get("vertices_m"))
        if rebuild_mode == "snapshot":
            _add(f"geom:{pid}", "primary", pid, "cached", "cpu", "snapshot replay reuses verified mesh")
        elif invoked_stages is not None and "primary" not in invoked_stages:
            _add(f"geom:{pid}", "primary", pid, "cached", "cpu", f"preserved by {edit_impact.scope.value}")  # type: ignore[union-attr]
        elif affected_parts is not None and pid not in affected_parts and has_geom:
            _add(f"geom:{pid}", "primary", pid, "cached", "cpu", "unaffected part preserved from cache")
        elif stop_idx < 1:
            _add(f"geom:{pid}", "primary", pid, "skipped_by_stop_after", "llm", "stopped after blockout")
        elif has_geom and (affected_parts is None and rebuild_mode != "recipe"):
            _add(f"geom:{pid}", "primary", pid, "cached", "cpu", "verified mesh loaded from resume state")
        else:
            exec_kind = "native" if (rebuild_mode == "recipe" or edit_impact is not None) else "llm"
            _add(f"geom:{pid}", "primary", pid, "pending", exec_kind, "geometry requires build/recomputation")

    for p in parts:
        pid = str(p["id"])
        has_mat = pid in scene_parts and bool(scene_parts[pid].get("material"))
        if rebuild_mode in ("snapshot", "recipe"):
            _add(f"mat:{pid}", "micro", pid, "cached", "cpu", "offline rebuild reuses saved material")
        elif stop_idx < 3:
            _add(f"mat:{pid}", "micro", pid, "skipped_by_stop_after", "llm", f"stopped after {config.stop_after}")
        elif edit_impact is not None:
            if pid in (affected_parts or set()):
                _add(f"mat:{pid}", "micro", pid, "pending", "cpu", f"local material update ({edit_impact.scope.value})")
            else:
                _add(f"mat:{pid}", "micro", pid, "cached", "cpu", "unaffected part material preserved")
        elif has_mat and "materials" in completed_set:
            _add(f"mat:{pid}", "micro", pid, "cached", "cpu", "material loaded from resume state")
        else:
            _add(f"mat:{pid}", "micro", pid, "pending", "llm", "material design pending")

    if config.stop_after is not None:
        _add(
            "export_blend_glb", "export", None, "skipped_by_stop_after",
            "blender", f"stopped after {config.stop_after}",
        )
    elif no_blender:
        _add("export_blend_glb", "export", None, "skipped_by_scope", "blender", "--no-blender set")
    else:
        _add(
            "export_blend_glb", "export", None, "pending",
            "blender", "export editable BLEND, autonomous GLB & preview",
        )

    pending_llm = sum(1 for n in nodes_list if n.status == "pending" and n.executor == "llm")
    pending_blender = sum(1 for n in nodes_list if n.status == "pending" and n.executor == "blender")
    if pending_llm > 0 and replay_path is None and rebuild_mode is None:
        if provider == "llamacpp" and not base_url and shutil.which("llm") is None:
            missing.append("local LLM endpoint (--base-url) or `llm` launcher not detected")

    hits = sum(1 for n in nodes_list if n.status == "cached") + cache_complete_count
    pending = sum(1 for n in nodes_list if n.status == "pending")
    skipped = sum(1 for n in nodes_list if n.status.startswith("skipped"))

    est_sec_min = round(pending_llm * 3.0 + pending_blender * 4.0 + 0.5, 1)
    est_sec_max = round(min(budget_caps.seconds, pending_llm * 15.0 + pending_blender * 20.0 + 2.0), 1)
    return DryRunPlan(
        plan_known=True,
        uncertainty_notice=None,
        config=config,
        nodes=tuple(nodes_list),
        cache_hits=hits,
        pending_count=pending,
        skipped_count=skipped,
        cost_range={
            "certainty": "planned_estimate",
            "llm_calls_min": pending_llm,
            "llm_calls_max": min(budget_caps.model_calls, pending_llm * 2),
            "seconds_min": est_sec_min,
            "seconds_max": est_sec_max,
            "triangles_max": budget_caps.triangles,
            "map_side_max": res.effective.bake.side,
            "texels_max": budget_caps.texels,
        },
        missing_resources=tuple(missing),
        edit_impact=edit_impact,
    )


# ─── 5. Structured Terminal Progress & Clean Blender/User Error Separation ───


@dataclass(frozen=True, slots=True)
class ProgressSnapshot:
    current_pass: str
    part_name: str | None
    completed_branches: int
    total_branches: int
    retries_used: int
    retry_limit: int
    model_calls: int
    elapsed_seconds: float
    triangles_used: int = 0
    first_failure_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "current_pass": self.current_pass,
            "part_name": self.part_name,
            "completed_branches": self.completed_branches,
            "total_branches": self.total_branches,
            "retries_used": self.retries_used,
            "retry_limit": self.retry_limit,
            "model_calls": self.model_calls,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "triangles_used": self.triangles_used,
            "first_failure_reason": self.first_failure_reason,
        }


def format_progress_line(snap: ProgressSnapshot) -> str:
    """Format one concise, structured progress status line without raw Blender noise."""
    part = snap.part_name or "-"
    base = (
        f"[pass={snap.current_pass}] part={part} "
        f"branches={snap.completed_branches}/{snap.total_branches} "
        f"retries={snap.retries_used}/{snap.retry_limit} "
        f"cost={snap.model_calls} calls, {snap.elapsed_seconds:.1f}s, {snap.triangles_used} tris"
    )
    if snap.first_failure_reason:
        return f"{base} | first_failure={snap.first_failure_reason}"
    return base


def format_user_error(
    message: str,
    *,
    stage: str | None = None,
    blender_log: Path | None = None,
) -> str:
    """Format a user-facing error cleanly, pointing to a separate Blender log instead of mixing raw output."""
    cleaned = message.strip().splitlines()[0] if message.strip() else "unknown error"
    prefix = f"[Error:{stage}]" if stage else "[Error]"
    if blender_log is not None:
        return f"{prefix} {cleaned} (Blender log: {blender_log})"
    return f"{prefix} {cleaned}"


class TerminalProgressReporter:
    """Tracks pass/branch/retry/cost/first-failure progress and isolates Blender logs from user messages."""

    def __init__(self, *, retry_limit: int = 3, blender_log_path: Path | None = None) -> None:
        self.retry_limit = retry_limit
        self.blender_log_path = blender_log_path
        self.first_failure: str | None = None
        self.history: list[ProgressSnapshot] = []
        self._blender_lines: list[str] = []

    def record_blender_output(self, line: str) -> None:
        """Route raw Blender output to the separate Blender log buffer, never mixing with user errors."""
        text = line.rstrip("\r\n")
        if not text:
            return
        self._blender_lines.append(text)
        if self.blender_log_path is not None:
            self.blender_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.blender_log_path.open("a", encoding="utf-8") as stream:
                stream.write(text + "\n")

    def update(
        self,
        *,
        current_pass: str,
        part_name: str | None = None,
        completed_branches: int = 0,
        total_branches: int = 0,
        retries_used: int = 0,
        model_calls: int = 0,
        elapsed_seconds: float = 0.0,
        triangles_used: int = 0,
        failure_reason: str | None = None,
    ) -> str:
        if failure_reason and self.first_failure is None:
            self.first_failure = failure_reason
        snap = ProgressSnapshot(
            current_pass=current_pass,
            part_name=part_name,
            completed_branches=completed_branches,
            total_branches=total_branches,
            retries_used=retries_used,
            retry_limit=self.retry_limit,
            model_calls=model_calls,
            elapsed_seconds=elapsed_seconds,
            triangles_used=triangles_used,
            first_failure_reason=self.first_failure,
        )
        self.history.append(snap)
        return format_progress_line(snap)


# ─── 6. Four Separate Verdicts, Failure Continuations & Offline HTML Report ──


@dataclass(frozen=True, slots=True)
class FailureContinuation:
    check_id: str
    category: str  # "requirement" | "brief" | "visual" | "export" | "pipeline"
    part_id: str | None
    measured: str
    target: str
    detail: str
    safe_point: str
    continue_command: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "category": self.category,
            "part_id": self.part_id,
            "measured": self.measured,
            "target": self.target,
            "detail": self.detail,
            "safe_point": self.safe_point,
            "continue_command": self.continue_command,
        }


def extract_four_verdicts(report: Mapping[str, Any]) -> dict[str, str]:
    """Return the 4 strictly separated F31 verdicts: built, exported, requirements_verified, visually_evaluated."""
    assembly = report.get("assembly") or {}
    export = report.get("export") or {}
    conformance = report.get("conformance") or {}
    verdicts = report.get("verdicts") or {}
    scene = report.get("scene") or {}
    combined = report.get("combined_review") or {}

    built = str(assembly.get("status") or ("ok" if report.get("status") == "ok" else "failed"))
    exported = str(export.get("status") or "skipped")
    req_verified = str(conformance.get("status") or "unverified")
    visual = str(
        verdicts.get("visual")
        or combined.get("overall_status")
        or scene.get("status")
        or "unverified"
    )
    return {
        "built": built,
        "exported": exported,
        "requirements_verified": req_verified,
        "visually_evaluated": visual,
    }


def _safe_continue_cmd(
    resume_ref: str,
    out_dir: str,
    *,
    part_id: str | None = None,
    scope: str | None = None,
    quality: str | None = None,
    rebuild_only: bool = False,
) -> str:
    if rebuild_only:
        return f"shapeforge assembly-rebuild {shlex.quote(resume_ref)} -o {shlex.quote(out_dir)} --mode snapshot"
    parts = ["shapeforge", "assembly-compose", "--resume", shlex.quote(resume_ref)]
    if part_id:
        parts.extend(["--target", shlex.quote(part_id)])
    if scope:
        parts.extend(["--edit-scope", scope])
    if quality:
        parts.extend(["--quality", quality])
    parts.extend(["-o", shlex.quote(out_dir)])
    return " ".join(parts)


def build_failure_continuations(
    report: Mapping[str, Any],
    *,
    report_dir: Path,
) -> list[FailureContinuation]:
    """Attach measurement, target, part ID, and a safe continuation command to every failure in ``report``."""
    out: list[FailureContinuation] = []
    outputs = report.get("outputs") or {}
    scene_ref = str(outputs.get("scene") or (report_dir / "assembly_scene.json"))
    resume_ref = str(outputs.get("report") or (report_dir / REPORT_NAME))
    in_bucket = report_dir.parent.name in ("accepted", "diagnostics")
    next_out = str(report_dir.parent / "repaired" if in_bucket else report_dir)
    quality = str((report.get("quality") or {}).get("requested") or "preview")

    for cat, block_key in (("brief", "brief_validation"), ("requirement", "conformance")):
        block = report.get(block_key)
        if not isinstance(block, Mapping):
            continue
        for chk in block.get("checks") or ():
            if not isinstance(chk, Mapping) or chk.get("status") == "ok":
                continue
            cid = str(chk.get("id") or "check")
            part_id = chk.get("part") or chk.get("target") or chk.get("element")
            part_str = str(part_id) if isinstance(part_id, str) and part_id else None
            measured = str(chk.get("measured", chk.get("actual", "n/a")))
            target = str(chk.get("expected", chk.get("target_value", chk.get("meters", "see detail"))))
            detail = str(chk.get("detail") or chk.get("reason") or "check failed")
            scope = "material-only" if "material" in cid.lower() or "color" in cid.lower() else "all-copies"
            out.append(FailureContinuation(
                check_id=cid,
                category=cat,
                part_id=part_str,
                measured=measured,
                target=target,
                detail=detail,
                safe_point="primary" if scope == "all-copies" else "micro",
                continue_command=_safe_continue_cmd(
                    resume_ref, next_out, part_id=part_str, scope=scope, quality=quality,
                ),
            ))

    # Visual critic defects if present.
    combined = report.get("combined_review") or {}
    for defect in combined.get("defects") or ():
        if not isinstance(defect, Mapping):
            continue
        affected = defect.get("affected_ids")
        pid = defect.get("part_id") or (affected[0] if isinstance(affected, list) and affected else None)
        part_str = str(pid) if pid else None
        out.append(FailureContinuation(
            check_id=str(defect.get("defect_id") or defect.get("code") or "visual_defect"),
            category="visual",
            part_id=part_str,
            measured=str(defect.get("measured", defect.get("severity", "defect"))),
            target=str(defect.get("expected", "pass visual critic")),
            detail=str(defect.get("description") or defect.get("detail") or "visual defect"),
            safe_point=str(defect.get("repair_stage") or "micro"),
            continue_command=_safe_continue_cmd(
                resume_ref, next_out, part_id=part_str, scope="material-only", quality=quality,
            ),
        ))

    # Export / format compatibility failures.
    export = report.get("export") or {}
    if isinstance(export, Mapping) and export.get("status") == "failed":
        out.append(FailureContinuation(
            check_id="export_failed",
            category="export",
            part_id=None,
            measured="failed",
            target="valid BLEND + GLB + render",
            detail=str(export.get("error") or "export failed"),
            safe_point="export",
            continue_command=_safe_continue_cmd(scene_ref, next_out, rebuild_only=True),
        ))
    compat = report.get("format_compatibility") or (
        export.get("format_compatibility") if isinstance(export, Mapping) else None
    )
    if isinstance(compat, Mapping):
        for loss in compat.get("mandatory_losses") or ():
            if not isinstance(loss, Mapping):
                continue
            pid = loss.get("part_id")
            out.append(FailureContinuation(
                check_id=str(loss.get("property_name") or "mandatory_loss"),
                category="export",
                part_id=str(pid) if pid else None,
                measured="not_transferred",
                target="preserved in export",
                detail=str(loss.get("detail") or "mandatory property lost"),
                safe_point="export",
                continue_command=_safe_continue_cmd(scene_ref, next_out, rebuild_only=True),
            ))

    # Generic pipeline failure if no specific check already captured it.
    if report.get("status") != "ok" and not out:
        out.append(FailureContinuation(
            check_id=str(report.get("failed_step") or "pipeline_error"),
            category="pipeline",
            part_id=None,
            measured="failed",
            target="ok",
            detail=str(report.get("error") or "pipeline failed"),
            safe_point="blockout",
            continue_command=_safe_continue_cmd(resume_ref, next_out, quality=quality),
        ))

    return out


def _rel_href(target: Path | str, base_dir: Path) -> str:
    try:
        rel = os.path.relpath(Path(target).resolve(), base_dir.resolve())
    except ValueError:
        rel = str(target)
    posix = Path(rel).as_posix()
    return urllib.parse.quote(posix, safe="/")


@dataclass(frozen=True, slots=True)
class OfflineUserReport:
    html_path: str
    json_path: str | None
    verdicts: dict[str, str]
    failures: tuple[FailureContinuation, ...]
    stage_views: dict[str, dict[str, Any]]
    closeups: tuple[dict[str, str], ...]
    maps: tuple[dict[str, str], ...]
    warnings: tuple[str, ...]
    file_links: tuple[dict[str, str], ...]
    revision_history: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "offline": True,
            "html_path": self.html_path,
            "json_path": self.json_path,
            "verdicts": dict(self.verdicts),
            "failures": [f.to_dict() for f in self.failures],
            "stage_views": self.stage_views,
            "closeups": list(self.closeups),
            "maps": list(self.maps),
            "warnings": list(self.warnings),
            "file_links": list(self.file_links),
            "revision_history": list(self.revision_history),
        }


def generate_offline_user_report(
    report: Mapping[str, Any],
    output_dir: Path,
    *,
    stage_renders: Mapping[str, Path | str] | None = None,
    closeups: Sequence[Mapping[str, Any]] = (),
    baked_maps: Sequence[Mapping[str, Any]] = (),
    revisions: Sequence[RevisionSummary] = (),
    revision_diff: Mapping[str, Any] | None = None,
    write_json_sidecar: bool = False,
) -> OfflineUserReport:
    """Generate a 100% self-contained offline local HTML report (zero network/CDN dependencies)."""
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / USER_REPORT_HTML_NAME
    json_path = out_dir / USER_REPORT_JSON_NAME if write_json_sidecar else None

    prompt = str(report.get("prompt") or "")
    verdicts = extract_four_verdicts(report)
    failures = tuple(build_failure_continuations(report, report_dir=out_dir))

    # Project assumptions from design_brief / design_record.
    brief_block = report.get("design_brief") or {}
    assumptions: list[str] = []
    if isinstance(brief_block, Mapping):
        for item in brief_block.get("assumptions") or brief_block.get("constraints") or ():
            assumptions.append(json.dumps(item, ensure_ascii=False) if isinstance(item, Mapping) else str(item))
    design_rec = report.get("design_record") or {}
    if isinstance(design_rec, Mapping):
        for key in ("style", "notes", "assumptions"):
            val = design_rec.get(key)
            if isinstance(val, list):
                assumptions.extend(str(v) for v in val)
            elif isinstance(val, str) and val:
                assumptions.append(f"{key}: {val}")

    # Locked camera metadata shared across the 4 model states.
    export = report.get("export") or {}
    camera_meta = (
        export.get("camera")
        or (report.get("review_bundle") or {}).get("camera_lock")
        or {"mode": "locked_three_quarter", "focal_length_mm": 50.0}
    )
    outputs = report.get("outputs") or {}
    final_render = outputs.get("render")
    stage_map = dict(stage_renders or {})
    stopped_pass = report.get("stopped_after_pass")

    # Auto-discover stage renders if placed in review_bundle/ or layout_review_*.
    for stage_name in ("blockout", "primary", "secondary", "micro"):
        if stage_name not in stage_map:
            cand = out_dir / "review_bundle" / f"{stage_name}_hero.png"
            if cand.is_file():
                stage_map[stage_name] = cand
            elif stage_name == "micro" and isinstance(final_render, str) and Path(final_render).is_file():
                stage_map[stage_name] = final_render

    stage_views: dict[str, dict[str, Any]] = {}
    for stage_name in ("blockout", "primary", "secondary", "micro"):
        img_ref = stage_map.get(stage_name)
        if img_ref is not None and Path(img_ref).is_file():
            stage_views[stage_name] = {
                "status": "rendered",
                "href": _rel_href(img_ref, out_dir),
                "label": Path(img_ref).name,
                "camera": camera_meta,
            }
        else:
            note = (
                f"stopped after {stopped_pass}"
                if stopped_pass and STOP_AFTER_PASSES.index(stage_name) > STOP_AFTER_PASSES.index(str(stopped_pass))
                else "not rendered in this run"
            )
            stage_views[stage_name] = {"status": "unavailable", "href": None, "label": note, "camera": camera_meta}

    # Closeups gallery.
    closeup_entries: list[dict[str, str]] = []
    for item in closeups:
        p = item.get("path")
        if p and Path(p).is_file():
            closeup_entries.append({"label": str(item.get("label") or Path(p).name), "href": _rel_href(p, out_dir)})
    rb_dir = out_dir / "review_bundle"
    if rb_dir.is_dir():
        for png in sorted(rb_dir.glob("*closeup*.png")):
            closeup_entries.append({"label": png.stem, "href": _rel_href(png, out_dir)})

    # Baked maps gallery.
    map_entries: list[dict[str, str]] = []
    for item in baked_maps:
        p = item.get("path")
        if p and Path(p).is_file():
            map_entries.append({
                "label": str(item.get("channel") or item.get("label") or Path(p).name),
                "href": _rel_href(p, out_dir),
            })
    for mdir in (out_dir / "maps", out_dir / "bakes"):
        if mdir.is_dir():
            for png in sorted(mdir.glob("*.png")):
                map_entries.append({"label": png.stem, "href": _rel_href(png, out_dir)})

    # Warnings.
    warnings_list: list[str] = []
    for w in (report.get("warnings") or ()):
        warnings_list.append(str(w))
    for part_id, mtrace in (report.get("materials") or {}).items():
        if isinstance(mtrace, Mapping):
            for w in mtrace.get("warnings") or ():
                warnings_list.append(f"[{part_id}] {w}")
    compat = report.get("format_compatibility") or (
        export.get("format_compatibility") if isinstance(export, Mapping) else None
    )
    if isinstance(compat, Mapping):
        for item in compat.get("not_transferred") or ():
            if isinstance(item, Mapping):
                tag = "MANDATORY LOSS" if item.get("mandatory") else "format note"
                warnings_list.append(f"[{tag}] {item.get('property_name')}: {item.get('detail')}")

    # Relative file links.
    file_links: list[dict[str, str]] = []
    for key, val in sorted(outputs.items()):
        if isinstance(val, str) and val:
            file_links.append({"label": key, "href": _rel_href(val, out_dir), "name": Path(val).name})
    if (out_dir / MANIFEST_NAME).is_file():
        file_links.append({
            "label": "manifest", "href": _rel_href(out_dir / MANIFEST_NAME, out_dir), "name": MANIFEST_NAME,
        })

    rev_hist = tuple(r.to_dict() for r in revisions)

    # Render clean, 100% self-contained offline HTML (no external URLs/scripts/fonts!).
    def _esc(val: Any) -> str:
        return html.escape(str(val), quote=True)

    def _badge_cls(st: str) -> str:
        low = st.lower()
        if low in ("ok", "accepted", "pass"):
            return "ok"
        if low in ("failed", "rejected", "fail"):
            return "fail"
        return "warn"

    verdict_cards = "".join(
        f'<div class="card { _badge_cls(val) }"><div class="lbl">{_esc(label)}</div>'
        f'<div class="val">{_esc(val)}</div></div>'
        for label, val in (
            ("Собрано (Built)", verdicts["built"]),
            ("Экспортировано (Exported)", verdicts["exported"]),
            ("Проверено по требованиям (Requirements)", verdicts["requirements_verified"]),
            ("Визуально оценено (Visual)", verdicts["visually_evaluated"]),
        )
    )

    stage_cards = []
    for st_name in ("blockout", "primary", "secondary", "micro"):
        info = stage_views[st_name]
        if info["href"]:
            media = f'<a href="{info["href"]}"><img src="{info["href"]}" alt="{_esc(st_name)}"></a>'
        else:
            media = f'<div class="placeholder">{_esc(info["label"])}</div>'
        stage_cards.append(
            f'<div class="stage"><h4>{_esc(st_name.title())}</h4>{media}'
            f'<div class="meta">Camera: {_esc(json.dumps(info["camera"], ensure_ascii=False))}</div></div>'
        )

    failure_rows = "".join(
        "<tr>"
        f"<td>{_esc(f.check_id)}</td>"
        f"<td>{_esc(f.part_id or '-')}</td>"
        f"<td>{_esc(f.measured)}</td>"
        f"<td>{_esc(f.target)}</td>"
        f"<td>{_esc(f.detail)}</td>"
        f"<td><code>{_esc(f.continue_command)}</code></td>"
        "</tr>"
        for f in failures
    ) or '<tr><td colspan="6">Отказов не зафиксировано.</td></tr>'

    assumptions_html = (
        "<ul>" + "".join(f"<li>{_esc(a)}</li>" for a in assumptions) + "</ul>"
        if assumptions
        else "<p>Явных допущений сверх текста запроса не зафиксировано.</p>"
    )
    closeups_html = (
        '<div class="grid">'
        + "".join(
            f'<figure><a href="{c["href"]}"><img src="{c["href"]}" alt="{_esc(c["label"])}"></a>'
            f'<figcaption>{_esc(c["label"])}</figcaption></figure>'
            for c in closeup_entries
        )
        + "</div>"
        if closeup_entries
        else "<p>Крупные планы не прикреплены.</p>"
    )
    maps_html = (
        '<div class="grid">'
        + "".join(
            f'<figure><a href="{m["href"]}"><img src="{m["href"]}" alt="{_esc(m["label"])}"></a>'
            f'<figcaption>{_esc(m["label"])}</figcaption></figure>'
            for m in map_entries
        )
        + "</div>"
        if map_entries
        else "<p>Отдельные карты не прикреплены (встроены в GLB или материал однородный).</p>"
    )
    warnings_html = (
        "<ul>" + "".join(f"<li>{_esc(w)}</li>" for w in warnings_list) + "</ul>"
        if warnings_list
        else "<p>Предупреждений нет.</p>"
    )
    diff_changes = (revision_diff or {}).get("changes") or []
    revisions_html = (
        "<ul>"
        + "".join(
            f"<li><b>{_esc(r.revision_id)}</b> [{_esc(r.bucket)}/{_esc(r.status)}] — "
            f"parts={_esc(', '.join(r.part_ids))}</li>"
            for r in revisions
        )
        + "</ul>"
        if revisions
        else "<p>Единственная ревизия.</p>"
    )
    if diff_changes:
        revisions_html += (
            "<h4>Изменения относительно предыдущей ревизии</h4><ul>"
            + "".join(f"<li><code>{_esc(json.dumps(c, ensure_ascii=False))}</code></li>" for c in diff_changes)
            + "</ul>"
        )
    files_html = (
        "<ul>"
        + "".join(
            f'<li><b>{_esc(f["label"])}</b>: <a href="{f["href"]}">{_esc(f["name"])}</a></li>'
            for f in file_links
        )
        + "</ul>"
    )

    doc_html = f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>ShapeForge Offline Report</title>
<style>
body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; color: #1f2430; background: #fafbfc; }}
h1, h2, h3, h4 {{ margin-top: 1.2em; }}
.verdicts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin: 16px 0; }}
.card {{ border: 1px solid #d0d7de; border-radius: 8px; padding: 12px; background: #fff; }}
.card.ok {{ border-left: 5px solid #1a7f37; }}
.card.warn {{ border-left: 5px solid #9a6700; }}
.card.fail {{ border-left: 5px solid #cf222e; }}
.card .lbl {{ font-size: 12px; color: #57606a; }}
.card .val {{ font-size: 18px; font-weight: 600; margin-top: 4px; }}
.stages, .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }}
.stage, figure {{ border: 1px solid #d0d7de; border-radius: 6px; padding: 10px; background: #fff; margin: 0; }}
img {{ max-width: 100%; height: auto; display: block; border-radius: 4px; }}
.placeholder {{ padding: 28px 10px; text-align: center; color: #57606a; background: #f3f4f6; border-radius: 4px; }}
.meta {{ font-size: 11px; color: #57606a; margin-top: 6px; word-break: break-all; }}
table {{ width: 100%; border-collapse: collapse; background: #fff; font-size: 13px; }}
th, td {{ border: 1px solid #d0d7de; padding: 8px; text-align: left; vertical-align: top; }}
th {{ background: #f6f8fa; }}
code {{ background: #f3f4f6; padding: 2px 5px; border-radius: 4px; font-size: 12px; word-break: break-all; }}
</style>
</head>
<body>
<h1>ShapeForge — Автономный отчёт</h1>
<p><b>Исходный запрос:</b> {_esc(prompt)}</p>
<p><b>Качество:</b> {_esc((report.get("quality") or {}).get("requested", "preview"))} |
<b>Публикация:</b> {_esc((report.get("publication") or {}).get("status", report.get("status", "unknown")))}</p>

<h2>Статусы проверки</h2>
<div class="verdicts">{verdict_cards}</div>

<h2>Отказы и команды продолжения с безопасной точки</h2>
<table>
<thead><tr>
<th>Проверка</th><th>ID детали</th><th>Измерение</th>
<th>Цель</th><th>Причина</th><th>Команда продолжения</th>
</tr></thead>
<tbody>{failure_rows}</tbody>
</table>

<h2>Четыре состояния модели (одинаковая камера)</h2>
<div class="stages">{"".join(stage_cards)}</div>

<h2>Проектные допущения</h2>
{assumptions_html}

<h2>Крупные планы</h2>
{closeups_html}

<h2>Карты материалов</h2>
{maps_html}

<h2>Ревизии и изменения</h2>
{revisions_html}

<h2>Предупреждения</h2>
{warnings_html}

<h2>Файлы ревизии</h2>
{files_html}
</body>
</html>
"""
    html_path.write_text(doc_html, encoding="utf-8")

    result = OfflineUserReport(
        html_path=str(html_path),
        json_path=str(json_path) if json_path is not None else None,
        verdicts=verdicts,
        failures=failures,
        stage_views=stage_views,
        closeups=tuple(closeup_entries),
        maps=tuple(map_entries),
        warnings=tuple(warnings_list),
        file_links=tuple(file_links),
        revision_history=rev_hist,
    )
    if json_path is not None:
        json_path.write_text(
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return result
