"""``shapeforge`` command line tool. Runs with any Python; launches Blender when needed."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import textwrap
import time
from contextlib import AbstractContextManager, nullcontext
from dataclasses import MISSING
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal
from urllib.parse import urlsplit

from .assembly_acceptance import verify_assembly_acceptance
from .assembly_brief import DesignBrief, build_design_brief, design_record, read_project
from .assembly_export import (
    AssemblyScene,
    AssemblySceneError,
    build_scene_document,
    export_scene,
    parse_scene_document,
)
from .assembly_inputs import read_requirements, requirements_from_prompt
from .assembly_limits import MAX_SCENE_BYTES, check_artifact_size, check_prompt_budget
from .assembly_measurements import REPLAY_NAME, MeasuredAssemblyClient, ReplayAssemblyClient, assembly_configuration
from .assembly_publication import AssemblyAttempt, stage_assembly_attempt
from .assembly_quality import AssemblyRequirements, bind_roles, evaluate_design, evaluate_requirements
from .assembly_scene_file import write_scene
from .assets import AssetDatabase, AssetError
from .core import REGISTRY, StructureError
from .instance_geometry import blender_input, points, triangle_count
from .llm_clients import (
    LOCAL_LLAMA_REPLY_TOKENS,
    LLMClient,
    LLMError,
    OpenAICompatibleClient,
    create_llm_client,
)
from .orchestrator import Orchestrator
from .quality_profile import (
    BudgetExceeded,
    ProfileResolution,
    QualityProfile,
    RunBudget,
    resolution_from_scene,
    resolve_profile,
    scene_quality_report,
    use_profile,
)
from .scene import Scene
from .tracing import observation, redact_content, trace_pipeline
from .types import ExecutionContext, PipelineBranch
from .units import UnitError, format_length, parse_length

PACKAGE_DIR = Path(__file__).resolve().parent
ENTRY = PACKAGE_DIR / "blender" / "entry.py"
MAC_BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")
GENERATIVE_SPEC_VERSION = 1
GENERATIVE_SPEC_FILENAME = "scene_spec.json"


def find_blender() -> str:
    candidates = [os.environ.get("SHAPEFORGE_BLENDER"), shutil.which("blender"), str(MAC_BLENDER)]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    raise SystemExit("Blender not found. Install it or set SHAPEFORGE_BLENDER=/path/to/blender")


def _format_default(kind: str, value: object) -> str:
    if value is MISSING:
        return "(required)"
    if value is None:
        return "auto"
    if kind == "length" and isinstance(value, float):
        return format_length(value)
    if kind == "angle":
        return f"{value:g}°"
    if isinstance(value, (list, tuple)) and not value:
        return "[]"
    return str(value).lower() if isinstance(value, bool) else str(value)


def _toml_value(kind: str, value: object) -> str:
    if value is None or value is MISSING:
        return '""'
    if isinstance(value, bool):
        return str(value).lower()
    if kind == "length" and isinstance(value, float):
        return f'"{format_length(value)}"'
    if isinstance(value, str):
        return f'"{value}"'
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(str(v) for v in value) + "]"
    return str(value)


def cmd_types(_args: argparse.Namespace) -> int:
    by_category: dict[str, list[str]] = {}
    for name, cls in sorted(REGISTRY.items()):
        by_category.setdefault(cls.category, []).append(name)
    for category, names in sorted(by_category.items()):
        print(f"{category}:")
        for name in names:
            doc = REGISTRY[name].description().splitlines()
            print(f"  {name:<12} {doc[0] if doc else ''}")
    return 0


def cmd_describe(args: argparse.Namespace) -> int:
    cls = REGISTRY.get(args.type)
    if cls is None:
        print(f"Unknown type {args.type!r}. Run 'shapeforge types'.", file=sys.stderr)
        return 1
    params = cls.params()
    if args.toml:
        print("[[object]]")
        print(f'type = "{args.type}"')
        for name, spec, default in params:
            if spec.kind in ("vector", "rotation", "items", "text"):
                continue
            print(f"{name} = {_toml_value(spec.kind, default)}")
        return 0
    doc = cls.description()
    print(f"{args.type} ({cls.category})")
    if doc:
        print(textwrap.indent(doc, "  ") + "\n")
    columns = [(name, spec.kind, _format_default(spec.kind, default)) for name, spec, default in params]
    widths = [max(len(column[i]) for column in columns) for i in range(3)]
    for (name, kind, default), (_, spec, _default) in zip(columns, params):
        options = f" [{'|'.join(spec.options)}]" if spec.options else ""
        print(f"  {name:<{widths[0]}}  {kind:<{widths[1]}}  {default:<{widths[2]}}  {spec.doc}{options}".rstrip())
    return 0


def _load(path: str) -> Scene:
    try:
        return Scene.load(path)
    except StructureError as exc:
        raise SystemExit(f"Error in {path}: {exc}") from None


def cmd_check(args: argparse.Namespace) -> int:
    scene = _load(args.scene)
    print(f"Scene '{scene.name}': {len(scene.objects)} object(s) OK")
    for obj in scene.objects:
        group = obj.build()
        parts = sum(1 for _ in group.walk())
        (x0, y0, z0), (x1, y1, z1) = group.world_bounds()
        size = f"{x1 - x0:.3f} x {y1 - y0:.3f} x {z1 - z0:.3f} m"
        print(f"  - {group.name} [{obj.type_name}] {parts} part(s), size {size}")
        for key, value in obj.info().items():
            print(f"      {key}: {value}")
    return 0


def _run_blender(args: list[str], background: bool) -> int:
    command = [find_blender()]
    if background:
        command += ["--background", "--factory-startup"]
    command += ["--python-exit-code", "1", "--python", str(ENTRY), "--", *args]
    return subprocess.call(command)


def cmd_build(args: argparse.Namespace) -> int:
    _load(args.scene)  # fail fast with a clear message before starting Blender
    stem = Path(args.scene).with_suffix("")
    blend = args.output or (None if (args.glb or args.render) else f"{stem}.blend")
    forwarded = [
        args.scene,
        "--resolution", args.resolution,
        "--samples", str(args.samples),
        "--engine", args.engine,
    ]
    if args.hdri:
        forwarded += ["--hdri", args.hdri]
    if args.no_denoiser:
        forwarded += ["--no-denoiser"]
    for flag, value in (("--blend", blend), ("--glb", args.glb), ("--render", args.render)):
        if value:
            Path(value).parent.mkdir(parents=True, exist_ok=True)
            forwarded += [flag, value]
    return _run_blender(forwarded, background=True)
def cmd_detail(args: argparse.Namespace) -> int:
    from pathlib import Path
    
    input_path = Path(args.blend)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}", file=sys.stderr)
        return 1
    
    output_path = Path(args.output) if args.output else input_path
    
    # Run detail pipeline inside Blender
    detail_entry = PACKAGE_DIR / "blender" / "detail_entry.py"
    if not detail_entry.exists():
        print(f"Error: Detail entry script not found: {detail_entry}", file=sys.stderr)
        return 1
    
    cmd = [
        find_blender(),
        "--background", "--factory-startup",
        "--python-exit-code", "1",
        "--python", str(detail_entry), "--",
        str(input_path),
        "--output", str(output_path),
        "--level", args.level,
        "--bark-scale", str(args.bark_scale),
        "--bark-detail", str(args.bark_detail),
        "--bark-strength", str(args.bark_strength),
        "--leaf-density", str(args.leaf_density),
        "--leaf-scale", str(args.leaf_scale),
        "--grass-density", str(args.grass_density),
        "--grass-length", str(args.grass_length),
    ]
    
    try:
        result = subprocess.call(cmd)
        if result == 0:
            print(f"Detail applied: {output_path}")
            return 0
        else:
            print(f"Error: Blender detail pipeline failed with exit code {result}", file=sys.stderr)
            return result
    except Exception as e:
        print(f"Error running detail pipeline: {e}", file=sys.stderr)
        return 1

def cmd_generate(args: argparse.Namespace) -> int:
    from .gateway.factory import ModelGatewayFactory
    from .scene import Scene
    from .text_to_scene_prompts import build_messages, load_few_shot_examples

    # Load few-shot examples
    examples_dir = Path(args.examples_dir) if args.examples_dir else None
    examples = load_few_shot_examples(examples_dir)

    # Build messages for LLM
    messages = build_messages(args.prompt, examples)

    # Create provider
    provider = ModelGatewayFactory.create(
        provider=args.provider,
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
    )

    # Generate TOML
    async def _generate():
        from .gateway.protocol import ChatMessage, ModelRequest
        req = ModelRequest(
            model=args.model,
            messages=[ChatMessage(role=m["role"], content=m["content"]) for m in messages],
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        return await provider.generate(req)

    resp = asyncio.run(_generate())
    toml_text = resp.content.strip()

    # Validate by parsing with Scene.load
    try:
        # Write to temp file to validate
        import tempfile
        with tempfile.NamedTemporaryFile(mode="w", suffix=".toml", delete=False) as f:
            f.write(toml_text)
            temp_path = f.name
        Scene.load(temp_path)
        Path(temp_path).unlink(missing_ok=True)
    except Exception as exc:
        print(f"Generated TOML failed validation: {exc}", file=sys.stderr)
        print("--- Generated TOML ---", file=sys.stderr)
        print(toml_text, file=sys.stderr)
        return 1

    # Output TOML
    if args.output:
        Path(args.output).write_text(toml_text, encoding="utf-8")
        print(f"Scene saved to {args.output}")
    else:
        print(toml_text)

    # Optionally build and render
    if args.build:
        if not args.render and not args.glb and not args.blend:
            print("--build requires at least one of --render, --glb, or --blend", file=sys.stderr)
            return 1

        # Write TOML to temp file for build
        import tempfile
        with tempfile.NamedTemporaryFile(mode="w", suffix=".toml", delete=False) as f:
            f.write(toml_text)
            temp_path = f.name

        try:
            build_args = argparse.Namespace(
                scene=temp_path,
                output=args.blend,
                glb=args.glb,
                render=args.render,
                resolution=args.resolution,
                samples=args.samples,
                engine=args.engine,
                hdri=args.hdri,
                no_denoiser=args.no_denoiser,
            )
            return cmd_build(build_args)
        finally:
            Path(temp_path).unlink(missing_ok=True)

    return 0


def _parse_resolution(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"\s*(\d+)\s*[x×]\s*(\d+)\s*", value)
    if match is None:
        raise ValueError(f"invalid resolution {value!r}; expected WIDTHxHEIGHT")
    width, height = int(match.group(1)), int(match.group(2))
    if width <= 0 or height <= 0:
        raise ValueError("resolution must be positive")
    return width, height


def _parse_area(value: str) -> dict[str, float]:
    parts = re.split(r"\s*[x×]\s*", value.strip())
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"invalid area {value!r}; expected WIDTHxDEPTH (e.g. 6x4m)")
    try:
        width, depth = (parse_length(part) for part in parts)
    except UnitError as exc:
        raise ValueError(str(exc)) from None
    if not (0 < width < math.inf and 0 < depth < math.inf):
        raise ValueError("area dimensions must be positive and finite")
    return {"width": width, "depth": depth}


def _load_json_object(path: str, what: str) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"cannot read {what} {path}: {exc}") from None
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {what} {path}: {exc}") from None
    if not isinstance(payload, dict):
        raise ValueError(f"{what} must contain a JSON object")
    return payload


def _render_settings(args: argparse.Namespace) -> dict[str, Any]:
    resolution_x, resolution_y = _parse_resolution(args.resolution)
    if args.samples < 1:
        raise ValueError("--samples must be at least 1")
    settings: dict[str, Any] = {
        "render": {
            "engine": args.engine,
            "resolution_x": resolution_x,
            "resolution_y": resolution_y,
            "samples": args.samples,
            "denoise": not args.no_denoiser,
        }
    }
    if getattr(args, "ground", None) is not None:
        settings["ground"] = bool(args.ground)
    return settings


def _compose_context(args: argparse.Namespace) -> tuple[dict[str, Any], Path]:
    try:
        filters = json.loads(args.filters or "{}")
    except json.JSONDecodeError as exc:
        raise ValueError(f"--filters is not valid JSON: {exc}") from None
    if not isinstance(filters, dict):
        raise ValueError("--filters must be a JSON object")

    constraints = _load_json_object(args.constraints, "constraints file") if args.constraints else {}
    if args.seed is not None:
        constraints["seed"] = args.seed
    area = _parse_area(args.area) if args.area else constraints.get("area")
    if area is not None and not isinstance(area, dict):
        raise ValueError("constraints.area must be an object with width/depth")
    if args.limit < 1:
        raise ValueError("--limit must be at least 1")

    settings = _render_settings(args)
    output_dir = Path(args.output) if args.output else (
        Path("out") / "compose" / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    context: dict[str, Any] = {
        "filters": filters,
        "constraints": constraints,
        "asset_limit": args.limit,
        "diversify": not args.no_diversify,
        "render_settings": settings,
        "output_dir": str(output_dir),
    }
    if area is not None:
        context["area"] = area
    return context, output_dir


def _build_compose_orchestrator(args: argparse.Namespace) -> Orchestrator:
    database: AssetDatabase | None = None
    if args.catalog or args.library:
        catalog = Path(
            args.catalog
            or os.environ.get("SHAPEFORGE_ASSET_CATALOG", "assets/.shapeforge_catalog.json")
        )
        library = Path(
            args.library
            or os.environ.get("SHAPEFORGE_ASSET_LIBRARY", "assets/library")
        )
        database = AssetDatabase(catalog)
        if library.is_dir():
            database.scan(library, save=True)
        elif args.library:
            raise ValueError(f"asset library not found: {library}")
    return Orchestrator(asset_database=database)


def _step_artifact(execution: ExecutionContext, suffix: str) -> dict[str, Any]:
    for step_id, value in execution.artifacts.items():
        if step_id.endswith(suffix) and isinstance(value, dict):
            return value
    return {}


async def _execute_pipeline(
    args: argparse.Namespace,
    context: dict[str, Any],
    orchestrator: Orchestrator,
    branch: PipelineBranch,
    start_daemon: bool = True,
) -> ExecutionContext | None:
    started = False
    try:
        if start_daemon and not getattr(orchestrator.daemon_client, "is_running", False):
            try:
                blender = args.blender or find_blender()
            except SystemExit as exc:
                print(str(exc), file=sys.stderr)
                return None
            await orchestrator.daemon_client.start_daemon(blender_executable=blender)
            started = True
        return await orchestrator.run(args.prompt, branch=branch, context=context)
    except Exception as exc:
        print(f"Pipeline failed: {exc}", file=sys.stderr)
        return None
    finally:
        if started:
            await orchestrator.daemon_client.stop_daemon()
        await orchestrator.aclose()


def _write_scene_file(output_dir: Path, document: dict[str, Any]) -> Path:
    """Keep the readable JSON form while it fits; use the binary container above it."""
    encoded = json.dumps(document, separators=(",", ":")).encode("utf-8")
    path = output_dir / ASSEMBLY_SCENE_FILENAME
    if len(encoded) <= MAX_SCENE_BYTES:
        output_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document, indent=2, default=str) + "\n", encoding="utf-8")
        return path
    write_scene(output_dir / CONTAINER_SCENE_FILENAME, document)
    if path.exists():
        path.unlink()
    return output_dir / CONTAINER_SCENE_FILENAME


def _write_report(output_dir: Path, filename: str, report: dict[str, Any]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    if filename.endswith("_report.json"):
        report = redact_content(report)
    path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def _build_compose_report(
    prompt: str,
    execution: ExecutionContext,
    output_dir: Path,
) -> dict[str, Any]:
    retrieved = _step_artifact(execution, "_retriever")
    composed = _step_artifact(execution, "_composer")
    validated = _step_artifact(execution, "_validator")
    rendered = _step_artifact(execution, "_render")
    validation = dict(validated)
    validation.pop("scene_spec", None)
    report: dict[str, Any] = {
        "status": "ok",
        "prompt": prompt,
        "session_id": execution.session_id,
        "branch": execution.branch.value,
        "retrieved": {
            "count": retrieved.get("count"),
            "assets": retrieved.get("assets", []),
        },
        "composition": {
            "object_count": composed.get("object_count"),
            "elements": composed.get("elements", []),
            "warnings": composed.get("warnings", []),
        },
        "validation": validation,
        "render": rendered,
        "outputs": {
            "render": rendered.get("render_path"),
            "glb": rendered.get("glb_path"),
            "blend": rendered.get("blend_path"),
            "report": str(output_dir / "composition_report.json"),
        },
    }
    error = execution.metadata.get("error")
    if error:
        report["status"] = "failed"
        report["error"] = error
        report["failed_step"] = execution.metadata.get("failed_step")
    return report


async def _run_compose(
    args: argparse.Namespace,
    context: dict[str, Any],
    output_dir: Path,
    orchestrator: Orchestrator,
) -> int:
    execution = await _execute_pipeline(args, context, orchestrator, PipelineBranch.KITBASH)
    if execution is None:
        return 1

    report = _build_compose_report(args.prompt, execution, output_dir)
    report_path = _write_report(output_dir, "composition_report.json", report)

    if report["status"] != "ok":
        print(
            f"Compose failed at {report.get('failed_step')}: {report.get('error')}",
            file=sys.stderr,
        )
        print(f"Report: {report_path}", file=sys.stderr)
        return 1

    composition = report["composition"]
    retrieved = report["retrieved"]
    validation = report["validation"]
    print(
        f"Composed {composition['object_count'] or 0} object(s) "
        f"from {retrieved['count'] or 0} retrieved asset(s)"
    )
    issues = validation.get("issues") or []
    print(f"Validation: {'ok' if validation.get('valid') else 'failed'} ({len(issues)} issue(s))")
    for label, key in (("Render", "render"), ("GLB", "glb"), ("Blend", "blend")):
        path = report["outputs"].get(key)
        if path:
            print(f"  {label}: {path}")
    print(f"  Report: {report_path}")
    return 0


def cmd_compose(args: argparse.Namespace) -> int:
    try:
        context, output_dir = _compose_context(args)
        orchestrator = _build_compose_orchestrator(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return asyncio.run(_run_compose(args, context, output_dir, orchestrator))


def _configure_generative_context(
    args: argparse.Namespace, output_dir: Path, context: dict[str, Any]
) -> None:
    constraints = _load_json_object(args.constraints, "constraints file") if args.constraints else {}
    context["constraints"] = constraints
    area = constraints.get("area")
    if area is not None and not isinstance(area, dict):
        raise ValueError("constraints.area must be an object with width/depth")
    if args.area:
        requested = _parse_area(args.area)
        context["requested_area"] = requested
        if area is None:
            constraints["area"] = requested
        else:
            for axis, value in requested.items():
                supplied = area.get(axis)
                if supplied is None or isinstance(supplied, bool):
                    raise ValueError(f"constraints.area.{axis} must be a positive length")
                try:
                    same = math.isclose(parse_length(supplied), value, abs_tol=1e-9)
                except UnitError as exc:
                    raise ValueError(f"constraints.area.{axis}: {exc}") from None
                if not same:
                    raise ValueError(f"--area {axis} conflicts with constraints.area.{axis}")
    layout_rules = _load_json_object(args.layout_rules, "layout rules file") if args.layout_rules else {}
    if args.seed is not None:
        layout_rules["seed"] = args.seed
    settings = _render_settings(args)
    context.update({
        "layout_rules": layout_rules,
        "render_settings": settings,
        "output_dir": str(output_dir),
        "plan_only": args.plan_only,
        "headboard": args.headboard,
    })
    if not args.plan_only:
        context["blender_executable"] = args.blender


def _build_generative_orchestrator(
    args: argparse.Namespace, context: dict[str, Any]
) -> Orchestrator:
    planning = context["planning"]
    explicit = "nodes" in context["constraints"]
    if args.deterministic_reason and not args.deterministic:
        raise ValueError("--deterministic-reason requires --deterministic")
    if explicit and args.deterministic:
        raise ValueError("constraints.nodes is a complete explicit plan; omit --deterministic")
    if explicit and not args.provider:
        planning.update(mode="explicit", provider=None, requested_model=None, reason="constraints.nodes supplied")
    if explicit and args.provider:
        raise ValueError("constraints.nodes is a complete explicit plan; omit --provider")
    if planning["mode"] != "llm":
        return Orchestrator()
    llm_client = create_llm_client(
        planning["provider"], base_url=args.base_url, api_key=args.api_key, model=planning["requested_model"]
    )
    return Orchestrator(llm_client=llm_client)


def _build_generative_report(
    prompt: str,
    execution: ExecutionContext | None,
    output_dir: Path,
    context: dict[str, Any],
    *,
    setup_error: str | None = None,
) -> dict[str, Any]:
    planner = _step_artifact(execution, "_planner") if execution else {}
    geometry = _step_artifact(execution, "_geometry") if execution else {}
    modeler = _step_artifact(execution, "_modeler") if execution else {}
    layout = _step_artifact(execution, "_layout") if execution else {}
    rendered = _step_artifact(execution, "_render") if execution else {}
    metadata = execution.metadata if execution else {}
    report: dict[str, Any] = {
        "status": "ok",
        "prompt": prompt,
        "session_id": execution.session_id if execution else None,
        "branch": PipelineBranch.GENERATIVE.value,
        "constraints": context.get("constraints", {}),
        "planning": dict(metadata.get("planning", context["planning"])),
        "plan": geometry.get("plan", planner.get("plan", {})),
        "modeler": {"object_count": modeler.get("object_count"), "scene_spec": modeler.get("scene_spec")},
        "materials": metadata.get("materials", {}),
        "layout": {
            "object_count": layout.get("object_count"),
            "validated": bool(layout),
            "scene_spec": layout.get("scene_spec"),
            "warnings": layout.get("warnings", []),
        },
        "render": rendered,
        "outputs": {
            "render": rendered.get("render_path"),
            "glb": rendered.get("glb_path"),
            "blend": rendered.get("blend_path"),
            "spec": None,
            "report": str(output_dir / "generative_report.json"),
        },
    }
    if "geometry" in metadata:
        report["geometry"] = metadata["geometry"]
    if "requested_area" in context:
        report["requested_area"] = context["requested_area"]
    if "source_spec" in context:
        report["source_spec"] = context["source_spec"]
    error = setup_error or metadata.get("error")
    if error:
        report["status"] = "failed"
        report["error"] = error
        report["failed_step"] = metadata.get("failed_step", "Execution Planning")
        if report["failed_step"] == "Execution Planning":
            report["planning"]["failure_reason"] = error
            report["planning"].setdefault("reason", error)
    return report


def _save_generative_spec(
    report: dict[str, Any], context: dict[str, Any], output_dir: Path,
) -> Path:
    scene = report["layout"]["scene_spec"]
    params_by_group = {obj["group_id"]: obj["params"] for obj in scene["objects"]}
    plan = dict(report["plan"])
    # Keep effective parameters, not the original constraints that could undo an edit.
    plan.pop("constraints", None)
    plan["nodes"] = [{**node, "params": params_by_group[node["id"]]} for node in plan["nodes"]]
    rules = dict(context.get("layout_rules") or {})
    rules["seed"] = scene["seed"]
    for key in ("margin", "clearance"):
        rules[key] = scene["metadata"]["layout"][key]
    return _write_report(output_dir, GENERATIVE_SPEC_FILENAME, {
        "schema_version": GENERATIVE_SPEC_VERSION,
        "plan": plan,
        "layout_rules": rules,
        "render_settings": context["render_settings"],
    })


async def _run_generative(
    prompt: str,
    context: dict[str, Any],
    output_dir: Path,
    orchestrator: Orchestrator,
) -> int:
    daemon = orchestrator.daemon_client
    plan_only = bool(context.get("plan_only"))
    owns_daemon = not plan_only and not getattr(daemon, "is_running", False)
    setup_error = None
    with trace_pipeline(prompt) as span:
        try:
            execution = await orchestrator.run(prompt, branch=PipelineBranch.GENERATIVE, context=context)
        except OSError as exc:
            execution = None
            setup_error = str(exc)
        finally:
            try:
                if owns_daemon:
                    await daemon.stop_daemon()
            finally:
                await orchestrator.aclose()
        report = _build_generative_report(prompt, execution, output_dir, context, setup_error=setup_error)
        if span is not None:
            report["langfuse_trace_id"] = span.trace_id
            span.update(output={
                "status": report["status"], "session_id": report["session_id"],
                **({key: report[key] for key in ("failed_step", "error") if report.get(key)}),
                "report": report["outputs"]["report"],
            })
            if report["status"] != "ok":
                span.update(level="ERROR", status_message=report["error"])
    if report["status"] == "ok" and not plan_only:
        report["outputs"]["spec"] = str(_save_generative_spec(report, context, output_dir))
    report_path = _write_report(output_dir, "generative_report.json", report)

    if report["status"] != "ok":
        print(
            f"Generative pipeline failed at {report.get('failed_step')}: {report.get('error')}",
            file=sys.stderr,
        )
        print(f"Report: {report_path}", file=sys.stderr)
        return 1

    plan = report["plan"] or {}
    modeler = report["modeler"]
    planning = report["planning"]
    provider = f" ({planning['provider']}/{planning['requested_model']})" if planning.get("provider") else ""
    print(f"Planning mode: {planning['mode']}{provider}")
    print(
        f"Planned {len(plan.get('nodes') or [])} family node(s); "
        f"generated {modeler.get('object_count') or 0} object(s)"
    )
    if not plan_only:
        print("Layout: validated")
    for label, key in (("Render", "render"), ("GLB", "glb"), ("Blend", "blend"), ("Spec", "spec")):
        path = report["outputs"].get(key)
        if path:
            print(f"  {label}: {path}")
    print(f"  Report: {report_path}")
    return 0


def _generative_output_dir(path: str | None) -> Path:
    return Path(path) if path else Path("out/generative") / datetime.now().strftime("%Y%m%d-%H%M%S")


def _generative_input_error(
    prompt: str, context: dict[str, Any], output_dir: Path, error: Exception,
) -> int:
    report = _build_generative_report(prompt, None, output_dir, context, setup_error=str(error))
    report_path = _write_report(output_dir, "generative_report.json", report)
    print(f"Error: {error}\nReport: {report_path}", file=sys.stderr)
    return 2


def cmd_generative(args: argparse.Namespace) -> int:
    output_dir = _generative_output_dir(args.output)
    context: dict[str, Any] = {"planning": {
        "mode": "deterministic" if args.deterministic else "llm",
        "provider": None if args.deterministic else args.provider or "local",
        "requested_model": None if args.deterministic else args.model,
        "attempts": 0,
        "validation_errors": [],
    }}
    if args.deterministic:
        context["planning"]["reason"] = args.deterministic_reason or "--deterministic requested"
    try:
        _configure_generative_context(args, output_dir, context)
        orchestrator = _build_generative_orchestrator(args, context)
    except (ValueError, LLMError) as exc:
        return _generative_input_error(args.prompt, context, output_dir, exc)
    return asyncio.run(_run_generative(args.prompt, context, output_dir, orchestrator))


def cmd_rebuild(args: argparse.Namespace) -> int:
    output_dir = _generative_output_dir(args.output)
    prompt = f"Rebuild {Path(args.spec).stem}"
    context: dict[str, Any] = {
        "planning": {
            "mode": "explicit", "provider": None, "requested_model": None, "attempts": 0,
            "validation_errors": [], "reason": "rebuild from a saved specification",
        },
        "source_spec": args.spec,
        "output_dir": str(output_dir),
        "blender_executable": args.blender,
    }
    try:
        data = _load_json_object(args.spec, "scene specification")
        version = data.get("schema_version")
        if type(version) is not int or version != GENERATIVE_SPEC_VERSION:
            raise ValueError(f"unsupported scene specification version: {version!r}")
        extra = set(data) - {"schema_version", "plan", "layout_rules", "render_settings"}
        if extra:
            raise ValueError(f"unknown scene specification fields: {', '.join(sorted(extra))}")
        for field in ("plan", "layout_rules", "render_settings"):
            if not isinstance(data.get(field), dict):
                raise ValueError(f"scene specification {field} must be an object")
        plan = dict(data["plan"])
        if not isinstance(plan.get("nodes"), list):
            raise ValueError("scene specification plan.nodes must be an array")
        prompt = str(plan.pop("prompt", None) or prompt)
        extra = set(plan) - {"name", "environment", "area", "nodes"}
        if extra:
            raise ValueError(f"unknown scene plan fields: {', '.join(sorted(extra))}")
        context.update(
            constraints=plan,
            layout_rules=data["layout_rules"],
            render_settings=data["render_settings"],
        )
    except ValueError as exc:
        return _generative_input_error(prompt, context, output_dir, exc)
    return asyncio.run(_run_generative(prompt, context, output_dir, Orchestrator()))


ASSEMBLY_COMPLETION_OPTIONS: dict[str, Any] = {
    "response_format": {"type": "json_object"},
    # Thinking mode degrades into verbatim loops under greedy (temperature=0.0)
    # decoding; fixed seed preserves reproducibility on the same llama.cpp build.
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "dry_multiplier": 0.8,
    "max_tokens": LOCAL_LLAMA_REPLY_TOKENS,
    "seed": 42,
    # Every call is independent: never reuse a previous prompt's KV cache.
    "cache_prompt": False,
    "chat_template_kwargs": {"enable_thinking": True},
}
# A full 15,000-token reply takes about 8 minutes at 31 tokens/s. The default
# 120 s timeout covered the old 3,600-token cap only by a few seconds.
ASSEMBLY_TIMEOUT_SECONDS = 1200.0
ASSEMBLY_GEOMETRY_FILENAME = "assembly_geometry.json"
ASSEMBLY_BLEND_FILENAME = "parts.blend"
ASSEMBLY_MATERIALS_FILENAME = "assembly_materials.json"
ASSEMBLY_GLB_FILENAME = "parts.glb"
ASSEMBLY_SCENE_FILENAME = "assembly_scene.json"
ASSEMBLY_DIAGNOSTICS_FILENAME = "assembly_diagnostics.json"
CONTAINER_SCENE_FILENAME = "assembly_scene.sfsc"
_AssemblyStage = Literal["plan", "geometry", "materials", "compose"]


def _assembly_output_dir(path: str | None) -> Path:
    return Path(path) if path else Path("out/assembly") / datetime.now().strftime("%Y%m%d-%H%M%S")


def _assembly_seed(value: str) -> int:
    seed = int(value)
    if not 0 <= seed <= 2**31 - 1:
        raise argparse.ArgumentTypeError("seed must be between 0 and 2147483647")
    return seed


def _assembly_max_replans(value: str) -> int:
    limit = int(value)
    if not 0 <= limit <= 20:
        raise argparse.ArgumentTypeError("max-replans must be between 0 and 20")
    return limit


def _mark_diagnostics_interrupted(path: Path) -> None:
    if not path.is_file():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data["status"] = "interrupted"
            data["updated_at"] = datetime.now().isoformat(timespec="seconds")
            tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, path)
    except (OSError, ValueError):
        pass


def _assembly_decoding(args: argparse.Namespace) -> dict[str, Any]:
    seed = getattr(args, "seed", None)
    if seed is None:
        seed = ASSEMBLY_COMPLETION_OPTIONS["seed"]
    return {**ASSEMBLY_COMPLETION_OPTIONS, "seed": seed}


def _build_assembly_orchestrator(args: argparse.Namespace) -> Orchestrator:
    provider = (args.provider or "llamacpp").lower().strip()
    client: LLMClient
    if replay := getattr(args, "replay", None):
        return Orchestrator(llm_client=MeasuredAssemblyClient(ReplayAssemblyClient(Path(replay)), budget=args.budget))
    if getattr(args, "visual_review", False) and provider == "gemini":
        raise ValueError("--visual-review requires an OpenAI-compatible endpoint accepting images")
    if provider in {"llamacpp", "llama.cpp"}:
        base_url = args.base_url or "http://localhost:8080/v1"
        endpoint = urlsplit(base_url)
        if (
            endpoint.scheme not in {"http", "https"} or endpoint.hostname not in {"localhost", "127.0.0.1", "::1"}
            or endpoint.username is not None or endpoint.query or endpoint.fragment
        ):
            raise ValueError("assembly llama.cpp uses an exclusive slot on a loopback endpoint")
        client = OpenAICompatibleClient(
            base_url=base_url,
            api_key=args.api_key or os.environ.get("SHAPEFORGE_LLAMA_API_KEY") or "local",
            model=args.model or "qwen2.5-coder:7b",
            timeout=ASSEMBLY_TIMEOUT_SECONDS,
            completion_options=_assembly_decoding(args),
            reset_context=True,
            supports_json_schema=True,
        )
    else:
        client = create_llm_client(
            provider,
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model or "qwen2.5-coder:7b",
        )
    if getattr(args, "measure_assembly", False):
        client = MeasuredAssemblyClient(
            client, capture=args.record_replay, secrets=_assembly_report_secrets(args),
            budget=getattr(args, "budget", None),
        )
    return Orchestrator(llm_client=client)


def _build_assembly_report(
    prompt: str,
    execution: ExecutionContext | None,
    output_dir: Path,
    *,
    setup_error: str | None = None,
    stage: _AssemblyStage = "plan",
) -> dict[str, Any]:
    metadata = execution.metadata if execution else {}
    geometry = stage != "plan"
    plan: dict[str, Any] = {}
    designs: dict[str, dict[str, Any]] = {}
    rank: dict[str, int] = {}
    materials = []
    composition: dict[str, Any] = {}
    if execution is not None:
        for artifact in execution.artifacts.values():
            if "assembly_plan" in artifact:
                plan = artifact["assembly_plan"]
            elif "material" in artifact:
                materials.append(artifact)
            elif "composition" in artifact:
                composition = artifact
            elif "part_id" in artifact and "instance" not in artifact:
                key = artifact["part_id"]
                geometry = artifact.get("geometry")
                if geometry is None:
                    # A design record without a mesh is a brief, not a built part;
                    # it must not displace one that was actually produced.
                    designs.setdefault(key, artifact)
                    rank.setdefault(key, -1)
                    continue
                score = (2 if "soft" in geometry else
                         1 if "ledger" in artifact or "details" in geometry else 0)
                if key not in designs or score >= rank.get(key, -1):
                    designs[key] = artifact
                    rank[key] = score
    report: dict[str, Any] = {
        "status": "ok",
        "session_id": execution.session_id if execution else None,
        "prompt": prompt,
        "branch": execution.branch.value if execution else PipelineBranch.ASSEMBLY.value,
        "plan": plan,
        "part_geometries" if geometry else "part_designs": list(designs.values()),
        "steps": metadata.get("steps", []),
        "outputs": {
            "plan": None,
            "report": str(output_dir / "assembly_report.json"),
        },
    }
    if "assembly_planning" in metadata:
        report["planning"] = metadata["assembly_planning"]
    if "assembly_repair" in metadata:
        report["repair"] = metadata["assembly_repair"]
    for section in ("nodes", "blockout", "unfinished", "budget_exceeded", "primary_acceptance", "details", "soft"):
        if section in metadata:
            report[section] = metadata[section]
    if stage == "plan":
        diag_path = output_dir / ASSEMBLY_DIAGNOSTICS_FILENAME
        if diag_path.is_file():
            report["outputs"]["diagnostics"] = str(diag_path)
    # The independent scene verdict, kept apart from the technical ones. A missing
    # reading is "unverified", so an unrun check never reads as an approval.
    review = metadata.get("visual_review") or {}
    report["scene"] = {
        "status": review.get("scene_status", "unverified"),
        # Whether this run asked for a scene verdict at all: an unrequested check is
        # not a failed one, but a requested and unrun check is unverified.
        "requested": bool(metadata.get("visual_review") or metadata.get("visual_review_requested")),
        "reading": review.get("reading"),
        "verdict": review.get("scene_verdict"),
        **(
            {"diagnostic": review["visual_diagnostic"]}
            if "visual_diagnostic" in review
            else {}
        ),
    }
    if geometry:
        report["geometry"] = metadata.get("geometry", {})
        report["outputs"].update(geometry=None, blend=None)
        reason = "part generation failed" if stage in ("materials", "compose") else "geometry generation failed"
        report["export"] = {"status": "skipped", "reason": reason}
    if stage in ("materials", "compose"):
        report["part_materials"] = materials
        report["materials"] = metadata.get("materials", {})
        report["outputs"].update(materials=None, glb=None)
    if stage == "compose":
        report["composition"] = composition
        report["composition_trace"] = metadata.get("composition", {})
        report["outputs"].update(scene=None, render=None)
    error = setup_error or metadata.get("error")
    if error:
        report["status"] = "failed"
        report["error"] = error
        report["failed_step"] = metadata.get("failed_step") or ("Setup" if setup_error else None)
    if stage == "compose":
        report["export"]["reason"] = "no assembled scene"
        report["assembly"] = {"status": report["status"]}
    return report


def _classify_progress_stage(message: str) -> str:
    lower = message.lower()
    if lower.startswith("[assembly round "):
        return "Running"
    if "a1 " in lower or "plan/" in lower or "planner" in lower or "planning" in lower:
        return "A1 Plan"
    if "a3 " in lower or "material" in lower or "surface/" in lower:
        return "A3 Materials"
    if (
        "a2 " in lower
        or "geometry" in lower
        or "build_primary/" in lower
        or "primary acceptance" in lower
        or "placement check" in lower
        or "detail/" in lower
        or "soft simulation" in lower
        or "part_" in lower
    ):
        return "A2 Geometry"
    if "export" in lower or "blender" in lower:
        return "A4 Export"
    if "a4 " in lower or "compose" in lower:
        return "A4 Compose"
    return "Running"


def _emit_progress_jsonl(
    path: Path | None,
    *,
    stage: str,
    message: str,
    step: str | None = None,
    secrets: tuple[str, ...] = (),
) -> None:
    if path is None:
        return
    clean_message = message
    clean_step = step
    for secret in secrets:
        if secret:
            clean_message = clean_message.replace(secret, "[REDACTED]")
            if clean_step is not None:
                clean_step = clean_step.replace(secret, "[REDACTED]")
    payload: dict[str, Any] = {
        "ts": round(time.time(), 3),
        "stage": stage,
        "message": clean_message[:500],
    }
    if clean_step:
        payload["step"] = clean_step
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
    except OSError:
        pass


class _ProgressJsonlHandler(logging.Handler):
    """Forward orchestrator INFO logs into compact JSONL progress events."""

    def __init__(self, path: Path, *, secrets: tuple[str, ...] = ()) -> None:
        super().__init__(level=logging.INFO)
        self._path = path
        self._secrets = secrets

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage().strip()
        except Exception:
            return
        if not message:
            return
        step: str | None = None
        if message.startswith("Executing step: "):
            step = message.removeprefix("Executing step: ").split(" (", 1)[0].strip()
        _emit_progress_jsonl(
            self._path,
            stage=_classify_progress_stage(message),
            step=step,
            message=message,
            secrets=self._secrets,
        )


async def _run_assembly(
    args: argparse.Namespace, output_dir: Path, orchestrator: Orchestrator, *, stage: _AssemblyStage,
    requirements: AssemblyRequirements | None, brief: DesignBrief | None,
    quality: ProfileResolution,
    attempt: AssemblyAttempt | None = None,
) -> int:
    prompt = args.prompt
    geometry = stage != "plan"
    execution: ExecutionContext | None = None
    setup_error: str | None = None
    secrets = _assembly_report_secrets(args)
    measured = getattr(orchestrator, "llm_client", None)
    replay = measured.client if isinstance(measured, MeasuredAssemblyClient) else None
    diag_path = output_dir / ASSEMBLY_DIAGNOSTICS_FILENAME if stage == "plan" else None
    orch_logger = logging.getLogger("shapeforge.orchestrator")
    progress_handler: logging.Handler | None = None
    jsonl_handler: logging.Handler | None = None
    prev_level: int | None = None
    progress_jsonl = getattr(args, "progress_jsonl", None)
    if stage == "plan" and not orch_logger.handlers:
        progress_handler = logging.StreamHandler(sys.stderr)
        progress_handler.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S"))
        prev_level = orch_logger.level
        orch_logger.setLevel(logging.INFO)
        orch_logger.addHandler(progress_handler)
    if progress_jsonl is not None:
        jsonl_handler = _ProgressJsonlHandler(Path(progress_jsonl), secrets=tuple(secrets))
        if prev_level is None:
            prev_level = orch_logger.level
        if orch_logger.level == logging.NOTSET or orch_logger.level > logging.INFO:
            orch_logger.setLevel(logging.INFO)
        orch_logger.addHandler(jsonl_handler)
        _emit_progress_jsonl(
            Path(progress_jsonl),
            stage="A1 Plan",
            message=f"Starting assembly-{stage}",
            secrets=tuple(secrets),
        )
    with trace_pipeline(prompt, secrets=secrets) as span:
        try:
            from .cli_control import (
                ExitCode,
                TerminalProgressReporter,
                build_failure_continuations,
                extract_four_verdicts,
                format_user_error,
                generate_offline_user_report,
                resolve_exit_code,
                save_interrupt_checkpoint,
                stop_pass_to_dag_pass,
            )

            stop_after_user = getattr(args, "stop_after", None)
            context: dict[str, Any] = {"assembly_stage": stage, "quality_profile": quality.effective.name}
            if stop_after_user:
                context["stop_after"] = stop_pass_to_dag_pass(stop_after_user)
            if diag_path is not None:
                context["diagnostics_path"] = str(diag_path)
                if getattr(args, "max_replans", None) is not None:
                    context["max_replans"] = args.max_replans
            if geometry and getattr(args, "visual_review", False):
                context["visual_review"] = True
            execution = await orchestrator.run(
                brief.planner_prompt() if (geometry and brief) else prompt,
                branch=PipelineBranch.ASSEMBLY,
                context=context,
            )
            if isinstance(replay, ReplayAssemblyClient) and not execution.metadata.get("error"):
                replay.require_complete()
        except (KeyboardInterrupt, asyncio.CancelledError):
            # Stop any Blender child cleanly & persist confirmed steps outside accepted/.
            daemon = getattr(orchestrator, "daemon_client", None)
            if daemon is not None and getattr(daemon, "is_running", False):
                try:
                    await daemon.stop_daemon()
                except Exception:
                    pass
            ckpt_root = attempt.root if attempt is not None else output_dir
            run_cfg = getattr(args, "run_config", None)
            try:
                ckpt = save_interrupt_checkpoint(
                    ckpt_root,
                    prompt=prompt,
                    session_id=attempt.attempt_id if attempt is not None else None,
                    completed_steps=(),
                    stopped_stage=stage,
                    reason="interrupted",
                    saved_settings=run_cfg.to_dict() if run_cfg is not None else {},
                )
                print(
                    f"Interrupted. Checkpoint saved: {ckpt.checkpoint_path}\n"
                    f"Resume with: {ckpt.resume_command}",
                    file=sys.stderr,
                )
            except OSError:
                pass
            if diag_path is not None:
                _mark_diagnostics_interrupted(diag_path)
                if diag_path.is_file():
                    print(f"Diagnostics: {diag_path}", file=sys.stderr)
            raise
        except Exception as exc:
            setup_error = str(exc)
        finally:
            if progress_handler is not None:
                orch_logger.removeHandler(progress_handler)
            if jsonl_handler is not None:
                orch_logger.removeHandler(jsonl_handler)
            if prev_level is not None:
                orch_logger.setLevel(prev_level)
            try:
                await orchestrator.aclose()
            except Exception as exc:
                setup_error = setup_error or f"failed to close the LLM client: {exc}"
        report = _build_assembly_report(prompt, execution, output_dir, setup_error=setup_error, stage=stage)
        report["quality"] = scene_quality_report(quality)
        if getattr(args, "run_config", None) is not None:
            report["run_config"] = args.run_config.to_dict()
        halted_after = execution.metadata.get("halted_after") if execution is not None else None
        stopped_pass = getattr(args, "stop_after", None)
        if halted_after or (stopped_pass and report["status"] == "ok"):
            report["stopped_after_pass"] = stopped_pass or str(halted_after)
            if halted_after:
                report["halted_after"] = halted_after
        for item in report.get("repair", {}).get("rounds", []):
            if (review := item.get("visual_review")) and (preview := review.pop("preview_png", None)):
                output_dir.mkdir(parents=True, exist_ok=True)
                path = output_dir / f"layout_review_{item['round']}.png"
                path.write_bytes(base64.b64decode(preview))
                review["preview"] = str(path)
        if report["plan"]:
            report["outputs"]["plan"] = str(
                _write_report(output_dir, "assembly_plan.json", report["plan"])
            )
            if geometry:
                report["outputs"]["geometry"] = str(_write_report(
                    output_dir, ASSEMBLY_GEOMETRY_FILENAME, _assembly_geometry_document(report),
                ))
            if stage in ("materials", "compose"):
                report["outputs"]["materials"] = str(_write_report(
                    output_dir, ASSEMBLY_MATERIALS_FILENAME, {
                        "schema_version": 1,
                        "status": report["status"],
                        "parts": report["part_materials"],
                    },
                ))
        scene = None
        deliberate_stop = bool(report.get("stopped_after_pass")) and stage == "compose"
        if deliberate_stop:
            report["export"] = {"status": "skipped", "reason": f"stopped after {report['stopped_after_pass']}"}
        elif geometry and report["status"] == "ok":
            if stage == "compose":
                # Instancing multiplies the placed cost even though the mesh is stored once.
                faces = {part["part_id"]: triangle_count(part["geometry"]) for part in report["part_geometries"]}
                estimated = sum(faces[item["part"]] for item in report["plan"]["instances"])
                # The baked-map cost is reserved inside the exporter, after the
                # scene-only and missing-Blender paths have already returned:
                # those runs never allocate a map and must not be rejected here.
                try:
                    args.budget.check_time()
                    args.budget.charge("triangles", estimated)
                except BudgetExceeded as exc:
                    report.update(status="failed", failed_step="Assembly export", error=str(exc),
                                  budget_exceeded=exc.detail())
                    report["export"] = {"status": "skipped", "reason": "budget exceeded"}
                else:
                    export_meter: AbstractContextManager[dict[str, Any]] = (
                        measured.measure_step("export") if isinstance(measured, MeasuredAssemblyClient)
                        else nullcontext({})
                    )
                    _emit_progress_jsonl(
                        Path(progress_jsonl) if progress_jsonl is not None else None,
                        stage="A4 Export",
                        message="Exporting assembled scene via Blender",
                        secrets=tuple(secrets),
                    )
                    try:
                        with export_meter as sample:
                            scene = await _export_assembly_composition(args, report, output_dir, orchestrator)
                            sample["status"] = report["export"]["status"]
                    except BudgetExceeded as exc:
                        report.update(status="failed", failed_step="Assembly export", error=str(exc),
                                      budget_exceeded=exc.detail())
                        report["export"] = {"status": "skipped", "reason": "budget exceeded"}
            else:
                await _preview_assembly_parts(args, report, output_dir, orchestrator)
        if budget := getattr(args, "budget", None):
            report["budget"] = budget.snapshot().to_dict()
        if attempt is not None:
            report["acceptance"] = verify_assembly_acceptance(report)
            assert brief is not None
            report["design_brief"] = brief.report()
            report["design_record"] = design_record(report, brief)
            inferred = requirements_from_prompt(prompt) if requirements is None else None
            report["brief_validation"], report["conformance"] = evaluate_design(
                scene, brief.checks(), requirements or inferred, brief.bindings(),
            )
            report["brief_validation"]["mandatory"] = any(item.kind != "preference" for item in brief.constraints)
            report["conformance"]["source"] = "file" if requirements is not None else "prompt" if inferred else "none"
            if inferred is not None and report["conformance"]["status"] == "ok":
                report["conformance"].update(
                    status="unverified", reason="inferred checks passed; no independent requirements file",
                )
            if isinstance(measured, MeasuredAssemblyClient):
                provider = args.provider or "llamacpp"
                replay_sha256 = replay.replay_sha256 if isinstance(replay, ReplayAssemblyClient) else None
                report["configuration"] = assembly_configuration(
                    provider, measured.model,
                    _assembly_decoding(args) if provider == "llamacpp" and not replay_sha256 else None,
                    visual_review=args.visual_review, replay_sha256=replay_sha256,
                )
                report["configuration"]["blender_version"] = report["export"].get("blender_version")
                report["metrics"] = measured.metrics()
                if measured.capture:
                    try:
                        measured.save_replay(output_dir / REPLAY_NAME)
                    except (OSError, ValueError) as exc:
                        report.update(status="failed", failed_step="Assembly replay capture", error=str(exc))
                    else:
                        report["outputs"]["replay"] = str(output_dir / REPLAY_NAME)
        if span is not None:
            report["langfuse_trace_id"] = span.trace_id
        if attempt is None:
            report = redact_content(report, secrets=secrets)
            report_path = _write_report(output_dir, "assembly_report.json", report)
        else:
            if not getattr(args, "no_html_report", False):
                html_rep = generate_offline_user_report(report, output_dir)
                report["outputs"]["user_report"] = html_rep.html_path
            report, report_path = attempt.publish(report, strict=args.strict_acceptance, secrets=secrets)
            # Re-render HTML report inside destination so links & final verdicts match published state!
            if not getattr(args, "no_html_report", False) and (report_path.parent / "user_report.html").is_file():
                try:
                    # Update only when diagnostic (accepted manifest hash covers user_report.html).
                    if report["publication"]["status"] != "accepted":
                        generate_offline_user_report(report, report_path.parent)
                except OSError:
                    pass
        if span is not None:
            span.update(output={
                "status": report["status"],
                "session_id": report["session_id"],
                **({key: report[key] for key in ("failed_step", "error") if report.get(key)}),
                **report["outputs"],
                **({key: report[key]["status"] for key in ("assembly", "export", "conformance")}
                   if stage == "compose" else {}),
                **({key: report["repair"][key] for key in ("replans", "max_replans", "model_calls", "retry_calls")
                    if key in report["repair"]}
                   if "repair" in report else {}),
            })
            if report["status"] != "ok":
                span.update(level="ERROR", status_message=report["error"])
    specs = (("Plan", "plan"), ("Diagnostics", "diagnostics"), ("Geometry", "geometry"), ("Materials", "materials"))
    artifacts = (("Scene", "scene"), ("Render", "render"), ("Blend", "blend"), ("GLB", "glb"))
    for part_id, trace in report.get("materials", {}).items():
        for warning in trace.get("warnings", []):
            print(f"Material warning ({part_id}): {warning}", file=sys.stderr)
    if stage == "compose":
        export = report["export"]
        conformance = report["conformance"]
        problems = ", ".join(item["id"] for item in conformance["checks"] if item["status"] != "ok")
        export_reason = f" ({export['reason']})" if "reason" in export else ""
        reason = problems or conformance.get("reason")
        four = extract_four_verdicts(report)
        plan_parts = (report.get("plan") or {}).get("parts") or []
        geom_parts = report.get("part_geometries") or []
        last_part = (
            str(geom_parts[-1]["part_id"])
            if geom_parts and isinstance(geom_parts[-1], dict) and geom_parts[-1].get("part_id")
            else (str(plan_parts[-1]["id"]) if plan_parts and isinstance(plan_parts[-1], dict) else None)
        )
        repair_raw = report.get("repair")
        repair_block: dict[str, Any] = repair_raw if isinstance(repair_raw, dict) else {}
        budget_raw = report.get("budget")
        budget_used_raw = budget_raw.get("used") if isinstance(budget_raw, dict) else None
        budget_used: dict[str, Any] = budget_used_raw if isinstance(budget_used_raw, dict) else {}
        metrics_raw = report.get("metrics")
        metrics_block: dict[str, Any] = metrics_raw if isinstance(metrics_raw, dict) else {}
        retry_limit = int(
            repair_block.get("max_replans")
            or getattr(quality.effective.budget, "retries", 3)
            or 3
        )
        retries_used = int(repair_block.get("retry_calls") or budget_used.get("retries") or 0)
        model_calls = int(
            repair_block.get("model_calls")
            or metrics_block.get("model_calls")
            or budget_used.get("model_calls")
            or 0
        )
        elapsed_s = float(budget_used.get("seconds") or 0.0)
        glb_meas = export.get("glb_measurement") if isinstance(export, dict) else None
        glb_tris = glb_meas.get("triangles") if isinstance(glb_meas, dict) else 0
        tris_used = int(glb_tris or budget_used.get("triangles") or 0)
        first_fail = (
            report.get("error")
            or (
                next(
                    (
                        f"{c.get('id')}: {c.get('detail')}"
                        for c in conformance.get("checks", [])
                        if isinstance(c, dict) and c.get("status") != "ok"
                    ),
                    None,
                )
            )
            or (export.get("error") if isinstance(export, dict) else None)
        )
        progress_pass = str(
            report.get("stopped_after_pass")
            or ("export" if export.get("status") == "ok" else "micro")
        )
        reporter = TerminalProgressReporter(retry_limit=retry_limit)
        print(
            reporter.update(
                current_pass=progress_pass,
                part_name=last_part,
                completed_branches=len(geom_parts),
                total_branches=len(plan_parts),
                retries_used=retries_used,
                model_calls=model_calls,
                elapsed_seconds=elapsed_s,
                triangles_used=tris_used,
                failure_reason=str(first_fail) if first_fail else None,
            ),
            file=sys.stderr,
        )
        print(f"Assembly: {four['built']}")
        print(f"Export: {four['exported']}{export_reason}")
        print(f"Pipeline checks: {report['acceptance']['status']}")
        print(f"Design brief: {report['brief_validation']['status']}")
        print(f"Final visual assessment: {four['visually_evaluated']}")
        for verdict in (report["brief_validation"], conformance):
            for item in verdict["checks"]:
                if item["status"] == "failed":
                    print(f"{item['id']}: {item['detail']}")
        print(f"Requirements: {four['requirements_verified']}" + (f" ({reason})" if reason else ""))
        print(f"Publication: {report['publication']['status']}")
        for fc in build_failure_continuations(report, report_dir=report_path.parent):
            part_hint = f" part={fc.part_id}" if fc.part_id else ""
            print(
                f"Failure [{fc.check_id}]{part_hint}: measured={fc.measured} target={fc.target} "
                f"-> continue: {fc.continue_command}"
            )
        if "repair" in report:
            repair = report["repair"]
            print(
                f"Model calls: {repair['model_calls']} ({repair['retry_calls']} in retries); "
                f"pipeline replans: {repair['replans']}/{repair.get('max_replans', '?')}"
            )
            for item in reversed(repair["rounds"]):
                if review := item.get("visual_review"):
                    if "verdict" in review:
                        diagnostic = review.get("diagnostic")
                        detail = f" — {diagnostic}" if diagnostic else ""
                        print(f"Visual layout review: {review['verdict']}{detail}")
                    break

    exit_code = resolve_exit_code(report, strict=getattr(args, "strict_acceptance", False))
    if exit_code == ExitCode.STOPPED_AT_PASS:
        ckpt_root = attempt.root if attempt is not None else output_dir
        ckpt = save_interrupt_checkpoint(
            ckpt_root,
            prompt=prompt,
            session_id=report.get("session_id") or (attempt.attempt_id if attempt is not None else None),
            completed_steps=[
                str(s.get("id") or s.get("name"))
                for s in (report.get("steps") or [])
                if isinstance(s, dict) and s.get("status") == "completed"
            ],
            stopped_stage=str(report.get("stopped_after_pass")),
            reason="stop_after_pass",
            saved_settings=args.run_config.to_dict() if getattr(args, "run_config", None) is not None else {},
            plan=report.get("plan") or None,
            scene_path=report["outputs"].get("scene"),
        )
        print(f"Stopped after pass: {report['stopped_after_pass']}")
        print(f"Checkpoint: {ckpt.checkpoint_path}")
        print(f"Continue with: {ckpt.resume_command}")
        print(f"Report: {report_path}")
        return int(ExitCode.STOPPED_AT_PASS)

    if report["status"] != "ok":
        print(
            format_user_error(
                f"Assembly pipeline failed at {report.get('failed_step')}: {report.get('error')}",
                stage=str(report.get("failed_step") or stage),
            ),
            file=sys.stderr,
        )
        for label, key in (("Report", "report"), *specs, *artifacts, ("User report", "user_report")):
            if path := report["outputs"].get(key):
                print(f"{label}: {path}", file=sys.stderr)
        return int(exit_code)

    if geometry:
        print(f"Designed geometry for {len(report['part_geometries'])} part(s)")
        if stage in ("materials", "compose"):
            print(f"Designed materials for {len(report['part_materials'])} part(s)")
        if stage == "compose":
            composed = (report.get("composition") or {}).get("composition") or {}
            print(f"Composed {len(composed.get('instances') or [])} instance(s)")
        if stage != "compose" and report["export"]["status"] == "skipped":
            print(f"Blender skipped: {report['export']['reason']}")
    else:
        if "repair" in report:
            repair = report["repair"]
            print(
                f"Model calls: {repair['model_calls']} ({repair['retry_calls']} in retries); "
                f"pipeline replans: {repair['replans']}/{repair.get('max_replans', '?')}"
            )
        print(
            f"Planned {len(report['plan'].get('parts') or [])} unique part(s); "
            f"designed {len(report['part_designs'])} part(s)"
        )
    for label, key in (*specs, *artifacts, ("User report", "user_report")):
        if path := report["outputs"].get(key):
            print(f"  {label}: {path}")
    print(f"  Report: {report_path}")
    return int(exit_code)


def _assembly_report_secrets(args: argparse.Namespace) -> tuple[str, ...]:
    return tuple(value for value in (args.api_key, os.environ.get("SHAPEFORGE_LLAMA_API_KEY")) if value)


def _cmd_assembly(args: argparse.Namespace, *, stage: _AssemblyStage) -> int:
    from .cli_control import (
        ExitCode,
        apply_budget_overrides,
        apply_local_scene_edit,
        compute_revision_diff,
        discover_revisions,
        format_edit_impact_preview,
        format_revisions_table,
        generate_offline_user_report,
        load_resume_state,
        parse_set_assignments,
        preview_edit_impact,
        resolve_run_config,
        run_dry_run,
    )

    output_dir = _assembly_output_dir(args.output)
    if getattr(args, "list_revisions", False):
        target_dir = Path(args.resume) if getattr(args, "resume", None) else output_dir
        revs = discover_revisions(target_dir)
        if getattr(args, "json", False):
            print(json.dumps([r.to_dict() for r in revs], indent=2, ensure_ascii=False))
        else:
            print(format_revisions_table(revs))
        return int(ExitCode.OK)

    try:
        resume_state: dict[str, Any] | None = None
        resume_arg = getattr(args, "resume", None)
        if resume_arg:
            resume_state = load_resume_state(resume_arg)

        saved_settings = resume_state.get("saved_settings") if isinstance(resume_state, dict) else None
        cli_cfg = {
            "quality": getattr(args, "quality", None),
            "stop_after": getattr(args, "stop_after", None),
            "resume": resume_arg,
            "seed": getattr(args, "seed", None),
            "max_seconds": getattr(args, "max_seconds", None),
            "max_triangles": getattr(args, "max_triangles", None),
            "max_map_size": getattr(args, "max_map_size", None),
            "max_texels": getattr(args, "max_texels", None),
        }
        run_config = resolve_run_config(
            cli_values=cli_cfg,
            saved=saved_settings,
            default_seed=ASSEMBLY_COMPLETION_OPTIONS["seed"],
        )
        args.run_config = run_config
        args.quality = run_config.quality
        args.seed = run_config.seed
        args.stop_after = run_config.stop_after

        if not getattr(args, "prompt", None):
            if resume_state and resume_state.get("prompt"):
                args.prompt = str(resume_state["prompt"])
            else:
                raise ValueError(
                    "prompt is required unless --resume provides a saved prompt or --list-revisions is set"
                )
        check_prompt_budget(args.prompt)

        quality = resolve_profile(run_config.quality)
        quality, budget_caps = apply_budget_overrides(quality, run_config)
        args.resolved_quality = quality

        targets = list(getattr(args, "target", None) or ())
        edit_scope = getattr(args, "edit_scope", None)
        set_updates = parse_set_assignments(getattr(args, "set_values", None))
        edit_impact = None
        if targets or edit_scope or set_updates:
            if not (resume_state and isinstance(resume_state.get("scene"), dict)):
                raise ValueError(
                    "Targeted edits (--target/--edit-scope/--set) require --resume pointing to a saved scene"
                )
            has_shape = bool(set(set_updates) & {"size_m", "width", "depth", "height", "scale"})
            scope_val = edit_scope or ("material-only" if set_updates and not has_shape else "all-copies")
            edit_impact = preview_edit_impact(resume_state["scene"], targets, scope_val, set_updates)

        if getattr(args, "dry_run", False):
            plan_out = run_dry_run(
                prompt=args.prompt,
                config=run_config,
                resume_state=resume_state,
                blender_executable=getattr(args, "blender", None),
                no_blender=bool(getattr(args, "no_blender", False)),
                provider=getattr(args, "provider", "llamacpp") or "llamacpp",
                model=getattr(args, "model", None),
                base_url=getattr(args, "base_url", None),
                brief_path=getattr(args, "brief", None),
                requirements_path=Path(args.requirements) if getattr(args, "requirements", None) else None,
                replay_path=Path(args.replay) if getattr(args, "replay", None) else None,
                edit_impact=edit_impact,
            )
            if getattr(args, "json", False):
                print(json.dumps(plan_out.to_dict(), indent=2, ensure_ascii=False))
            else:
                print(plan_out.format_terminal())
            return int(ExitCode.OK)

        # Deterministic local edit or quality upgrade on resumed scene: ZERO LLM calls!
        if (
            stage == "compose"
            and resume_state is not None
            and isinstance(resume_state.get("scene"), dict)
            and run_config.stop_after is None
            and getattr(args, "replay", None) is None
        ):
            if edit_impact is not None:
                print(format_edit_impact_preview(edit_impact))
                edited_doc, impact = apply_local_scene_edit(
                    resume_state["scene"], targets, edit_impact.scope, set_updates,
                )
            else:
                edited_doc = dict(resume_state["scene"])
                impact = None
            edited_doc["quality"] = scene_quality_report(quality)
            rev_diff = compute_revision_diff(resume_state["scene"], edited_doc)
            parsed = parse_scene_document(edited_doc)
            output_dir.mkdir(parents=True, exist_ok=True)
            scene_out = _write_scene_file(output_dir, edited_doc)
            export_block: dict[str, Any]
            if getattr(args, "no_blender", False):
                export_block = {"status": "skipped", "reason": "--no-blender"}
            else:
                blender = getattr(args, "blender", None) or find_blender()
                with use_profile(quality):
                    exp_res = asyncio.run(export_scene(parsed, output_dir, blender))
                export_block = {"status": "ok", **exp_res}
            edit_report: dict[str, Any] = {
                "status": "ok",
                "prompt": edited_doc["prompt"],
                "assembly": {"status": "ok"},
                "acceptance": {"status": "ok"},
                "conformance": {"status": "unverified", "checks": []},
                "verdicts": {"technical": "ok", "independent": "unverified", "visual": "unverified"},
                "quality": edited_doc["quality"],
                "run_config": run_config.to_dict(),
                **({"edit_impact": impact.to_dict()} if impact is not None else {}),
                "revision_diff": rev_diff,
                "llm_calls": 0,
                "export": export_block,
                "outputs": {
                    "scene": str(scene_out),
                    **({k: export_block[k] for k in ("blend", "glb", "render") if k in export_block}),
                    "report": str(output_dir / "assembly_report.json"),
                },
            }
            if not getattr(args, "no_html_report", False):
                html_rep = generate_offline_user_report(
                    edit_report,
                    output_dir,
                    revisions=discover_revisions(Path(resume_arg).parent if resume_arg else output_dir),
                    revision_diff=rev_diff,
                )
                edit_report["outputs"]["user_report"] = html_rep.html_path
            rep_path = _write_report(output_dir, "assembly_report.json", edit_report)
            print(f"Scene: {scene_out}")
            print(f"Report: {rep_path}")
            return int(ExitCode.OK)

        if stage == "compose":
            # One ledger spans every model call, retry, replan and export of this attempt.
            args.budget = RunBudget(budget_caps)
        context = stage_assembly_attempt(output_dir) if stage == "compose" else nullcontext()
        with context as attempt:
            return _start_assembly(args, attempt.staging if attempt else output_dir, stage, attempt)
    except BudgetExceeded as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return int(ExitCode.INVALID_INPUT)
    except (OSError, ValueError, AssemblySceneError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return int(ExitCode.INVALID_INPUT)


def _start_assembly(
    args: argparse.Namespace, output_dir: Path, stage: _AssemblyStage, attempt: AssemblyAttempt | None,
) -> int:
    requirements = None
    brief = None
    quality = getattr(args, "resolved_quality", None) or resolve_profile(getattr(args, "quality", None) or "preview")
    try:
        if attempt is not None:
            brief = build_design_brief(args.prompt, read_project(args.brief))
            requirements = read_requirements(
                Path(args.requirements) if args.requirements is not None else None, strict=args.strict_acceptance,
            )
            if requirements:
                bind_roles(requirements, brief.project.role_map)
        orchestrator = _build_assembly_orchestrator(args)
    except (OSError, ValueError, LLMError) as exc:
        report = _build_assembly_report(args.prompt, None, output_dir, setup_error=str(exc), stage=stage)
        secrets = _assembly_report_secrets(args)
        if attempt is not None:
            report["acceptance"] = verify_assembly_acceptance(report)
            report["conformance"] = evaluate_requirements(None, requirements)
            if brief:
                report["design_brief"] = brief.report()
            report, report_path = attempt.publish(report, strict=args.strict_acceptance, secrets=secrets)
        else:
            report = redact_content(report, secrets=secrets)
            report_path = _write_report(output_dir, "assembly_report.json", report)
        print(f"Error: {report['error']}\nReport: {report_path}", file=sys.stderr)
        return 2
    return asyncio.run(
        _run_assembly(args, output_dir, orchestrator, stage=stage, requirements=requirements,
                      brief=brief, quality=quality, attempt=attempt),
    )


def cmd_assembly_plan(args: argparse.Namespace) -> int:
    return _cmd_assembly(args, stage="plan")


def cmd_assembly_geometry(args: argparse.Namespace) -> int:
    return _cmd_assembly(args, stage="geometry")


def cmd_assembly_materials(args: argparse.Namespace) -> int:
    return _cmd_assembly(args, stage="materials")


async def _export_assembly_composition(
    args: argparse.Namespace, report: dict[str, Any], output_dir: Path, orchestrator: Orchestrator,
) -> AssemblyScene | None:
    composition = report["composition"]
    try:
        document = build_scene_document(
            report["prompt"], report["plan"], report["part_geometries"], report["part_materials"],
            composition["composition"], quality=report.get("quality"),
        )
        scene = parse_scene_document(document)
        scene_path = _write_scene_file(output_dir, document)
    except (AssemblySceneError, OSError) as exc:
        error = str(exc)
        report.update(status="failed", failed_step="Assembly scene", error=error)
        report["assembly"] = {"status": "failed", "error": error}
        report["export"] = {"status": "skipped", "reason": "no assembled scene"}
        return None
    report["outputs"]["scene"] = str(scene_path)
    if args.no_blender:
        report["export"] = {"status": "skipped", "reason": "--no-blender"}
        return scene
    blender = args.blender
    if blender is None:
        try:
            blender = find_blender()
        except SystemExit:
            report["export"] = {"status": "skipped", "reason": "Blender not found"}
            return scene
    # Only now is a bake certain to happen, so the cost is reserved immediately
    # before Blender allocates any map; a shortfall stops the export here.
    budget = getattr(args, "budget", None)
    textured = sum(1 for item in report["part_materials"] if item["material"].get("texture"))
    # The scene records the enforced profile, so the charge uses the caps a
    # rebuild would resolve rather than whatever profile a caller hopes for.
    baked = resolution_from_scene(report["quality"]).effective.bake
    reservation = budget.reserve(texels=textured * baked.texels()) if budget else nullcontext({})
    with reservation:
        with observation("Assembly composition export", {
            "instances": len(document["instances"]),
            "scene": str(scene_path),
        }) as span:
            try:
                result = await export_scene(scene, output_dir, blender, orchestrator.daemon_client)
            except Exception as exc:
                report.update(status="failed", failed_step="Assembly export", error=f"Assembly export failed: {exc}")
                report["export"] = {"status": "failed", "error": str(exc)}
                report["export"]["isolation"] = orchestrator.daemon_client.isolation_status
            else:
                document["render_settings"] = {
                    **document["render_settings"],
                    "camera": dict(result["camera"]),
                }
                _write_scene_file(output_dir, document)
                report["outputs"].update(
                    render=result["render"], blend=result["blend"], glb=result["glb"],
                )
                report["export"] = {
                    "status": "ok", "render": result["render"],
                    "blend": result["blend"], "glb": result["glb"],
                    "blender_version": result["blender_version"],
                    "isolation": result["isolation"],
                    "exported_glb": result["exported_glb"],
                    **({"glb_verification": result["glb_verification"]} if result.get("glb_verification") else {}),
                    **({"blend_hierarchy": result["blend_hierarchy"]} if result.get("blend_hierarchy") else {}),
                    **(
                        {"format_compatibility": result["format_compatibility"]}
                        if result.get("format_compatibility")
                        else {}
                    ),
                    **({"round_trip": result["round_trip"]} if result.get("round_trip") else {}),
                    **({"uv_reports": result["uv_reports"]} if result.get("uv_reports") else {}),
                    **({"glb_slots": result["glb_slots"]} if result.get("glb_slots") else {}),
                }
                if result.get("format_compatibility"):
                    report["format_compatibility"] = result["format_compatibility"]
            if span is not None:
                span.update(output=report["export"])
                if report["status"] != "ok":
                    span.update(level="ERROR", status_message=report["error"])
    return scene


def cmd_assembly_compose(args: argparse.Namespace) -> int:
    return _cmd_assembly(args, stage="compose")


def cmd_assembly_rebuild(args: argparse.Namespace) -> int:
    from .cli_control import (
        ExitCode,
        apply_budget_overrides,
        apply_local_scene_edit,
        compute_revision_diff,
        discover_revisions,
        format_edit_impact_preview,
        format_revisions_table,
        format_user_error,
        generate_offline_user_report,
        parse_set_assignments,
        preview_edit_impact,
        resolve_run_config,
        run_dry_run,
    )
    from .export_contract import (
        ExecutorCompatibilityError,
        RebuildMode,
        SnapshotIsolationGuard,
        load_scene_for_rebuild,
    )

    output_dir = _assembly_output_dir(args.output)
    if getattr(args, "list_revisions", False):
        revs = discover_revisions(Path(args.scene) if args.scene else output_dir)
        if getattr(args, "json", False):
            print(json.dumps([r.to_dict() for r in revs], indent=2, ensure_ascii=False))
        else:
            print(format_revisions_table(revs))
        return int(ExitCode.OK)

    mode = getattr(args, "mode", RebuildMode.AUTO.value)
    allow_mismatch = bool(getattr(args, "allow_executor_mismatch", False))
    verify_rt = bool(getattr(args, "verify_round_trip", False))
    try:
        if not args.scene:
            raise ValueError("scene path is required unless --list-revisions is set")
        prepared = load_scene_for_rebuild(
            Path(args.scene),
            mode=mode,
            allow_executor_mismatch=allow_mismatch,
        )
        scene = prepared.scene
        orig_doc = scene.to_document()
        saved_q = (scene.quality or {}).get("requested") or (scene.quality or {}).get("profile")
        run_config = resolve_run_config(
            cli_values={
                "quality": getattr(args, "quality", None),
                "max_seconds": getattr(args, "max_seconds", None),
                "max_triangles": getattr(args, "max_triangles", None),
                "max_map_size": getattr(args, "max_map_size", None),
                "max_texels": getattr(args, "max_texels", None),
            },
            saved={"quality": saved_q} if saved_q else None,
        )
        resolution = (
            resolve_profile(run_config.quality)
            if getattr(args, "quality", None)
            else (resolution_from_scene(scene.quality) if scene.quality else resolve_profile(run_config.quality))
        )
        resolution, _ = apply_budget_overrides(resolution, run_config)

        targets = list(getattr(args, "target", None) or ())
        edit_scope = getattr(args, "edit_scope", None)
        set_updates = parse_set_assignments(getattr(args, "set_values", None))
        edit_impact = None
        rev_diff = None
        if targets or edit_scope or set_updates:
            scope_val = edit_scope or (
                "material-only"
                if set_updates and not (set(set_updates) & {"size_m", "width", "depth", "height", "scale"})
                else "all-copies"
            )
            edit_impact = preview_edit_impact(orig_doc, targets, scope_val, set_updates)

        if getattr(args, "dry_run", False):
            plan_out = run_dry_run(
                prompt=scene.prompt,
                config=run_config,
                resume_state={"plan": orig_doc["plan"], "scene": orig_doc, "completed_steps": ["plan", "materials"]},
                blender_executable=getattr(args, "blender", None),
                no_blender=False,
                edit_impact=edit_impact,
                rebuild_mode=prepared.resolved_mode,
            )
            if getattr(args, "json", False):
                print(json.dumps(plan_out.to_dict(), indent=2, ensure_ascii=False))
            else:
                print(plan_out.format_terminal())
            return int(ExitCode.OK)

        if edit_impact is not None:
            print(format_edit_impact_preview(edit_impact))
            edited_doc, edit_impact = apply_local_scene_edit(orig_doc, targets, edit_impact.scope, set_updates)
            if getattr(args, "quality", None):
                edited_doc["quality"] = scene_quality_report(resolution)
            rev_diff = compute_revision_diff(orig_doc, edited_doc)
            scene = parse_scene_document(edited_doc, recompute_recipes=(prepared.resolved_mode == "recipe"))
            output_dir.mkdir(parents=True, exist_ok=True)
            _write_scene_file(output_dir, edited_doc)
        blender = args.blender or find_blender()
    except (AssemblySceneError, ExecutorCompatibilityError, OSError, ValueError, SystemExit) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return int(ExitCode.INVALID_INPUT)
    try:
        guard = SnapshotIsolationGuard() if prepared.resolved_mode == "snapshot" else nullcontext()
        with guard, use_profile(resolution):
            result = asyncio.run(
                export_scene(
                    scene,
                    output_dir,
                    blender,
                    verify_round_trip=verify_rt,
                    test_relocation=verify_rt,
                )
            )
    except Exception as exc:
        path = _write_report(output_dir, "assembly_rebuild_report.json", {
            "status": "failed",
            "scene": str(Path(args.scene).resolve()),
            **prepared.to_report_block(),
            "error": str(exc),
        })
        print(format_user_error(f"Assembly rebuild failed: {exc}", stage="rebuild"), file=sys.stderr)
        print(f"Report: {path}", file=sys.stderr)
        return int(ExitCode.TECHNICAL_FAILURE)
    rt_block = result.get("round_trip")
    rebuild_ok = rt_block is None or rt_block.get("passed", False)
    rebuild_report: dict[str, Any] = {
        "status": "ok" if rebuild_ok else "failed",
        "prompt": scene.prompt,
        "scene": str(Path(args.scene).resolve()),
        "assembly": {"status": "ok"},
        "export": {"status": "ok", **result},
        "conformance": {"status": "unverified", "checks": []},
        "verdicts": {"technical": "ok", "independent": "unverified", "visual": "unverified"},
        "quality": scene.quality or scene_quality_report(resolution),
        "outputs": {
            "scene": str(Path(args.scene).resolve()),
            "blend": result["blend"],
            "glb": result["glb"],
            "render": result["render"],
            "report": str(output_dir / "assembly_rebuild_report.json"),
        },
        **prepared.to_report_block(),
        **({"edit_impact": edit_impact.to_dict()} if edit_impact is not None else {}),
        **({"revision_diff": rev_diff} if rev_diff is not None else {}),
        **result,
    }
    if not getattr(args, "no_html_report", False):
        html_rep = generate_offline_user_report(
            rebuild_report, output_dir, revision_diff=rev_diff,
        )
        rebuild_report["outputs"]["user_report"] = html_rep.html_path
    path = _write_report(output_dir, "assembly_rebuild_report.json", rebuild_report)
    print(f"Blend: {result['blend']}")
    print(f"GLB: {result['glb']}")
    print(f"Render: {result['render']}")
    if html_out := rebuild_report["outputs"].get("user_report"):
        print(f"User report: {html_out}")
    print(f"Report: {path}")
    return int(ExitCode.OK if rebuild_ok else ExitCode.SCENE_REJECTED)


def _assembly_geometry_document(report: dict[str, Any]) -> dict[str, Any]:
    document: dict[str, Any] = {
        "prompt": report["prompt"],
        "plan": report["plan"],
        "parts": report["part_geometries"],
        "geometry": report["geometry"],
        "status": report["status"],
    }
    for key in ("session_id", "error", "failed_step"):
        if report.get(key) is not None:
            document[key] = report[key]
    return document


async def _export_parts_preview(
    orchestrator: Orchestrator,
    artifacts: list[dict[str, Any]],
    output_dir: Path,
    blender_executable: str,
    materials: dict[str, dict[str, Any]] | None,
    quality: QualityProfile,
) -> tuple[Path, Path | None]:
    """Export isolated meshes; preserve native nodes in BLEND before baking to GLB."""
    daemon = orchestrator.daemon_client
    if daemon.is_running:
        raise RuntimeError("refusing to clear an already-running Blender scene")
    path = output_dir.resolve() / ASSEMBLY_BLEND_FILENAME
    glb = path.with_name(ASSEMBLY_GLB_FILENAME) if materials is not None else None
    with TemporaryDirectory(dir=path.parent, prefix=".parts-") as directory:
        candidate = Path(directory) / path.name
        glb_candidate = Path(directory) / glb.name if glb is not None else None
        try:
            await daemon.start_daemon(blender_executable=blender_executable, assembly_workspace=Path(directory))
            await daemon.call("clear_scene")
            cursor = 0.0
            objects = []
            for artifact in artifacts:
                part_id = artifact["part_id"]
                mesh = artifact["geometry"]
                width = max(v[0] for v in points(mesh))
                params = {
                    "name": f"part_{part_id}", **blender_input(mesh),
                    "smooth_angle": 40.0,
                    "transform": {"location": [cursor, 0.0, 0.0]},
                }
                if materials is not None:
                    params["part_material"] = materials[part_id]
                result = await daemon.call("add_custom_mesh", params)
                if glb_candidate is not None:
                    objects.append(result["object_id"])
                cursor += width + max(width * 0.1, 0.001)
            await daemon.call("export", {"path": str(candidate), "format": "BLEND"})
            check_artifact_size(candidate, "BLEND preview")
            if glb_candidate is not None:
                await daemon.call(
                    "export_part_materials_glb", {"path": str(glb_candidate), "objects": objects,
                                                  "resolution": quality.bake.side},
                )
                check_artifact_size(glb_candidate, "GLB preview")
        finally:
            await daemon.stop_daemon()
        candidate.replace(path)
        if glb_candidate is not None and glb is not None:
            glb_candidate.replace(glb)
    return path, glb


async def _preview_assembly_parts(
    args: argparse.Namespace, report: dict[str, Any], output_dir: Path, orchestrator: Orchestrator,
) -> None:
    if args.no_blender:
        report["export"] = {"status": "skipped", "reason": "--no-blender"}
        return
    blender = args.blender
    if blender is None:
        try:
            blender = find_blender()
        except SystemExit:
            report["export"] = {"status": "skipped", "reason": "Blender not found"}
            return
    quality = resolve_profile(getattr(args, "quality", "preview")).effective
    materials = None
    stage = "geometry"
    if "part_materials" in report:
        materials = {artifact["part_id"]: artifact["material"] for artifact in report["part_materials"]}
        stage = "materials"
    name = f"Assembly {stage} export"
    with observation(name, {
        "parts": [artifact["part_id"] for artifact in report["part_geometries"]],
        "blend": str(output_dir / ASSEMBLY_BLEND_FILENAME),
        **({"glb": str(output_dir / ASSEMBLY_GLB_FILENAME)} if materials is not None else {}),
    }) as span:
        try:
            path, glb = await _export_parts_preview(
                orchestrator, report["part_geometries"], output_dir, blender, materials, quality,
            )
        except Exception as exc:
            prefix = "Blend export failed" if materials is None else "Material preview export failed"
            report.update(status="failed", failed_step=name, error=f"{prefix}: {exc}")
            report["export"] = {"status": "failed", "error": str(exc)}
        else:
            report["outputs"]["blend"] = str(path)
            report["export"] = {"status": "ok", "path": str(path)}
            if glb is not None:
                report["outputs"]["glb"] = str(glb)
                report["export"]["glb"] = str(glb)
        report["export"]["isolation"] = orchestrator.daemon_client.isolation_status
        if span is not None:
            span.update(output=report["export"])
            if report["status"] != "ok":
                span.update(level="ERROR", status_message=report["error"])


def _asset_catalog_path(args: argparse.Namespace) -> Path:
    return Path(
        args.catalog
        or os.environ.get("SHAPEFORGE_ASSET_CATALOG", "assets/.shapeforge_catalog.json")
    )


def _load_asset_database(args: argparse.Namespace) -> AssetDatabase:
    catalog = _asset_catalog_path(args)
    if not catalog.is_file():
        raise FileNotFoundError(f"asset catalog not found: {catalog}")
    return AssetDatabase(catalog)


def _format_dimensions(record: Any) -> str:
    dimensions = record.dimensions
    if not dimensions:
        return "-"
    return (
        f"{dimensions['width']:.2f}x{dimensions['depth']:.2f}x"
        f"{dimensions['height']:.2f}m"
    )


def cmd_asset_scan(args: argparse.Namespace) -> int:
    catalog = _asset_catalog_path(args)
    library = Path(
        args.directory
        or os.environ.get("SHAPEFORGE_ASSET_LIBRARY", "assets/library")
    )
    try:
        database = AssetDatabase(catalog)
        records = database.scan(library, recursive=not args.no_recursive, save=True)
    except (AssetError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Indexed {len(records)} asset(s) from {library}")
    print(f"Catalog: {catalog} ({len(database)} total)")
    return 0


def cmd_asset_list(args: argparse.Namespace) -> int:
    try:
        database = _load_asset_database(args)
    except (AssetError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    records = database.all()
    if args.category:
        records = [record for record in records if record.category == args.category]
    if args.style:
        records = [record for record in records if (record.style or "") == args.style]
    if args.json:
        print(json.dumps([record.to_dict() for record in records], indent=2, default=str))
        return 0
    if not records:
        print("No assets in catalog.")
        return 0
    print(f"{'id':<24} {'category':<12} {'style':<12} {'dimensions':<20} name")
    for record in records:
        print(
            f"{record.id:<24} {record.category:<12} {record.style or '-':<12} "
            f"{_format_dimensions(record):<20} {record.name}"
        )
    return 0


def cmd_asset_info(args: argparse.Namespace) -> int:
    try:
        database = _load_asset_database(args)
    except (AssetError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    record = database.get(args.asset_id)
    if record is None:
        print(
            f"Unknown asset {args.asset_id!r}. Run 'shapeforge asset list'.",
            file=sys.stderr,
        )
        return 1
    if args.json:
        print(json.dumps(record.to_dict(), indent=2, default=str))
        return 0
    print(f"{record.id}: {record.name}")
    print(f"  category: {record.category}")
    print(f"  style: {record.style or '-'}")
    print(f"  tags: {', '.join(record.tags) or '-'}")
    print(f"  dimensions: {_format_dimensions(record)}")
    print(f"  path: {record.path or '-'}")
    print(f"  version: {record.version or '-'}")
    if record.anchors:
        print(f"  anchors: {len(record.anchors)}")
    return 0


def cmd_asset_search(args: argparse.Namespace) -> int:
    try:
        database = _load_asset_database(args)
    except (AssetError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    filters: dict[str, Any] = {}
    if args.category:
        filters["category"] = args.category
    if args.style:
        filters["style"] = args.style
    matches = database.search(args.query, filters, limit=args.limit)
    if args.json:
        print(json.dumps(
            [{"asset": match.asset.to_dict(), "score": match.score} for match in matches],
            indent=2,
            default=str,
        ))
        return 0
    if not matches:
        print("No matching assets.")
        return 0
    print(f"{'id':<24} {'score':>6}  {'category':<12} name")
    for match in matches:
        print(
            f"{match.asset.id:<24} {match.score:6.2f}  "
            f"{match.asset.category:<12} {match.asset.name}"
        )
    return 0


def _texture_index_path(args: argparse.Namespace) -> Path:
    return Path(
        args.catalog
        or os.environ.get("SHAPEFORGE_TEXTURE_INDEX", "assets/textures/.shapeforge_textures.json")
    )


def _load_texture_index(args: argparse.Namespace) -> Any:
    from .texture_library import TextureIndex

    catalog = _texture_index_path(args)
    if not catalog.is_file():
        raise FileNotFoundError(f"texture index not found: {catalog}")
    return TextureIndex.load(catalog)


def cmd_texture_scan(args: argparse.Namespace) -> int:
    from .texture_library import TextureIndex, TextureLibraryError

    catalog = _texture_index_path(args)
    library = Path(
        args.directory
        or os.environ.get("SHAPEFORGE_TEXTURE_LIBRARY", "src/shapeforge/textures")
    )
    try:
        index = TextureIndex.load(catalog) if catalog.is_file() else TextureIndex()
        imported = index.scan_directory(library, provider=args.provider)
        index.save(catalog)
    except (TextureLibraryError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps({"indexed": [s.id for s in imported], "total": len(index)}, indent=2))
        return 0
    print(f"Indexed {len(imported)} texture set(s) from {library}")
    print(f"Index: {catalog} ({len(index)} total)")
    return 0


def cmd_texture_import(args: argparse.Namespace) -> int:
    from .texture_library import (
        TextureIndex,
        TextureLibraryError,
        import_ambientcg_dir,
        import_polyhaven_dir,
        import_texture_dir,
    )

    catalog = _texture_index_path(args)
    metadata: dict[str, Any] = {}
    if args.license:
        metadata["license"] = args.license
    if args.author:
        metadata["author"] = args.author
    if args.tile:
        metadata["tile_size_m"] = [args.tile[0], args.tile[1]]
    try:
        if args.provider == "polyhaven":
            tset = import_polyhaven_dir(args.directory, set_id=args.id, metadata=metadata)
        elif args.provider == "ambientcg":
            tset = import_ambientcg_dir(args.directory, set_id=args.id, metadata=metadata)
        else:
            tset = import_texture_dir(args.directory, set_id=args.id, metadata=metadata, provider=args.provider)
        index = TextureIndex.load(catalog) if catalog.is_file() else TextureIndex()
        index.add(tset)
        index.save(catalog)
    except (TextureLibraryError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(tset.to_dict(), indent=2, ensure_ascii=False))
        return 0
    print(f"Imported texture set {tset.id!r} ({tset.category}, {tset.license.spdx}, {tset.max_resolution}px)")
    if tset.missing_maps:
        print(f"  missing_maps: {', '.join(tset.missing_maps)}")
    if tset.provenance_warnings:
        for warning in tset.provenance_warnings:
            print(f"  warning: {warning}")
    return 0


def cmd_texture_list(args: argparse.Namespace) -> int:
    from .texture_library import TextureLibraryError

    try:
        index = _load_texture_index(args)
    except (TextureLibraryError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    sets = index.all_sets()
    if args.category:
        sets = [s for s in sets if s.category == args.category.lower()]
    if args.tone:
        sets = [s for s in sets if s.tone == args.tone.lower()]
    if args.license:
        sets = [s for s in sets if s.license.spdx.upper() == args.license.upper()]
    if args.json:
        print(json.dumps([s.to_dict() for s in sets], indent=2, ensure_ascii=False))
        return 0
    if not sets:
        print("No texture sets in index.")
        return 0
    print(f"{'id':<24} {'category':<10} {'tone':<10} {'res':>6}  {'license':<12} maps")
    for s in sets:
        print(
            f"{s.id:<24} {s.category:<10} {s.tone:<10} {s.max_resolution:>6}  "
            f"{s.license.spdx:<12} {','.join(sorted(s.maps))}"
        )
    return 0


def cmd_texture_info(args: argparse.Namespace) -> int:
    from .texture_library import TextureLibraryError

    try:
        index = _load_texture_index(args)
        tset = index.get(args.set_id, verify_files=args.verify)
    except (TextureLibraryError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(tset.to_dict(), indent=2, ensure_ascii=False))
        return 0
    print(f"{tset.id} ({tset.category}, {tset.tone}, {tset.sample_hex})")
    print(f"  license: {tset.license.spdx} (proven={tset.license.proven}, redist={tset.license.redistributable})")
    print(f"  tile_size_m: {tset.tile_size_m[0]:.3f} x {tset.tile_size_m[1]:.3f}")
    print(f"  normal_convention: {tset.normal_convention}")
    print(f"  maps: {', '.join(sorted(tset.maps))}")
    if tset.missing_maps:
        print(f"  missing_maps: {', '.join(tset.missing_maps)}")
    if tset.provenance_warnings:
        print(f"  warnings: {'; '.join(tset.provenance_warnings)}")
    return 0


def cmd_texture_search(args: argparse.Namespace) -> int:
    from .texture_library import TextureLibraryError

    try:
        index = _load_texture_index(args)
        hits = index.search(
            args.query,
            category=args.category,
            tone=args.tone,
            direction=args.direction,
            min_resolution=args.min_res,
            license_filter=args.license,
            limit=args.limit,
        )
    except (TextureLibraryError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(
            [{"id": h.texture_set.id, "score": h.score, "matched_terms": list(h.matched_terms)} for h in hits],
            indent=2,
            ensure_ascii=False,
        ))
        return 0
    if not hits:
        print("No matching texture sets.")
        return 0
    print(f"{'id':<24} {'score':>6}  {'category':<10} {'tone':<10} matched")
    for h in hits:
        print(
            f"{h.texture_set.id:<24} {h.score:6.2f}  {h.texture_set.category:<10} "
            f"{h.texture_set.tone:<10} {', '.join(h.matched_terms)}"
        )
    return 0


def cmd_texture_bundle(args: argparse.Namespace) -> int:
    from .texture_library import RedistributionBlockedError, TextureLibraryError, package_portable_bundle

    try:
        index = _load_texture_index(args)
        sets = [index.get(sid, verify_files=True) for sid in args.set_ids]
        manifest = package_portable_bundle(
            args.output_dir, sets, target_resolution=args.resolution,
        )
    except (RedistributionBlockedError, TextureLibraryError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False))
        return 0
    print(f"Packaged {len(manifest.sets)} texture set(s) to {args.output_dir}")
    print(f"Manifest: {manifest.manifest_path}")
    return 0


def cmd_texture_download(args: argparse.Namespace) -> int:
    from .texture_library import (
        TextureIndex,
        TextureLibraryError,
        download_ambientcg_set,
        download_polyhaven_set,
    )

    try:
        if args.provider == "polyhaven":
            tset = download_polyhaven_set(
                args.asset_id, args.dest_dir, resolution=args.resolution, explicit_download=True,
            )
        else:
            tset = download_ambientcg_set(
                args.asset_id, args.dest_dir, resolution=args.resolution, explicit_download=True,
            )
        if args.catalog:
            catalog = _texture_index_path(args)
            index = TextureIndex.load(catalog) if catalog.is_file() else TextureIndex()
            index.add(tset)
            index.save(catalog)
    except (TextureLibraryError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(tset.to_dict(), indent=2, ensure_ascii=False))
        return 0
    print(f"Downloaded and indexed {tset.id!r} ({tset.license.spdx}) into {args.dest_dir}")
    return 0


def _reconstruct_context(args: argparse.Namespace) -> tuple[dict[str, Any], Path]:
    images: list[str] = []
    for raw in args.images:
        path = Path(raw).expanduser()
        if not path.is_file():
            raise ValueError(f"input photo not found: {path}")
        images.append(str(path.resolve()))
    if args.reference_dimension is not None and args.reference_dimension <= 0:
        raise ValueError("--reference-dimension must be positive")
    output_dir = Path(args.output) if args.output else (
        Path("out") / "reconstruct" / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    context: dict[str, Any] = {
        "image_paths": images,
        "output_dir": str(output_dir),
        "prompt": args.prompt or "",
        "reference_dimension_m": args.reference_dimension,
        "reference_axis": args.reference_axis,
        "enable_critic": bool(args.enable_critic),
    }
    return context, output_dir


def _build_reconstruct_orchestrator(args: argparse.Namespace) -> Orchestrator:
    from photo_to_3d.config import AppConfig

    config = AppConfig.from_env()
    if args.provider:
        config.models.provider = args.provider
    if args.vision_model:
        config.models.vision_model = args.vision_model
    if args.api_key:
        config.models.api_key = args.api_key
    if args.base_url:
        config.models.base_url = args.base_url
    if args.blender:
        config.blender.executable = Path(args.blender)
    config.models.resolve_vision_model()
    return Orchestrator(reconstruction_config=config)


def _build_reconstruct_report(
    prompt: str,
    execution: ExecutionContext,
    output_dir: Path,
) -> dict[str, Any]:
    gatekeeper = _step_artifact(execution, "_gatekeeper")
    analyzer = _step_artifact(execution, "_analyzer")
    modeler = _step_artifact(execution, "_modeler")
    critic = _step_artifact(execution, "_critic")
    report: dict[str, Any] = {
        "status": "ok",
        "prompt": prompt,
        "session_id": execution.session_id,
        "branch": execution.branch.value,
        "gatekeeper": {
            "passed": gatekeeper.get("passed"),
            "contact_sheet_path": gatekeeper.get("contact_sheet_path"),
            "image_paths": gatekeeper.get("image_paths", []),
        },
        "decomposition": analyzer.get("decomposition"),
        "model": {
            "model_path": modeler.get("model_path"),
            "blend_path": modeler.get("blend_path"),
            "script_path": modeler.get("script_path"),
            "renders": modeler.get("renders", []),
        },
        "critic": critic or None,
        "outputs": {
            "model": modeler.get("model_path"),
            "blend": modeler.get("blend_path"),
            "renders": modeler.get("renders", []),
            "report": str(output_dir / "reconstruction_report.json"),
        },
    }
    error = execution.metadata.get("error")
    if error:
        report["status"] = "failed"
        report["error"] = error
        report["failed_step"] = execution.metadata.get("failed_step")
    return report


async def _run_reconstruct(
    args: argparse.Namespace,
    context: dict[str, Any],
    output_dir: Path,
    orchestrator: Orchestrator,
) -> int:
    execution = await _execute_pipeline(
        args,
        context,
        orchestrator,
        PipelineBranch.RECONSTRUCTION,
        start_daemon=False,
    )
    if execution is None:
        return 1

    report = _build_reconstruct_report(args.prompt or "", execution, output_dir)
    report_path = _write_report(output_dir, "reconstruction_report.json", report)

    if report["status"] != "ok":
        print(
            f"Reconstruction failed at {report.get('failed_step')}: {report.get('error')}",
            file=sys.stderr,
        )
        print(f"Report: {report_path}", file=sys.stderr)
        return 1

    model = report["model"]
    decomposition = report["decomposition"] or {}
    family = decomposition.get("family") if isinstance(decomposition, dict) else None
    label = family.get("type") if isinstance(family, dict) else "object"
    renders = model.get("renders") or []
    print(f"Reconstructed {label}: {model.get('model_path')}")
    if model.get("blend_path"):
        print(f"  Blend: {model['blend_path']}")
    print(f"  Renders: {len(renders)}")
    critic = report.get("critic") or {}
    if critic.get("critic_score") is not None:
        print(f"  Critic score: {critic['critic_score']}")
    print(f"  Report: {report_path}")
    return 0


def cmd_reconstruct(args: argparse.Namespace) -> int:
    try:
        context, output_dir = _reconstruct_context(args)
        orchestrator = _build_reconstruct_orchestrator(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return asyncio.run(_run_reconstruct(args, context, output_dir, orchestrator))


def cmd_open(args: argparse.Namespace) -> int:
    forwarded = ["--ui"]
    if args.scene:
        _load(args.scene)
        forwarded.insert(0, args.scene)
    return _run_blender(forwarded, background=False)


def cmd_install_addon(_args: argparse.Namespace) -> int:
    blender = find_blender()
    probe = "import bpy; print('ADDONS=' + bpy.utils.user_resource('SCRIPTS', path='addons', create=True))"
    out = subprocess.run(
        [blender, "--background", "--factory-startup", "--python-expr", probe], capture_output=True, text=True
    ).stdout
    line = next((entry for entry in out.splitlines() if entry.startswith("ADDONS=")), None)
    if line is None:
        raise SystemExit("Could not determine Blender's add-on directory")
    target = Path(line.removeprefix("ADDONS=")) / "shapeforge"
    if target.is_symlink() or target.exists():
        if target.is_symlink() and target.resolve() == PACKAGE_DIR:
            print(f"Already linked: {target}")
        else:
            raise SystemExit(f"{target} already exists; remove it first")
    else:
        target.symlink_to(PACKAGE_DIR, target_is_directory=True)
        print(f"Linked {target} -> {PACKAGE_DIR}")
    enable = (
        "import bpy; bpy.ops.preferences.addon_enable(module='shapeforge'); "
        "bpy.context.preferences.use_preferences_save = True; bpy.ops.wm.save_userpref()"
    )
    code = subprocess.call([blender, "--background", "--python-exit-code", "1", "--python-expr", enable])
    if code == 0:
        print(
            "Enabled. In Blender: 3D Viewport > Add (Shift+A) > ShapeForge, "
            "or the ShapeForge tab in the sidebar (N)."
        )
    return code


def cmd_ui(args: argparse.Namespace) -> int:
    from .ui.models import validate_bind_host
    from .ui.runner import RunnerConfig

    try:
        host = validate_bind_host(args.host, allow_remote=args.allow_remote)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if not 1 <= args.port <= 65535:
        print(f"Port must be between 1 and 65535, got {args.port}", file=sys.stderr)
        return 2

    use_external = any(
        value is not None for value in (args.provider, args.base_url, args.model, args.api_key)
    )
    try:
        if use_external:
            runner_config = RunnerConfig(
                output_root=Path(args.output_dir),
                mode="external",
                provider=args.provider or "llamacpp",
                base_url=args.base_url,
                model=args.model,
                api_key=args.api_key,
                visual_review=args.visual_review,
                no_blender=args.no_blender,
            )
        else:
            runner_config = RunnerConfig(
                output_root=Path(args.output_dir),
                mode="local_llm",
                llm_executable=args.llm_executable,
                think_budget=args.think_budget,
                visual_review=args.visual_review,
                no_blender=args.no_blender,
            )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    try:
        import uvicorn

        from .ui.app import create_app
    except ImportError:
        print(
            "ShapeForge Web UI requires optional dependencies. Install them with:\n"
            "  uv sync --extra ui",
            file=sys.stderr,
        )
        return 1

    app = create_app(config=runner_config)
    display_host = "127.0.0.1" if host == "0.0.0.0" else host
    url = f"http://{display_host}:{args.port}/"
    print(f"ShapeForge Web UI listening on {url} (mode={runner_config.mode})", flush=True)

    if args.open:
        import threading
        import webbrowser

        timer = threading.Timer(0.6, webbrowser.open, args=(url,))
        timer.daemon = True
        timer.start()

    uvicorn.run(app, host=host, port=args.port, log_level="info")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="shapeforge", description="Build Blender scenes from measurements.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("types", help="List available structure types").set_defaults(func=cmd_types)

    p = sub.add_parser("describe", help="Show the parameters of a structure type")
    p.add_argument("type", help="Structure type name, e.g. table")
    p.add_argument("--toml", action="store_true", help="Print a ready-to-edit TOML snippet")
    p.set_defaults(func=cmd_describe)

    p = sub.add_parser("check", help="Validate a scene file and print derived measurements")
    p.add_argument("scene", help="Scene file (.toml or .json)")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("build", help="Build a scene in Blender (headless)")
    p.add_argument("scene", help="Scene file (.toml or .json)")
    p.add_argument("-o", "--output", help="Output .blend (default: next to the scene file)")
    p.add_argument("--glb", help="Also export a .glb")
    p.add_argument("--render", help="Also render a .png")
    p.add_argument("--resolution", default="1600x1000", help="Render resolution as WIDTHxHEIGHT")
    p.add_argument("--samples", type=int, default=256, help="Render samples")
    p.add_argument("--engine", choices=["CYCLES", "EEVEE", "WORKBENCH"], default="CYCLES",
                   help="Render engine (default: CYCLES)")
    p.add_argument("--hdri", help="Path to HDRI/EXR environment map for world lighting")
    p.add_argument("--no-denoiser", action="store_true", help="Disable denoiser (Cycles only)")
    p.set_defaults(func=cmd_build)
    p = sub.add_parser("generate", help="Generate a scene from text prompt using LLM")
    p.add_argument("prompt", help="Text description of the scene")
    p.add_argument("-o", "--output", help="Output .toml file (default: stdout)")
    p.add_argument("--provider", default="local", help="LLM provider: local, ollama, openai, mock")
    p.add_argument("--model", default="qwen3.5-4b", help="Model name")
    p.add_argument("--base-url", help="Custom API base URL")
    p.add_argument("--api-key", help="API key for cloud providers")
    p.add_argument("--temperature", type=float, default=0.1, help="Sampling temperature")
    p.add_argument("--max-tokens", type=int, default=4096, help="Maximum response tokens")
    p.add_argument("--examples-dir", help="Directory with few-shot examples (.toml + .txt pairs)")
    p.add_argument("--build", action="store_true", help="Also build and render the generated scene")
    p.add_argument("--render", help="Render output path (requires --build)")
    p.add_argument("--glb", help="GLB output path (requires --build)")
    p.add_argument("--blend", help="Blend output path (requires --build)")
    p.add_argument("--resolution", default="1600x1000", help="Render resolution as WIDTHxHEIGHT")
    p.add_argument("--samples", type=int, default=256, help="Render samples")
    p.add_argument("--engine", choices=["CYCLES", "EEVEE", "WORKBENCH"], default="CYCLES",
                   help="Render engine (default: CYCLES)")
    p.add_argument("--hdri", help="HDRI path for rendering (requires --build)")
    p.add_argument("--no-denoiser", action="store_true", help="Disable denoiser (Cycles only)")
    p.set_defaults(func=cmd_generate)
    p = sub.add_parser(
        "compose",
        help="Compose a scene from the asset library and render it",
        description="Compose a scene from the asset library and render it with Blender.",
        epilog="Example: shapeforge compose \"cozy cabin in autumn forest\" "
               "--library assets/library --area 6x4m",
    )
    p.add_argument("prompt", help="Text description of the scene")
    p.add_argument("-o", "--output", help="Output directory (default: out/compose/<timestamp>)")
    p.add_argument("--catalog", help="Asset catalog JSON (default: SHAPEFORGE_ASSET_CATALOG)")
    p.add_argument("--library", help="Asset library directory to scan (default: SHAPEFORGE_ASSET_LIBRARY)")
    p.add_argument("--filters", default="{}", help='Retriever filters as JSON, e.g. \'{"category": "furniture"}\'')
    p.add_argument("--constraints", help="JSON file with composer constraints (elements, area, circulation, ...)")
    p.add_argument("--area", help="Scene area as WIDTHxDEPTH, e.g. 6x4m")
    p.add_argument("--limit", type=int, default=20, help="Maximum retrieved assets (default: 20)")
    p.add_argument("--no-diversify", action="store_true", help="Disable MMR diversification")
    p.add_argument("--seed", type=int, help="Layout seed")
    p.add_argument("--engine", choices=["CYCLES", "EEVEE", "WORKBENCH"], default="CYCLES",
                   help="Render engine (default: CYCLES)")
    p.add_argument("--resolution", default="1600x1000", help="Render resolution as WIDTHxHEIGHT")
    p.add_argument("--samples", type=int, default=256, help="Render samples")
    p.add_argument("--no-denoiser", action="store_true", help="Disable denoiser (Cycles only)")
    ground = p.add_mutually_exclusive_group()
    ground.add_argument("--ground", dest="ground", action="store_true", default=None,
                        help="Force a ground plane")
    ground.add_argument("--no-ground", dest="ground", action="store_false", default=None,
                        help="Disable the ground plane")
    p.add_argument("--blender", help="Blender executable (default: autodetect)")
    p.set_defaults(func=cmd_compose)
    p = sub.add_parser(
        "generative",
        help="Generate a parametric scene from text and render it",
        description="Plan, instantiate, lay out, and render a parametric scene from a text prompt.",
        epilog="Example: shapeforge generative \"wooden table with 4 chairs\" --area 5x5m",
    )
    p.add_argument("prompt", help="Text description of the scene")
    p.add_argument("-o", "--output", help="Output directory (default: out/generative/<timestamp>)")
    p.add_argument("--constraints", help="JSON file with planner constraints (nodes, environment, area, name, ...)")
    p.add_argument("--area", help="Scene area as WIDTHxDEPTH, e.g. 5x5m")
    p.add_argument("--layout-rules", help="JSON file with layout rules such as circulation zones")
    p.add_argument("--seed", type=int, help="Layout seed")
    planning = p.add_mutually_exclusive_group()
    planning.add_argument("--provider", choices=["local", "ollama", "openai", "llamacpp", "gemini"],
                          help="LLM provider (default: local Ollama-compatible endpoint)")
    planning.add_argument("--deterministic", action="store_true", help="Use the keyword baseline without an LLM")
    p.add_argument("--deterministic-reason", help="Record why --deterministic was selected")
    p.add_argument("--model", default="qwen2.5:3b", help="LLM model name (default: qwen2.5:3b)")
    p.add_argument("--plan-only", action="store_true", help="Validate the plan, geometry and materials without Blender")
    p.add_argument("--headboard", choices=["mesh", "profile"], help="Generate the bed headboard from a mesh or outline")
    p.add_argument("--base-url", help="Custom API base URL for --provider")
    p.add_argument("--api-key", help="API key for cloud providers")
    p.add_argument("--engine", choices=["CYCLES", "EEVEE", "WORKBENCH"], default="CYCLES",
                   help="Render engine (default: CYCLES)")
    p.add_argument("--resolution", default="1600x1000", help="Render resolution as WIDTHxHEIGHT")
    p.add_argument("--samples", type=int, default=256, help="Render samples")
    p.add_argument("--no-denoiser", action="store_true", help="Disable denoiser (Cycles only)")
    ground = p.add_mutually_exclusive_group()
    ground.add_argument("--ground", dest="ground", action="store_true", default=None,
                        help="Force a ground plane")
    ground.add_argument("--no-ground", dest="ground", action="store_false", default=None,
                        help="Disable the ground plane")
    p.add_argument("--blender", help="Blender executable (default: autodetect)")
    p.set_defaults(func=cmd_generative)
    p = sub.add_parser("rebuild", help="Rebuild an edited generative scene specification without an LLM")
    p.add_argument("spec", help="Path to scene_spec.json")
    p.add_argument("-o", "--output", help="Output directory (default: out/generative/<timestamp>)")
    p.add_argument("--blender", help="Blender executable (default: autodetect)")
    p.set_defaults(func=cmd_rebuild)
    p = sub.add_parser(
        "assembly-plan",
        help="Decompose an object into unique parts and design each part",
        description="Run the assembly planner and per-part design pipeline without Blender. "
                    "Writes assembly_report.json and, when the planner validates, assembly_plan.json.",
        epilog="Example: shapeforge assembly-plan \"oak writing desk\" --provider llamacpp "
               "--base-url http://127.0.0.1:8080/v1 --model qwen3.5-4b -o out/desk",
    )
    p.add_argument("prompt", help="Text description of the object")
    p.add_argument("-o", "--output", help="Output directory (default: out/assembly/<timestamp>)")
    p.add_argument("--provider", choices=["local", "ollama", "openai", "llamacpp", "gemini"],
                   default="llamacpp", help="LLM provider (default: llamacpp)")
    p.add_argument("--model", help="LLM model name (default: qwen2.5-coder:7b)")
    p.add_argument("--base-url", help="Custom API base URL for --provider")
    p.add_argument("--api-key", help="API key for cloud providers")
    p.add_argument(
        "--max-replans",
        type=_assembly_max_replans,
        default=None,
        help="Maximum repair replan rounds in A1 planning (default: 3)",
    )
    p.set_defaults(func=cmd_assembly_plan)
    for command, handler, help_text, files, description in (
        ("assembly-geometry", cmd_assembly_geometry,
         "Design independent geometry for every part of an assembly plan",
         "assembly_geometry.json and, when Blender is available, parts.blend",
         "Writes isolated parts, not an assembled object."),
        ("assembly-materials", cmd_assembly_materials,
         "Generate geometry and PBR materials for every part",
         "assembly_geometry.json, assembly_materials.json and, with Blender, parts.blend and parts.glb",
         "Writes isolated parts, not an assembled object."),
        ("assembly-compose", cmd_assembly_compose,
         "Compose the parts at their joints and export the assembled object",
         "assembly_scene.json and, with Blender, assembly.blend, assembly.glb and a preview",
         "The scene document rebuilds offline without an LLM."),
    ):
        p = sub.add_parser(
            command, help=help_text,
            description=f"{help_text}. {description} Writes {files}.",
            epilog=f'Example: shapeforge {command} "oak writing desk" --provider llamacpp '
                   "--base-url http://127.0.0.1:8080/v1 --model qwen3.5-4b -o out/desk",
        )
        if command == "assembly-compose":
            p.add_argument(
                "prompt", nargs="?",
                help="Text description of the object (optional with --resume/--list-revisions)",
            )
        else:
            p.add_argument("prompt", help="Text description of the object")
        p.add_argument("-o", "--output", help="Output directory (default: out/assembly/<timestamp>)")
        p.add_argument("--provider", choices=["local", "ollama", "openai", "llamacpp", "gemini"],
                       default="llamacpp", help="LLM provider (default: llamacpp)")
        p.add_argument("--model", help="LLM model name (default: qwen2.5-coder:7b)")
        p.add_argument("--base-url", help="Custom API base URL for --provider")
        p.add_argument("--api-key", help="API key for cloud providers")
        p.add_argument("--seed", type=_assembly_seed, default=None,
                       help=f"llama.cpp decoding seed (CLI > env > saved > {ASSEMBLY_COMPLETION_OPTIONS['seed']})")
        blender = p.add_mutually_exclusive_group()
        blender.add_argument("--blender", help="Blender executable for preview exports (default: autodetect)")
        blender.add_argument("--no-blender", action="store_true", help="Write JSON only, without preview exports")
        if command == "assembly-compose":
            p.add_argument("--brief", type=Path, metavar="JSON", help="User design inputs shared with the planner")
            p.add_argument("--quality", choices=("preview", "standard", "high"), default=None,
                           help="Quality profile (precedence: CLI > env > saved > preview)")
            p.add_argument(
                "--stop-after", choices=("blockout", "primary", "secondary", "micro"), default=None,
                help="Stop cleanly after the chosen pass and write a resumable checkpoint (exit code 4)",
            )
            p.add_argument("--resume", metavar="PATH", help="Resume from an attempt dir, report, scene, or checkpoint")
            p.add_argument("--max-seconds", type=float, default=None, help="Wall-clock time limit in seconds")
            p.add_argument("--max-triangles", type=int, default=None, help="Maximum total triangle budget")
            p.add_argument("--max-map-size", type=int, default=None, help="Maximum texture map side in pixels")
            p.add_argument("--max-texels", type=int, default=None, help="Maximum total baked texel budget")
            p.add_argument(
                "--dry-run", action="store_true",
                help="Show upcoming nodes, cache hits, cost range & missing resources",
            )
            p.add_argument("--list-revisions", action="store_true", help="List revisions and stable part/instance IDs")
            p.add_argument(
                "--target", action="append", metavar="ID",
                help="Target stable part or instance ID (repeatable)",
            )
            p.add_argument(
                "--edit-scope",
                choices=("all-copies", "this-instance", "preserve-shape", "material-only"),
                default=None,
                help="Edit scope: all-copies, this-instance, preserve-shape, or material-only",
            )
            p.add_argument("--set", dest="set_values", action="append", metavar="KEY=VAL",
                           help="Parameter edit (e.g. width=0.8, size_m=0.8,0.4,0.05, base_color=#2b4c7e)")
            p.add_argument("--no-html-report", action="store_true", help="Skip generating user_report.html")
            p.add_argument(
                "--progress-jsonl", type=Path, default=None,
                help="Append structured JSONL progress events for external UI/monitor consumers",
            )
            p.add_argument("--json", action="store_true", help="Emit JSON for --dry-run or --list-revisions")
            p.add_argument(
                "--visual-review", action="store_true",
                help="Review renders of the generated meshes with a vision-capable model before composition",
            )
            p.add_argument(
                "--requirements", metavar="JSON", help="Check a versioned requirements file against the scene",
            )
            p.add_argument(
                "--strict-acceptance", action="store_true",
                help="Require a valid requirements file, completed export and passing independent checks",
            )
            replay = p.add_mutually_exclusive_group()
            replay.add_argument("--replay", metavar="JSON", help="Replay matching recorded replies without a provider")
            replay.add_argument("--record-replay", action="store_true",
                                help="Save reply content in the private attempt")
            p.set_defaults(measure_assembly=True)
        p.set_defaults(func=handler)
    p = sub.add_parser(
        "assembly-rebuild",
        help="Rebuild a composed assembly scene without an LLM",
        description="Load assembly_scene.json and export .blend, baked .glb and a preview with no model calls.",
        epilog="Example: shapeforge assembly-rebuild out/desk/assembly_scene.json -o out/desk/rebuilt",
    )
    p.add_argument("scene", nargs="?", help="Path to assembly_scene.json or assembly_scene.sfsc")
    p.add_argument("-o", "--output", help="Output directory (default: out/assembly/<timestamp>)")
    p.add_argument("--blender", help="Blender executable (default: autodetect)")
    p.add_argument("--quality", choices=("preview", "standard", "high"), default=None,
                   help="Override quality profile for offline rebuild")
    p.add_argument("--max-seconds", type=float, default=None, help="Wall-clock time limit in seconds")
    p.add_argument("--max-triangles", type=int, default=None, help="Maximum triangle cap")
    p.add_argument("--max-map-size", type=int, default=None, help="Maximum texture map side in pixels")
    p.add_argument("--max-texels", type=int, default=None, help="Maximum total baked texel cap")
    p.add_argument(
        "--dry-run", action="store_true",
        help="Preview rebuild nodes, cache hits & edit impact without running",
    )
    p.add_argument("--list-revisions", action="store_true", help="List revisions under the given path")
    p.add_argument("--target", action="append", metavar="ID", help="Target stable part or instance ID for local edit")
    p.add_argument(
        "--edit-scope",
        choices=("all-copies", "this-instance", "preserve-shape", "material-only"),
        default=None,
        help="Edit scope: all-copies, this-instance, preserve-shape, or material-only",
    )
    p.add_argument("--set", dest="set_values", action="append", metavar="KEY=VAL",
                   help="Local edit assignment (e.g. height=0.8, base_color=#2b4c7e, roughness=0.3)")
    p.add_argument("--no-html-report", action="store_true", help="Skip generating user_report.html")
    p.add_argument("--json", action="store_true", help="Emit JSON for --dry-run or --list-revisions")
    p.add_argument(
        "--mode",
        choices=("auto", "snapshot", "recipe"),
        default="auto",
        help="Replay frozen snapshot arrays (snapshot) or recompute from recipe with executor check (recipe)",
    )
    p.add_argument(
        "--allow-executor-mismatch",
        action="store_true",
        help="Allow recipe recomputation when recorded executor versions differ",
    )
    p.add_argument(
        "--verify-round-trip",
        action="store_true",
        help="Open exported BLEND and re-import GLB in clean relocated Blender processes to verify fidelity",
    )
    p.set_defaults(func=cmd_assembly_rebuild)
    p = sub.add_parser("asset", help="Manage the asset catalog")
    asset_sub = p.add_subparsers(dest="asset_command", required=True)

    ap = asset_sub.add_parser("scan", help="Index a mesh directory into the catalog")
    ap.add_argument("directory", nargs="?",
                    help="Directory with GLB/GLTF/OBJ/FBX/STL files (default: SHAPEFORGE_ASSET_LIBRARY)")
    ap.add_argument("--catalog", help="Catalog JSON path (default: SHAPEFORGE_ASSET_CATALOG)")
    ap.add_argument("--no-recursive", action="store_true", help="Only scan the top directory")
    ap.set_defaults(func=cmd_asset_scan)

    lp = asset_sub.add_parser("list", help="List catalog assets")
    lp.add_argument("--catalog", help="Catalog JSON path (default: SHAPEFORGE_ASSET_CATALOG)")
    lp.add_argument("--category", help="Only show this category")
    lp.add_argument("--style", help="Only show this style")
    lp.add_argument("--json", action="store_true", help="Print full asset records as JSON")
    lp.set_defaults(func=cmd_asset_list)

    ip = asset_sub.add_parser("info", help="Show one catalog asset")
    ip.add_argument("asset_id", help="Asset id")
    ip.add_argument("--catalog", help="Catalog JSON path (default: SHAPEFORGE_ASSET_CATALOG)")
    ip.add_argument("--json", action="store_true", help="Print the full asset record as JSON")
    ip.set_defaults(func=cmd_asset_info)

    sp = asset_sub.add_parser("search", help="Search catalog assets")
    sp.add_argument("query", help="Search query")
    sp.add_argument("--catalog", help="Catalog JSON path (default: SHAPEFORGE_ASSET_CATALOG)")
    sp.add_argument("--category", help="Only search this category")
    sp.add_argument("--style", help="Only search this style")
    sp.add_argument("--limit", type=int, default=10, help="Maximum results (default: 10)")
    sp.add_argument("--json", action="store_true", help="Print results with scores as JSON")
    sp.set_defaults(func=cmd_asset_search)

    tp = sub.add_parser("texture", help="Manage the local PBR texture library (F23)")
    tex_sub = tp.add_subparsers(dest="texture_command", required=True)

    t_scan = tex_sub.add_parser("scan", help="Scan a directory of PBR texture sets into the index")
    t_scan.add_argument("directory", nargs="?", help="Texture root directory")
    t_scan.add_argument("--catalog", help="Texture index JSON path")
    t_scan.add_argument("--provider", default="local", choices=["local", "polyhaven", "ambientcg"])
    t_scan.add_argument("--json", action="store_true")
    t_scan.set_defaults(func=cmd_texture_scan)

    t_imp = tex_sub.add_parser("import", help="Import one local texture set directory")
    t_imp.add_argument("directory", help="Directory containing image maps")
    t_imp.add_argument("--id", help="Explicit texture set ID")
    t_imp.add_argument("--catalog", help="Texture index JSON path")
    t_imp.add_argument("--provider", default="local", choices=["local", "polyhaven", "ambientcg"])
    t_imp.add_argument("--license", help="SPDX license identifier (e.g. CC0-1.0)")
    t_imp.add_argument("--author", help="Author or attribution string")
    t_imp.add_argument("--tile", nargs=2, type=float, metavar=("W", "H"), help="Physical tile size in meters")
    t_imp.add_argument("--json", action="store_true")
    t_imp.set_defaults(func=cmd_texture_import)

    t_list = tex_sub.add_parser("list", help="List indexed PBR texture sets")
    t_list.add_argument("--catalog", help="Texture index JSON path")
    t_list.add_argument("--category", help="Filter by category")
    t_list.add_argument("--tone", help="Filter by tone")
    t_list.add_argument("--license", help="Filter by SPDX license")
    t_list.add_argument("--json", action="store_true")
    t_list.set_defaults(func=cmd_texture_list)

    t_info = tex_sub.add_parser("info", help="Show metadata and provenance for one texture set")
    t_info.add_argument("set_id", help="Texture set ID")
    t_info.add_argument("--catalog", help="Texture index JSON path")
    t_info.add_argument("--verify", action="store_true", help="Verify SHA-256 hashes of every map on disk")
    t_info.add_argument("--json", action="store_true")
    t_info.set_defaults(func=cmd_texture_info)

    t_search = tex_sub.add_parser("search", help="Search indexed PBR texture sets (zero-match returns empty)")
    t_search.add_argument("query", nargs="?", default="", help="Free-text RU/EN search query")
    t_search.add_argument("--catalog", help="Texture index JSON path")
    t_search.add_argument("--category", help="Filter by category")
    t_search.add_argument("--tone", help="Filter by tone")
    t_search.add_argument("--direction", help="Filter by texture direction")
    t_search.add_argument("--min-res", type=int, help="Minimum resolution in pixels")
    t_search.add_argument("--license", help="Filter by SPDX license")
    t_search.add_argument("--limit", type=int, default=10)
    t_search.add_argument("--json", action="store_true")
    t_search.set_defaults(func=cmd_texture_search)

    t_bundle = tex_sub.add_parser("bundle", help="Package permitted texture sets into a portable offline bundle")
    t_bundle.add_argument("output_dir", help="Destination bundle directory")
    t_bundle.add_argument("set_ids", nargs="+", help="Texture set IDs to include")
    t_bundle.add_argument("--catalog", help="Texture index JSON path")
    t_bundle.add_argument("--resolution", type=int, help="Optional max side resolution for packaged maps")
    t_bundle.add_argument("--json", action="store_true")
    t_bundle.set_defaults(func=cmd_texture_bundle)

    t_dl = tex_sub.add_parser("download", help="Explicitly download a Poly Haven or ambientCG texture set")
    t_dl.add_argument("provider", choices=["polyhaven", "ambientcg"])
    t_dl.add_argument("asset_id", help="Upstream asset ID (e.g. oak_veneer_01, Wood049)")
    t_dl.add_argument("dest_dir", help="Local destination directory")
    t_dl.add_argument("--resolution", default="1k", help="Target resolution (e.g. 1k, 2k, 4k)")
    t_dl.add_argument("--catalog", help="Optionally add downloaded set to this index JSON")
    t_dl.add_argument("--json", action="store_true")
    t_dl.set_defaults(func=cmd_texture_download)

    p = sub.add_parser(
        "reconstruct",
        help="Reconstruct a 3D model from photos",
        description="Run preprocessing, gatekeeping, vision decomposition, deterministic build, "
                    "and an optional visual critic through the Orchestrator.",
        epilog="Example: shapeforge reconstruct chair.jpg --prompt \"wooden chair\" -o out/chair",
    )
    p.add_argument("images", nargs="+", help="Input photo paths")
    p.add_argument("-o", "--output", help="Output directory (default: out/reconstruct/<timestamp>)")
    p.add_argument("--prompt", help="Object description hint")
    p.add_argument("--reference-dimension", type=float,
                   help="Known physical dimension in meters for scale resolution")
    p.add_argument("--reference-axis", choices=["width", "depth", "height"], default="height",
                   help="Axis described by --reference-dimension (default: height)")
    p.add_argument("--enable-critic", action="store_true",
                   help="Run the visual critic after the build")
    p.add_argument("--provider", help="Vision provider: local, ollama, openai, gemini")
    p.add_argument("--vision-model", help="VLM model identifier")
    p.add_argument("--api-key", help="API key for cloud providers")
    p.add_argument("--base-url", help="Custom API base URL for --provider")
    p.add_argument("--blender", help="Blender executable (default: autodetect)")
    p.set_defaults(func=cmd_reconstruct)

    p = sub.add_parser("detail", help="Post-process .blend with Geometry Nodes detail modifiers")
    p.add_argument("blend", help="Input .blend file")
    p.add_argument("-o", "--output", help="Output .blend file (default: overwrite input)")
    p.add_argument("--level", choices=["none", "low", "medium", "high"], default="medium",
                   help="Detail level: none=none, low=bark, medium=bark+leaves+grass, high=all")
    p.add_argument("--bark-scale", type=float, default=50.0, help="Bark noise scale")
    p.add_argument("--bark-detail", type=float, default=8.0, help="Bark noise detail")
    p.add_argument("--bark-strength", type=float, default=0.02, help="Bark displacement strength (meters)")
    p.add_argument("--leaf-density", type=float, default=20.0, help="Leaf instances per area unit")
    p.add_argument("--leaf-scale", type=float, default=1.0, help="Leaf scale multiplier")
    p.add_argument("--grass-density", type=float, default=5000.0, help="Grass blades per area unit")
    p.add_argument("--grass-length", type=float, default=0.15, help="Grass blade length (meters)")
    p.set_defaults(func=cmd_detail)

    p = sub.add_parser("open", help="Open Blender with the scene built and the ShapeForge UI loaded")
    p.add_argument("scene", nargs="?", help="Scene file to open (optional)")
    p.set_defaults(func=cmd_open)

    sub.add_parser(
        "install-addon", help="Install the ShapeForge add-on into Blender"
    ).set_defaults(func=cmd_install_addon)

    p = sub.add_parser(
        "ui",
        help="Start the optional local browser UI for Text -> 3D assembly",
        description="Serve the local ShapeForge Web UI on loopback (127.0.0.1) and spawn the LLM on demand per job.",
    )
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1; loopback only)")
    p.add_argument("--port", type=int, default=7860, help="Bind port (default: 7860)")
    p.add_argument(
        "--allow-remote", action="store_true",
        help="Explicitly allow binding to a non-loopback network interface",
    )
    p.add_argument("-o", "--output-dir", default="out/ui", help="Directory for UI job outputs (default: out/ui)")
    p.add_argument("--open", action="store_true", help="Open the UI in your default web browser on start")
    p.add_argument("--llm-executable", default="llm", help="Local on-demand LLM launcher executable (default: llm)")
    p.add_argument(
        "--think-budget", default=None,
        help="Override LLAMA_ARG_THINK_BUDGET for on-demand local LLM runs",
    )
    p.add_argument("--visual-review", action="store_true", help="Enable visual layout review during assembly-compose")
    p.add_argument("--no-blender", action="store_true", help="Run assembly-compose without Blender export")
    p.add_argument(
        "--provider", choices=["local", "ollama", "openai", "llamacpp", "gemini"], default=None,
        help="Use an external LLM endpoint instead of the default on-demand local llm launcher",
    )
    p.add_argument("--base-url", default=None, help="External LLM API base URL (implies external mode)")
    p.add_argument("--model", default=None, help="External LLM model identifier (implies external mode)")
    p.add_argument("--api-key", default=None, help="API key for external LLM provider")
    p.set_defaults(func=cmd_ui)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
