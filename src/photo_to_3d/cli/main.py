"""Main command line interface (CLI) for Photo-to-3D Studio."""

import argparse
import json
import sys
import webbrowser
from collections.abc import Sequence
from pathlib import Path

from photo_to_3d.cli.doctor import EnvironmentDoctor
from photo_to_3d.cli.terminal import TerminalUI
from photo_to_3d.config import (
    CODER_MODEL_DEPRECATION,
    AppConfig,
)
from photo_to_3d.models.common import PipelineStatus, RenderEngine, ViewType
from photo_to_3d.models.input import ImageInput, PipelineInput, RenderSettings
from photo_to_3d.pipeline.agent_pipeline import AgentReconstructionPipeline
from photo_to_3d.report.html_report import HtmlReportGenerator, format_metric


def create_parser() -> argparse.ArgumentParser:
    """Configures the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="photo-to-3d",
        description="AI Photo-to-3D Studio: Reconstruct parametric 3D models from casual photographs.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True, help="Sub-commands")

    # 1. BUILD COMMAND
    build_parser = subparsers.add_parser(
        "build",
        help="Reconstruct a 3D model from one or more casual photos.",
    )
    build_parser.add_argument(
        "images",
        nargs="+",
        type=Path,
        help="Input photos; optionally label views as path:view (e.g. front.jpg:front).",
    )
    build_parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="Custom destination directory for session artifacts (default: out/sessions/<session_id>).",
    )
    build_parser.add_argument(
        "-p",
        "--prompt",
        type=str,
        default=None,
        help="Optional descriptive hint for the object (e.g. 'wooden coffee table').",
    )
    build_parser.add_argument(
        "--reference-dimension",
        type=float,
        default=None,
        help="Known physical dimension in meters for metric scale resolution.",
    )
    build_parser.add_argument(
        "--reference-axis",
        choices=["width", "depth", "height"],
        default="height",
        help="Axis described by --reference-dimension (default: height).",
    )
    build_parser.add_argument(
        "--engine",
        type=str,
        choices=["WORKBENCH", "EEVEE", "CYCLES"],
        default="WORKBENCH",
        help="Blender rendering engine for preview capture (default: WORKBENCH).",
    )
    build_parser.add_argument(
        "--provider",
        type=str,
        default=None,
        help="AI model provider: 'local', 'ollama', 'openai', 'gemini' (default: local).",
    )
    build_parser.add_argument(
        "--vision-model",
        type=str,
        default=None,
        help="VLM model identifier (default: qwen2-vl:7b).",
    )
    build_parser.add_argument(
        "--coder-model",
        type=str,
        default=None,
        help="Deprecated and ignored; scene scripts come from the deterministic compiler.",
    )
    build_parser.add_argument(
        "--enable-critic",
        action="store_true",
        default=False,
        help="Enable Visual Critic inspection and iterative refinement cycle.",
    )
    build_parser.add_argument(
        "--no-report",
        action="store_true",
        default=False,
        help="Skip generation of the interactive HTML summary report.",
    )
    build_parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Output structured JSON summary instead of formatted terminal UI.",
    )

    # 2. INSPECT COMMAND
    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Inspect a previously generated 3D modeling session.",
    )
    inspect_parser.add_argument(
        "session",
        type=Path,
        help="Path to session directory or session_manifest.json file.",
    )
    inspect_parser.add_argument(
        "--open",
        action="store_true",
        default=False,
        help="Open the HTML inspection report in the system default web browser.",
    )
    inspect_parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Print session manifest as JSON to stdout.",
    )

    # 3. DOCTOR COMMAND
    doctor_parser = subparsers.add_parser(
        "doctor",
        help="Diagnose system environment, Blender availability, and AI models.",
    )
    doctor_parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Output diagnostics result as JSON.",
    )

    return parser


def parse_image_spec(spec: str) -> tuple[Path, ViewType, str | None]:
    """Split an optional ':view' suffix off an image argument.

    Paths legitimately contain colons (Windows drive letters, colons in directory
    names), so the suffix is only treated as a view when it names a known ViewType.
    A suffix that looks like a mistyped view is reported rather than silently
    folded back into the path.

    Returns the path, the resolved view hint, and an error message when the spec
    is malformed.
    """
    path_text, separator, view_text = spec.rpartition(":")
    if separator and path_text:
        try:
            return Path(path_text), ViewType(view_text.lower()), None
        except ValueError:
            prefix_is_file = Path(path_text).expanduser().is_file()
            whole_is_file = Path(spec).expanduser().is_file()
            if prefix_is_file and not whole_is_file:
                valid = ", ".join(view.value for view in ViewType)
                return (
                    Path(spec),
                    ViewType.UNKNOWN,
                    f"Unknown view '{view_text}' in '{spec}'. Valid views: {valid}.",
                )

    return Path(spec), ViewType.UNKNOWN, None


def handle_build(args: argparse.Namespace) -> int:
    """Executes the 3D reconstruction pipeline on the provided images."""
    ui = TerminalUI()
    if not args.json:
        ui.header("AI Photo-to-3D Studio — Reconstruction Pipeline")

    # Validate image paths exist
    valid_images: list[ImageInput] = []
    for image_spec in args.images:
        raw_path, raw_view, spec_error = parse_image_spec(str(image_spec))
        if spec_error:
            if args.json:
                print(json.dumps({"error": spec_error}))
            else:
                print(ui.red(f"Error: {spec_error}"))
            return 1
        path = raw_path.expanduser().resolve()
        if not path.is_file():
            if args.json:
                print(json.dumps({"error": f"Image file not found: {path}"}))
            else:
                print(ui.red(f"Error: Input photo does not exist: {path}"))
            return 1
        valid_images.append(ImageInput(path=path, view_hint=raw_view))

    # Resolve AppConfig
    config = AppConfig.from_env()
    if args.provider:
        config.models.provider = args.provider
    if args.vision_model:
        config.models.vision_model = args.vision_model
    warnings_emitted: list[str] = []
    if args.coder_model:
        config.models.coder_model = args.coder_model
        warnings_emitted.append(CODER_MODEL_DEPRECATION)
        if not args.json:
            print(ui.yellow(f"Warning: --coder-model is ignored. {CODER_MODEL_DEPRECATION}"))

    try:
        config.models.resolve_vision_model()
    except ValueError as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}))
        else:
            print(ui.red(f"Error: {exc}"))
        return 1

    engine_enum = RenderEngine.WORKBENCH
    if args.engine == "EEVEE":
        engine_enum = RenderEngine.EEVEE
    elif args.engine == "CYCLES":
        engine_enum = RenderEngine.CYCLES

    pipeline_input = PipelineInput(
        images=valid_images,
        object_prompt=args.prompt,
        reference_dimension_m=args.reference_dimension,
        reference_axis=args.reference_axis,
        output_dir=args.output_dir.resolve() if args.output_dir else None,
        render_settings=RenderSettings(engine=engine_enum),
    )

    pipeline = AgentReconstructionPipeline(
        config=config,
        enable_critic=args.enable_critic,
    )

    if not args.json:
        print(f"Input Photos:   {len(valid_images)} file(s)")
        if args.prompt:
            print(f"Object Hint:    {args.prompt}")
        print(f"AI Provider:    {config.models.provider}")
        print(f"Visual Critic:  {'Enabled' if args.enable_critic else 'Disabled'}")
        print("")

    output = pipeline.run_sync(pipeline_input)

    # Generate HTML report if not disabled
    report_path_str: str | None = None
    if not args.no_report:
        session_dir = output.manifest_path.parent if output.manifest_path else (
            args.output_dir or (config.storage.base_dir / output.session_id)
        )
        if session_dir.is_dir():
            try:
                rep_file = HtmlReportGenerator.generate(session_dir)
                report_path_str = str(rep_file.resolve())
            except Exception as exc:
                if not args.json:
                    print(ui.yellow(f"Warning: HTML report generation failed: {exc}"))

    if args.json:
        payload = output.model_dump(mode="json")
        if report_path_str:
            payload["report_path"] = report_path_str
        if warnings_emitted:
            payload["warnings"] = warnings_emitted
        print(json.dumps(payload, indent=2))
    else:
        ui.print_result_summary(output, report_path=report_path_str)

    if output.status == PipelineStatus.SUCCESS:
        return 0
    elif output.status in (PipelineStatus.REJECTED, PipelineStatus.CANCELLED):
        return 2
    else:
        return 1


def handle_inspect(args: argparse.Namespace) -> int:
    """Inspects a session directory, outputs manifest, and optionally opens report."""
    ui = TerminalUI()
    target_path: Path = args.session.resolve()

    if target_path.is_file() and target_path.name == "session_manifest.json":
        session_dir = target_path.parent
        manifest_file = target_path
    elif target_path.is_dir():
        session_dir = target_path
        manifest_file = target_path / "session_manifest.json"
    else:
        print(ui.red(f"Error: Invalid session path: {target_path}"))
        return 1

    if not manifest_file.is_file():
        print(ui.red(f"Error: session_manifest.json not found in {session_dir}"))
        return 1

    try:
        manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(ui.red(f"Error: Cannot read session manifest '{manifest_file}': {exc}"))
        return 1
    if not isinstance(manifest_data, dict):
        print(ui.red(f"Error: Session manifest '{manifest_file}' is not a JSON object."))
        return 1

    if args.json:
        print(json.dumps(manifest_data, indent=2))
        return 0

    # Ensure HTML report exists or regenerate it
    report_file = session_dir / "report.html"
    if not report_file.is_file():
        try:
            report_file = HtmlReportGenerator.generate(session_dir)
        except Exception as exc:
            print(ui.yellow(f"Warning: Could not generate HTML report: {exc}"))

    ui.header(f"Session Inspection: {session_dir.name}")
    status = str(manifest_data.get("status") or "unknown").upper()
    exec_time = manifest_data.get("execution_time_seconds")

    print(f"Status:       {status}")
    print(f"Duration:     {format_metric(exec_time)}s")
    if manifest_data.get("error_message"):
        print(f"Message:      {ui.red(manifest_data['error_message'])}")

    artifacts = manifest_data.get("artifacts", {})
    if artifacts.get("model_glb"):
        print(f"Model GLB:    {artifacts['model_glb']}")
    if artifacts.get("scene_blend"):
        print(f"Blend:        {artifacts['scene_blend']}")
    if report_file.is_file():
        print(f"HTML Report:  {ui.cyan(str(report_file.resolve()))}")

    if args.open:
        if report_file.is_file():
            print(f"\nOpening {report_file.name} in browser...")
            webbrowser.open(report_file.as_uri())
        else:
            print(ui.red("Error: Cannot open report, report.html not found."))
            return 1

    return 0


def handle_doctor(args: argparse.Namespace) -> int:
    """Runs environment diagnostics."""
    report = EnvironmentDoctor.run_diagnostics()

    if args.json:
        print(report.model_dump_json(indent=2))
    else:
        print(EnvironmentDoctor.format_terminal(report))

    return 0 if report.all_passed else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Top-level CLI execution entry point."""
    parser = create_parser()
    args = parser.parse_args(argv)

    if args.command == "build":
        return handle_build(args)
    elif args.command == "inspect":
        return handle_inspect(args)
    elif args.command == "doctor":
        return handle_doctor(args)

    return 0


if __name__ == "__main__":
    sys.exit(main())
