"""``shapeforge`` command line tool. Runs with any Python; launches Blender when needed."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import textwrap
from dataclasses import MISSING
from pathlib import Path

from .core import REGISTRY, StructureError
from .scene import Scene
from .units import format_length

PACKAGE_DIR = Path(__file__).resolve().parent
ENTRY = PACKAGE_DIR / "blender" / "entry.py"
MAC_BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")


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
    import asyncio
    from .gateway.factory import ModelGatewayFactory
    from .text_to_scene_prompts import build_messages, load_few_shot_examples
    from .scene import Scene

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
        scene = Scene.load(temp_path)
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="shapeforge", description="Build Blender scenes from measurements.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("types", help="List available structure types").set_defaults(func=cmd_types)

    p = sub.add_parser("describe", help="Show the parameters of a structure type")
    p.add_argument("type")
    p.add_argument("--toml", action="store_true", help="Print a ready-to-edit TOML snippet")
    p.set_defaults(func=cmd_describe)

    p = sub.add_parser("check", help="Validate a scene file and print derived measurements")
    p.add_argument("scene")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("build", help="Build a scene in Blender (headless)")
    p.add_argument("scene")
    p.add_argument("-o", "--output", help="Output .blend (default: next to the scene file)")
    p.add_argument("--glb", help="Also export a .glb")
    p.add_argument("--render", help="Also render a .png")
    p.add_argument("--resolution", default="1600x1000")
    p.add_argument("--samples", type=int, default=256)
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
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--examples-dir", help="Directory with few-shot examples (.toml + .txt pairs)")
    p.add_argument("--build", action="store_true", help="Also build and render the generated scene")
    p.add_argument("--render", help="Render output path (requires --build)")
    p.add_argument("--glb", help="GLB output path (requires --build)")
    p.add_argument("--blend", help="Blend output path (requires --build)")
    p.add_argument("--resolution", default="1600x1000")
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--engine", choices=["CYCLES", "EEVEE", "WORKBENCH"], default="CYCLES")
    p.add_argument("--hdri", help="HDRI path for rendering (requires --build)")
    p.add_argument("--no-denoiser", action="store_true")
    p.set_defaults(func=cmd_generate)
    p = sub.add_parser("detail", help="Post-process .blend with Geometry Nodes detail modifiers")
    p.add_argument("blend", help="Input .blend file")
    p.add_argument("-o", "--output", help="Output .blend file (default: overwrite input)")
    p.add_argument("--level", choices=["none", "low", "medium", "high"], default="medium",
                   help="Detail level: none=none, low=bark, medium=bark+leaves+grass, high=all")
    p.add_argument("--bark-scale", type=float, default=50.0)
    p.add_argument("--bark-detail", type=float, default=8.0)
    p.add_argument("--bark-strength", type=float, default=0.02)
    p.add_argument("--leaf-density", type=float, default=20.0)
    p.add_argument("--leaf-scale", type=float, default=1.0)
    p.add_argument("--grass-density", type=float, default=5000.0)
    p.add_argument("--grass-length", type=float, default=0.15)
    p.set_defaults(func=cmd_detail)

    p = sub.add_parser("open", help="Open Blender with the scene built and the ShapeForge UI loaded")
    p.add_argument("scene", nargs="?")
    p.set_defaults(func=cmd_open)

    sub.add_parser(
        "install-addon", help="Install the ShapeForge add-on into Blender"
    ).set_defaults(func=cmd_install_addon)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
