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
    forwarded = [args.scene, "--resolution", args.resolution, "--samples", str(args.samples)]
    for flag, value in (("--blend", blend), ("--glb", args.glb), ("--render", args.render)):
        if value:
            Path(value).parent.mkdir(parents=True, exist_ok=True)
            forwarded += [flag, value]
    return _run_blender(forwarded, background=True)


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
    p.add_argument("--samples", type=int, default=32)
    p.set_defaults(func=cmd_build)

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
