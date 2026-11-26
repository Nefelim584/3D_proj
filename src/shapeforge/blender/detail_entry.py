"""Script executed by Blender for detail pipeline: ``blender --python detail_entry.py -- BLEND [options]``."""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import bpy  # noqa: E402

from shapeforge.detail.pipeline import detail_pipeline, DetailLevel  # noqa: E402


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="shapeforge-detail (inside Blender)")
    parser.add_argument("blend", help="Input .blend file")
    parser.add_argument("--output", help="Output .blend file (default: overwrite input)")
    parser.add_argument("--level", choices=["none", "low", "medium", "high"], default="medium")
    parser.add_argument("--bark-scale", type=float, default=50.0)
    parser.add_argument("--bark-detail", type=float, default=8.0)
    parser.add_argument("--bark-strength", type=float, default=0.02)
    parser.add_argument("--leaf-density", type=float, default=20.0)
    parser.add_argument("--leaf-scale", type=float, default=1.0)
    parser.add_argument("--grass-density", type=float, default=5000.0)
    parser.add_argument("--grass-length", type=float, default=0.15)
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    
    input_path = Path(args.blend)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}", file=sys.stderr)
        return 1
    
    output_path = Path(args.output) if args.output else input_path
    
    level = DetailLevel(args.level)
    
    try:
        result_path = detail_pipeline(
            blend_path=input_path,
            output_path=output_path,
            level=level,
            bark_scale=args.bark_scale,
            bark_detail=args.bark_detail,
            bark_strength=args.bark_strength,
            leaf_density=args.leaf_density,
            leaf_scale=args.leaf_scale,
            grass_density=args.grass_density,
            grass_length=args.grass_length,
        )
        print(f"Detail applied: {result_path}")
        return 0
    except Exception as e:
        traceback.print_exc()
        print(f"Error applying detail: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    try:
        code = main(argv)
    except Exception:
        traceback.print_exc()
        code = 1
    sys.exit(code)