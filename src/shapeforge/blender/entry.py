"""Script executed by Blender: ``blender --python entry.py -- SCENE [options]``.

The ``shapeforge`` command line tool launches this; it can also be used directly.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import bpy  # noqa: E402

from shapeforge.blender import addon  # noqa: E402
from shapeforge.blender.builder import Builder, setup_scene  # noqa: E402
from shapeforge.core import StructureError  # noqa: E402
from shapeforge.scene import Scene  # noqa: E402


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="shapeforge (inside Blender)")
    parser.add_argument("scene", nargs="?", help="Scene file (.toml, .json or .py)")
    parser.add_argument("--blend", help="Save the result as a .blend file")
    parser.add_argument("--glb", help="Export the result as glTF binary (.glb)")
    parser.add_argument("--render", help="Render a still image (.png)")
    parser.add_argument("--resolution", default="1600x1000")
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--engine", choices=["CYCLES", "EEVEE", "WORKBENCH"], default="CYCLES",
                        help="Render engine (default: CYCLES)")
    parser.add_argument("--hdri", help="Path to HDRI/EXR environment map for world lighting")
    parser.add_argument("--no-denoiser", action="store_true", help="Disable denoiser (Cycles only)")
    parser.add_argument("--ui", action="store_true", help="Register the ShapeForge add-on UI")
    return parser.parse_args(argv)


def clear_scene() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for datablocks in (bpy.data.meshes, bpy.data.materials, bpy.data.cameras, bpy.data.lights):
        for block in list(datablocks):
            if block.users == 0:
                datablocks.remove(block)


def render(path: str, resolution: str, samples: int, engine: str = "CYCLES",
           hdri: str | None = None, no_denoiser: bool = False) -> None:
    scene = bpy.context.scene

    # --- Engine selection ---
    engines = {e.identifier for e in scene.render.bl_rna.properties["engine"].enum_items}
    target_engine = engine if engine in engines else ("CYCLES" if "CYCLES" in engines else next(iter(engines)))
    scene.render.engine = target_engine

    # --- HDRI World setup ---
    if hdri and Path(hdri).is_file():
        world = bpy.data.worlds.new("ShapeForge_World")
        # world.use_nodes deprecated in Blender 6.0+ (worlds always use nodes)
        # Don't set it to avoid deprecation warning
        nodes = world.node_tree.nodes
        links = world.node_tree.links
        nodes.clear()
        tex_coord = nodes.new(type="ShaderNodeTexCoord")
        mapping = nodes.new(type="ShaderNodeMapping")
        env_tex = nodes.new(type="ShaderNodeTexEnvironment")
        env_tex.image = bpy.data.images.load(hdri)
        env_tex.projection = "EQUIRECTANGULAR"
        background = nodes.new(type="ShaderNodeBackground")
        output = nodes.new(type="ShaderNodeOutputWorld")
        links.new(tex_coord.outputs["Generated"], mapping.inputs["Vector"])
        links.new(mapping.outputs["Vector"], env_tex.inputs["Vector"])
        links.new(env_tex.outputs["Color"], background.inputs["Color"])
        links.new(background.outputs["Background"], output.inputs["Surface"])
        scene.world = world

    # --- Cycles specific settings ---
    if target_engine == "CYCLES":
        scene.cycles.samples = samples
        if not no_denoiser and hasattr(scene.cycles, "use_denoising"):
            scene.cycles.use_denoising = True
            if hasattr(scene.cycles, "denoiser"):
                scene.cycles.denoiser = "OPENIMAGEDENOISE"
        # Use GPU if available
        if hasattr(bpy.context.preferences.addons.get("cycles"), "preferences"):
            try:
                bpy.context.preferences.addons["cycles"].preferences.compute_device_type = "CUDA"
                bpy.context.preferences.addons["cycles"].preferences.get_devices()
                for d in bpy.context.preferences.addons["cycles"].preferences.devices:
                    d.use = True
                scene.cycles.device = "GPU"
            except Exception:
                pass  # fallback to CPU

    # --- EEVEE specific settings ---
    elif target_engine in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = samples

    # --- Common render settings ---
    width, height = (int(v) for v in resolution.lower().split("x"))
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(Path(path).resolve())
    scene.render.film_transparent = False  # HDRI provides background

    bpy.ops.render.render(write_still=True)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.ui:
        addon.register()
    if not args.scene:
        return 0
    try:
        scene = Scene.load(args.scene)
    except StructureError as exc:
        print(f"ShapeForge error: {exc}", file=sys.stderr)
        return 1

    clear_scene()
    bpy.context.scene.name = scene.name
    collection = bpy.data.collections.new(scene.name)
    bpy.context.scene.collection.children.link(collection)
    builder = Builder(collection)
    for structure in scene.objects:
        builder.add(structure)
    setup_scene(collection, camera=scene.camera, lights=scene.lights, ground=scene.ground)
    count = sum(1 for o in collection.all_objects if o.type == "MESH")
    print(f"ShapeForge: built {len(scene.objects)} structure(s), {count} mesh object(s)")

    if args.blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(args.blend).resolve()), compress=False)
        print(f"ShapeForge: saved {args.blend}")
    if args.glb:
        bpy.ops.export_scene.gltf(filepath=str(Path(args.glb).resolve()), export_format="GLB")
        print(f"ShapeForge: exported {args.glb}")
    if args.render:
        render(args.render, args.resolution, args.samples, args.engine, args.hdri, args.no_denoiser)
        print(f"ShapeForge: rendered {args.render}")
    return 0


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    try:
        code = main(argv)
    except Exception:
        traceback.print_exc()
        code = 1
    if bpy.app.background:
        sys.exit(code)
    elif code:
        print("ShapeForge: build failed, see the error above", file=sys.stderr)
