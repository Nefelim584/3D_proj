"""Cloth simulation inside the Blender daemon.

The solver is Blender's own; this module only builds the lattice, pins, and
colliders from the validated spec, steps the scene, and returns measured vertex
positions. Every acceptance decision lives in :mod:`soft_body`, so a frame is
never called settled here.
"""

from __future__ import annotations

from typing import Any

import bpy


def _lattice(spec: dict[str, Any]) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """The simulation sheet in metres, row major, plus its triangles."""
    x, y, _ = spec["cells"]
    bounds = spec["bounds_m"]
    step_x, step_y = bounds[0] / x, bounds[1] / y
    vertices = [(i * step_x, j * step_y, 0.0) for j in range(y + 1) for i in range(x + 1)]

    def index(i: int, j: int) -> int:
        return j * (x + 1) + i

    faces: list[tuple[int, int, int]] = []
    for j in range(y):
        for i in range(x):
            faces.append((index(i, j), index(i + 1, j), index(i + 1, j + 1)))
            faces.append((index(i, j), index(i + 1, j + 1), index(i, j + 1)))
    return vertices, faces


def _pin_groups(obj: Any, spec: dict[str, Any]) -> list[str]:
    """One vertex group per attachment, named so the report can cite it."""
    names = []
    for index, attachment in enumerate(spec.get("attachments", [])):
        name = f"pin_{index}"
        group = obj.vertex_groups.new(name=name)
        low, high = attachment["vertex_range"]
        size = len(obj.data.vertices)
        if high > size:
            raise ValueError(f"attachment {index} names vertices beyond the {size}-vertex sheet")
        group.add(list(range(low, high)), 1.0, "REPLACE")
        names.append(name)
    return names


def _collider_objects(colliders: list[dict[str, Any]], root: Any, *, friction: float) -> list[Any]:
    made = []
    for collider in colliders:
        mesh = bpy.data.meshes.new(f"collider_{collider['part']}")
        mesh.from_pydata([tuple(p) for p in collider["vertices_m"]], [],
                         [tuple(f) for f in collider["faces"]])
        mesh.update()
        obj = bpy.data.objects.new(f"collider_{collider['part']}", mesh)
        root.objects.link(obj)
        # A mesh has no collision settings until the Collision modifier exists.
        obj.modifiers.new("Collision", "COLLISION")
        settings = obj.collision
        settings.use = True
        # An open sheet has no inside, so a cloth can slip through a zero-thickness
        # surface. Give the obstacle the solver's own clearance as real thickness.
        thickness = float(collider.get("thickness_m", 0.002))
        settings.thickness_outer = thickness
        settings.thickness_inner = thickness
        settings.cloth_friction = float(friction)
        settings.use_culling = False
        made.append(obj)
    return made


def simulate(params: dict[str, Any]) -> dict[str, Any]:
    """Step the cloth and return every frame's vertices, in metres.

    Frames are recorded whether or not they look plausible: convergence and
    penetration are judged by the caller, which holds the acceptance rules.
    """
    spec = params["spec"]
    physics = spec["physics"]
    scene = bpy.context.scene
    frames = int(physics["frames"])
    substeps = int(physics["substeps"])
    scene.render.fps = 24
    scene.frame_start = 1
    scene.frame_end = frames
    scene.use_gravity = True
    scene.gravity = (0.0, 0.0, -float(physics["gravity_m_s2"]))

    vertices, faces = _lattice(spec)
    # Start clear of the support: a cloth that begins inside a collider cannot
    # resolve the overlap and falls straight through.
    lift = max((max(p[2] for p in c["vertices_m"]) for c in params.get("colliders", [])), default=0.0)
    drop = float(spec.get("start_gap_m", 0.01)) + float(spec["thickness_m"])
    z0 = lift + drop
    vertices = [(x, y, z + z0) for x, y, z in vertices]
    mesh = bpy.data.meshes.new("soft_sim")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new("soft_sim", mesh)
    scene.collection.objects.link(obj)

    cloth = obj.modifiers.new("Cloth", "CLOTH")
    settings = cloth.settings
    settings.quality = max(1, min(20, substeps))
    settings.mass = float(physics["mass_kg_m2"])
    settings.tension_stiffness = float(physics["tension"])
    settings.compression_stiffness = float(physics["tension"])
    settings.shear_stiffness = float(physics["tension"]) / 2
    settings.bending_stiffness = float(physics["bending"])
    # Blender 5.3 has no scalar velocity damping; the per-axis damping fields
    # are the correct place for it, applied to both stretch and bend.
    settings.air_damping = float(physics["damping"])
    settings.tension_damping = float(physics["damping"])
    settings.compression_damping = float(physics["damping"])
    settings.shear_damping = float(physics["damping"])
    settings.bending_damping = float(physics["damping"])
    if spec["kind"] == "cushion":
        settings.use_pressure = True
        settings.uniform_pressure_force = float(physics["pressure"])
    cloth.collision_settings.use_self_collision = True
    cloth.collision_settings.use_collision = True
    cloth.collision_settings.distance_min = float(spec["thickness_m"]) / 2
    cloth.collision_settings.friction = float(physics["friction"])

    # Cloth pins through the modifier's own vertex group: an object-space group
    # name. The first attachment is the pinning group, matching one cloth.
    pin_names = _pin_groups(obj, spec)
    if pin_names:
        cloth.vertex_group_mass = pin_names[0]
    colliders = _collider_objects(params.get("colliders", []), scene.collection,
                                  friction=float(params.get("friction", 5.0)))

    scene.frame_set(1)
    recorded: list[list[list[float]]] = []
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for frame in range(1, frames + 1):
        scene.frame_set(frame)
        depsgraph.update()
        evaluated = obj.evaluated_get(depsgraph)
        positions = [tuple(evaluated.matrix_world @ v.co) for v in evaluated.data.vertices]
        recorded.append([[float(c) for c in p] for p in positions])

    for collider in colliders:
        bpy.data.objects.remove(collider, do_unlink=True)
    bpy.data.objects.remove(obj, do_unlink=True)
    return {"frames": recorded, "vertices": len(vertices), "faces": faces,
            "solver": f"blender-{bpy.app.version_string}"}
