"""Compose, render and export an assembly scene without an LLM.

The scene document is the offline ``rebuild`` contract for stage A4: it stores
the validated plan, each design's mesh and material, and the solved instance
transforms. :func:`export_scene` builds exactly that document in Blender, so a
saved scene reproduces the assembled object with no model calls.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .assembly import AssemblyPlan
from .assembly_budget import DIRECT_LIMIT, check_triangle_budget, procedural_limit
from .assembly_glb import GlbError, measure_glb, verify_glb_against_scene
from .assembly_limits import (
    ASSEMBLY_RENDER_ENGINES,
    MAX_ASSEMBLY_COORDINATE_M,
    check_artifact_size,
    check_lighting_budget,
    check_prompt_budget,
    check_render_budget,
)
from .blender.client import BlenderDaemonClient
from .generative import fit_camera
from .instance_geometry import blender_input, triangle_count
from .mesh_spec import fit_solid_to_unit_box, validate_part_anchors, validate_solid_mesh
from .part_materials import parse_part_material
from .part_operations import validate_assembly_operations
from .primary_acceptance import placed_world
from .quality_profile import active_profile, validate_scene_quality

SCENE_SCHEMA_VERSION = 1
ASSEMBLY_BLEND_FILENAME = "assembly.blend"
ASSEMBLY_GLB_FILENAME = "assembly.glb"
ASSEMBLY_RENDER_FILENAME = "assembly_render.png"
ASSEMBLY_MATERIALS_FILENAME = "assembly_materials.json"

DEFAULT_RENDER_SETTINGS: dict[str, Any] = {
    "render": {
        "engine": "CYCLES",
        "resolution_x": 1200,
        "resolution_y": 800,
        "samples": 128,
        "denoise": True,
    },
    "camera": {"direction": [0.65, -0.85, 0.5], "focal_length": 50.0},
    "lighting": {"rig": "THREE_POINT", "params": {}},
}

Vec3 = tuple[float, float, float]

# A recipe is compiled locally, so its cached metres may have passed through the
# v2 container, whose float32 positions are guaranteed within this distance of
# the authored value. A JSON scene never rounds, so it must match exactly.
_RECIPE_FLOAT32_TOLERANCE_M = 1e-6

# A compiled recipe is stored with the arrays it produced. The compiler returns
# exactly these keys; a reader accepts either the full record or a recipe-only
# record that it regenerates offline.
_RECIPE_GEOMETRY_KEYS = frozenset({"method", "recipe", "vertices_m", "faces", "surfaces", "costs"})
_RECIPE_ONLY_GEOMETRY_KEYS = frozenset({"method", "recipe"})
_F21_OPTIONAL_KEYS = frozenset({
    "uvs",
    "bake_uvs",
    "profile_uvs",
    "tangents",
    "normals",
    "seams",
    "uv_metadata",
    "surface_groups",
    "surface_names",
})


class AssemblySceneError(ValueError):
    """A scene document cannot be built or reproduced."""


@dataclass(frozen=True, slots=True)
class ScenePart:
    part_id: str
    geometry: dict[str, Any]
    material: dict[str, Any]
    material_graph: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class SceneInstance:
    id: str
    part: str
    location: Vec3
    rotation: Vec3


@dataclass(frozen=True, slots=True)
class AssemblyScene:
    prompt: str
    plan: AssemblyPlan
    parts: dict[str, ScenePart]
    instances: tuple[SceneInstance, ...]
    bounds_min: Vec3
    bounds_max: Vec3
    size_m: Vec3
    warnings: tuple[str, ...]
    settings: dict[str, Any]
    quality: dict[str, Any] | None = None
    executors: dict[str, Any] | None = None

    def to_document(self) -> dict[str, Any]:
        return {
            "schema_version": SCENE_SCHEMA_VERSION,
            "prompt": self.prompt,
            "plan": self.plan.model_dump(mode="json"),
            "parts": [
                {
                    "part_id": part.part_id,
                    "geometry": dict(part.geometry),
                    "material": dict(part.material),
                    **({"material_graph": dict(part.material_graph)} if part.material_graph is not None else {}),
                }
                for part in (self.parts[part.id] for part in self.plan.parts)
            ],
            "instances": [
                {
                    "id": instance.id,
                    "part": instance.part,
                    "location": list(instance.location),
                    "rotation": list(instance.rotation),
                }
                for instance in self.instances
            ],
            "bounds": {"min": list(self.bounds_min), "max": list(self.bounds_max)},
            "size_m": list(self.size_m),
            "warnings": list(self.warnings),
            "render_settings": self.settings,
            **({"quality": self.quality} if self.quality is not None else {}),
            **({"executors": dict(self.executors)} if self.executors is not None else {}),
        }


def build_scene_document(
    prompt: str,
    plan: dict[str, Any],
    geometries: list[dict[str, Any]],
    materials: list[dict[str, Any]],
    composition: dict[str, Any],
    settings: dict[str, Any] | None = None,
    quality: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the model-independent scene document from pipeline artifacts."""
    geometry_by_part = {artifact["part_id"]: artifact["geometry"] for artifact in geometries}
    material_by_part = {artifact["part_id"]: artifact["material"] for artifact in materials}
    for part in plan["parts"]:
        part_id = part["id"]
        if part_id not in geometry_by_part:
            raise AssemblySceneError(f"composition is missing geometry for part {part_id!r}")
        if part_id not in material_by_part:
            raise AssemblySceneError(f"composition is missing a material for part {part_id!r}")
    rendered_settings = _merge_settings(settings)
    document = {
        "schema_version": SCENE_SCHEMA_VERSION,
        "prompt": prompt,
        "plan": plan,
        "parts": [
            {
                "part_id": part["id"],
                "geometry": geometry_by_part[part["id"]],
                "material": material_by_part[part["id"]],
            }
            for part in plan["parts"]
        ],
        "instances": composition["instances"],
        "bounds": composition["bounds"],
        "size_m": composition["size_m"],
        "warnings": composition["warnings"],
        "render_settings": rendered_settings,
        **({"quality": quality} if quality is not None else {}),
    }
    return parse_scene_document(document, settings).to_document()


def parse_scene_document(
    value: object,
    settings: dict[str, Any] | None = None,
    *,
    dense: bool = False,
    recompute_recipes: bool = True,
) -> AssemblyScene:
    """Validate a saved scene document or a freshly built one.

    ``dense`` marks a v2 container: its meshes were authored by an executor
    rather than emitted in one model reply, so a part is bounded by the
    assembly triangle budget instead of the frozen 128/252 reply cell. The
    total is still enforced by :func:`check_triangle_budget`, so this never
    raises the profile ceiling. A v1 JSON scene keeps the reply cell.

    ``recompute_recipes=False`` is used by F30 snapshot replay: stored verified
    mesh arrays are validated and replayed directly without re-running recipe
    compilers or simulators.
    """
    data = _object(value, "scene")
    allowed = {
        "schema_version", "prompt", "plan", "parts", "instances", "bounds", "size_m",
        "warnings", "render_settings", "quality", "executors",
    }
    unexpected = set(data) - allowed
    if unexpected:
        raise AssemblySceneError(f"scene has unexpected field(s): {', '.join(sorted(unexpected))}")
    if data.get("schema_version") != SCENE_SCHEMA_VERSION:
        raise AssemblySceneError(f"scene schema_version must be {SCENE_SCHEMA_VERSION}")
    prompt = data.get("prompt")
    if not isinstance(prompt, str) or not prompt:
        raise AssemblySceneError("scene.prompt must be a non-empty string")
    try:
        check_prompt_budget(prompt)
    except ValueError as exc:
        raise AssemblySceneError(str(exc)) from None
    try:
        plan = AssemblyPlan.model_validate(data.get("plan"))
    except Exception as exc:  # pydantic ValidationError is not imported here on purpose
        raise AssemblySceneError(f"scene.plan is invalid: {exc}") from None

    raw_parts = data.get("parts")
    if not isinstance(raw_parts, list) or len(raw_parts) != len(plan.parts):
        raise AssemblySceneError("scene.parts must contain exactly one entry per planned part")
    parts: dict[str, ScenePart] = {}
    declared = {part.id: part for part in plan.parts}
    for index, raw in enumerate(raw_parts):
        part = _object(raw, f"parts[{index}]")
        part_keys = {"part_id", "geometry", "material"} | ({"material_graph"} & set(part))
        _keys(part, f"parts[{index}]", part_keys)
        part_id = part["part_id"]
        if not isinstance(part_id, str) or part_id not in declared:
            raise AssemblySceneError(f"scene part {part_id!r} is not declared by the plan")
        if part_id in parts:
            raise AssemblySceneError(f"scene has two entries for part {part_id!r}")
        geometry = _parse_geometry(
            part["geometry"], declared[part_id], part_id, dense=dense, recompute_recipes=recompute_recipes,
        )
        try:
            material = parse_part_material(part["material"]).to_dict()
        except ValueError as exc:
            raise AssemblySceneError(f"material for part {part_id!r} is invalid: {exc}") from None
        material_graph: dict[str, Any] | None = None
        if "material_graph" in part and part["material_graph"] is not None:
            from .material_graph import (
                MaterialGraphError,
                compile_material_recipe,
                parse_material_graph,
                parse_material_recipe,
            )

            raw_mg = part["material_graph"]
            try:
                if isinstance(raw_mg, dict) and "nodes" in raw_mg and "links" in raw_mg:
                    material_graph = parse_material_graph(raw_mg).to_dict()
                else:
                    material_graph = compile_material_recipe(parse_material_recipe(raw_mg)).to_dict()
            except (MaterialGraphError, ValueError) as exc:
                raise AssemblySceneError(f"material_graph for part {part_id!r} is invalid: {exc}") from None
        parts[part_id] = ScenePart(part_id, geometry, material, material_graph=material_graph)
    missing = sorted(set(declared) - set(parts))
    if missing:
        raise AssemblySceneError(f"scene is missing part(s): {', '.join(missing)}")
    try:
        check_triangle_budget({part: triangle_count(entry.geometry) for part, entry in parts.items()}, plan.instances)
    except ValueError as exc:
        raise AssemblySceneError(str(exc)) from exc

    raw_instances = data.get("instances")
    if not isinstance(raw_instances, list) or len(raw_instances) != len(plan.instances):
        raise AssemblySceneError("scene.instances must contain exactly one entry per planned instance")
    instances: dict[str, SceneInstance] = {}
    declared_instances = {instance.id: instance.part for instance in plan.instances}
    for index, raw in enumerate(raw_instances):
        instance = _object(raw, f"instances[{index}]")
        _keys(instance, f"instances[{index}]", {"id", "part", "location", "rotation"})
        instance_id = instance["id"]
        if not isinstance(instance_id, str) or instance_id not in declared_instances:
            raise AssemblySceneError(f"scene instance {instance_id!r} is not declared by the plan")
        if instance_id in instances:
            raise AssemblySceneError(f"scene has two placements for instance {instance_id!r}")
        if instance["part"] != declared_instances[instance_id]:
            raise AssemblySceneError(
                f"scene instance {instance_id!r} uses part {instance['part']!r}, "
                f"but the plan says {declared_instances[instance_id]!r}"
            )
        location = _vec3(instance["location"], f"instances[{index}].location")
        rotation = _vec3(instance["rotation"], f"instances[{index}].rotation")
        instances[instance_id] = SceneInstance(instance_id, instance["part"], location, rotation)
    missing = sorted(set(declared_instances) - set(instances))
    if missing:
        raise AssemblySceneError(f"scene is missing placement(s): {', '.join(missing)}")

    bounds = _object(data.get("bounds"), "scene.bounds")
    _keys(bounds, "scene.bounds", {"min", "max"})
    bounds_min = _vec3(bounds["min"], "scene.bounds.min")
    bounds_max = _vec3(bounds["max"], "scene.bounds.max")
    size_m = _vec3(data.get("size_m"), "scene.size_m")
    for axis in range(3):
        if bounds_max[axis] <= bounds_min[axis] or size_m[axis] <= 0:
            raise AssemblySceneError("scene bounds must enclose a positive volume")
        if abs((bounds_max[axis] - bounds_min[axis]) - size_m[axis]) > 1e-6:
            raise AssemblySceneError("scene size_m must match its bounds")
    raw_warnings = data.get("warnings", [])
    if not isinstance(raw_warnings, list) or len(raw_warnings) > 128 or not all(
        isinstance(item, str) and len(item) <= 400 for item in raw_warnings
    ):
        raise AssemblySceneError("scene.warnings must contain at most 128 short strings")

    merged = _merge_settings(settings if settings is not None else data.get("render_settings"))
    try:
        quality = validate_scene_quality(data["quality"]) if "quality" in data else None
    except ValueError as exc:
        raise AssemblySceneError(str(exc)) from None
    executors: dict[str, Any] | None = None
    if "executors" in data and data["executors"] is not None:
        executors = dict(_object(data["executors"], "scene.executors"))
    return AssemblyScene(
        prompt=prompt,
        plan=plan,
        parts=parts,
        instances=tuple(instances[instance.id] for instance in plan.instances),
        bounds_min=bounds_min,
        bounds_max=bounds_max,
        size_m=size_m,
        warnings=tuple(raw_warnings),
        settings=merged,
        quality=quality,
        executors=executors,
    )


def bake_side(scene: AssemblyScene) -> int:
    """A scene cannot raise the executor cap; its recorded profile may only lower it."""
    recorded = (scene.quality or {}).get("bake", {}).get("side", active_profile().bake.side)
    return min(recorded, active_profile().bake.side)


async def export_scene(
    scene: AssemblyScene,
    output_dir: str | Path,
    blender_executable: str,
    daemon: Any = None,
    *,
    verify_round_trip: bool = False,
    test_relocation: bool = False,
) -> dict[str, Any]:
    """Build the scene in Blender, render a preview and export BLEND + baked GLB."""
    from .export_contract import (
        build_blend_hierarchy_plan,
        build_format_compatibility_report,
        verify_round_trip_in_blender,
    )

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    client = daemon or BlenderDaemonClient()
    if client.is_running:
        raise AssemblySceneError("refusing to clear an already-running Blender scene")
    blend = output_dir / ASSEMBLY_BLEND_FILENAME
    glb = output_dir / ASSEMBLY_GLB_FILENAME
    render = output_dir / ASSEMBLY_RENDER_FILENAME
    blend_plan = build_blend_hierarchy_plan(scene)

    with TemporaryDirectory(dir=output_dir, prefix=".assembly-") as directory:
        temporary = Path(directory)
        blend_candidate = temporary / blend.name
        glb_candidate = temporary / glb.name
        render_candidate = temporary / render.name
        settings = scene.settings
        render_settings = dict(settings["render"])
        render_settings["engine"] = str(render_settings["engine"]).upper()
        camera_config = dict(settings["camera"])
        lighting = dict(settings["lighting"])
        try:
            await client.start_daemon(blender_executable=blender_executable, assembly_workspace=temporary)
            worker = await client.call("health_check")
            await client.call("clear_scene")
            part_sizes = {part.id: part.size_m for part in scene.plan.parts}
            max_bake_side = bake_side(scene)
            part_uv_bundles: dict[str, dict[str, Any]] = {}
            uv_reports: dict[str, dict[str, Any]] = {}
            part_resolutions: dict[str, int] = {}
            for part_id, part in scene.parts.items():
                has_graph_tex = bool(
                    part.material_graph
                    and any(
                        not ch.get("is_constant", True)
                        for k, ch in part.material_graph.get("outputs", {}).items()
                        if k in ("base_color", "roughness", "metallic", "normal")
                    )
                )
                if (part.material.get("texture") is None and not has_graph_tex) or "instances" in part.geometry:
                    continue
                meta = part.geometry.get("uv_metadata") or {}
                if "bake_uvs" in part.geometry or meta.get("layer_name") == "SF_BakeUV":
                    meta_side = meta.get("atlas_size")
                    if (
                        isinstance(meta_side, int)
                        and not isinstance(meta_side, bool)
                        and 1 <= meta_side <= max_bake_side
                    ):
                        part_uv_bundles[part_id] = {"atlas_size": meta_side}
                    continue
                bundle = _prepare_part_uvs(part.geometry, part_id, max_bake_side)
                if bundle is not None:
                    part_uv_bundles[part_id] = bundle
                    uv_reports[part_id] = {
                        "uv_map": bundle["uv_map"].to_dict(),
                        "atlas": bundle["atlas"].to_dict(),
                        "quality": bundle["quality"].to_dict(),
                        "glb_slots": bundle["glb_slots"].to_dict(),
                    }

            object_names = []
            for instance in scene.instances:
                part = scene.parts[instance.part]
                size = part_sizes[instance.part]
                inst_plan = blend_plan.instances[instance.id]
                mesh_payload = blender_input(part.geometry, [s / 2 for s in size])
                bundle = part_uv_bundles.get(instance.part)
                if bundle is not None and "uv_map" in bundle:
                    mesh_payload.setdefault(
                        "bake_uvs", [[u, v] for u, v in bundle["uv_map"].corner_uvs],
                    )
                    mesh_payload.setdefault(
                        "profile_uvs", [[u, v] for u, v in bundle["profile_uvs"]],
                    )
                    mesh_payload.setdefault(
                        "seams", [[a, b] for a, b in bundle["uv_map"].seams],
                    )
                custom_mesh_call: dict[str, Any] = {
                    "name": f"inst_{instance.id}",
                    **mesh_payload,
                    "smooth_angle": 40.0,
                    "transform": {
                        "location": list(instance.location),
                        "rotation": list(instance.rotation),
                    },
                    "part_material": part.material,
                    "part_id": inst_plan.part_id,
                    "collection": inst_plan.collection,
                    "share_mesh": inst_plan.share_mesh,
                    "sf_metadata": inst_plan.sf_metadata,
                }
                if inst_plan.curves:
                    custom_mesh_call["curves"] = list(inst_plan.curves)
                if part.material_graph is not None:
                    custom_mesh_call["material_graph"] = part.material_graph
                result = await client.call("add_custom_mesh", custom_mesh_call)
                object_names.append(result["object_id"])
                if bundle is not None:
                    sized = bundle["atlas"].atlas_size if "atlas" in bundle else bundle.get("atlas_size")
                    if isinstance(sized, int) and sized < max_bake_side:
                        part_resolutions[result["object_id"]] = sized

            lo, hi = scene.bounds_min, scene.bounds_max
            ground_scale = min(max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 1.0) * 8.0, 5000.0)
            await client.call("add_primitive", {
                "type": "PLANE",
                "name": "Ground",
                "transform": {
                    "location": [
                        (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2] - 0.001,
                    ],
                    "scale": [ground_scale, ground_scale, 1.0],
                },
            })

            aspect = (
                _positive(render_settings.get("resolution_x", 1200), "resolution_x")
                / _positive(render_settings.get("resolution_y", 800), "resolution_y")
            )
            camera = _camera(scene, camera_config, aspect)
            await client.call("set_camera", {
                "type": "PERSP",
                "params": {
                    "location": list(camera["location"]),
                    "rotation": list(camera["rotation"]),
                    "focal_length": camera["focal_length"],
                },
            })
            await client.call("set_lighting", lighting)
            await client.call("render", {
                "output_path": str(render_candidate), "settings": render_settings,
            })
            check_artifact_size(render_candidate, "preview")
            await client.call("export", {"path": str(blend_candidate), "format": "BLEND"})
            check_artifact_size(blend_candidate, "BLEND")
            glb_export_params: dict[str, Any] = {
                "path": str(glb_candidate),
                "objects": object_names,
                "resolution": max_bake_side,
            }
            if part_resolutions:
                glb_export_params["part_resolutions"] = part_resolutions
            glb_export_result = await client.call("export_part_materials_glb", glb_export_params)
            check_artifact_size(glb_candidate, "GLB")
        finally:
            await client.stop_daemon()
        arrays = {}
        for instance, name in zip(scene.instances, object_names, strict=True):
            geometry = scene.parts[instance.part].geometry
            if "instances" in geometry:
                placed = placed_world(geometry, instance, name)
                arrays[name] = (placed.vertices, placed.faces)
        # Reject dropped or misplaced elements before publishing any file.
        try:
            exported = measure_glb(glb_candidate, arrays=arrays)
        except GlbError as exc:
            raise AssemblySceneError(f"exported GLB is unreadable: {exc}") from None
        tolerance = 1e-3
        declared = tuple(high - low for low, high in zip(scene.bounds_min, scene.bounds_max, strict=True))
        if any(abs(a - b) > tolerance for a, b in zip(exported.size, declared, strict=True)):
            raise AssemblySceneError(
                f"exported GLB spans {[round(value, 6) for value in exported.size]} m, "
                f"but the scene declares {[round(value, 6) for value in declared]} m"
            )
        has_real_glb_export = isinstance(glb_export_result, dict) and bool(glb_export_result.get("objects"))
        try:
            glb_match = verify_glb_against_scene(
                glb_candidate,
                scene,
                strict_materials=has_real_glb_export,
                strict_normals=has_real_glb_export,
                strict_indices=has_real_glb_export,
            )
        except GlbError as exc:
            raise AssemblySceneError(f"exported GLB failed inspection: {exc}") from None
        if not glb_match.passed:
            raise AssemblySceneError(
                "exported GLB failed F30 verification: " + "; ".join(glb_match.errors)
            )
        blend_candidate.replace(blend)
        glb_candidate.replace(glb)
        render_candidate.replace(render)

    materials_sidecar: Path | None = None
    graph_entries = {
        part.part_id: part.material_graph
        for part in scene.parts.values()
        if part.material_graph is not None
    }
    if graph_entries:
        from .material_graph import parse_material_graph, save_material_sidecar

        materials_sidecar = save_material_sidecar(
            output_dir / ASSEMBLY_MATERIALS_FILENAME,
            {pid: parse_material_graph(g) for pid, g in graph_entries.items()},
        )

    slots_by_obj: dict[str, Any] = {}
    if isinstance(glb_export_result, dict) and glb_export_result.get("objects"):
        slots_by_obj = {
            item["object_id"]: item["glb_slots"]
            for item in glb_export_result["objects"]
            if isinstance(item, dict) and item.get("glb_slots")
        }

    round_trip_report = None
    if verify_round_trip:
        round_trip_report = verify_round_trip_in_blender(
            scene,
            blend,
            glb,
            blender_executable,
            test_relocation=test_relocation,
        )

    compat_report = build_format_compatibility_report(
        scene,
        blend_plan=blend_plan,
        glb_inspection=glb_match.inspection,
        glb_match=glb_match,
        round_trip=round_trip_report,
        glb_slots=slots_by_obj or None,
        materials_sidecar=str(materials_sidecar) if materials_sidecar is not None else None,
    )

    output_record: dict[str, Any] = {
        "blend": str(blend),
        "glb": str(glb),
        "render": str(render),
        "camera": camera,
        "lighting": lighting,
        "render_settings": render_settings,
        "blender_version": worker.get("blender_version"),
        "isolation": client.isolation_status,
        "objects": object_names,
        "exported_glb": exported.to_dict(),
        "glb_verification": glb_match.to_dict(),
        "blend_hierarchy": blend_plan.to_dict(),
        "format_compatibility": compat_report.to_dict(),
    }
    if round_trip_report is not None:
        output_record["round_trip"] = round_trip_report.to_dict()
    if materials_sidecar is not None:
        output_record["materials_sidecar"] = str(materials_sidecar)
    if uv_reports:
        output_record["uv_reports"] = uv_reports
    if slots_by_obj:
        output_record["glb_slots"] = slots_by_obj
    return output_record


async def export_review_bundle(
    scene: AssemblyScene,
    output_dir: Path,
    *,
    stage: str = "micro",
    client: BlenderDaemonClient | None = None,
    blender_executable: str | None = None,
    camera_lock: Any | None = None,
    baked_glb_path: Path | None = None,
    baked_maps: dict[str, Path] | None = None,
    baked_maps_by_part: dict[str, dict[str, Path]] | None = None,
    detail_ledger: dict[str, Any] | None = None,
    changed_regions: list[dict[str, Any]] | None = None,
    include_back: bool = False,
    include_bottom: bool = False,
    budget: Any | None = None,
    vlm_profile: Any | None = None,
    resolution: tuple[int, int] | None = None,
    samples: int | None = None,
    bundle_id: str | None = None,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Produce a stage-appropriate F26 ReviewBundle for ``scene`` using final solved poses & materials.

    ``stage="blockout"`` executes cheaply via the pure-Python software
    projection renderer; ``"primary"``, ``"secondary"``, and ``"micro"`` build
    the exact ``AssemblyScene`` inside a confined Blender daemon and render all
    required passes atomically.
    """
    from .review_bundle import (
        CameraLock,
        ReviewStage,
        ViewBudget,
        VlmProfile,
        render_blockout_bundle,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    typed_stage: ReviewStage = stage  # type: ignore[assignment]
    if typed_stage == "blockout":
        lock_obj = (
            CameraLock.from_dict(camera_lock)
            if isinstance(camera_lock, dict)
            else camera_lock
        )
        budget_obj = ViewBudget(**budget) if isinstance(budget, dict) else budget
        vlm_obj = VlmProfile(**vlm_profile) if isinstance(vlm_profile, dict) else vlm_profile
        bundle = render_blockout_bundle(
            scene.to_document(),
            output_dir,
            bundle_id=bundle_id or "blockout_review",
            camera_lock=lock_obj,
            budget=budget_obj,
            vlm_profile=vlm_obj,
            include_back=include_back,
            include_bottom=include_bottom,
            detail_ledger=detail_ledger,
            resolution=resolution or (256, 256),
        )
        return bundle.to_dict()

    if client is None:
        client = BlenderDaemonClient()
    if client.is_running:
        raise AssemblySceneError("refusing to clear an already-running Blender scene")

    # Confine the Blender worker to workspace_root (defaulting to output_dir).
    effective_root = workspace_root.resolve() if workspace_root is not None else output_dir.resolve()
    try:
        if blender_executable is not None:
            await client.start_daemon(blender_executable=blender_executable, assembly_workspace=effective_root)
        else:
            await client.start_daemon(assembly_workspace=effective_root)
        await client.call("clear_scene")
        part_sizes = {part.id: part.size_m for part in scene.plan.parts}
        object_names: list[str] = []
        instance_to_part: dict[str, str] = {}
        material_specs: dict[str, dict[str, Any]] = {}
        for part_id, part in scene.parts.items():
            material_specs[part_id] = dict(part.material)

        for instance in scene.instances:
            part = scene.parts[instance.part]
            size = part_sizes[instance.part]
            mesh_payload = blender_input(part.geometry, [s / 2 for s in size])
            custom_mesh_call: dict[str, Any] = {
                "name": f"inst_{instance.id}",
                **mesh_payload,
                "smooth_angle": 40.0,
                "transform": {
                    "location": list(instance.location),
                    "rotation": list(instance.rotation),
                },
                "part_material": part.material,
            }
            if part.material_graph is not None:
                custom_mesh_call["material_graph"] = part.material_graph
            result = await client.call("add_custom_mesh", custom_mesh_call)
            oid = result["object_id"]
            object_names.append(oid)
            instance_to_part[oid] = instance.part

        req: dict[str, Any] = {
            "bundle_id": bundle_id or f"review_{typed_stage}",
            "stage": typed_stage,
            "object_names": object_names,
            "instance_to_part": instance_to_part,
            "material_specs": material_specs,
            "include_back": include_back,
            "include_bottom": include_bottom,
        }
        if camera_lock is not None:
            req["camera_lock"] = camera_lock.to_dict() if hasattr(camera_lock, "to_dict") else dict(camera_lock)
        if baked_glb_path is not None:
            req["baked_glb_path"] = str(baked_glb_path)
        if baked_maps:
            req["baked_maps"] = {k: str(v) for k, v in baked_maps.items()}
        if baked_maps_by_part:
            req["baked_maps_by_part"] = {
                pid: {ch: str(p) for ch, p in mp.items()} for pid, mp in baked_maps_by_part.items()
            }
        if detail_ledger is not None:
            req["detail_ledger"] = detail_ledger
        if changed_regions:
            req["changed_regions"] = list(changed_regions)
        if budget is not None:
            req["budget"] = budget.to_dict() if hasattr(budget, "to_dict") else dict(budget)
        if vlm_profile is not None:
            req["vlm_profile"] = vlm_profile.to_dict() if hasattr(vlm_profile, "to_dict") else dict(vlm_profile)
        if resolution is not None:
            req["resolution"] = [int(resolution[0]), int(resolution[1])]
        if samples is not None:
            req["samples"] = int(samples)

        return await client.call(
            "render_review_bundle",
            {"request": req, "output_dir": str(output_dir.resolve())},
        )
    finally:
        await client.stop_daemon()


# --- document helpers ------------------------------------------------------


def _merge_settings(value: object) -> dict[str, Any]:
    raw = _object(value, "render_settings") if value is not None else {}
    unexpected = set(raw) - {"render", "camera", "lighting"}
    if unexpected:
        raise AssemblySceneError(f"render_settings has unexpected field(s): {', '.join(sorted(unexpected))}")
    render = {**DEFAULT_RENDER_SETTINGS["render"], **_object(raw.get("render", {}), "render_settings.render")}
    camera = {**DEFAULT_RENDER_SETTINGS["camera"], **_object(raw.get("camera", {}), "render_settings.camera")}
    lighting = {
        **DEFAULT_RENDER_SETTINGS["lighting"],
        **_object(raw.get("lighting", {}), "render_settings.lighting"),
    }
    _keys(render, "render_settings.render", {"engine", "resolution_x", "resolution_y", "samples", "denoise"})
    camera_keys = {"direction", "focal_length"} | ({"location", "rotation"} & set(camera))
    _keys(camera, "render_settings.camera", camera_keys)
    if ("location" in camera) != ("rotation" in camera):
        raise AssemblySceneError("camera must have both location and rotation or neither")
    _keys(lighting, "render_settings.lighting", {"rig", "params"})
    try:
        check_render_budget(render["resolution_x"], render["resolution_y"], render["samples"])
        check_lighting_budget(lighting["rig"], lighting["params"])
    except ValueError as exc:
        raise AssemblySceneError(str(exc)) from None
    if not isinstance(render["engine"], str) or render["engine"].upper() not in ASSEMBLY_RENDER_ENGINES:
        raise AssemblySceneError("render.engine is not an allowed assembly render engine")
    if not isinstance(render["denoise"], bool):
        raise AssemblySceneError("render.denoise must be true or false")
    focal = _positive(camera.get("focal_length", 50.0), "camera.focal_length")
    if "direction" in camera:
        _vec3(camera["direction"], "camera.direction")
    for key in ("location", "rotation"):
        if key in camera:
            _vec3(camera[key], f"camera.{key}")
    camera["focal_length"] = focal
    return {"render": render, "camera": camera, "lighting": lighting}


def _camera(scene: AssemblyScene, config: dict[str, Any], aspect: float) -> dict[str, Any]:
    focal = _positive(config.get("focal_length", 50.0), "camera.focal_length")
    if "location" in config and "rotation" in config:
        location = _vec3(config["location"], "camera.location")
        rotation = _vec3(config["rotation"], "camera.rotation")
    else:
        direction = _vec3(config.get("direction", DEFAULT_RENDER_SETTINGS["camera"]["direction"]),
                          "camera.direction")
        if direction == (0.0, 0.0, 0.0):
            raise AssemblySceneError("camera.direction must not be zero")
        location, rotation = fit_camera(
            (scene.bounds_min, scene.bounds_max), direction=direction,
            focal_length=focal, aspect=aspect,
        )
    return {"location": list(location), "rotation": list(rotation), "focal_length": focal}


def _parse_geometry(
    value: object, part: Any, part_id: str, *, dense: bool = False, recompute_recipes: bool = True,
) -> dict[str, Any]:
    geometry = _object(value, f"geometry for part {part_id!r}")
    if "details" in geometry:
        if not recompute_recipes and "vertices_m" in geometry and "faces" in geometry:
            return _parse_snapshot_geometry(geometry, part, part_id)
        from .detail_mesh import rebuild

        details = _object(geometry["details"], "details")
        if geometry.get("method") == "recipe":
            _keys(details, "details", {"plans"})
            source = {"method": "recipe", "recipe": geometry.get("recipe")}
        else:
            _keys(details, "details", {"primary", "plans"})
            source = _object(details["primary"], "primary")
            if "details" in source or source.get("method") not in ("mesh", "procedural"):
                raise AssemblySceneError("invalid detail source")
        base = _parse_geometry(source, part, part_id, recompute_recipes=recompute_recipes)
        try:
            regenerated = rebuild(base, part, details["plans"])
        except ValueError as exc:
            raise AssemblySceneError(f"invalid details for part {part_id!r}: {exc}") from exc
        if set(geometry) != set(regenerated) or any(
            geometry[key] != regenerated[key]
            for key in ("method", "details", "operations", "instances") if key in regenerated
        ):
            raise AssemblySceneError(f"stale detail source for {part_id!r}")
        _check_cached_recipe(regenerated, geometry, part_id, dense=dense)
        return regenerated
    if geometry.get("method") == "recipe":
        if not recompute_recipes:
            return _parse_snapshot_geometry(geometry, part, part_id)
        return _parse_recipe_geometry(geometry, part, part_id, dense=dense)
    # ``fit`` is optional because interpretation of ``vertices_m`` did not
    # change: those metres remain the single source of truth. When recorded it
    # is checked against the declared size, so a future mapping cannot be
    # reintroduced silently or a stale artifact reinterpreted.
    # ``soft`` records the accepted simulation: solver, frame and the render
    # parameters. The arrays remain the source of truth, so the snapshot is kept
    # as provenance rather than replayed into a different mesh.
    allowed = {"method", "vertices_m", "faces", "operations", "fit", "tessellation", "soft"} | _F21_OPTIONAL_KEYS
    unexpected = set(geometry) - allowed
    if unexpected:
        raise AssemblySceneError(f"geometry for {part_id!r} has unexpected field(s): {', '.join(sorted(unexpected))}")
    method = geometry.get("method", "mesh")
    if method not in ("mesh", "procedural"):
        raise AssemblySceneError(f"geometry for {part_id!r} has an unknown method")
    operations = geometry.get("operations", [])
    if not isinstance(operations, list):
        raise AssemblySceneError(f"geometry for part {part_id!r} operations must be a list")
    if method == "procedural":
        try:
            max_vertices, max_triangles = procedural_limit(validate_assembly_operations(operations))
        except ValueError as exc:
            raise AssemblySceneError(f"operations for part {part_id!r} are invalid: {exc}") from None
    else:
        if operations:
            raise AssemblySceneError(f"mesh for part {part_id!r} cannot include operations")
        if dense or "soft" in geometry:
            # A container mesh or a simulated shell is executor output, not one
            # model reply. The assembly ceiling still bounds every part.
            ceiling = active_profile().assembly.triangles
            max_vertices, max_triangles = ceiling, ceiling
        else:
            max_vertices, max_triangles = DIRECT_LIMIT
    vertices = geometry.get("vertices_m")
    faces = geometry.get("faces")
    if not isinstance(vertices, list) or not isinstance(faces, list) or not vertices:
        raise AssemblySceneError(f"geometry for part {part_id!r} needs vertices_m and faces lists")
    if len(vertices) > max_vertices or len(faces) > max_triangles:
        raise AssemblySceneError(
            f"geometry for {part_id!r} exceeds {max_vertices} vertices / {max_triangles} triangles"
        )
    extents = _metric_extents(vertices, part, part_id)
    try:
        normalized, fitted_faces = fit_solid_to_unit_box(
            vertices, faces, max_vertices=max_vertices, max_triangles=max_triangles,
        )
        vertices_unit, faces_unit = validate_solid_mesh(
            normalized, fitted_faces, max_vertices=max_vertices, max_triangles=max_triangles,
        )
        validate_part_anchors(vertices_unit, faces_unit, [anchor.model_dump() for anchor in part.anchors])
    except ValueError as exc:
        raise AssemblySceneError(f"geometry for part {part_id!r} is invalid: {exc}") from None
    cleaned: dict[str, Any] = {"vertices_m": vertices, "faces": faces}
    if "method" in geometry:
        cleaned["method"] = method
    if "operations" in geometry:
        cleaned["operations"] = operations
    if "fit" in geometry:
        cleaned["fit"] = _check_fit(geometry["fit"], part, part_id, extents)
    if "tessellation" in geometry:
        cleaned["tessellation"] = _check_tessellation(geometry["tessellation"], part_id)
    if "soft" in geometry:
        cleaned["soft"] = _check_soft(geometry["soft"], part_id)
    cleaned.update(_check_uv_attributes(geometry, vertices, faces, part_id))
    return cleaned


def _prepare_part_uvs(geometry: dict[str, Any], part_id: str, max_side: int) -> dict[str, Any] | None:
    """Build deterministic metric F21 UVs for a textured part before Blender baking."""
    from .uv_mapping import build_part_uvs, surface_labels_from_map

    vertices = geometry.get("vertices_m")
    faces = geometry.get("faces")
    if not isinstance(vertices, list) or not isinstance(faces, list) or not vertices or not faces:
        return None
    if any(not isinstance(face, (list, tuple)) or len(face) != 3 for face in faces):
        return None
    surfaces = geometry.get("surfaces") if isinstance(geometry.get("surfaces"), dict) else None
    labels = surface_labels_from_map(len(faces), surfaces)
    method = "auto"
    axis = "z"
    grid_widths: list[int] | None = None
    grid_distances: list[float] | None = None
    grid_closed = False

    if geometry.get("method") == "procedural":
        ops = geometry.get("operations") or []
        if ops and isinstance(ops[0], dict):
            first_op = ops[0].get("op")
            axis = str(ops[0].get("axis", "z")) if ops[0].get("axis") in ("x", "y", "z") else "z"
            if first_op == "revolve":
                method = "revolve"
            elif first_op == "loft":
                method = "sweep"
    elif geometry.get("method") == "recipe":
        recipe = geometry.get("recipe") or {}
        ops = recipe.get("operations") or []
        by_id = {op.get("id"): op for op in ops if isinstance(op, dict)}
        out_op = by_id.get(recipe.get("output"))
        if isinstance(out_op, dict):
            op_name = out_op.get("op")
            params = out_op.get("params") or {}
            if params.get("axis") in ("x", "y", "z"):
                axis = str(params["axis"])
            if op_name == "revolve":
                method = "revolve"
            elif op_name in ("sweep", "advanced_loft"):
                method = "sweep"
        if surfaces:
            wall_outer = surfaces.get("wall:outer")
            param = wall_outer.get("parameterization") if isinstance(wall_outer, dict) else None
            if isinstance(param, dict) and isinstance(param.get("s_m"), list):
                widths: list[int] = []
                for wall_key in ("wall:outer", *(k for k in sorted(surfaces) if k.startswith("hole:"))):
                    entry = surfaces.get(wall_key)
                    p = entry.get("parameterization") if isinstance(entry, dict) else None
                    rings = p.get("rings") if isinstance(p, dict) else None
                    if isinstance(rings, list) and rings and isinstance(rings[0], list) and len(rings[0]) >= 4:
                        widths.append(len(rings[0]) - 1)
                if widths:
                    grid_widths = widths
                    grid_distances = [float(s) for s in param["s_m"]]
                    grid_closed = bool(param.get("closed", False))
                    method = "sweep"

    return build_part_uvs(
        vertices,
        faces,
        labels,
        method=method,
        axis=axis,
        grid_widths=grid_widths,
        grid_distances=grid_distances,
        grid_closed=grid_closed,
        max_atlas_side=max_side,
        enforce_profile_cap=True,
        base_material_name=f"part_{part_id}",
    )


def _check_uv_attributes(
    geometry: dict[str, Any],
    vertices: list[Any],
    faces: list[Any],
    part_id: str,
) -> dict[str, Any]:
    """Validate optional F21 UV, tangent, normal, seam and surface-group arrays."""
    present = _F21_OPTIONAL_KEYS & set(geometry)
    if not present:
        return {}
    from .uv_mapping import topology_digest

    out: dict[str, Any] = {}
    corner_count = len(faces) * 3
    for key in ("uvs", "bake_uvs", "profile_uvs"):
        if key not in geometry:
            continue
        raw = geometry[key]
        if not isinstance(raw, list) or len(raw) not in (corner_count, len(vertices)):
            raise AssemblySceneError(
                f"{key} for part {part_id!r} must have {corner_count} corner or {len(vertices)} vertex pairs"
            )
        cleaned_uvs: list[list[float]] = []
        for idx, pair in enumerate(raw):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise AssemblySceneError(f"{key}[{idx}] for part {part_id!r} must be a 2-number [u, v] pair")
            u, v = pair[0], pair[1]
            if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in (u, v)):
                raise AssemblySceneError(f"{key}[{idx}] for part {part_id!r} must contain finite numbers")
            cleaned_uvs.append([float(u), float(v)])
        out[key] = cleaned_uvs
    if "normals" in geometry:
        raw_n = geometry["normals"]
        if not isinstance(raw_n, list) or len(raw_n) != len(vertices):
            raise AssemblySceneError(f"normals for part {part_id!r} must have one triple per vertex")
        out["normals"] = [list(_vec3(item, f"normals[{idx}]")) for idx, item in enumerate(raw_n)]
    if "tangents" in geometry:
        raw_t = geometry["tangents"]
        if not isinstance(raw_t, list) or len(raw_t) != len(vertices):
            raise AssemblySceneError(f"tangents for part {part_id!r} must have one 4-vector per vertex")
        cleaned_t: list[list[float]] = []
        for idx, vec in enumerate(raw_t):
            if not isinstance(vec, (list, tuple)) or len(vec) != 4:
                raise AssemblySceneError(f"tangents[{idx}] for part {part_id!r} must be [tx, ty, tz, sign]")
            if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in vec):
                raise AssemblySceneError(f"tangents[{idx}] for part {part_id!r} must contain finite numbers")
            tx, ty, tz, w = float(vec[0]), float(vec[1]), float(vec[2]), float(vec[3])
            if abs(math.sqrt(tx * tx + ty * ty + tz * tz) - 1.0) > 1e-2 or abs(abs(w) - 1.0) > 1e-4:
                raise AssemblySceneError(f"tangents[{idx}] for part {part_id!r} must be unit-length with sign +/-1")
            cleaned_t.append([tx, ty, tz, w])
        out["tangents"] = cleaned_t
    if "seams" in geometry:
        raw_s = geometry["seams"]
        if not isinstance(raw_s, list) or len(raw_s) > corner_count:
            raise AssemblySceneError(f"seams for part {part_id!r} must be a list of edge index pairs")
        cleaned_s: list[list[int]] = []
        for idx, edge in enumerate(raw_s):
            if (
                not isinstance(edge, (list, tuple))
                or len(edge) != 2
                or any(type(v) is not int or not 0 <= v < len(vertices) for v in edge)
            ):
                raise AssemblySceneError(f"seams[{idx}] for part {part_id!r} must reference two valid vertices")
            cleaned_s.append([edge[0], edge[1]])
        out["seams"] = cleaned_s
    if "surface_groups" in geometry or "surface_names" in geometry:
        groups = geometry.get("surface_groups")
        names = geometry.get("surface_names")
        if not isinstance(groups, list) or len(groups) != len(faces) or not isinstance(names, list) or not names:
            raise AssemblySceneError(f"surface_groups and surface_names for part {part_id!r} are malformed")
        if any(type(g) is not int or not 0 <= g < len(names) for g in groups):
            raise AssemblySceneError(f"surface_groups for part {part_id!r} references out-of-range surface_names")
        if any(not isinstance(n, str) or not n for n in names):
            raise AssemblySceneError(f"surface_names for part {part_id!r} must contain non-empty strings")
        out["surface_groups"] = list(groups)
        out["surface_names"] = list(names)
    if "uv_metadata" in geometry:
        meta = _object(geometry["uv_metadata"], f"uv_metadata for part {part_id!r}")
        expected_digest = topology_digest(vertices, faces)
        recorded_digest = meta.get("topology_digest")
        if recorded_digest is not None and recorded_digest != expected_digest:
            raise AssemblySceneError(
                f"uv_metadata for part {part_id!r} is stale after topology change "
                f"(expected {expected_digest[:12]}, got {str(recorded_digest)[:12]})"
            )
        out["uv_metadata"] = dict(meta)
    return out


def _check_soft(value: object, part_id: str) -> dict[str, Any]:
    """A soft record must name its solver and an accepted frame."""
    if not isinstance(value, dict):
        raise AssemblySceneError(f"geometry for part {part_id!r} has a malformed soft record")
    unexpected = set(value) - {"snapshot", "render_edge_m", "hem_m", "thickness_m"}
    if unexpected:
        raise AssemblySceneError(f"soft record for {part_id!r} has unexpected field(s): "
                                 f"{', '.join(sorted(unexpected))}")
    snapshot = value.get("snapshot")
    if not isinstance(snapshot, dict) or snapshot.get("converged") is not True:
        raise AssemblySceneError(f"soft record for {part_id!r} must carry an accepted snapshot")
    for key in ("render_edge_m", "hem_m", "thickness_m"):
        if key in value and (isinstance(value[key], bool) or not isinstance(value[key], (int, float))
                             or value[key] < 0):
            raise AssemblySceneError(f"soft record for {part_id!r} has an invalid {key}")
    return dict(value)


def _parse_snapshot_geometry(geometry: dict[str, Any], part: Any, part_id: str) -> dict[str, Any]:
    """Validate stored frozen mesh arrays directly for F30 snapshot replay without re-running recipes."""
    vertices = geometry.get("vertices_m")
    faces = geometry.get("faces")
    if not isinstance(vertices, list) or not isinstance(faces, list) or not vertices or not faces:
        raise AssemblySceneError(
            f"snapshot replay for part {part_id!r} requires stored vertices_m and faces"
        )
    ceiling = active_profile().assembly.triangles
    if len(vertices) > ceiling or len(faces) > ceiling:
        raise AssemblySceneError(f"snapshot geometry for {part_id!r} exceeds {ceiling} vertices/triangles")
    if "instances" not in geometry:
        _metric_extents(vertices, part, part_id)
    cleaned = dict(geometry)
    cleaned.update(_check_uv_attributes(geometry, vertices, faces, part_id))
    return cleaned


def _parse_recipe_geometry(
    geometry: dict[str, Any], part: Any, part_id: str, *, dense: bool,
) -> dict[str, Any]:
    """Recompile a recipe and accept only the mesh that recipe actually produces.

    The saved arrays are evidence, not a source of truth: the recipe is
    rebuilt from its declared parameters and the plan's part, with no model
    call, and every cached value must agree with that build. A recipe-only
    record (``method`` and ``recipe`` alone) is regenerated the same way, which
    is the offline path that needs no cached arrays at all.
    """
    base_keys = set(geometry) - _F21_OPTIONAL_KEYS
    if base_keys == _RECIPE_ONLY_GEOMETRY_KEYS:
        cached = False
    elif base_keys in (_RECIPE_GEOMETRY_KEYS, _RECIPE_GEOMETRY_KEYS | {"instances"}):
        cached = True
    else:
        raise AssemblySceneError(
            f"geometry for part {part_id!r} must contain exactly method and recipe, or "
            f"{', '.join(sorted(_RECIPE_GEOMETRY_KEYS))}"
        )
    # Imported here so a scene can be read without loading the compiler; only a
    # recipe part needs it, and the import stays cycle-free either way.
    from .geometry_recipe import build_recipe

    try:
        regenerated = build_recipe(geometry["recipe"], part.model_dump(mode="json"), require_solid=True)
    except ValueError as exc:
        raise AssemblySceneError(f"recipe for part {part_id!r} is invalid: {exc}") from None
    if not isinstance(regenerated, dict) or set(regenerated) - {"instances"} != _RECIPE_GEOMETRY_KEYS:
        raise AssemblySceneError(f"recipe for part {part_id!r} did not compile to a recipe geometry")
    if regenerated.get("method") != "recipe":
        raise AssemblySceneError(f"recipe for part {part_id!r} did not compile to a recipe geometry")
    if cached:
        if set(regenerated) != base_keys or regenerated.get("instances") != geometry.get("instances"):
            raise AssemblySceneError(f"cached instances for part {part_id!r} are stale")
        _check_cached_recipe(regenerated, geometry, part_id, dense=dense)
    extra = _check_uv_attributes(geometry, regenerated["vertices_m"], regenerated["faces"], part_id)
    if extra:
        regenerated = {**regenerated, **extra}
    # ``build_recipe`` already rejects a bad graph, an unknown or unbounded
    # parameter, a mesh that is not closed and outward-wound, an anchor off the
    # surface, and a body whose origin or size disagrees with the part. Nothing
    # is re-derived here: the compiled record, including its metre arrays, is
    # what the caller gets back.
    return regenerated


def _check_cached_recipe(
    regenerated: dict[str, Any], cached: dict[str, Any], part_id: str, *, dense: bool,
) -> None:
    """Reject a stored recipe build that its own recipe no longer reproduces."""
    for key in ("surfaces", "costs"):
        if not isinstance(cached[key], dict):
            raise AssemblySceneError(
                f"cached geometry for part {part_id!r} is stale: {key} must be an object")
        if cached[key] != regenerated[key]:
            raise AssemblySceneError(
                f"cached geometry for part {part_id!r} is stale: {key} differ from the rebuild")
    raw_faces = cached["faces"]
    if not isinstance(raw_faces, list) or not all(
        isinstance(face, list) and len(face) == 3
        and all(isinstance(item, int) and not isinstance(item, bool) for item in face)
        for face in raw_faces
    ):
        raise AssemblySceneError(
            f"cached geometry for part {part_id!r} is stale: faces must be integer triangles")
    if raw_faces != regenerated["faces"]:
        raise AssemblySceneError(
            f"cached geometry for part {part_id!r} is stale: faces differ from the rebuild")
    raw_vertices = cached["vertices_m"]
    if not isinstance(raw_vertices, list) or not raw_vertices:
        raise AssemblySceneError(
            f"cached geometry for part {part_id!r} is stale: vertices_m must be a non-empty list")
    for vertex in raw_vertices:
        if not isinstance(vertex, list) or len(vertex) != 3 or not all(
            isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(item)
            for item in vertex
        ):
            raise AssemblySceneError(
                f"cached geometry for part {part_id!r} is stale: vertices_m must be finite numbers")
    if len(raw_vertices) != len(regenerated["vertices_m"]):
        raise AssemblySceneError(
            f"cached geometry for part {part_id!r} is stale: vertex count differs from the rebuild")
    # Only the v2 container rounds positions to float32; a JSON scene writes the
    # compiler's values verbatim, so any drift there means the artifact is stale.
    tolerance = _RECIPE_FLOAT32_TOLERANCE_M if dense else 0.0
    for saved, built in zip(raw_vertices, regenerated["vertices_m"], strict=True):
        if any(abs(a - b) > tolerance for a, b in zip(saved, built, strict=True)):
            raise AssemblySceneError(
                f"cached geometry for part {part_id!r} is stale: vertices differ from the rebuild")


def _metric_extents(vertices: list[Any], part: Any, part_id: str) -> list[float]:
    """Check a metre-space mesh against the plan: zero origin and declared size."""
    extents = []
    for axis, name in enumerate(("X", "Y", "Z")):
        coordinates = [vertex[axis] for vertex in vertices if isinstance(vertex, list) and len(vertex) == 3]
        if len(coordinates) != len(vertices):
            raise AssemblySceneError(f"geometry for part {part_id!r} has a malformed vertex")
        if not all(isinstance(value, (int, float)) and not isinstance(value, bool)
                   and math.isfinite(value) for value in coordinates):
            raise AssemblySceneError(f"geometry for part {part_id!r} has a non-finite coordinate")
        minimum = min(coordinates)
        if abs(minimum) > 1e-6:
            raise AssemblySceneError(f"geometry for part {part_id!r} must start at zero on {name}")
        extents.append(max(coordinates) - minimum)
        if abs(extents[-1] - part.size_m[axis]) > 1e-6:
            raise AssemblySceneError(
                f"geometry for part {part_id!r} spans {extents[-1]:.6f}m on {name}, "
                f"but the plan declares {part.size_m[axis]:.6f}m"
            )
    return extents


def _check_tessellation(value: object, part_id: str) -> dict[str, Any]:
    """Validate the recorded density evidence against the mesh it describes."""
    data = _object(value, f"tessellation for part {part_id!r}")
    required = {"segments", "radius_m", "chord_error_m", "target_chord_error_m"}
    allowed = required | {"shortfall"}
    missing = required - set(data)
    if missing:
        raise AssemblySceneError(
            f"tessellation for part {part_id!r} is missing {', '.join(sorted(missing))}")
    unexpected = set(data) - allowed
    if unexpected:
        raise AssemblySceneError(
            f"tessellation for part {part_id!r} has unexpected field(s): {', '.join(sorted(unexpected))}")
    for name in ("radius_m", "chord_error_m", "target_chord_error_m"):
        number = data[name]
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number) or number < 0:
            raise AssemblySceneError(f"tessellation for part {part_id!r} has an invalid {name}")
    segments = data["segments"]
    if isinstance(segments, bool) or not isinstance(segments, int) or segments < 3:
        raise AssemblySceneError(f"tessellation for part {part_id!r} has an invalid segment count")
    achieved = data["chord_error_m"]
    shortfall = achieved > data["target_chord_error_m"] + 1e-12
    if bool(data.get("shortfall", False)) != shortfall:
        raise AssemblySceneError(
            f"tessellation for part {part_id!r} disagrees about whether the target tolerance was met")
    return data


def _check_fit(value: object, part: Any, part_id: str, extents: list[float]) -> dict[str, Any]:
    """Validate a recorded authored-to-metre mapping against the actual mesh.

    The record is evidence, not an instruction: ``vertices_m`` are already in
    metres. A scale that would not reproduce them means the artifact and its
    own provenance disagree, which is a corrupted artifact rather than an
    alternative interpretation to honor.
    """
    fit = _object(value, f"fit for part {part_id!r}")
    required = {"mode", "authored_extent", "scale"}
    allowed = required | {"distorts_section"}
    unexpected = set(fit) - allowed
    if unexpected or required - set(fit):
        raise AssemblySceneError(
            f"fit for part {part_id!r} must contain exactly "
            f"{', '.join(sorted(required))} and optionally distorts_section"
        )
    if "distorts_section" in fit and not isinstance(fit["distorts_section"], bool):
        raise AssemblySceneError(f"fit.distorts_section for {part_id!r} must be true or false")
    if fit["mode"] != "per_axis":
        raise AssemblySceneError(f"fit for part {part_id!r} has an unknown mode")
    authored = _vec3(fit["authored_extent"], f"fit.authored_extent for {part_id!r}")
    scale = _vec3(fit["scale"], f"fit.scale for {part_id!r}")
    for axis, name in enumerate(("X", "Y", "Z")):
        if authored[axis] <= 0 or scale[axis] <= 0:
            raise AssemblySceneError(f"fit for part {part_id!r} must be positive on {name}")
        recorded = authored[axis] * scale[axis]
        if abs(recorded - extents[axis]) > 1e-6:
            raise AssemblySceneError(
                f"fit for part {part_id!r} maps {authored[axis]:.6f} x {scale[axis]:.6f} = "
                f"{recorded:.6f}m on {name}, but the mesh spans {extents[axis]:.6f}m"
            )
    return dict(fit)


# --- strict helpers --------------------------------------------------------


def _object(value: object, what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise AssemblySceneError(f"{what} must be an object")
    return value


def _keys(data: dict[str, Any], what: str, expected: set[str]) -> None:
    missing = expected - set(data)
    if missing:
        raise AssemblySceneError(f"{what} is missing field(s): {', '.join(sorted(missing))}")
    unexpected = set(data) - expected
    if unexpected:
        raise AssemblySceneError(f"{what} has unexpected field(s): {', '.join(sorted(unexpected))}")


def _vec3(value: object, what: str) -> Vec3:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise AssemblySceneError(f"{what} must be a three-number list")
    result = []
    for component in value:
        if isinstance(component, bool) or not isinstance(component, (int, float)):
            raise AssemblySceneError(f"{what} must contain only numbers")
        if not -MAX_ASSEMBLY_COORDINATE_M <= component <= MAX_ASSEMBLY_COORDINATE_M:
            raise AssemblySceneError(f"{what} must contain finite values within ±{MAX_ASSEMBLY_COORDINATE_M:g}")
        result.append(float(component))
    return (result[0], result[1], result[2])


def _positive(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise AssemblySceneError(f"{what} must be a positive number")
    result = float(value)
    if result <= 0:
        raise AssemblySceneError(f"{what} must be a positive number")
    return result
