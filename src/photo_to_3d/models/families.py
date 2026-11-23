"""Typed parametric-family bridge backed by the ShapeForge structure registry."""

from __future__ import annotations

import math
import re
from dataclasses import MISSING
from typing import Any

from photo_to_3d.models.common import PrimitiveShape
from photo_to_3d.models.decomposition import (
    BoundingBox,
    ColorSpec,
    ComponentSpec,
    ObjectDecomposition,
    ParametricFamily,
)
from photo_to_3d.models.scale import ScaleSource, ScaleSpec, resolve_scale
from shapeforge import REGISTRY, Structure, StructureError, create
from shapeforge.materials import Material

FAMILY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "table": ("table", "desk", "coffee table", "dining table"),
    "chair": ("chair", "stool", "seat"),
    "shelf": ("shelf", "bookcase", "cabinet"),
    "dining_set": ("dining set", "table and chairs", "dining furniture"),
    "wall": ("wall", "partition", "interior wall"),
    "room": ("room", "interior", "space"),
    "stairs": ("stairs", "staircase", "steps"),
    "roof": ("roof", "gable", "roofline"),
    "house": ("house", "building", "home"),
}


def supported_families() -> tuple[str, ...]:
    """Return registered structures that can be used by photo-to-3D."""
    return tuple(sorted(name for name in FAMILY_KEYWORDS if name in REGISTRY))


def classify_family(category: str, hint: str = "") -> str | None:
    """Map a category hint to a known family without guessing unsupported shapes."""
    text = f"{category} {hint}".lower()
    for family, keywords in FAMILY_KEYWORDS.items():
        if any(keyword in text for keyword in keywords):
            return family
    return None


def family_schema(family: str) -> dict[str, Any]:
    """Generate a JSON-compatible parameter schema from ParamSpec metadata."""
    structure_cls = REGISTRY.get(family)
    if structure_cls is None:
        raise StructureError(f"Unknown parametric family {family!r}")

    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, spec, default in structure_cls.params():
        if spec.kind == "material":
            continue
        value_schema: dict[str, Any]
        if spec.kind in {"length", "number"}:
            value_schema = {"type": "number", "minimum": spec.min or 0.0}
        elif spec.kind == "integer":
            value_schema = {"type": "integer", "minimum": spec.min or 0}
        elif spec.kind == "flag":
            value_schema = {"type": "boolean"}
        elif spec.kind == "choice":
            value_schema = {"type": "string", "enum": list(spec.options)}
        elif spec.kind == "material":
            value_schema = {"type": ["string", "object"]}
        elif spec.kind == "text":
            value_schema = {"type": "string"}
        elif spec.kind in {"vector", "rotation"}:
            value_schema = {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 3,
                "maxItems": 3,
            }
        else:
            value_schema = {}
        if spec.doc:
            value_schema["description"] = spec.doc
        if default is not MISSING and default is not None:
            try:
                value_schema["default"] = spec.coerce(default) if spec.coerce else default
            except (TypeError, ValueError):
                value_schema["default"] = default
        properties[name] = value_schema
        if default is None and not spec.optional:
            required.append(name)

    return {
        "type": "object",
        "title": family,
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def _finite_fallback(spec: Any, default: Any, minimum: float) -> float | int:
    """Resolve a declared default into a finite number usable as a repair value.

    Length defaults are declared as unit strings such as '1.6m', so they have to go
    through the spec's coercion before they can replace a numeric parameter.
    """
    if default is not MISSING and default is not None:
        try:
            coerced = spec.coerce(default) if spec.coerce else default
        except (TypeError, ValueError):
            coerced = None
        if isinstance(coerced, (int, float)) and math.isfinite(coerced):
            return int(coerced) if spec.kind == "integer" else float(coerced)
    return int(minimum) if spec.kind == "integer" else minimum


def repair_family_parameters(family: str, parameters: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Clamp scalar parameters to declared bounds and repair common relational violations."""
    structure_cls = REGISTRY.get(family)
    if structure_cls is None:
        raise StructureError(f"Unknown parametric family {family!r}")

    repaired = dict(parameters)
    changed = False
    for name, spec, default in structure_cls.params():
        if name not in repaired:
            continue
        value = repaired[name]
        if spec.kind in {"length", "number", "integer"} and isinstance(value, (int, float)):
            minimum = (
                max(spec.min, 1e-6)
                if spec.min is not None
                else (1 if spec.kind == "integer" else 0.001)
            )
            if isinstance(value, float) and not math.isfinite(value):
                # NaN and infinity pass every ordering comparison below, so they would
                # otherwise reach the compiler and emit an undefined name into the script.
                repaired[name] = _finite_fallback(spec, default, minimum)
                changed = True
            elif value < minimum:
                repaired[name] = int(minimum) if spec.kind == "integer" else minimum
                changed = True
        if spec.options and value not in spec.options:
            repaired[name] = default if default is not MISSING else spec.options[0]
            changed = True

    if family == "table":
        height = float(repaired.get("height", 0.75))
        top = float(repaired.get("top_thickness", 0.04))
        if top >= height:
            repaired["top_thickness"] = max(0.001, height * 0.25)
            changed = True
        width = float(repaired.get("width", 1.6))
        depth = float(repaired.get("depth", 0.9))
        leg = float(repaired.get("leg_size", 0.06))
        inset = float(repaired.get("leg_inset", 0.05))
        min_dimension = min(width, depth)
        max_leg = max(1e-9, min_dimension / 4)
        if leg > max_leg:
            repaired["leg_size"] = max_leg
            changed = True
            leg = max_leg
        max_inset = max(0.0, min_dimension / 2 - leg)
        if inset > max_inset:
            repaired["leg_inset"] = max_inset
            changed = True

    return repaired, changed


def instantiate_family(
    family: str,
    parameters: dict[str, Any],
) -> tuple[Structure, dict[str, Any], bool]:
    """Instantiate a family, applying bounded repairs when raw values are invalid."""
    repaired_parameters, repaired = repair_family_parameters(family, parameters)
    try:
        return create({"type": family, **repaired_parameters}), repaired_parameters, repaired
    except StructureError:
        structure_cls = REGISTRY.get(family)
        if structure_cls is None:
            raise
        defaults = {
            name: default
            for name, _, default in structure_cls.params()
            if default is not MISSING
        }
        return create({"type": family, **defaults}), defaults, True


def _scaled_triplet(
    values: tuple[float, float, float], factor: float
) -> tuple[float, float, float]:
    """Multiply exactly three values, preserving the fixed-length tuple type."""
    x, y, z = values
    return (x * factor, y * factor, z * factor)


def _material_to_color(material: Material | None) -> ColorSpec:
    if material is None:
        return ColorSpec()
    rgb = tuple(max(0.0, min(1.0, channel)) for channel in material.color[:3])
    return ColorSpec(
        hex_color="#" + "".join(f"{round(channel * 255):02X}" for channel in rgb),
        roughness=material.roughness,
        metallic=material.metallic,
    )


def decomposition_from_family(
    family: str,
    parameters: dict[str, Any],
    confidence: float = 1.0,
    reference_dimension_m: float | None = None,
    reference_axis: str = "height",
    focal_length_mm: float | None = None,
    subject_distance_m: float | None = None,
) -> ObjectDecomposition:
    """Build the generic compiler input from a validated ShapeForge family."""
    structure, normalized, repaired = instantiate_family(family, parameters)
    components: list[ComponentSpec] = []
    for part_index, (part, transforms) in enumerate(structure.build().walk(), start=1):
        vertices = list(part.mesh.vertices)
        for transform in reversed(transforms):
            vertices = [transform.apply(vertex) for vertex in vertices]
        xs, ys, zs = zip(*vertices)
        minimum = (min(xs), min(ys), min(zs))
        maximum = (max(xs), max(ys), max(zs))
        dimensions = tuple(maximum[index] - minimum[index] for index in range(3))
        position = tuple((minimum[index] + maximum[index]) / 2 for index in range(3))
        base_name = re.sub(r"[^a-z0-9]+", "_", part.name.lower()).strip("_") or "part"
        unique_name = f"{base_name}_{part_index}"
        components.append(
            ComponentSpec(
                name=unique_name,
                shape=PrimitiveShape.BOX,
                dimensions=dimensions,
                position=position,
                color=_material_to_color(part.material),
            )
        )

    bounds = structure.build().world_bounds()
    bbox = BoundingBox(
        width=bounds[1][0] - bounds[0][0],
        depth=bounds[1][1] - bounds[0][1],
        height=bounds[1][2] - bounds[0][2],
    )
    scale = resolve_scale(
        family,
        width=bbox.width,
        depth=bbox.depth,
        height=bbox.height,
        reference_dimension_m=reference_dimension_m,
        reference_axis=reference_axis,
        focal_length_mm=focal_length_mm,
        subject_distance_m=subject_distance_m,
    )
    if scale.meters_per_unit is not None and scale.source in {
        ScaleSource.USER_PROVIDED,
        ScaleSource.EXIF_ESTIMATE,
    }:
        for component in components:
            component.dimensions = _scaled_triplet(component.dimensions, scale.meters_per_unit)
            component.position = _scaled_triplet(component.position, scale.meters_per_unit)
        bbox = BoundingBox(
            width=bbox.width * scale.meters_per_unit,
            depth=bbox.depth * scale.meters_per_unit,
            height=bbox.height * scale.meters_per_unit,
        )
    if (
        reference_dimension_m is None
        and focal_length_mm is None
        and subject_distance_m is None
    ):
        scale = ScaleSpec(
            source=ScaleSource.FAMILY_PARAMETERS,
            meters_per_unit=1.0,
            evidence="ShapeForge family parameters are metric.",
        )
    return ObjectDecomposition(
        category=f"family/{family}",
        description=type(structure).__name__,
        bounding_box=bbox,
        components=components,
        estimated_symmetry="family_defined",
        notes=[
            f"parametric_family={family}",
            f"family_parameters={normalized}",
            *(["family_parameters_repaired"] if repaired else []),
        ],
        family=ParametricFamily(
            type=family,
            parameters=normalized,
            confidence=confidence,
            repaired=repaired,
        ),
        scale=scale,
    )
