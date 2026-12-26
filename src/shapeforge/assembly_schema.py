"""JSON Schema for the A2 geometry reply, enforced by constrained decoding.

A prompt can ask for arrays and short profiles; only a grammar makes a string
where a pair belongs, a field outside ``base``, or a profile longer than the
segment budget impossible. The schema mirrors :func:`_validate_geometry`, so a
schema-valid reply still needs the local checks for geometry, but never fails
on JSON shape alone.

Where the mesh budget depends on one field, that field is pinned per variant
and the cap is exact. A product of two free fields, such as ``curves * steps``
in ``curve_extrude``, cannot be expressed in JSON Schema; those factors keep
their documented ranges and the local builder reports the total.
"""

from __future__ import annotations

from typing import Any

from pydantic import TypeAdapter

from .assembly import Identifier
from .assembly_budget import DIRECT_LIMIT, procedural_limit, recipe_caps, revolve_profile_limit
from .geometry_recipe import MAX_NODES, REGISTRY, Feature, Selector

_MAX_CURVE_SEGMENTS = 16
_MAX_CURVE_STEPS = 12
_MAX_CURVE_POINTS = 128
_MAX_LOFT_SECTIONS = 32

_PAIR = {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number"}}
_INDEX_TRIPLE = {
    "type": "array", "minItems": 3, "maxItems": 3,
    "items": {"type": "integer", "minimum": 0},
}
_AXIS = {"enum": ["x", "y", "z"]}
_AMOUNT = {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 0.5}


def outline_limit(steps: int | None) -> int:
    """Outline points accepted at these rounding steps, matching the builder.

    ``None`` is an unbeveled extrusion, which has two vertex rings.
    """
    max_vertices, max_triangles = procedural_limit("extrude")
    rings = 2 if steps is None else 2 * (steps + 1)
    # The builder checks rings*count vertices and 2*rings*count - 4 triangles.
    return min(recipe_caps().max_outline_points, max_vertices // rings, (max_triangles + 4) // (2 * rings))


def _curve_budget(steps: int | None) -> int:
    """Sampled outline points an extrusion accepts at these rounding steps."""
    max_vertices, max_triangles = procedural_limit("curve_extrude")
    rings = 2 if steps is None else 2 * (steps + 1)
    return min(recipe_caps().max_curve_points, max_vertices // rings, (max_triangles + 4) // (2 * rings))


def loft_section_limit(segments: int) -> int:
    """Loft sections accepted at this ring count, matching the builder."""
    max_vertices, max_triangles = procedural_limit("loft")
    return min(recipe_caps().max_loft_sections, (max_vertices - 2) // segments, max_triangles // (2 * segments))


def _round(steps: int) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"op": {"const": "round"}, "amount": _AMOUNT, "steps": {"const": steps}},
        "required": ["op", "amount", "steps"],
        "additionalProperties": False,
    }


_BEVEL = {
    "type": "object",
    "properties": {"op": {"const": "bevel"}, "amount": _AMOUNT},
    "required": ["op", "amount"],
    "additionalProperties": False,
}


def _extrude(steps: int | None) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "op": {"const": "extrude"},
            "axis": _AXIS,
            "outline": {
                "type": "array", "minItems": 3, "maxItems": outline_limit(steps), "items": _PAIR,
            },
        },
        "required": ["op", "axis", "outline"],
        "additionalProperties": False,
    }


def _curve_extrude(steps: int | None) -> dict[str, Any]:
    # A reply is accepted only if curves * steps fits the sample budget. That
    # product cannot be expressed in JSON Schema, so the curve count is capped
    # by the budget divided by the largest allowed step count: every reachable
    # product then fits, and no fitting recipe is hidden.
    caps = recipe_caps()
    if caps.max_curve_segments < 2:
        raise ValueError("curve_extrude needs at least 2 curve segments in this profile")
    curves = max(2, min(caps.max_curve_segments, _curve_budget(steps) // caps.max_curve_steps))
    return {
        "type": "object",
        "properties": {
            "op": {"const": "curve_extrude"},
            "axis": _AXIS,
            "start": _PAIR,
            "curves": {
                "type": "array", "minItems": 2, "maxItems": curves,
                "items": {"type": "array", "minItems": 3, "maxItems": 3, "items": _PAIR},
            },
            "steps": {"type": "integer", "minimum": 2, "maximum": caps.max_curve_steps},
        },
        "required": ["op", "axis", "start", "curves", "steps"],
        "additionalProperties": False,
    }


def _revolve(segments: int, axes: list[str], *, evenly_spaced: bool) -> dict[str, Any]:
    # Both forms consume one ring per entry.
    key = "radii" if evenly_spaced else "profile"
    return {
        "type": "object",
        "properties": {
            "op": {"const": "revolve"},
            "axis": {"enum": axes},
            "segments": {"const": segments},
            key: {
                "type": "array",
                "minItems": 2,
                "maxItems": revolve_profile_limit(segments),
                "items": {"type": "number", "minimum": 0} if evenly_spaced else _PAIR,
            },
        },
        "required": ["op", "axis", "segments", key],
        "additionalProperties": False,
    }


def _loft(segments: int) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "op": {"const": "loft"},
            "axis": _AXIS,
            "segments": {"const": segments},
            "sections": {
                "type": "array", "minItems": 2, "maxItems": loft_section_limit(segments),
                # Height may be 0; widths must be positive, which the builder checks.
                "items": {"type": "array", "minItems": 3, "maxItems": 3,
                          "items": {"type": "number", "minimum": 0, "maximum": 1}},
            },
            "power": {"type": "number", "minimum": 2, "maximum": 8},
            "wave": {
                "type": "object",
                "properties": {
                    "count": {"type": "integer", "minimum": 2, "maximum": max(2, segments // 4)},
                    "amount": {"type": "number", "exclusiveMinimum": 0, "maximum": 0.2},
                },
                "required": ["count", "amount"],
                "additionalProperties": False,
            },
        },
        "required": ["op", "axis", "sections", "power", "segments"],
        "additionalProperties": False,
    }


def with_refusal(schema: dict[str, Any]) -> dict[str, Any]:
    """Make refusal a disjoint reply, keeping Pydantic's local references at the root."""
    spec = {key: value for key, value in schema.items() if key != "$defs"}
    variants = spec["anyOf"].copy() if set(spec) == {"anyOf"} else [spec]
    variants.append({
        "type": "object",
        "properties": {"refusal": {"type": "string", "minLength": 1, "maxLength": 400}},
        "required": ["refusal"],
        "additionalProperties": False,
    })
    result = {"anyOf": variants}
    if "$defs" in schema:
        result["$defs"] = schema["$defs"]
    return result


def _closed(properties: dict[str, Any], optional: str | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "additionalProperties": False,
            "required": [key for key in properties if key != optional]}


def placements_schema(
    children: list[str], choices: dict[str, tuple[int, int]], *, allow_refusal: bool = True,
) -> dict[str, Any]:
    """One position per selecting joint, including parents that are themselves children."""
    rows = [
        _closed({"child": {"const": child}, "roll_deg": (
            {"enum": list(choices[child])} if child in choices
            else {"type": "number", "minimum": -360, "maximum": 360}
        )})
        for child in children
    ]
    joints = ({"type": "array", "prefixItems": rows, "minItems": len(rows), "maxItems": len(rows)}
              if rows else {"const": []})
    schema = _closed({"joints": joints})
    return with_refusal(schema) if allow_refusal else schema


def _features(part_id: str) -> dict[str, Any]:
    """Describe wiring only. Concrete parameter grammars follow the checked plan."""
    name = TypeAdapter(Identifier).json_schema()
    variants = []
    for op, spec in REGISTRY.items():
        if "build_primary" not in spec.passes:
            continue
        ports = _closed(dict.fromkeys(spec.inputs, name), spec.optional)
        variants.append(_closed({"id": name, "op": {"const": op}, "inputs": ports,
                                 "result": {"const": spec.result}}))
    return _closed({"part": {"const": part_id}, "method": {"const": "features"},
                    "operations": {"type": "array", "minItems": 1, "maxItems": MAX_NODES,
                                   "items": {"anyOf": variants}}, "output": name})


def _fragment_fields(schema: dict[str, Any]) -> None:
    """Feature replies have part dimensions but no caller-provided variable table."""
    for key in ("anyOf", "oneOf"):
        if key in schema:
            choices = [item for item in schema[key]
                       if item.get("$ref") != "#/$defs/Parameter" and item.get("type") != "null"]
            if len(choices) == 1:
                del schema[key]
                schema.update(choices[0])
            else:
                schema[key] = choices
    for value in schema.values():
        if isinstance(value, dict):
            _fragment_fields(value)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    _fragment_fields(item)


def _require_variant(schema: dict[str, Any], required: str, *omit: str) -> dict[str, Any]:
    properties = {key: value for key, value in schema["properties"].items() if key not in omit}
    return {**schema, "properties": properties, "required": [*schema.get("required", []), required]}


def fragment_schema(
    feature: Feature, revolve_axes: list[str], *, allow_refusal: bool = True,
) -> dict[str, Any]:
    """One already typed node. Never offer an operation name or a change to its links."""
    spec = REGISTRY[feature.op]
    params = spec.params.model_json_schema()
    definitions = params.pop("$defs", {})
    definitions.pop("Parameter", None)
    _fragment_fields(params)
    properties = params["properties"]
    if "segments" in properties:
        properties["segments"] = {"enum": list(recipe_caps().segments)}
    if feature.op == "difference":
        if "tool" in feature.inputs:
            del properties["bore"], definitions["Bore"]
        else:
            params = _require_variant(params, "bore", "offset_m")
            params["properties"]["material_from"] = {"const": "body"}
            bore = definitions["Bore"]
            bore["properties"]["segments"] = {"enum": list(recipe_caps().segments)}
            through = {**bore, "properties": {k: v for k, v in bore["properties"].items() if k != "depth_m"}}
            through["properties"]["mode"] = {"const": "through"}
            blind = _require_variant(bore, "depth_m")
            blind["properties"]["mode"] = {"const": "blind"}
            definitions["Bore"] = {"anyOf": [through, blind]}
    if feature.op == "intersection":
        properties.pop("allow_empty")
    if feature.op == "sweep":
        if "profile" in feature.inputs:
            del properties["profile2d"]
            definitions = {k: v for k, v in definitions.items() if k in {"Path3D", "PathNode", "SectionKey"}}
        else:
            params = _require_variant(params, "profile2d")
    if feature.op in ("extrude", "profile"):
        if "profile" in feature.inputs:
            del properties["outline"], properties["profile2d"]
            definitions = {key: value for key, value in definitions.items() if key == "Fraction"}
        else:
            params = {"anyOf": [_require_variant(params, "outline", "profile2d"),
                                _require_variant(params, "profile2d", "outline")]}
    if feature.op == "revolve":
        # A partial sweep can fit a non-square envelope without stretching a ring.
        variants = []
        for source in (_require_variant(params, "radii", "profile"),
                       _require_variant(params, "profile", "radii", "depth_m")):
            if revolve_axes:
                variants.append({**source, "properties": {**source["properties"], "axis": {"enum": revolve_axes}}})
            other = [a for a in "xyz" if a not in revolve_axes]
            if other:
                partial = _require_variant(source, "angle_deg")
                partial["properties"].update(axis={"enum": other},
                                             angle_deg={"type": "number", "exclusiveMinimum": 0,
                                                        "exclusiveMaximum": 360})
                variants.append(partial)
        params = {"anyOf": variants}
    fields = {"params": params}
    if spec.selector and "mask" not in feature.inputs:
        selector = TypeAdapter(Selector).json_schema()
        definitions.update(selector.pop("$defs", {}))
        fields["selector"] = selector
    schema = _closed(fields)
    if definitions:
        schema["$defs"] = definitions
    return with_refusal(schema) if allow_refusal else schema


def geometry_schema(
    part_id: str,
    *,
    revolve_axes: list[str] | None = None,
    decided_method: str | None = None,
    allow_refusal: bool = True,
) -> dict[str, Any]:
    """JSON Schema accepting one closed solid for ``part_id`` (optionally narrowed by ``decided_method``)."""
    part = {"const": part_id}
    procedural = {"part": part, "method": {"const": "procedural"}}
    mesh_variant: dict[str, Any] = {
        "type": "object",
        "properties": {
            "part": part,
            "method": {"const": "mesh"},
            "vertices": {"type": "array", "minItems": 4, "maxItems": DIRECT_LIMIT[0], "items": {
                "type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"},
            }},
            "faces": {"type": "array", "minItems": 4, "maxItems": DIRECT_LIMIT[1], "items": _INDEX_TRIPLE},
        },
        "required": ["part", "method", "vertices", "faces"],
        "additionalProperties": False,
    }

    def variant(base: dict[str, Any], edge: dict[str, Any] | None = None) -> dict[str, Any]:
        # Edge treatment applies to extrusions only, so it appears in those
        # variants alone; a revolve or loft carrying edge is not expressible.
        properties: dict[str, Any] = {**procedural, "base": base, "mirror": _AXIS}
        if edge is not None:
            properties["edge"] = edge
        return {
            "type": "object",
            "properties": properties,
            "required": ["part", "method", "base"],
            "additionalProperties": False,
        }

    axes = list("xyz") if revolve_axes is None else revolve_axes
    include_mesh = decided_method in (None, "extrude", "mesh")
    include_extrude = decided_method in (None, "extrude")
    include_revolve = bool(axes) and decided_method in (None, "revolve")
    include_loft = decided_method in (None, "loft")

    variants: list[dict[str, Any]] = []
    if include_mesh:
        variants.append(mesh_variant)
    if include_extrude:
        variants.append(variant(_extrude(None)))
        variants.append(variant(_extrude(None), _BEVEL))
        variants.append(variant(_curve_extrude(None)))
        for steps in range(2, 9):
            variants.append(variant(_extrude(steps), _round(steps)))
            variants.append(variant(_curve_extrude(steps), _round(steps)))
    if include_revolve:
        for segments in recipe_caps().segments:
            variants.append(variant(_revolve(segments, axes, evenly_spaced=True)))
            variants.append(variant(_revolve(segments, axes, evenly_spaced=False)))
    if include_loft:
        variants.extend(variant(_loft(segments)) for segments in recipe_caps().segments)
    variants.append(_features(part_id))
    schema = {"anyOf": variants}
    return with_refusal(schema) if allow_refusal else schema
