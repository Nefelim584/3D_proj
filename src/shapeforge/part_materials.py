"""Strict per-part PBR materials for assembly parts.

One material description is produced independently for each part in an
assembly. There is no preset table and no material-name selection: a model must
send the numeric surface parameters and, optionally, one procedural texture
pattern.

Wire format (all lengths are meters)::

    {
      "base_color": "#rrggbb",          # required, CSS hex, opaque
      "roughness": 0.0,                  # required, 0 .. 1
      "metallic": 0.0,                   # required, 0 .. 1
      "texture": null | {                # optional; null is the same as absent
        "pattern": {"op": "noise", "scale_m": [x, y, z]},
        "color": "#rrggbb",              # required texture tint
        "roughness": 0.5,                # required texture roughness, 0 .. 1
        "relief_m": 0.002                # required bump height, 0 .. 0.01
      }
    }

The pattern object is discriminated by ``op``:

* ``{"op": "noise", "scale_m": [x, y, z]}`` — feature size per axis.
* ``{"op": "bands", "axis": "x" | "y" | "z", "spacing_m": 0.1,
  "distortion": 0.0}`` — ``axis`` is the direction the bands run; ``distortion``
  warps them and is in ``0 .. 1``.
* ``{"op": "weave", "axis": "x" | "y" | "z", "spacing_m": 0.1}`` — ``axis`` is
  normal to the principal weave plane.

Every object accepts exactly the keys shown above. Unknown keys, booleans used
as numbers, numeric strings, non-finite values, colors outside the opaque CSS
``#RRGGBB`` form, and values outside the physical ranges are rejected. Lengths
``scale_m`` and ``spacing_m`` must be between ``0.00005`` and ``10`` meters;
``relief_m`` must be between ``0`` and ``0.01`` meters.

:meth:`PartMaterial.to_dict` is the canonical serialization: colors are
lower-case, numbers are floats, ``scale_m`` is a fresh list, and ``texture`` is
omitted when the material has none. :func:`srgb_to_linear` reuses the same
validated CSS hex syntax and returns opaque linear RGBA with alpha ``1.0``.

This module uses only the standard library so it also runs inside Blender's
bundled Python.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "COORD_SOURCES",
    "Bands",
    "MaterialCoordinates",
    "Noise",
    "PartMaterial",
    "PartMaterialError",
    "PartTexture",
    "Weave",
    "parse_material_coordinates",
    "parse_part_material",
    "srgb_to_linear",
]

# Physically useful model-space features: tiny grain through large panels.
_MIN_LENGTH_M = 0.00005
_MAX_LENGTH_M = 10.0
_MAX_RELIEF_M = 0.01

_HEX_COLOR = re.compile(r"#[0-9a-fA-F]{6}")
_AXES = frozenset({"x", "y", "z"})
_OP_NAMES = ("bands", "noise", "weave")
COORD_SOURCES = ("local_meters", "profile", "uv", "planar", "triplanar")
_COORD_SOURCE_SET = frozenset(COORD_SOURCES)
_UV_LAYER_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")


class PartMaterialError(ValueError):
    """A part-material payload does not satisfy the typed wire contract."""


def _number(value: object, label: str, *, minimum: float, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PartMaterialError(f"{label} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise PartMaterialError(f"{label} must be a finite number") from exc
    if not math.isfinite(number):
        raise PartMaterialError(f"{label} must be a finite number")
    if not minimum <= number <= maximum:
        raise PartMaterialError(f"{label} must be between {minimum:g} and {maximum:g}")
    return number


def _unit(value: object, label: str) -> float:
    return _number(value, label, minimum=0.0, maximum=1.0)


def _length(value: object, label: str) -> float:
    return _number(value, label, minimum=_MIN_LENGTH_M, maximum=_MAX_LENGTH_M)


def _color(value: object, label: str) -> str:
    if not isinstance(value, str) or _HEX_COLOR.fullmatch(value) is None:
        raise PartMaterialError(f"{label} must be a #RRGGBB hex color")
    return value.lower()


def _scale_m(value: object, label: str) -> tuple[float, float, float]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence) or len(value) != 3:
        raise PartMaterialError(f"{label} must be a three-number [x, y, z] array")
    return (
        _length(value[0], f"{label}[0]"),
        _length(value[1], f"{label}[1]"),
        _length(value[2], f"{label}[2]"),
    )


def _axis(value: object, label: str) -> str:
    if not isinstance(value, str) or value not in _AXES:
        raise PartMaterialError(f"{label} must be one of x, y, z")
    return value


def _object(value: object, label: str) -> Mapping[Any, Any]:
    if not isinstance(value, Mapping):
        raise PartMaterialError(f"{label} must be a JSON object")
    return value


def _keys(value: Mapping[Any, Any], label: str, *, required: set[str], allowed: set[str]) -> None:
    actual = set(value)
    missing = required - actual
    if missing:
        names = ", ".join(sorted(missing))
        raise PartMaterialError(f"{label} is missing required field(s): {names}")
    unknown = actual - allowed
    if unknown:
        names = ", ".join(sorted(repr(key) for key in unknown))
        raise PartMaterialError(f"{label} has unexpected field(s): {names}")


@dataclass(frozen=True, slots=True)
class Noise:
    """Isotropic noise whose feature size may differ on each local axis."""

    scale_m: tuple[float, float, float]
    op: str = "noise"

    def __post_init__(self) -> None:
        if self.op != "noise":
            raise PartMaterialError("pattern.op must be 'noise' for a Noise pattern")
        object.__setattr__(self, "scale_m", _scale_m(self.scale_m, "pattern.scale_m"))

    def to_dict(self) -> dict[str, Any]:
        return {"op": "noise", "scale_m": list(self.scale_m)}


@dataclass(frozen=True, slots=True)
class Bands:
    """Directional bands; ``axis`` is the direction the bands run."""

    axis: str
    spacing_m: float
    distortion: float
    op: str = "bands"

    def __post_init__(self) -> None:
        if self.op != "bands":
            raise PartMaterialError("pattern.op must be 'bands' for a Bands pattern")
        object.__setattr__(self, "axis", _axis(self.axis, "pattern.axis"))
        object.__setattr__(self, "spacing_m", _length(self.spacing_m, "pattern.spacing_m"))
        object.__setattr__(self, "distortion", _unit(self.distortion, "pattern.distortion"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "op": "bands",
            "axis": self.axis,
            "spacing_m": self.spacing_m,
            "distortion": self.distortion,
        }


@dataclass(frozen=True, slots=True)
class Weave:
    """Woven pattern; ``axis`` is normal to the principal weave plane."""

    axis: str
    spacing_m: float
    op: str = "weave"

    def __post_init__(self) -> None:
        if self.op != "weave":
            raise PartMaterialError("pattern.op must be 'weave' for a Weave pattern")
        object.__setattr__(self, "axis", _axis(self.axis, "pattern.axis"))
        object.__setattr__(self, "spacing_m", _length(self.spacing_m, "pattern.spacing_m"))

    def to_dict(self) -> dict[str, Any]:
        return {"op": "weave", "axis": self.axis, "spacing_m": self.spacing_m}


@dataclass(frozen=True, slots=True)
class MaterialCoordinates:
    """Explicit coordinate source for authored surface patterns, separate from bake UVs.

    ``local_meters`` samples local mesh space in metres; ``profile`` samples
    parametric arc-length/perimeter coordinates in metres; ``uv`` samples a
    named authored UV layer (never a temporary bake UV layer); ``planar``
    projects local metres onto the plane normal to ``axis``; ``triplanar``
    blends the three orthogonal local-metre projections by surface normal.
    """

    source: str = "local_meters"
    uv_layer: str | None = None
    axis: str | None = None
    blend: float | None = None
    scale_m: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.source, str) or self.source not in _COORD_SOURCE_SET:
            allowed = ", ".join(COORD_SOURCES)
            raise PartMaterialError(f"coordinates.source must be one of {allowed}")
        if self.uv_layer is not None:
            if self.source != "uv":
                raise PartMaterialError("coordinates.uv_layer is only allowed when source is 'uv'")
            if not isinstance(self.uv_layer, str):
                raise PartMaterialError("coordinates.uv_layer must be a valid UV layer name")
            if self.uv_layer.startswith("__sf_bake_uv_") or self.uv_layer == "SF_BakeUV":
                raise PartMaterialError("authored material coordinates may not reference an internal bake UV layer")
            if _UV_LAYER_NAME.fullmatch(self.uv_layer) is None:
                raise PartMaterialError("coordinates.uv_layer must be a valid UV layer name")
        if self.axis is not None:
            if self.source != "planar":
                raise PartMaterialError("coordinates.axis is only allowed when source is 'planar'")
            object.__setattr__(self, "axis", _axis(self.axis, "coordinates.axis"))
        if self.blend is not None:
            if self.source != "triplanar":
                raise PartMaterialError("coordinates.blend is only allowed when source is 'triplanar'")
            object.__setattr__(self, "blend", _unit(self.blend, "coordinates.blend"))
        if self.scale_m is not None:
            object.__setattr__(self, "scale_m", _length(self.scale_m, "coordinates.scale_m"))

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"source": self.source}
        if self.uv_layer is not None:
            data["uv_layer"] = self.uv_layer
        if self.axis is not None:
            data["axis"] = self.axis
        if self.blend is not None:
            data["blend"] = self.blend
        if self.scale_m is not None:
            data["scale_m"] = self.scale_m
        return data


def parse_material_coordinates(value: object) -> MaterialCoordinates:
    """Validate an authored material coordinate specification."""
    if isinstance(value, MaterialCoordinates):
        return value
    data = _object(value, "coordinates")
    _keys(
        data,
        "coordinates",
        required={"source"},
        allowed={"source", "uv_layer", "axis", "blend", "scale_m"},
    )
    return MaterialCoordinates(
        source=data["source"],
        uv_layer=data.get("uv_layer"),
        axis=data.get("axis"),
        blend=data.get("blend"),
        scale_m=data.get("scale_m"),
    )


@dataclass(frozen=True, slots=True)
class PartTexture:
    """One procedural pattern plus its tint, roughness, physical relief and coordinate source."""

    pattern: Noise | Bands | Weave
    color: str
    roughness: float
    relief_m: float
    coordinates: MaterialCoordinates | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.pattern, (Noise, Bands, Weave)):
            raise PartMaterialError("texture.pattern must be a Noise, Bands or Weave pattern")
        object.__setattr__(self, "color", _color(self.color, "texture.color"))
        object.__setattr__(self, "roughness", _unit(self.roughness, "texture.roughness"))
        object.__setattr__(
            self,
            "relief_m",
            _number(self.relief_m, "texture.relief_m", minimum=0.0, maximum=_MAX_RELIEF_M),
        )
        if self.coordinates is not None and not isinstance(self.coordinates, MaterialCoordinates):
            raise PartMaterialError("texture.coordinates must be a MaterialCoordinates or null")

    @property
    def effective_coordinates(self) -> MaterialCoordinates:
        return self.coordinates if self.coordinates is not None else MaterialCoordinates(source="local_meters")

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "pattern": self.pattern.to_dict(),
            "color": self.color,
            "roughness": self.roughness,
            "relief_m": self.relief_m,
        }
        if self.coordinates is not None:
            data["coordinates"] = self.coordinates.to_dict()
        return data


@dataclass(frozen=True, slots=True)
class PartMaterial:
    """PBR surface properties for one independent assembly part."""

    base_color: str
    roughness: float
    metallic: float
    texture: PartTexture | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_color", _color(self.base_color, "base_color"))
        object.__setattr__(self, "roughness", _unit(self.roughness, "roughness"))
        object.__setattr__(self, "metallic", _unit(self.metallic, "metallic"))
        if self.texture is not None and not isinstance(self.texture, PartTexture):
            raise PartMaterialError("texture must be a PartTexture or null")

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical JSON-compatible wire object.

        The optional ``texture`` key is omitted when there is no texture; the
        result always contains ``base_color``, ``roughness`` and ``metallic``.
        """
        data: dict[str, Any] = {
            "base_color": self.base_color,
            "roughness": self.roughness,
            "metallic": self.metallic,
        }
        if self.texture is not None:
            data["texture"] = self.texture.to_dict()
        return data


def _parse_pattern(value: object) -> Noise | Bands | Weave:
    data = _object(value, "pattern")
    op = data.get("op")
    if op == "noise":
        _keys(data, "pattern", required={"op", "scale_m"}, allowed={"op", "scale_m"})
        return Noise(scale_m=data["scale_m"])
    if op == "bands":
        _keys(
            data,
            "pattern",
            required={"op", "axis", "spacing_m", "distortion"},
            allowed={"op", "axis", "spacing_m", "distortion"},
        )
        return Bands(
            axis=data["axis"],
            spacing_m=data["spacing_m"],
            distortion=data["distortion"],
        )
    if op == "weave":
        _keys(
            data,
            "pattern",
            required={"op", "axis", "spacing_m"},
            allowed={"op", "axis", "spacing_m"},
        )
        return Weave(axis=data["axis"], spacing_m=data["spacing_m"])
    allowed = ", ".join(_OP_NAMES)
    raise PartMaterialError(f"pattern.op must be one of {allowed}")


def _parse_texture(value: object) -> PartTexture:
    data = _object(value, "texture")
    _keys(
        data,
        "texture",
        required={"pattern", "color", "roughness", "relief_m"},
        allowed={"pattern", "color", "roughness", "relief_m", "coordinates"},
    )
    coords_value = data.get("coordinates")
    coordinates = None if coords_value is None else parse_material_coordinates(coords_value)
    return PartTexture(
        pattern=_parse_pattern(data["pattern"]),
        color=data["color"],
        roughness=data["roughness"],
        relief_m=data["relief_m"],
        coordinates=coordinates,
    )


def parse_part_material(value: object) -> PartMaterial:
    """Validate a JSON-shaped part material or pass through a parsed one.

    The accepted wire object has exactly ``base_color``, ``roughness``,
    ``metallic`` and an optional ``texture``. ``texture`` may be absent or
    ``null``. Every nested object is strict about its keys.
    """
    if isinstance(value, PartMaterial):
        return value
    data = _object(value, "part material")
    _keys(
        data,
        "part material",
        required={"base_color", "roughness", "metallic"},
        allowed={"base_color", "roughness", "metallic", "texture"},
    )
    texture_value = data.get("texture")
    texture = None if texture_value is None else _parse_texture(texture_value)
    return PartMaterial(
        base_color=data["base_color"],
        roughness=data["roughness"],
        metallic=data["metallic"],
        texture=texture,
    )


def part_material_schema() -> dict[str, Any]:
    """Wire grammar from the same limits used by the local material parser."""
    def obj(properties: dict[str, Any], *, optional: str | None = None) -> dict[str, Any]:
        return {
            "type": "object", "properties": properties, "additionalProperties": False,
            "required": [key for key in properties if key != optional],
        }

    color = {"type": "string", "pattern": f"^{_HEX_COLOR.pattern}$"}
    unit = {"type": "number", "minimum": 0, "maximum": 1}
    length = {"type": "number", "minimum": _MIN_LENGTH_M, "maximum": _MAX_LENGTH_M}
    axes = {"enum": sorted(_AXES)}
    pattern = {"anyOf": [
        obj({"op": {"const": "noise"},
             "scale_m": {"type": "array", "items": length, "minItems": 3, "maxItems": 3}}),
        obj({"op": {"const": "bands"}, "axis": axes, "spacing_m": length, "distortion": unit}),
        obj({"op": {"const": "weave"}, "axis": axes, "spacing_m": length}),
    ]}
    texture = obj({
        "pattern": pattern, "color": color, "roughness": unit,
        "relief_m": {"type": "number", "minimum": 0, "maximum": _MAX_RELIEF_M},
    })
    return obj({
        "base_color": color, "roughness": unit, "metallic": unit,
        "texture": {"anyOf": [texture, {"type": "null"}]},
    }, optional="texture")


def srgb_to_linear(color: str) -> tuple[float, float, float, float]:
    """Convert an opaque ``#RRGGBB`` shade to linear RGBA for Blender.

    The returned alpha is always ``1.0``. The conversion follows the standard
    sRGB transfer function and is intentionally unrounded so callers can reuse
    the result in node graphs without losing precision.
    """
    normalized = _color(color, "color")
    channels = [int(normalized[index : index + 2], 16) / 255.0 for index in (1, 3, 5)]
    linear = [channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4 for channel in channels]
    return (linear[0], linear[1], linear[2], 1.0)


_NATURAL_TEXTURE_RE = re.compile(
    r"\b("
    r"wood|wooden|oak|walnut|pine|birch|maple|ash|beech|cedar|teak|mahogany|cherry|plywood|timber|lumber|"
    r"bamboo|cork|bark|"
    r"stone|marble|granite|slate|concrete|brick|terracotta|travertine|sandstone|limestone|"
    r"fabric|cloth|linen|cotton|wool|denim|canvas|tweed|burlap|velvet|suede|leather|rattan|wicker|woven|knit|"
    r"дерев\w*|дуб\w*|орех\w*|сосн\w*|бер[её]з\w*|бамбук\w*|"
    r"кам\w*|мрамор\w*|гранит\w*|бетон\w*|кирпич\w*|"
    r"ткан\w*|л[её]н|льн\w*|хлоп\w*|шерст\w*|кож\w*|ротанг\w*"
    r")\b",
    re.IGNORECASE,
)

_EXPLICIT_MATERIAL_RE = re.compile(
    r"\b("
    r"metal|metallic|steel|iron|aluminum|aluminium|brass|bronze|copper|chrome|titanium|gold|silver|tin|zinc|"
    r"plastic|acrylic|nylon|pvc|resin|polymer|rubber|silicone|foam|"
    r"glass|crystal|ceramic|porcelain|clay|plaster|paint|painted|enamel|lacquer|coating|varnish|matte|glossy|"
    r"метал\w*|стал\w*|желез\w*|алюмин\w*|латун\w*|бронз\w*|мед\w*|хром\w*|"
    r"пластик\w*|резин\w*|стекл\w*|керамик\w*|фарфор\w*|крас\w*|эмал\w*|лак\w*"
    r")\b",
    re.IGNORECASE,
)


def has_natural_surface_pattern(description: str) -> bool:
    """Whether a surface description names a naturally textured substrate (wood, stone, fabric, leather)."""
    return bool(description and _NATURAL_TEXTURE_RE.search(description))


def has_explicit_material(description: str) -> bool:
    """Whether a surface description names a physical substrate/material rather than only a colour."""
    return bool(description and (_NATURAL_TEXTURE_RE.search(description) or _EXPLICIT_MATERIAL_RE.search(description)))
