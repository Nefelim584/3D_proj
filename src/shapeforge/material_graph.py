"""F22: typed PBR material recipes, restricted shader graphs, coating stacks and physical validation.

Standard library only (plus :mod:`shapeforge.part_materials`), so host Python
and Blender's bundled Python share the exact same contracts, macro compiler,
graph validator and canonical serialization.

Design invariants:

* Small LLMs author high-level physical layers (:class:`MaterialRecipe`), never
  raw 100-socket Blender node graphs. Trusted macro operations compile a recipe
  into a bounded, validated :class:`MaterialGraph`.
* Existing ``PartMaterial`` payloads (uniform, ``noise``, ``bands``, ``weave``)
  convert losslessly into equivalent graphs; constant PBR channels stay
  constants (``is_constant=True``) and never spawn redundant bake textures.
* Coating layers (``primer``, ``paint``, ``varnish``, ``dirt``, ``wear``,
  ``chip``) compose physically: chips/wear reveal the full properties (color,
  roughness, metallic, normal) of the exposed lower layer rather than merely
  darkening RGB, and normals combine directionally via ``Bump`` chaining or
  normalized vector mixing rather than RGBA mixing.
* Modifying a coating layer (e.g. varnish) never alters the substrate layer's
  digest or nodes.
* Physical audit checks ranges, relief ceilings, pattern contrast and active
  reachability: a disconnected pattern or mask node never counts as visible.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .part_materials import (
    Bands,
    MaterialCoordinates,
    Noise,
    PartMaterial,
    PartMaterialError,
    Weave,
    parse_material_coordinates,
    parse_part_material,
    srgb_to_linear,
)

__all__ = [
    "ALLOWED_NODE_TYPES",
    "BAKE_OUTPUT_SPECS",
    "COATING_KINDS",
    "MASK_KINDS",
    "MATERIAL_GRAPH_VERSION",
    "MATERIAL_RECIPE_VERSION",
    "MAX_COATINGS",
    "MAX_GRAPH_LINKS",
    "MAX_GRAPH_NODES",
    "MAX_PROCEDURAL_SAMPLES",
    "MAX_REGIONS",
    "SUBSTRATE_KINDS",
    "SUBSTRATE_PATTERNS",
    "CoatingLayer",
    "GraphLink",
    "GraphNode",
    "GroupInputSpec",
    "MaskSpec",
    "MaterialGraph",
    "MaterialGraphError",
    "MaterialRecipe",
    "OutputChannel",
    "PhysicalAuditReport",
    "RegionAssignment",
    "SubstrateLayer",
    "VariationSpec",
    "compile_material_recipe",
    "compile_micro_detail_material",
    "compile_texture_set_material",
    "layered_material_schema",
    "load_material_sidecar",
    "parse_material_graph",
    "parse_material_recipe",
    "part_material_to_graph",
    "part_material_to_recipe",
    "recipe_from_llm_layers",
    "save_material_sidecar",
    "texture_image_id",
    "validate_material_graph",
    "validate_physical_consistency",
]

MATERIAL_RECIPE_VERSION = 1
MATERIAL_GRAPH_VERSION = 1

MAX_GRAPH_NODES = 128
MAX_GRAPH_LINKS = 256
MAX_PROCEDURAL_SAMPLES = 24
MAX_COATINGS = 8
MAX_REGIONS = 16
MAX_RELIEF_M = 0.01
MIN_SCALE_M = 0.00005
MAX_SCALE_M = 10.0

_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,63}$")
_HEX_RE = re.compile(r"#[0-9a-fA-F]{6}")
_AXES = frozenset({"x", "y", "z"})

SUBSTRATE_KINDS = (
    "wood",
    "metal",
    "fabric",
    "stone",
    "ceramic",
    "plastic",
    "rubber",
    "leather",
    "generic",
)
SUBSTRATE_PATTERNS = (
    "uniform",
    "wood_grain",
    "brushed_metal",
    "weave",
    "noise",
    "bands",
    "voronoi",
)
COATING_KINDS = ("primer", "paint", "varnish", "dirt", "wear", "chip")
MASK_KINDS = (
    "uniform",
    "noise",
    "voronoi",
    "wave",
    "curvature",
    "ao",
    "accessibility",
    "edge_distance",
    "orientation",
    "region",
    "contact",
    "image",
    "height_band",
)

# Restricted shader node set from F22 + group boundary interfaces.
SHADER_NODE_TYPES = frozenset({
    "Mapping",
    "Noise",
    "Voronoi",
    "Wave",
    "ColorRamp",
    "Math",
    "VectorMath",
    "Mix",
    "Bump",
    "NormalMap",
    "ImageTexture",
    "PrincipledBSDF",
})
ALLOWED_NODE_TYPES = SHADER_NODE_TYPES | frozenset({"GroupInput", "GroupOutput"})
SAMPLER_NODE_TYPES = frozenset({"Noise", "Voronoi", "Wave", "ImageTexture"})

# Explicit output channel specifications: color space and physical units.
BAKE_OUTPUT_SPECS: dict[str, dict[str, Any]] = {
    "base_color": {
        "socket_name": "Base Color",
        "socket_type": "RGBA",
        "colorspace": "sRGB",
        "units": "albedo_0_1",
        "linear_data": False,
    },
    "roughness": {
        "socket_name": "Roughness",
        "socket_type": "FLOAT",
        "colorspace": "Non-Color",
        "units": "roughness_0_1",
        "linear_data": True,
    },
    "metallic": {
        "socket_name": "Metallic",
        "socket_type": "FLOAT",
        "colorspace": "Non-Color",
        "units": "metallic_0_1",
        "linear_data": True,
    },
    "normal": {
        "socket_name": "Normal",
        "socket_type": "VECTOR",
        "colorspace": "Non-Color",
        "units": "unit_normal_xyz",
        "linear_data": True,
    },
    "height": {
        "socket_name": "Height",
        "socket_type": "FLOAT",
        "colorspace": "Non-Color",
        "units": "meters",
        "linear_data": True,
    },
    "ao": {
        "socket_name": "AO",
        "socket_type": "FLOAT",
        "colorspace": "Non-Color",
        "units": "occlusion_0_1",
        "linear_data": True,
    },
    "curvature": {
        "socket_name": "Curvature",
        "socket_type": "FLOAT",
        "colorspace": "Non-Color",
        "units": "curvature_signed_1_m",
        "linear_data": True,
    },
    "mask": {
        "socket_name": "Mask",
        "socket_type": "FLOAT",
        "colorspace": "Non-Color",
        "units": "mask_0_1",
        "linear_data": True,
    },
}

_MATH_OPS = frozenset({
    "ADD",
    "SUBTRACT",
    "MULTIPLY",
    "DIVIDE",
    "POWER",
    "MINIMUM",
    "MAXIMUM",
    "SINE",
    "COSINE",
    "FLOOR",
    "MODULO",
    "ABSOLUTE",
    "SMOOTH_MIN",
    "GREATER_THAN",
    "LESS_THAN",
})
_VECTOR_MATH_OPS = frozenset({
    "ADD",
    "SUBTRACT",
    "MULTIPLY",
    "SCALE",
    "NORMALIZE",
    "ABSOLUTE",
    "DOT_PRODUCT",
    "CROSS_PRODUCT",
    "LENGTH",
})
_MIX_DATA_TYPES = frozenset({"FLOAT", "RGBA", "VECTOR"})
_WAVE_TYPES = frozenset({"BANDS", "RINGS"})
_WAVE_DIRS = frozenset({"X", "Y", "Z", "DIAGONAL", "SPHERICAL"})
_VORONOI_FEATURES = frozenset({"F1", "F2", "SMOOTH_F1", "DISTANCE_TO_EDGE"})
_SOCKET_TYPES = frozenset({"FLOAT", "RGBA", "VECTOR", "SHADER"})

# Socket tables per shader node type: {node_type: (inputs_dict, outputs_dict)}.
# Mix sockets depend on params["data_type"] and are resolved dynamically.
_NODE_SOCKETS: dict[str, tuple[dict[str, str], dict[str, str]]] = {
    "Mapping": (
        {"Vector": "VECTOR", "Location": "VECTOR", "Rotation": "VECTOR", "Scale": "VECTOR"},
        {"Vector": "VECTOR"},
    ),
    "Noise": (
        {
            "Vector": "VECTOR",
            "Scale": "FLOAT",
            "Detail": "FLOAT",
            "Roughness": "FLOAT",
            "Distortion": "FLOAT",
        },
        {"Fac": "FLOAT", "Color": "RGBA"},
    ),
    "Voronoi": (
        {"Vector": "VECTOR", "Scale": "FLOAT", "Randomness": "FLOAT"},
        {"Distance": "FLOAT", "Color": "RGBA", "Position": "VECTOR"},
    ),
    "Wave": (
        {
            "Vector": "VECTOR",
            "Scale": "FLOAT",
            "Distortion": "FLOAT",
            "Detail": "FLOAT",
            "Detail Scale": "FLOAT",
            "Detail Roughness": "FLOAT",
            "Phase Offset": "FLOAT",
        },
        {"Fac": "FLOAT", "Color": "RGBA"},
    ),
    "ColorRamp": ({"Fac": "FLOAT"}, {"Color": "RGBA", "Alpha": "FLOAT"}),
    "Math": ({"Value": "FLOAT", "Value_001": "FLOAT", "Value_002": "FLOAT"}, {"Value": "FLOAT"}),
    "VectorMath": (
        {"Vector": "VECTOR", "Vector_001": "VECTOR", "Scale": "FLOAT"},
        {"Vector": "VECTOR", "Value": "FLOAT"},
    ),
    "Bump": (
        {"Strength": "FLOAT", "Distance": "FLOAT", "Height": "FLOAT", "Normal": "VECTOR"},
        {"Normal": "VECTOR"},
    ),
    "NormalMap": ({"Strength": "FLOAT", "Color": "RGBA"}, {"Normal": "VECTOR"}),
    "ImageTexture": (
        {"Vector": "VECTOR"},
        {
            "Color": "RGBA",
            "Alpha": "FLOAT",
            "Value": "FLOAT",
            "R": "FLOAT",
            "G": "FLOAT",
            "B": "FLOAT",
        },
    ),
    "PrincipledBSDF": (
        {
            "Base Color": "RGBA",
            "Metallic": "FLOAT",
            "Roughness": "FLOAT",
            "IOR": "FLOAT",
            "Alpha": "FLOAT",
            "Normal": "VECTOR",
            "Coat Weight": "FLOAT",
            "Coat Roughness": "FLOAT",
            "Coat IOR": "FLOAT",
            "Coat Normal": "VECTOR",
        },
        {"BSDF": "SHADER"},
    ),
}


class MaterialGraphError(ValueError):
    """A material recipe, shader graph or physical consistency rule was violated."""


# --------------------------------------------------------------------------- scalar validators


def _id(value: object, label: str) -> str:
    if not isinstance(value, str) or _ID_RE.fullmatch(value) is None:
        raise MaterialGraphError(f"{label} must be a valid identifier (1..64 chars)")
    return value


def _num(value: object, label: str, *, minimum: float, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MaterialGraphError(f"{label} must be a finite number")
    num = float(value)
    if not math.isfinite(num) or not minimum <= num <= maximum:
        raise MaterialGraphError(f"{label} must be between {minimum:g} and {maximum:g}")
    return num


def _unit(value: object, label: str) -> float:
    return _num(value, label, minimum=0.0, maximum=1.0)


def _hex_color(value: object, label: str) -> str:
    if not isinstance(value, str) or _HEX_RE.fullmatch(value) is None:
        raise MaterialGraphError(f"{label} must be a #RRGGBB hex color")
    return value.lower()


def _scale3(value: object, label: str) -> tuple[float, float, float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        s = _num(value, label, minimum=MIN_SCALE_M, maximum=MAX_SCALE_M)
        return (s, s, s)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 3:
        raise MaterialGraphError(f"{label} must be a positive length or 3-number [x, y, z] array")
    return (
        _num(value[0], f"{label}[0]", minimum=MIN_SCALE_M, maximum=MAX_SCALE_M),
        _num(value[1], f"{label}[1]", minimum=MIN_SCALE_M, maximum=MAX_SCALE_M),
        _num(value[2], f"{label}[2]", minimum=MIN_SCALE_M, maximum=MAX_SCALE_M),
    )


def _vec3_nonneg(value: object, label: str, *, maximum: float = 10.0) -> tuple[float, float, float]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 3:
        raise MaterialGraphError(f"{label} must be a 3-number array")
    return (
        _num(value[0], f"{label}[0]", minimum=0.0, maximum=maximum),
        _num(value[1], f"{label}[1]", minimum=0.0, maximum=maximum),
        _num(value[2], f"{label}[2]", minimum=0.0, maximum=maximum),
    )


def _canonical_digest(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _color_distance_linear(c0: str, c1: str) -> float:
    a = srgb_to_linear(c0)
    b = srgb_to_linear(c1)
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a[:3], b[:3], strict=True)))


# --------------------------------------------------------------------------- Recipe layer contracts


@dataclass(frozen=True, slots=True)
class VariationSpec:
    """Controlled per-instance coordinate jitter without duplicating the shader network."""

    enabled: bool = False
    offset_range_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_range_deg: float = 0.0
    scale_jitter: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise MaterialGraphError("variation.enabled must be a boolean")
        object.__setattr__(self, "offset_range_m", _vec3_nonneg(self.offset_range_m, "variation.offset_range_m"))
        object.__setattr__(
            self,
            "rotation_range_deg",
            _num(self.rotation_range_deg, "variation.rotation_range_deg", minimum=0.0, maximum=360.0),
        )
        object.__setattr__(
            self, "scale_jitter", _num(self.scale_jitter, "variation.scale_jitter", minimum=0.0, maximum=0.5),
        )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 0 <= self.seed <= 2**31 - 1:
            raise MaterialGraphError("variation.seed must be an integer in [0, 2^31 - 1]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "offset_range_m": list(self.offset_range_m),
            "rotation_range_deg": self.rotation_range_deg,
            "scale_jitter": self.scale_jitter,
            "seed": self.seed,
        }


@dataclass(frozen=True, slots=True)
class MaskSpec:
    """Procedural, geometric (AO/curvature) or image mask controlling a coating layer."""

    kind: str = "uniform"
    scale_m: tuple[float, float, float] = (0.1, 0.1, 0.1)
    threshold: float = 0.5
    softness: float = 0.15
    strength: float = 1.0
    invert: bool = False
    axis: str | None = None
    image_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or self.kind not in MASK_KINDS:
            raise MaterialGraphError(f"mask.kind must be one of {', '.join(MASK_KINDS)}")
        object.__setattr__(self, "scale_m", _scale3(self.scale_m, "mask.scale_m"))
        object.__setattr__(self, "threshold", _unit(self.threshold, "mask.threshold"))
        object.__setattr__(self, "softness", _num(self.softness, "mask.softness", minimum=0.001, maximum=1.0))
        object.__setattr__(self, "strength", _unit(self.strength, "mask.strength"))
        if not isinstance(self.invert, bool):
            raise MaterialGraphError("mask.invert must be a boolean")
        if self.axis is not None and (not isinstance(self.axis, str) or self.axis not in _AXES):
            raise MaterialGraphError("mask.axis must be x, y or z")
        if self.kind == "image":
            if not self.image_id or not isinstance(self.image_id, str):
                raise MaterialGraphError("image mask requires a non-empty image_id")
            _id(self.image_id, "mask.image_id")
        elif self.image_id is not None:
            raise MaterialGraphError("mask.image_id is only allowed when mask.kind is 'image'")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "scale_m": list(self.scale_m),
            "threshold": self.threshold,
            "softness": self.softness,
            "strength": self.strength,
            "invert": self.invert,
        }
        if self.axis is not None:
            out["axis"] = self.axis
        if self.image_id is not None:
            out["image_id"] = self.image_id
        return out


@dataclass(frozen=True, slots=True)
class SubstrateLayer:
    """Base physical material substrate (wood, metal, fabric, stone, ceramic, etc.)."""

    kind: str
    base_color: str
    roughness: float
    metallic: float
    pattern: str = "uniform"
    secondary_color: str | None = None
    secondary_roughness: float | None = None
    scale_m: tuple[float, float, float] = (0.1, 0.1, 0.1)
    axis: str = "z"
    distortion: float = 0.0
    relief_m: float = 0.0
    detail: float = 4.0

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or self.kind not in SUBSTRATE_KINDS:
            raise MaterialGraphError(f"substrate.kind must be one of {', '.join(SUBSTRATE_KINDS)}")
        object.__setattr__(self, "base_color", _hex_color(self.base_color, "substrate.base_color"))
        object.__setattr__(self, "roughness", _unit(self.roughness, "substrate.roughness"))
        object.__setattr__(self, "metallic", _unit(self.metallic, "substrate.metallic"))
        if not isinstance(self.pattern, str) or self.pattern not in SUBSTRATE_PATTERNS:
            raise MaterialGraphError(f"substrate.pattern must be one of {', '.join(SUBSTRATE_PATTERNS)}")
        if self.secondary_color is not None:
            object.__setattr__(self, "secondary_color", _hex_color(self.secondary_color, "substrate.secondary_color"))
        if self.secondary_roughness is not None:
            object.__setattr__(
                self, "secondary_roughness", _unit(self.secondary_roughness, "substrate.secondary_roughness"),
            )
        object.__setattr__(self, "scale_m", _scale3(self.scale_m, "substrate.scale_m"))
        if not isinstance(self.axis, str) or self.axis not in _AXES:
            raise MaterialGraphError("substrate.axis must be one of x, y, z")
        object.__setattr__(self, "distortion", _unit(self.distortion, "substrate.distortion"))
        object.__setattr__(
            self, "relief_m", _num(self.relief_m, "substrate.relief_m", minimum=0.0, maximum=MAX_RELIEF_M),
        )
        object.__setattr__(self, "detail", _num(self.detail, "substrate.detail", minimum=0.0, maximum=12.0))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "base_color": self.base_color,
            "roughness": self.roughness,
            "metallic": self.metallic,
            "pattern": self.pattern,
            "scale_m": list(self.scale_m),
            "axis": self.axis,
            "distortion": self.distortion,
            "relief_m": self.relief_m,
            "detail": self.detail,
        }
        if self.secondary_color is not None:
            out["secondary_color"] = self.secondary_color
        if self.secondary_roughness is not None:
            out["secondary_roughness"] = self.secondary_roughness
        return out

    def digest(self) -> str:
        return _canonical_digest(self.to_dict())


@dataclass(frozen=True, slots=True)
class CoatingLayer:
    """One surface coating or aging layer applied over the lower stack."""

    id: str
    kind: str
    roughness: float
    color: str | None = None
    metallic: float = 0.0
    opacity: float = 1.0
    coat_weight: float = 0.0
    ior: float = 1.5
    relief_m: float = 0.0
    expose_layer: str | None = None
    mask: MaskSpec | None = None

    def __post_init__(self) -> None:
        _id(self.id, "coating.id")
        if not isinstance(self.kind, str) or self.kind not in COATING_KINDS:
            raise MaterialGraphError(f"coating.kind must be one of {', '.join(COATING_KINDS)}")
        object.__setattr__(self, "roughness", _unit(self.roughness, f"coating[{self.id}].roughness"))
        if self.color is not None:
            object.__setattr__(self, "color", _hex_color(self.color, f"coating[{self.id}].color"))
        elif self.kind in ("primer", "paint", "dirt"):
            raise MaterialGraphError(f"coating {self.id!r} of kind {self.kind!r} requires color")
        object.__setattr__(self, "metallic", _unit(self.metallic, f"coating[{self.id}].metallic"))
        object.__setattr__(self, "opacity", _unit(self.opacity, f"coating[{self.id}].opacity"))
        object.__setattr__(self, "coat_weight", _unit(self.coat_weight, f"coating[{self.id}].coat_weight"))
        object.__setattr__(self, "ior", _num(self.ior, f"coating[{self.id}].ior", minimum=1.0, maximum=2.5))
        object.__setattr__(
            self, "relief_m", _num(self.relief_m, f"coating[{self.id}].relief_m", minimum=0.0, maximum=MAX_RELIEF_M),
        )
        if self.kind == "varnish" and self.coat_weight == 0.0:
            object.__setattr__(self, "coat_weight", self.opacity if self.opacity > 0.0 else 1.0)
        if self.expose_layer is not None:
            if self.expose_layer not in ("substrate", "previous"):
                raise MaterialGraphError("coating.expose_layer must be 'substrate' or 'previous'")
            if self.kind not in ("wear", "chip"):
                raise MaterialGraphError("coating.expose_layer is only allowed on 'wear' or 'chip' layers")
        elif self.kind == "chip":
            # Chips always expose a real underlying physical layer rather than merely darkening RGB.
            object.__setattr__(self, "expose_layer", "substrate")
        if self.mask is not None and not isinstance(self.mask, MaskSpec):
            raise MaterialGraphError("coating.mask must be a MaskSpec or None")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "kind": self.kind,
            "roughness": self.roughness,
            "metallic": self.metallic,
            "opacity": self.opacity,
            "coat_weight": self.coat_weight,
            "ior": self.ior,
            "relief_m": self.relief_m,
        }
        if self.color is not None:
            out["color"] = self.color
        if self.expose_layer is not None:
            out["expose_layer"] = self.expose_layer
        if self.mask is not None:
            out["mask"] = self.mask.to_dict()
        return out

    def digest(self) -> str:
        return _canonical_digest(self.to_dict())


@dataclass(frozen=True, slots=True)
class RegionAssignment:
    """Bind a named surface region of one part to a shared material ID."""

    region: str
    material_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.region, str) or not self.region.strip() or len(self.region) > 128:
            raise MaterialGraphError("region assignment requires a non-empty region name")
        _id(self.material_id, "region.material_id")

    def to_dict(self) -> dict[str, str]:
        return {"region": self.region, "material_id": self.material_id}


@dataclass(frozen=True, slots=True)
class MaterialRecipe:
    """Versioned high-level layered PBR material specification."""

    id: str
    substrate: SubstrateLayer
    version: int = MATERIAL_RECIPE_VERSION
    physical_scale_m: float = 1.0
    coordinates: MaterialCoordinates = MaterialCoordinates(source="local_meters")
    coatings: tuple[CoatingLayer, ...] = ()
    variation: VariationSpec = VariationSpec()
    outputs: tuple[str, ...] = tuple(BAKE_OUTPUT_SPECS)
    require_visible_pattern: bool = False
    regions: tuple[RegionAssignment, ...] = ()

    def __post_init__(self) -> None:
        _id(self.id, "recipe.id")
        if isinstance(self.version, bool) or self.version != MATERIAL_RECIPE_VERSION:
            raise MaterialGraphError(f"unsupported MaterialRecipe version {self.version!r}")
        if not isinstance(self.substrate, SubstrateLayer):
            raise MaterialGraphError("recipe.substrate must be a SubstrateLayer")
        object.__setattr__(
            self,
            "physical_scale_m",
            _num(self.physical_scale_m, "recipe.physical_scale_m", minimum=0.001, maximum=100.0),
        )
        if not isinstance(self.coordinates, MaterialCoordinates):
            raise MaterialGraphError("recipe.coordinates must be a MaterialCoordinates")
        if len(self.coatings) > MAX_COATINGS:
            raise MaterialGraphError(f"recipe exceeds maximum of {MAX_COATINGS} coating layers")
        seen_ids: set[str] = set()
        for coating in self.coatings:
            if not isinstance(coating, CoatingLayer):
                raise MaterialGraphError("recipe.coatings entries must be CoatingLayer")
            if coating.id in seen_ids:
                raise MaterialGraphError(f"duplicate coating id {coating.id!r}")
            seen_ids.add(coating.id)
        if not isinstance(self.variation, VariationSpec):
            raise MaterialGraphError("recipe.variation must be a VariationSpec")
        if not self.outputs or any(out not in BAKE_OUTPUT_SPECS for out in self.outputs):
            raise MaterialGraphError(f"recipe.outputs must be a subset of {', '.join(BAKE_OUTPUT_SPECS)}")
        if len(self.regions) > MAX_REGIONS:
            raise MaterialGraphError(f"recipe exceeds maximum of {MAX_REGIONS} region assignments")
        seen_regions: set[str] = set()
        for assign in self.regions:
            if not isinstance(assign, RegionAssignment):
                raise MaterialGraphError("recipe.regions entries must be RegionAssignment")
            if assign.region in seen_regions:
                raise MaterialGraphError(f"duplicate region assignment for {assign.region!r}")
            seen_regions.add(assign.region)

    def with_coating_updated(self, coating_id: str, **updates: Any) -> MaterialRecipe:
        """Return a new recipe updating one coating layer without touching the substrate."""
        found = False
        new_coatings: list[CoatingLayer] = []
        for coating in self.coatings:
            if coating.id == coating_id:
                new_coatings.append(replace(coating, **updates))
                found = True
            else:
                new_coatings.append(coating)
        if not found:
            raise MaterialGraphError(f"coating {coating_id!r} not found in recipe {self.id!r}")
        return replace(self, coatings=tuple(new_coatings))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "version": self.version,
            "id": self.id,
            "physical_scale_m": self.physical_scale_m,
            "coordinates": self.coordinates.to_dict(),
            "substrate": self.substrate.to_dict(),
            "coatings": [c.to_dict() for c in self.coatings],
            "variation": self.variation.to_dict(),
            "outputs": list(self.outputs),
            "require_visible_pattern": self.require_visible_pattern,
        }
        if self.regions:
            out["regions"] = [r.to_dict() for r in self.regions]
        return out

    def digest(self) -> str:
        return _canonical_digest(self.to_dict())


# --------------------------------------------------------------------------- Typed shader graph contracts


@dataclass(frozen=True, slots=True)
class GroupInputSpec:
    """One named editable input exposed on the compiled Blender NodeGroup."""

    name: str
    socket_type: str
    default: Any
    minimum: float | None = None
    maximum: float | None = None
    layer: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise MaterialGraphError("group input name must be non-empty")
        if self.socket_type not in _SOCKET_TYPES or self.socket_type == "SHADER":
            raise MaterialGraphError(f"invalid group input socket_type {self.socket_type!r}")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "socket_type": self.socket_type,
            "default": list(self.default) if isinstance(self.default, tuple) else self.default,
        }
        if self.minimum is not None:
            out["minimum"] = self.minimum
        if self.maximum is not None:
            out["maximum"] = self.maximum
        if self.layer is not None:
            out["layer"] = self.layer
        return out


@dataclass(frozen=True, slots=True)
class GraphNode:
    """One validated shader node inside a MaterialGraph."""

    id: str
    type: str
    params: dict[str, Any]
    layer: str | None = None

    def __post_init__(self) -> None:
        _id(self.id, "node.id")
        if self.type not in ALLOWED_NODE_TYPES:
            raise MaterialGraphError(
                f"node {self.id!r} uses disallowed type {self.type!r}; "
                f"allowed: {', '.join(sorted(SHADER_NODE_TYPES))}"
            )
        if not isinstance(self.params, Mapping):
            raise MaterialGraphError(f"node {self.id!r}.params must be an object")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"id": self.id, "type": self.type, "params": dict(self.params)}
        if self.layer is not None:
            out["layer"] = self.layer
        return out


@dataclass(frozen=True, slots=True)
class GraphLink:
    """Directed typed socket connection between two nodes."""

    from_node: str
    from_socket: str
    to_node: str
    to_socket: str

    def __post_init__(self) -> None:
        _id(self.from_node, "link.from_node")
        _id(self.to_node, "link.to_node")
        if not self.from_socket or not self.to_socket:
            raise MaterialGraphError("link sockets must be non-empty strings")
        if self.from_node == self.to_node:
            raise MaterialGraphError(f"self-link on node {self.from_node!r} is forbidden")

    def to_dict(self) -> dict[str, str]:
        return {
            "from_node": self.from_node,
            "from_socket": self.from_socket,
            "to_node": self.to_node,
            "to_socket": self.to_socket,
        }


@dataclass(frozen=True, slots=True)
class OutputChannel:
    """Typed bake output with explicit color space, physical units and constant-folding flag."""

    name: str
    socket_name: str
    socket_type: str
    colorspace: str
    units: str
    linear_data: bool
    is_constant: bool
    constant_value: Any = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "socket_name": self.socket_name,
            "socket_type": self.socket_type,
            "colorspace": self.colorspace,
            "units": self.units,
            "linear_data": self.linear_data,
            "is_constant": self.is_constant,
        }
        if self.is_constant and self.constant_value is not None:
            out["constant_value"] = (
                list(self.constant_value) if isinstance(self.constant_value, tuple) else self.constant_value
            )
        return out


@dataclass(frozen=True, slots=True)
class MaterialGraph:
    """Canonical validated PBR shader graph compiled into an editable Blender NodeGroup."""

    id: str
    version: int
    physical_scale_m: float
    coordinates: MaterialCoordinates
    inputs: tuple[GroupInputSpec, ...]
    nodes: tuple[GraphNode, ...]
    links: tuple[GraphLink, ...]
    outputs: dict[str, OutputChannel]
    layer_digests: dict[str, str]
    variation: VariationSpec = VariationSpec()
    require_visible_pattern: bool = False
    recipe: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def needs_bake_textures(self) -> bool:
        """True only when at least one PBR channel varies spatially (never for pure constants)."""
        return any(
            not ch.is_constant
            for name, ch in self.outputs.items()
            if name in ("base_color", "roughness", "metallic", "normal")
        )

    def nodes_in_layer(self, layer: str) -> tuple[GraphNode, ...]:
        return tuple(node for node in self.nodes if node.layer == layer)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "version": self.version,
            "id": self.id,
            "physical_scale_m": self.physical_scale_m,
            "coordinates": self.coordinates.to_dict(),
            "variation": self.variation.to_dict(),
            "require_visible_pattern": self.require_visible_pattern,
            "layer_digests": dict(sorted(self.layer_digests.items())),
            "inputs": [inp.to_dict() for inp in self.inputs],
            "nodes": [node.to_dict() for node in self.nodes],
            "links": [link.to_dict() for link in self.links],
            "outputs": {k: self.outputs[k].to_dict() for k in sorted(self.outputs)},
        }
        if self.recipe is not None:
            out["recipe"] = self.recipe
        if self.metadata:
            out["metadata"] = self.metadata
        return out

    def digest(self) -> str:
        return _canonical_digest(self.to_dict())


@dataclass(frozen=True, slots=True)
class PhysicalAuditReport:
    """Result of physical consistency, range, contrast and active-path auditing."""

    passed: bool
    violations: tuple[str, ...]
    warnings: tuple[str, ...]
    active_nodes: tuple[str, ...]
    disconnected_pattern_nodes: tuple[str, ...]
    active_samplers: int
    constant_outputs: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "violations": list(self.violations),
            "warnings": list(self.warnings),
            "active_node_count": len(self.active_nodes),
            "disconnected_pattern_nodes": list(self.disconnected_pattern_nodes),
            "active_samplers": self.active_samplers,
            "constant_outputs": list(self.constant_outputs),
        }


# --------------------------------------------------------------------------- Graph validation


def _node_socket_types(
    node: GraphNode,
    group_inputs: Mapping[str, str],
    group_outputs: Mapping[str, str],
) -> tuple[dict[str, str], dict[str, str]]:
    if node.type == "GroupInput":
        return {}, dict(group_inputs)
    if node.type == "GroupOutput":
        return dict(group_outputs), {}
    if node.type == "Mix":
        dtype = str(node.params.get("data_type", "FLOAT"))
        if dtype not in _MIX_DATA_TYPES:
            raise MaterialGraphError(f"node {node.id!r}: Mix data_type must be FLOAT, RGBA or VECTOR")
        return {"Factor": "FLOAT", "A": dtype, "B": dtype}, {"Result": dtype}
    return _NODE_SOCKETS[node.type]


def _sockets_compatible(src_type: str, dst_type: str) -> bool:
    if src_type == dst_type:
        return True
    # SHADER never converts to or from numeric data.
    if "SHADER" in (src_type, dst_type):
        return False
    # Scalar FLOAT broadcasts safely to RGBA or VECTOR; RGBA->FLOAT luminance is disallowed unless explicit.
    if src_type == "FLOAT" and dst_type in ("RGBA", "VECTOR"):
        return True
    return False


def _validate_node_params(node: GraphNode) -> None:
    p = node.params
    t = node.type
    if t == "Math":
        op = p.get("operation")
        if op not in _MATH_OPS:
            raise MaterialGraphError(f"node {node.id!r}: unsupported Math operation {op!r}")
        for key in ("Value", "Value_001", "Value_002"):
            if key in p:
                _num(p[key], f"{node.id}.{key}", minimum=-1e6, maximum=1e6)
    elif t == "VectorMath":
        op = p.get("operation")
        if op not in _VECTOR_MATH_OPS:
            raise MaterialGraphError(f"node {node.id!r}: unsupported VectorMath operation {op!r}")
        if "Scale" in p:
            _num(p["Scale"], f"{node.id}.Scale", minimum=-1e6, maximum=1e6)
        for key in ("Vector", "Vector_001"):
            if key in p:
                vec = p[key]
                if not isinstance(vec, Sequence) or isinstance(vec, (str, bytes)) or len(vec) != 3:
                    raise MaterialGraphError(f"{node.id}.{key} must be a 3-number vector")
                for i, c in enumerate(vec):
                    _num(c, f"{node.id}.{key}[{i}]", minimum=-1e6, maximum=1e6)
    elif t == "Noise":
        if "Scale" in p:
            _num(p["Scale"], f"{node.id}.Scale", minimum=0.001, maximum=1e5)
        if "Detail" in p:
            _num(p["Detail"], f"{node.id}.Detail", minimum=0.0, maximum=16.0)
        if "Roughness" in p:
            _unit(p["Roughness"], f"{node.id}.Roughness")
        if "Distortion" in p:
            _num(p["Distortion"], f"{node.id}.Distortion", minimum=0.0, maximum=16.0)
    elif t == "Voronoi":
        if "feature" in p and p["feature"] not in _VORONOI_FEATURES:
            raise MaterialGraphError(f"node {node.id!r}: invalid Voronoi feature {p['feature']!r}")
        if "Scale" in p:
            _num(p["Scale"], f"{node.id}.Scale", minimum=0.001, maximum=1e5)
        if "Randomness" in p:
            _unit(p["Randomness"], f"{node.id}.Randomness")
    elif t == "Wave":
        if "wave_type" in p and p["wave_type"] not in _WAVE_TYPES:
            raise MaterialGraphError(f"node {node.id!r}: invalid Wave type {p['wave_type']!r}")
        if "bands_direction" in p and p["bands_direction"] not in _WAVE_DIRS:
            raise MaterialGraphError(f"node {node.id!r}: invalid Wave direction {p['bands_direction']!r}")
        if "Scale" in p:
            _num(p["Scale"], f"{node.id}.Scale", minimum=0.001, maximum=1e5)
        if "Distortion" in p:
            _num(p["Distortion"], f"{node.id}.Distortion", minimum=0.0, maximum=32.0)
        if "Detail" in p:
            _num(p["Detail"], f"{node.id}.Detail", minimum=0.0, maximum=16.0)
    elif t == "ColorRamp":
        stops = p.get("stops")
        if not isinstance(stops, Sequence) or len(stops) < 2 or len(stops) > 16:
            raise MaterialGraphError(f"node {node.id!r}: ColorRamp requires 2..16 stops")
        prev_pos = -1.0
        for idx, stop in enumerate(stops):
            if not isinstance(stop, Mapping) or "position" not in stop or "color" not in stop:
                raise MaterialGraphError(f"node {node.id!r}.stops[{idx}] requires position and color")
            pos = _unit(stop["position"], f"{node.id}.stops[{idx}].position")
            if pos < prev_pos:
                raise MaterialGraphError(f"node {node.id!r}: ColorRamp stop positions must be non-decreasing")
            prev_pos = pos
            col = stop["color"]
            if not isinstance(col, Sequence) or isinstance(col, (str, bytes)) or len(col) != 4:
                raise MaterialGraphError(f"node {node.id!r}.stops[{idx}].color must be RGBA")
            for ch in col:
                _unit(ch, f"{node.id}.stops[{idx}].color")
    elif t == "Mix":
        dtype = p.get("data_type", "FLOAT")
        if dtype not in _MIX_DATA_TYPES:
            raise MaterialGraphError(f"node {node.id!r}: Mix data_type must be FLOAT, RGBA or VECTOR")
        blend_type = p.get("blend_type", "MIX")
        if blend_type not in ("MIX", "MULTIPLY"):
            raise MaterialGraphError(f"node {node.id!r}: Mix blend_type must be MIX or MULTIPLY")
        if "Factor" in p:
            _unit(p["Factor"], f"{node.id}.Factor")
    elif t == "Bump":
        if "Strength" in p:
            _unit(p["Strength"], f"{node.id}.Strength")
        if "Distance" in p:
            _num(p["Distance"], f"{node.id}.Distance", minimum=0.0, maximum=MAX_RELIEF_M)
    elif t == "NormalMap":
        if "Strength" in p:
            _num(p["Strength"], f"{node.id}.Strength", minimum=0.0, maximum=2.0)
    elif t == "ImageTexture":
        if "image_id" in p and p["image_id"] is not None:
            _id(p["image_id"], f"{node.id}.image_id")
        if "colorspace" in p and p["colorspace"] not in ("sRGB", "Non-Color"):
            raise MaterialGraphError(f"node {node.id!r}: ImageTexture colorspace must be 'sRGB' or 'Non-Color'")
        if "normal_convention" in p and p["normal_convention"] is not None:
            if p["normal_convention"] not in ("opengl", "directx"):
                raise MaterialGraphError(
                    f"node {node.id!r}: ImageTexture normal_convention must be 'opengl' or 'directx'"
                )
        if "packed_channels" in p and p["packed_channels"] is not None:
            pc = p["packed_channels"]
            if not isinstance(pc, Mapping) or not set(pc).issubset({"R", "G", "B"}):
                raise MaterialGraphError(f"node {node.id!r}: packed_channels keys must be a subset of R, G, B")
    elif t == "PrincipledBSDF":
        for unit_key in ("Metallic", "Roughness", "Alpha", "Coat Weight", "Coat Roughness"):
            if unit_key in p:
                _unit(p[unit_key], f"{node.id}.{unit_key}")
        for ior_key in ("IOR", "Coat IOR"):
            if ior_key in p:
                _num(p[ior_key], f"{node.id}.{ior_key}", minimum=1.0, maximum=2.5)
        if "Base Color" in p:
            col = p["Base Color"]
            if not isinstance(col, Sequence) or isinstance(col, (str, bytes)) or len(col) != 4:
                raise MaterialGraphError(f"{node.id}.Base Color must be RGBA")
            for ch in col:
                _unit(ch, f"{node.id}.Base Color")


def validate_material_graph(graph: MaterialGraph) -> list[str]:
    """Validate node types, socket types, parameter ranges, budgets, cycles and return topological order."""
    if graph.version != MATERIAL_GRAPH_VERSION:
        raise MaterialGraphError(f"unsupported MaterialGraph version {graph.version!r}")
    if len(graph.nodes) > MAX_GRAPH_NODES:
        raise MaterialGraphError(f"graph has {len(graph.nodes)} nodes; limit is {MAX_GRAPH_NODES}")
    if len(graph.links) > MAX_GRAPH_LINKS:
        raise MaterialGraphError(f"graph has {len(graph.links)} links; limit is {MAX_GRAPH_LINKS}")

    by_id: dict[str, GraphNode] = {}
    sampler_count = 0
    for node in graph.nodes:
        if node.id in by_id:
            raise MaterialGraphError(f"duplicate node id {node.id!r}")
        by_id[node.id] = node
        if node.type in SAMPLER_NODE_TYPES:
            sampler_count += 1
        _validate_node_params(node)
    if sampler_count > MAX_PROCEDURAL_SAMPLES:
        raise MaterialGraphError(
            f"graph uses {sampler_count} procedural/image samplers; limit is {MAX_PROCEDURAL_SAMPLES}"
        )

    if "input" not in by_id or by_id["input"].type != "GroupInput":
        raise MaterialGraphError("graph must define a GroupInput node with id 'input'")
    if "output" not in by_id or by_id["output"].type != "GroupOutput":
        raise MaterialGraphError("graph must define a GroupOutput node with id 'output'")

    group_input_sockets = {inp.name: inp.socket_type for inp in graph.inputs}
    group_output_sockets = {"BSDF": "SHADER"}
    for ch in graph.outputs.values():
        spec = BAKE_OUTPUT_SPECS.get(ch.name)
        if spec is None:
            raise MaterialGraphError(f"unknown output channel {ch.name!r}")
        if ch.colorspace != spec["colorspace"] or ch.linear_data != spec["linear_data"] or ch.units != spec["units"]:
            raise MaterialGraphError(
                f"output channel {ch.name!r} has mismatched colorspace/units "
                f"(expected {spec['colorspace']} / {spec['units']})"
            )
        group_output_sockets[ch.socket_name] = ch.socket_type

    socket_tables = {
        nid: _node_socket_types(node, group_input_sockets, group_output_sockets)
        for nid, node in by_id.items()
    }

    adj: dict[str, list[str]] = defaultdict(list)
    indegree: dict[str, int] = {nid: 0 for nid in by_id}
    occupied_inputs: set[tuple[str, str]] = set()

    for link in graph.links:
        if link.from_node not in by_id:
            raise MaterialGraphError(f"link references unknown source node {link.from_node!r}")
        if link.to_node not in by_id:
            raise MaterialGraphError(f"link references unknown target node {link.to_node!r}")
        _, src_outputs = socket_tables[link.from_node]
        dst_inputs, _ = socket_tables[link.to_node]
        if link.from_socket not in src_outputs:
            raise MaterialGraphError(
                f"node {link.from_node!r} ({by_id[link.from_node].type}) has no output socket {link.from_socket!r}"
            )
        if link.to_socket not in dst_inputs:
            raise MaterialGraphError(
                f"node {link.to_node!r} ({by_id[link.to_node].type}) has no input socket {link.to_socket!r}"
            )
        src_t = src_outputs[link.from_socket]
        dst_t = dst_inputs[link.to_socket]
        if not _sockets_compatible(src_t, dst_t):
            raise MaterialGraphError(
                f"incompatible socket types: {link.from_node}.{link.from_socket} ({src_t}) -> "
                f"{link.to_node}.{link.to_socket} ({dst_t})"
            )
        key = (link.to_node, link.to_socket)
        if key in occupied_inputs:
            raise MaterialGraphError(f"input socket {link.to_node}.{link.to_socket} has multiple incoming links")
        occupied_inputs.add(key)
        adj[link.from_node].append(link.to_node)
        indegree[link.to_node] += 1

    # Kahn topological sort -> cycle detection.
    queue: deque[str] = deque(sorted(nid for nid, deg in indegree.items() if deg == 0))
    topo: list[str] = []
    while queue:
        cur = queue.popleft()
        topo.append(cur)
        for nxt in sorted(adj[cur]):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)
    if len(topo) != len(by_id):
        raise MaterialGraphError("material graph contains a cycle")

    # Verify PrincipledBSDF feeds output.BSDF.
    bsdf_link = next(
        (lnk for lnk in graph.links if lnk.to_node == "output" and lnk.to_socket == "BSDF"),
        None,
    )
    if bsdf_link is None or by_id[bsdf_link.from_node].type != "PrincipledBSDF":
        raise MaterialGraphError("graph output.BSDF must be driven by a PrincipledBSDF node")

    return topo


def validate_physical_consistency(
    graph: MaterialGraph,
    *,
    require_visible_pattern: bool | None = None,
    min_pattern_contrast: float = 0.02,
) -> PhysicalAuditReport:
    """Audit active reachability, physical ranges, normal blending, relief and pattern visibility."""
    validate_material_graph(graph)
    by_id = {node.id: node for node in graph.nodes}
    need_pattern = graph.require_visible_pattern if require_visible_pattern is None else require_visible_pattern

    # Reverse BFS from GroupOutput -> exact active node set.
    incoming: dict[str, list[GraphLink]] = defaultdict(list)
    for lnk in graph.links:
        incoming[lnk.to_node].append(lnk)

    active: set[str] = {"output"}
    q: deque[str] = deque(["output"])
    while q:
        cur = q.popleft()
        for lnk in incoming.get(cur, ()):
            if lnk.from_node not in active:
                active.add(lnk.from_node)
                q.append(lnk.from_node)

    # Active ancestors specifically reaching PrincipledBSDF (what actually renders!).
    bsdf_ids = {n.id for n in graph.nodes if n.type == "PrincipledBSDF" and n.id in active}
    render_active: set[str] = set(bsdf_ids)
    rq: deque[str] = deque(sorted(bsdf_ids))
    while rq:
        cur = rq.popleft()
        for lnk in incoming.get(cur, ()):
            if lnk.from_node not in render_active:
                render_active.add(lnk.from_node)
                rq.append(lnk.from_node)

    violations: list[str] = []
    warnings: list[str] = []

    all_samplers = sorted(n.id for n in graph.nodes if n.type in SAMPLER_NODE_TYPES)
    active_samplers = [nid for nid in all_samplers if nid in render_active]
    disconnected_patterns = [nid for nid in all_samplers if nid not in render_active]

    if disconnected_patterns:
        warnings.append(
            f"disconnected pattern node(s) ignored: {', '.join(disconnected_patterns)}"
        )

    # Normals must NEVER be mixed as RGBA; require directional vector/Bump combination.
    for lnk in graph.links:
        dst = by_id[lnk.to_node]
        src = by_id[lnk.from_node]
        if lnk.to_socket in ("Normal", "Coat Normal") and src.type == "Mix" and src.params.get("data_type") == "RGBA":
            violations.append(
                f"node {src.id!r} mixes normals as RGBA into {dst.id}.{lnk.to_socket}; combine normals as directions"
            )

    # Every mask node (ids ending with '_mask' or layer containing ':mask') must reach an active output.
    for node in graph.nodes:
        if node.id.endswith("_mask") or (node.layer and ":mask" in node.layer):
            if node.id not in active:
                violations.append(f"mask node {node.id!r} has no active path to shader or mask output")

    # Relief amplitude check on all active Bump nodes.
    active_bump_relief = 0.0
    for nid in render_active:
        node = by_id[nid]
        if node.type == "Bump":
            dist = float(node.params.get("Distance", 0.0))
            if dist > MAX_RELIEF_M:
                violations.append(f"bump node {nid!r} relief {dist} m exceeds {MAX_RELIEF_M} m")
            active_bump_relief = max(active_bump_relief, dist)

    # Pattern visibility and contrast check.
    if need_pattern:
        if not active_samplers:
            violations.append(
                "required visible surface pattern has no active sampler reaching PrincipledBSDF "
                "(disconnected pattern nodes do not count)"
            )
        else:
            # Verify active mixes/ramps/bumps actually create contrast rather than equal A==B.
            has_contrast = active_bump_relief > 0.0
            for nid in render_active:
                node = by_id[nid]
                if node.type == "ImageTexture":
                    has_contrast = True
                elif node.type == "ColorRamp":
                    stops = node.params.get("stops", ())
                    if len(stops) >= 2:
                        c0 = stops[0]["color"]
                        c1 = stops[-1]["color"]
                        delta = math.sqrt(sum((a - b) ** 2 for a, b in zip(c0[:3], c1[:3], strict=True)))
                        if delta >= min_pattern_contrast:
                            has_contrast = True
                elif node.type == "Mix":
                    dtype = node.params.get("data_type")
                    a_val = node.params.get("A")
                    b_val = node.params.get("B")
                    a_linked = any(lnk.to_node == nid and lnk.to_socket == "A" for lnk in graph.links)
                    b_linked = any(lnk.to_node == nid and lnk.to_socket == "B" for lnk in graph.links)
                    if dtype == "RGBA" and a_val is not None and b_val is not None:
                        delta = math.sqrt(sum((x - y) ** 2 for x, y in zip(a_val[:3], b_val[:3], strict=True)))
                        if delta >= min_pattern_contrast:
                            has_contrast = True
                    elif dtype == "FLOAT" and a_val is not None and b_val is not None:
                        if abs(float(a_val) - float(b_val)) >= min_pattern_contrast:
                            has_contrast = True
                    elif a_linked or b_linked:
                        # Driven by named editable group input -> verify default values differ if both are inputs.
                        in_defaults = {inp.name: inp.default for inp in graph.inputs}
                        la = next((lnk for lnk in graph.links if lnk.to_node == nid and lnk.to_socket == "A"), None)
                        lb = next((lnk for lnk in graph.links if lnk.to_node == nid and lnk.to_socket == "B"), None)
                        va = in_defaults.get(la.from_socket) if (la and la.from_node == "input") else a_val
                        vb = in_defaults.get(lb.from_socket) if (lb and lb.from_node == "input") else b_val
                        if (
                            isinstance(va, (list, tuple))
                            and isinstance(vb, (list, tuple))
                            and len(va) >= 3
                            and len(vb) >= 3
                        ):
                            delta = math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(va[:3], vb[:3])))
                            if delta >= min_pattern_contrast:
                                has_contrast = True
                        elif isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                            if abs(float(va) - float(vb)) >= min_pattern_contrast:
                                has_contrast = True
                        else:
                            has_contrast = True
            if not has_contrast:
                violations.append(
                    "required visible pattern produces zero contrast across color, roughness and relief"
                )

    constant_outputs = tuple(sorted(name for name, ch in graph.outputs.items() if ch.is_constant))
    return PhysicalAuditReport(
        passed=not violations,
        violations=tuple(violations),
        warnings=tuple(warnings),
        active_nodes=tuple(sorted(active)),
        disconnected_pattern_nodes=tuple(disconnected_patterns),
        active_samplers=len(active_samplers),
        constant_outputs=constant_outputs,
    )


# --------------------------------------------------------------------------- Macro compiler: Recipe -> MaterialGraph


class _GraphBuilder:
    def __init__(self) -> None:
        self.inputs: list[GroupInputSpec] = [
            GroupInputSpec("Vector", "VECTOR", (0.0, 0.0, 0.0), layer="coords"),
            GroupInputSpec("ObjectNormal", "VECTOR", (0.0, 0.0, 1.0), layer="coords"),
            GroupInputSpec("ObjectRandom", "FLOAT", 0.0, 0.0, 1.0, layer="variation"),
            GroupInputSpec("AO", "FLOAT", 1.0, 0.0, 1.0, layer="coords"),
            GroupInputSpec("Curvature", "FLOAT", 0.5, 0.0, 1.0, layer="coords"),
        ]
        self.nodes: list[GraphNode] = [GraphNode("input", "GroupInput", {}, layer="coords")]
        self.links: list[GraphLink] = []
        self._input_names: set[str] = {spec.name for spec in self.inputs}

    def add_input(
        self,
        name: str,
        socket_type: str,
        default: Any,
        *,
        minimum: float | None = None,
        maximum: float | None = None,
        layer: str | None = None,
    ) -> str:
        if name not in self._input_names:
            self.inputs.append(GroupInputSpec(name, socket_type, default, minimum, maximum, layer))
            self._input_names.add(name)
        return name

    def add_node(self, node_id: str, node_type: str, params: dict[str, Any], *, layer: str) -> str:
        self.nodes.append(GraphNode(node_id, node_type, params, layer=layer))
        return node_id

    def link(self, src_node: str, src_socket: str, dst_node: str, dst_socket: str) -> None:
        self.links.append(GraphLink(src_node, src_socket, dst_node, dst_socket))


def _axis_band_dir(axis: str) -> str:
    return {"x": "Y", "y": "Z", "z": "X"}[axis]


def _build_mask_nodes(
    b: _GraphBuilder,
    prefix: str,
    mask: MaskSpec,
    coords: tuple[str, str],
    layer_tag: str,
) -> tuple[str, str]:
    """Compile one MaskSpec into a ``(node_id, socket)`` returning a ``FLOAT`` mask in ``[0, 1]``."""
    mask_layer = f"{layer_tag}:mask"
    kind = mask.kind
    raw: tuple[str, str]

    if kind == "uniform":
        n = b.add_node(
            f"{prefix}_mask",
            "Math",
            {"operation": "MULTIPLY", "Value": mask.strength, "Value_001": 1.0},
            layer=mask_layer,
        )
        return n, "Value"

    if kind in ("noise", "voronoi", "wave"):
        m_id = b.add_node(
            f"{prefix}_map",
            "Mapping",
            {"Scale": [1.0 / s for s in mask.scale_m]},
            layer=mask_layer,
        )
        b.link(coords[0], coords[1], m_id, "Vector")
        if kind == "noise":
            s_id = b.add_node(
                f"{prefix}_src", "Noise", {"Scale": 1.0, "Detail": 4.0, "Roughness": 0.55}, layer=mask_layer,
            )
            b.link(m_id, "Vector", s_id, "Vector")
            raw = (s_id, "Fac")
        elif kind == "voronoi":
            s_id = b.add_node(
                f"{prefix}_src", "Voronoi", {"Scale": 1.0, "Randomness": 0.85, "feature": "F1"}, layer=mask_layer,
            )
            b.link(m_id, "Vector", s_id, "Vector")
            raw = (s_id, "Distance")
        else:
            w_dir = _axis_band_dir(mask.axis or "z")
            s_id = b.add_node(
                f"{prefix}_src",
                "Wave",
                {"wave_type": "BANDS", "bands_direction": w_dir, "Scale": 1.0, "Distortion": 1.5, "Detail": 2.0},
                layer=mask_layer,
            )
            b.link(m_id, "Vector", s_id, "Vector")
            raw = (s_id, "Fac")
    elif kind == "curvature":
        raw = ("input", "Curvature")
    elif kind == "ao":
        raw = ("input", "AO")
    elif kind == "accessibility":
        acc_in = b.add_input("Accessibility", "FLOAT", 1.0, minimum=0.0, maximum=1.0, layer="coords")
        raw = ("input", acc_in)
    elif kind == "edge_distance":
        edge_in = b.add_input("EdgeDistance", "FLOAT", 0.0, minimum=0.0, maximum=1.0, layer="coords")
        raw = ("input", edge_in)
    elif kind == "region":
        reg_in = b.add_input("RegionMask", "FLOAT", 1.0, minimum=0.0, maximum=1.0, layer="coords")
        raw = ("input", reg_in)
    elif kind == "contact":
        con_in = b.add_input("ContactMask", "FLOAT", 0.0, minimum=0.0, maximum=1.0, layer="coords")
        raw = ("input", con_in)
    elif kind == "orientation":
        axis_v = {"x": [1.0, 0.0, 0.0], "y": [0.0, 1.0, 0.0], "z": [0.0, 0.0, 1.0]}[mask.axis or "z"]
        dot_id = b.add_node(
            f"{prefix}_orient_dot",
            "VectorMath",
            {"operation": "DOT_PRODUCT", "Vector_001": axis_v},
            layer=mask_layer,
        )
        b.link("input", "ObjectNormal", dot_id, "Vector")
        # Map [-1, 1] dot product to [0, 1].
        add_id = b.add_node(
            f"{prefix}_orient_shift", "Math", {"operation": "ADD", "Value_001": 1.0}, layer=mask_layer,
        )
        b.link(dot_id, "Value", add_id, "Value")
        half_id = b.add_node(
            f"{prefix}_orient_half", "Math", {"operation": "MULTIPLY", "Value_001": 0.5}, layer=mask_layer,
        )
        b.link(add_id, "Value", half_id, "Value")
        raw = (half_id, "Value")
    elif kind == "height_band":
        axis_v = {"x": [1.0, 0.0, 0.0], "y": [0.0, 1.0, 0.0], "z": [0.0, 0.0, 1.0]}[mask.axis or "z"]
        sep_id = b.add_node(
            f"{prefix}_sep",
            "VectorMath",
            {"operation": "DOT_PRODUCT", "Vector_001": axis_v},
            layer=mask_layer,
        )
        b.link(coords[0], coords[1], sep_id, "Vector")
        norm_id = b.add_node(
            f"{prefix}_norm", "Math", {"operation": "DIVIDE", "Value_001": mask.scale_m[2]}, layer=mask_layer,
        )
        b.link(sep_id, "Value", norm_id, "Value")
        raw = (norm_id, "Value")
    elif kind == "image":
        img_id = b.add_node(
            f"{prefix}_img",
            "ImageTexture",
            {"image_id": mask.image_id, "colorspace": "Non-Color"},
            layer=mask_layer,
        )
        b.link(coords[0], coords[1], img_id, "Vector")
        raw = (img_id, "Alpha")
    else:
        raise MaterialGraphError(f"unsupported mask kind {kind!r}")

    lo = max(0.0, mask.threshold - 0.5 * mask.softness)
    hi = min(1.0, mask.threshold + 0.5 * mask.softness)
    if hi <= lo + 1e-5:
        hi = min(1.0, lo + 1e-4)
        lo = max(0.0, hi - 1e-4)
    c0 = (1.0, 1.0, 1.0, 1.0) if mask.invert else (0.0, 0.0, 0.0, 1.0)
    c1 = (0.0, 0.0, 0.0, 1.0) if mask.invert else (1.0, 1.0, 1.0, 1.0)
    ramp_id = b.add_node(
        f"{prefix}_ramp",
        "ColorRamp",
        {"stops": [{"position": lo, "color": list(c0)}, {"position": hi, "color": list(c1)}]},
        layer=mask_layer,
    )
    b.link(raw[0], raw[1], ramp_id, "Fac")
    # Use ColorRamp.Alpha? Alpha stays 1.0 on stops; instead extract luminance via Math on R?
    # Even cleaner: put the ramp value in stop.color[3] (Alpha) AND RGB so Alpha outputs exact scalar [0, 1]!
    c0_val = 1.0 if mask.invert else 0.0
    c1_val = 0.0 if mask.invert else 1.0
    b.nodes[-1] = GraphNode(
        ramp_id,
        "ColorRamp",
        {
            "stops": [
                {"position": lo, "color": [c0_val, c0_val, c0_val, c0_val]},
                {"position": hi, "color": [c1_val, c1_val, c1_val, c1_val]},
            ]
        },
        layer=mask_layer,
    )
    strength_input = b.add_input(
        f"{prefix} Strength", "FLOAT", mask.strength, minimum=0.0, maximum=1.0, layer=layer_tag,
    )
    mul_id = b.add_node(f"{prefix}_mask", "Math", {"operation": "MULTIPLY"}, layer=mask_layer)
    b.link(ramp_id, "Alpha", mul_id, "Value")
    b.link("input", strength_input, mul_id, "Value_001")
    return mul_id, "Value"


def _combine_normals(
    b: _GraphBuilder,
    prefix: str,
    normal_a: tuple[str, str],
    normal_b: tuple[str, str],
    factor: tuple[str, str] | float,
    layer_tag: str,
) -> tuple[str, str]:
    """Blend two surface normal directions with ``Mix(VECTOR)`` + ``VectorMath(NORMALIZE)``."""
    mix_params: dict[str, Any] = {"data_type": "VECTOR"}
    if isinstance(factor, float):
        mix_params["Factor"] = factor
    mix_id = b.add_node(f"{prefix}_norm_mix", "Mix", mix_params, layer=layer_tag)
    if not isinstance(factor, float):
        b.link(factor[0], factor[1], mix_id, "Factor")
    b.link(normal_a[0], normal_a[1], mix_id, "A")
    b.link(normal_b[0], normal_b[1], mix_id, "B")
    norm_id = b.add_node(f"{prefix}_norm_unit", "VectorMath", {"operation": "NORMALIZE"}, layer=layer_tag)
    b.link(mix_id, "Result", norm_id, "Vector")
    return norm_id, "Vector"


def _apply_coatings(
    b: _GraphBuilder,
    coatings: Sequence[CoatingLayer],
    *,
    coords: tuple[str, str],
    sub_state: tuple[
        tuple[str, str], tuple[str, str], tuple[str, str], tuple[str, str], tuple[str, str] | None,
    ],
    cur_state: tuple[
        tuple[str, str], tuple[str, str], tuple[str, str], tuple[str, str], tuple[str, str] | None,
    ],
    const_flags: tuple[bool, bool, bool, bool, bool],
    const_vals: tuple[tuple[float, float, float, float], float, float],
    layer_digests: dict[str, str],
) -> tuple[Any, ...]:
    """Compose coating layers onto a base PBR state (procedural or F23 texture set)."""
    cur_color, cur_rough, cur_metal, cur_normal, cur_height = cur_state
    prev_state = cur_state
    color_is_const, rough_is_const, metal_is_const, normal_is_const, height_is_const = const_flags
    const_color, const_rough, const_metal = const_vals

    coat_weight_sig: tuple[str, str] | None = None
    coat_rough_sig: tuple[str, str] | None = None
    coat_ior_val = 1.5
    coat_normal_sig: tuple[str, str] | None = None
    last_mask_sig: tuple[str, str] | None = None

    for coating in coatings:
        cid = coating.id
        clayer = f"coating:{cid}"
        layer_digests[clayer] = coating.digest()
        safe_id = re.sub(r"[^A-Za-z0-9_]", "_", cid)

        mask_spec = coating.mask or MaskSpec(kind="uniform", strength=coating.opacity)
        mask_sig = _build_mask_nodes(b, f"c_{safe_id}", mask_spec, coords, clayer)
        if coating.mask is not None and coating.opacity < 1.0:
            op_in = b.add_input(
                f"{cid} Opacity", "FLOAT", coating.opacity, minimum=0.0, maximum=1.0, layer=clayer,
            )
            eff_id = b.add_node(f"c_{safe_id}_eff_mask", "Math", {"operation": "MULTIPLY"}, layer=clayer)
            b.link(mask_sig[0], mask_sig[1], eff_id, "Value")
            b.link("input", op_in, eff_id, "Value_001")
            mask_sig = (eff_id, "Value")
        last_mask_sig = mask_sig

        if coating.kind == "varnish":
            cw_in = b.add_input(
                f"{cid} Coat Weight", "FLOAT", coating.coat_weight, minimum=0.0, maximum=1.0, layer=clayer,
            )
            cr_in = b.add_input(
                f"{cid} Coat Roughness", "FLOAT", coating.roughness, minimum=0.0, maximum=1.0, layer=clayer,
            )
            cw_mul = b.add_node(f"c_{safe_id}_coat_w", "Math", {"operation": "MULTIPLY"}, layer=clayer)
            b.link(mask_sig[0], mask_sig[1], cw_mul, "Value")
            b.link("input", cw_in, cw_mul, "Value_001")
            coat_weight_sig = (cw_mul, "Value")
            coat_rough_sig = ("input", cr_in)
            coat_ior_val = coating.ior
            if coating.relief_m > 0.0:
                vbump = b.add_node(
                    f"c_{safe_id}_bump", "Bump", {"Strength": 1.0, "Distance": coating.relief_m}, layer=clayer,
                )
                b.link(mask_sig[0], mask_sig[1], vbump, "Height")
                b.link(cur_normal[0], cur_normal[1], vbump, "Normal")
                coat_normal_sig = (vbump, "Normal")
                normal_is_const = False
            continue

        if coating.kind in ("chip", "wear") and coating.expose_layer is not None:
            target_c, target_r, target_m, target_n, target_h = (
                sub_state if coating.expose_layer == "substrate" else prev_state
            )
            cm = b.add_node(f"c_{safe_id}_expose_col", "Mix", {"data_type": "RGBA"}, layer=clayer)
            b.link(mask_sig[0], mask_sig[1], cm, "Factor")
            b.link(cur_color[0], cur_color[1], cm, "A")
            b.link(target_c[0], target_c[1], cm, "B")
            cur_color = (cm, "Result")

            rm = b.add_node(f"c_{safe_id}_expose_rough", "Mix", {"data_type": "FLOAT"}, layer=clayer)
            b.link(mask_sig[0], mask_sig[1], rm, "Factor")
            b.link(cur_rough[0], cur_rough[1], rm, "A")
            b.link(target_r[0], target_r[1], rm, "B")
            cur_rough = (rm, "Result")

            mm = b.add_node(f"c_{safe_id}_expose_metal", "Mix", {"data_type": "FLOAT"}, layer=clayer)
            b.link(mask_sig[0], mask_sig[1], mm, "Factor")
            b.link(cur_metal[0], cur_metal[1], mm, "A")
            b.link(target_m[0], target_m[1], mm, "B")
            cur_metal = (mm, "Result")

            cur_normal = _combine_normals(b, f"c_{safe_id}", cur_normal, target_n, mask_sig, clayer)
            if coating.relief_m > 0.0:
                cbump = b.add_node(
                    f"c_{safe_id}_chip_bump", "Bump", {"Strength": 1.0, "Distance": coating.relief_m}, layer=clayer,
                )
                b.link(mask_sig[0], mask_sig[1], cbump, "Height")
                b.link(cur_normal[0], cur_normal[1], cbump, "Normal")
                cur_normal = (cbump, "Normal")

            if target_h is not None and cur_height is not None:
                hm = b.add_node(f"c_{safe_id}_expose_h", "Mix", {"data_type": "FLOAT"}, layer=clayer)
                b.link(mask_sig[0], mask_sig[1], hm, "Factor")
                b.link(cur_height[0], cur_height[1], hm, "A")
                b.link(target_h[0], target_h[1], hm, "B")
                cur_height = (hm, "Result")
            else:
                cur_height = mask_sig

            if coat_weight_sig is not None:
                inv_m = b.add_node(
                    f"c_{safe_id}_inv_coat", "Math", {"operation": "SUBTRACT", "Value": 1.0}, layer=clayer,
                )
                b.link(mask_sig[0], mask_sig[1], inv_m, "Value_001")
                att_c = b.add_node(f"c_{safe_id}_att_coat", "Math", {"operation": "MULTIPLY"}, layer=clayer)
                b.link(coat_weight_sig[0], coat_weight_sig[1], att_c, "Value")
                b.link(inv_m, "Value", att_c, "Value_001")
                coat_weight_sig = (att_c, "Value")

            color_is_const = rough_is_const = metal_is_const = normal_is_const = height_is_const = False
            continue

        prev_state = (cur_color, cur_rough, cur_metal, cur_normal, cur_height)
        c_col_in = b.add_input(
            f"{cid} Color", "RGBA", srgb_to_linear(coating.color or "#808080"), layer=clayer,
        )
        c_rough_in = b.add_input(
            f"{cid} Roughness", "FLOAT", coating.roughness, minimum=0.0, maximum=1.0, layer=clayer,
        )
        c_metal_in = b.add_input(
            f"{cid} Metallic", "FLOAT", coating.metallic, minimum=0.0, maximum=1.0, layer=clayer,
        )

        cm = b.add_node(f"c_{safe_id}_col", "Mix", {"data_type": "RGBA"}, layer=clayer)
        b.link(mask_sig[0], mask_sig[1], cm, "Factor")
        b.link(cur_color[0], cur_color[1], cm, "A")
        b.link("input", c_col_in, cm, "B")
        cur_color = (cm, "Result")

        rm = b.add_node(f"c_{safe_id}_rough", "Mix", {"data_type": "FLOAT"}, layer=clayer)
        b.link(mask_sig[0], mask_sig[1], rm, "Factor")
        b.link(cur_rough[0], cur_rough[1], rm, "A")
        b.link("input", c_rough_in, rm, "B")
        cur_rough = (rm, "Result")

        mm = b.add_node(f"c_{safe_id}_metal", "Mix", {"data_type": "FLOAT"}, layer=clayer)
        b.link(mask_sig[0], mask_sig[1], mm, "Factor")
        b.link(cur_metal[0], cur_metal[1], mm, "A")
        b.link("input", c_metal_in, mm, "B")
        cur_metal = (mm, "Result")

        if coating.relief_m > 0.0:
            cbump = b.add_node(
                f"c_{safe_id}_bump", "Bump", {"Strength": 1.0, "Distance": coating.relief_m}, layer=clayer,
            )
            b.link(mask_sig[0], mask_sig[1], cbump, "Height")
            b.link(cur_normal[0], cur_normal[1], cbump, "Normal")
            cur_normal = (cbump, "Normal")
            normal_is_const = False

        if cur_height is None:
            cur_height = mask_sig
        else:
            hadd = b.add_node(f"c_{safe_id}_height", "Math", {"operation": "ADD"}, layer=clayer)
            b.link(cur_height[0], cur_height[1], hadd, "Value")
            b.link(mask_sig[0], mask_sig[1], hadd, "Value_001")
            cur_height = (hadd, "Value")

        if mask_spec.kind != "uniform":
            color_is_const = rough_is_const = metal_is_const = height_is_const = False
        else:
            alpha = mask_spec.strength * coating.opacity
            c_lin = srgb_to_linear(coating.color or "#808080")
            const_color = (
                const_color[0] * (1.0 - alpha) + c_lin[0] * alpha,
                const_color[1] * (1.0 - alpha) + c_lin[1] * alpha,
                const_color[2] * (1.0 - alpha) + c_lin[2] * alpha,
                1.0,
            )
            const_rough = const_rough * (1.0 - alpha) + coating.roughness * alpha
            const_metal = const_metal * (1.0 - alpha) + coating.metallic * alpha

    return (
        cur_color,
        cur_rough,
        cur_metal,
        cur_normal,
        cur_height,
        coat_weight_sig,
        coat_rough_sig,
        coat_ior_val,
        coat_normal_sig,
        last_mask_sig,
        color_is_const,
        rough_is_const,
        metal_is_const,
        normal_is_const,
        height_is_const,
        const_color,
        const_rough,
        const_metal,
    )


def texture_image_id(set_id: str, role: str) -> str:
    """Return a canonical F22 ImageTexture ``image_id`` (1..64 chars starting with a letter)."""
    safe_set = re.sub(r"[^A-Za-z0-9_.-]", "_", set_id)
    safe_role = re.sub(r"[^A-Za-z0-9_.-]", "_", role)
    candidate = f"tex_{safe_set}:{safe_role}"
    if len(candidate) <= 64:
        return candidate
    digest = hashlib.sha256(f"{set_id}:{role}".encode()).hexdigest()[:10]
    keep = max(4, 64 - len(f"tex__{digest}:{safe_role}"))
    return f"tex_{safe_set[:keep]}_{digest}:{safe_role}"


def compile_texture_set_material(
    texture_set: Mapping[str, Any] | Any,
    selection: Mapping[str, Any] | Any | None = None,
    *,
    material_id: str | None = None,
    coordinates: MaterialCoordinates = MaterialCoordinates(source="uv"),
    coatings: Sequence[CoatingLayer] = (),
    variation: VariationSpec = VariationSpec(),
    outputs: Sequence[str] = tuple(BAKE_OUTPUT_SPECS),
    require_visible_pattern: bool = False,
) -> MaterialGraph:
    """Compile an F23 TextureSet + TextureSelection (plus optional F22 coatings) into a MaterialGraph.

    Pure stdlib: accepts either ``TextureSet``/``TextureSelection`` objects or
    their canonical ``to_dict()`` mappings, so Blender and host Python share
    identical graph compilation.
    """
    tset = texture_set.to_dict() if hasattr(texture_set, "to_dict") else dict(texture_set)
    sel = (
        (selection.to_dict() if hasattr(selection, "to_dict") else dict(selection))
        if selection is not None
        else {}
    )

    set_id = tset.get("id")
    if not isinstance(set_id, str) or not set_id:
        raise MaterialGraphError("texture_set must have a non-empty string id")
    if sel and sel.get("texture_set_id") is not None and sel["texture_set_id"] != set_id:
        raise MaterialGraphError(
            f"selection texture_set_id {sel['texture_set_id']!r} does not match texture_set {set_id!r}"
        )

    ambiguous_files = tset.get("ambiguous_files") or []
    normal_conv = str(tset.get("normal_convention") or "none")
    if ambiguous_files or normal_conv == "ambiguous":
        raise MaterialGraphError(
            f"texture_set {set_id!r} has ambiguous channels or normal convention; resolve before compilation"
        )

    maps_raw = tset.get("maps")
    if not isinstance(maps_raw, Mapping) or not maps_raw:
        raise MaterialGraphError(f"texture_set {set_id!r} has no maps")
    maps: dict[str, Mapping[str, Any]] = {}
    for role, cmap in maps_raw.items():
        if not isinstance(cmap, Mapping):
            raise MaterialGraphError(f"texture_set {set_id!r} map {role!r} must be an object")
        if cmap.get("ambiguous"):
            raise MaterialGraphError(f"texture_set {set_id!r} map {role!r} is marked ambiguous")
        maps[str(role)] = cmap

    tile = tset.get("tile_size_m") or [1.0, 1.0]
    if not isinstance(tile, Sequence) or len(tile) != 2:
        raise MaterialGraphError("texture_set.tile_size_m must be [width_m, height_m]")
    tile_w = _num(tile[0], "texture_set.tile_size_m[0]", minimum=0.001, maximum=100.0)
    tile_h = _num(tile[1], "texture_set.tile_size_m[1]", minimum=0.001, maximum=100.0)

    scale_mult = _num(sel.get("scale_multiplier", 1.0), "selection.scale_multiplier", minimum=0.1, maximum=10.0)
    rotation_deg = _num(sel.get("rotation_deg", 0.0), "selection.rotation_deg", minimum=-360.0, maximum=360.0)
    normal_strength = _num(sel.get("normal_strength", 1.0), "selection.normal_strength", minimum=0.0, maximum=2.0)
    roughness_offset = _num(sel.get("roughness_offset", 0.0), "selection.roughness_offset", minimum=-0.5, maximum=0.5)
    tint_hex = sel.get("tint_color")
    if tint_hex is not None:
        tint_hex = _hex_color(tint_hex, "selection.tint_color")

    if len(coatings) > MAX_COATINGS:
        raise MaterialGraphError(f"texture material exceeds maximum of {MAX_COATINGS} coating layers")
    if not outputs or any(out not in BAKE_OUTPUT_SPECS for out in outputs):
        raise MaterialGraphError(f"outputs must be a subset of {', '.join(BAKE_OUTPUT_SPECS)}")

    raw_mat_id = material_id or f"tex_{re.sub(r'[^A-Za-z0-9_.-]', '_', set_id)}"
    mat_id = _id(raw_mat_id[:64], "material_id")

    b = _GraphBuilder()
    coords: tuple[str, str] = ("input", "Vector")
    if variation.enabled:
        var_offset = b.add_input("Variation Offset", "VECTOR", variation.offset_range_m, layer="variation")
        rand_off = b.add_node("var_rand_offset", "VectorMath", {"operation": "SCALE"}, layer="variation")
        b.link("input", var_offset, rand_off, "Vector")
        b.link("input", "ObjectRandom", rand_off, "Scale")
        var_add = b.add_node("var_coord_add", "VectorMath", {"operation": "ADD"}, layer="variation")
        b.link(coords[0], coords[1], var_add, "Vector")
        b.link(rand_off, "Vector", var_add, "Vector_001")
        coords = (var_add, "Vector")

    # Physical tile scale + user/LLM rotation adjustment.
    tile_map = b.add_node(
        "tex_mapping",
        "Mapping",
        {
            "Scale": [1.0 / (tile_w * scale_mult), 1.0 / (tile_h * scale_mult), 1.0],
            "Rotation": [0.0, 0.0, math.radians(rotation_deg)],
        },
        layer="coords",
    )
    b.link(coords[0], coords[1], tile_map, "Vector")
    tex_coords: tuple[str, str] = (tile_map, "Vector")

    sub_layer = "substrate"
    raw_sample_hex = tset.get("sample_hex")
    sample_hex: str = (
        raw_sample_hex if isinstance(raw_sample_hex, str) and _HEX_RE.fullmatch(raw_sample_hex) else "#808080"
    )

    # Packed ORM/ARM/RMA/MRA sampler (shared single ImageTexture split by explicit R/G/B sockets).
    packed_wires: dict[str, tuple[str, str]] = {}
    if "orm" in maps:
        orm_map = maps["orm"]
        raw_packed = orm_map.get("packed_channels")
        if isinstance(raw_packed, Mapping):
            packed_dict = {str(k): str(v) for k, v in raw_packed.items()}
        elif isinstance(raw_packed, Sequence) and not isinstance(raw_packed, (str, bytes)) and len(raw_packed) == 3:
            packed_dict = {"R": str(raw_packed[0]), "G": str(raw_packed[1]), "B": str(raw_packed[2])}
        else:
            packed_dict = {"R": "ao", "G": "roughness", "B": "metallic"}
        orm_id = b.add_node(
            "tex_orm",
            "ImageTexture",
            {
                "image_id": texture_image_id(set_id, "orm"),
                "colorspace": "Non-Color",
                "packed_channels": packed_dict,
            },
            layer=sub_layer,
        )
        b.link(tex_coords[0], tex_coords[1], orm_id, "Vector")
        for chan, sub_role in packed_dict.items():
            if chan in ("R", "G", "B"):
                packed_wires[sub_role] = (orm_id, chan)

    # Base color (+ optional multiply tint).
    const_color = srgb_to_linear(sample_hex)
    if "base_color" in maps:
        bc_node = b.add_node(
            "tex_base_color",
            "ImageTexture",
            {"image_id": texture_image_id(set_id, "base_color"), "colorspace": "sRGB"},
            layer=sub_layer,
        )
        b.link(tex_coords[0], tex_coords[1], bc_node, "Vector")
        sub_color: tuple[str, str] = (bc_node, "Color")
        color_is_const = False
        if tint_hex is not None:
            tint_in = b.add_input("Tint Color", "RGBA", srgb_to_linear(tint_hex), layer=sub_layer)
            tint_mix = b.add_node(
                "tex_tint_mul",
                "Mix",
                {"data_type": "RGBA", "blend_type": "MULTIPLY", "Factor": 1.0},
                layer=sub_layer,
            )
            b.link(sub_color[0], sub_color[1], tint_mix, "A")
            b.link("input", tint_in, tint_mix, "B")
            sub_color = (tint_mix, "Result")
    else:
        base_hex: str = tint_hex if isinstance(tint_hex, str) else sample_hex
        col_in = b.add_input("Base Color", "RGBA", srgb_to_linear(base_hex), layer=sub_layer)
        sub_color = ("input", col_in)
        const_color = srgb_to_linear(base_hex)
        color_is_const = True

    # Roughness (standalone, inverted glossiness, packed ORM, or constant).
    const_rough = 0.5
    if "roughness" in maps:
        rg_node = b.add_node(
            "tex_roughness",
            "ImageTexture",
            {"image_id": texture_image_id(set_id, "roughness"), "colorspace": "Non-Color"},
            layer=sub_layer,
        )
        b.link(tex_coords[0], tex_coords[1], rg_node, "Vector")
        sub_rough: tuple[str, str] = (rg_node, "Value")
        rough_is_const = False
    elif "glossiness" in maps:
        gl_node = b.add_node(
            "tex_glossiness",
            "ImageTexture",
            {"image_id": texture_image_id(set_id, "glossiness"), "colorspace": "Non-Color"},
            layer=sub_layer,
        )
        b.link(tex_coords[0], tex_coords[1], gl_node, "Vector")
        inv_gl = b.add_node(
            "tex_gloss_invert",
            "Math",
            {"operation": "SUBTRACT", "Value": 1.0, "use_clamp": True},
            layer=sub_layer,
        )
        b.link(gl_node, "Value", inv_gl, "Value_001")
        sub_rough = (inv_gl, "Value")
        rough_is_const = False
    elif "roughness" in packed_wires:
        sub_rough = packed_wires["roughness"]
        rough_is_const = False
    else:
        r_in = b.add_input("Base Roughness", "FLOAT", const_rough, minimum=0.0, maximum=1.0, layer=sub_layer)
        sub_rough = ("input", r_in)
        rough_is_const = True

    if roughness_offset != 0.0:
        ro_in = b.add_input("Roughness Offset", "FLOAT", roughness_offset, minimum=-0.5, maximum=0.5, layer=sub_layer)
        ro_add = b.add_node("tex_rough_offset", "Math", {"operation": "ADD", "use_clamp": True}, layer=sub_layer)
        b.link(sub_rough[0], sub_rough[1], ro_add, "Value")
        b.link("input", ro_in, ro_add, "Value_001")
        sub_rough = (ro_add, "Value")
        if rough_is_const:
            const_rough = max(0.0, min(1.0, const_rough + roughness_offset))

    # Metallic (standalone, packed ORM, or constant 0.0).
    const_metal = 0.0
    if "metallic" in maps:
        mt_node = b.add_node(
            "tex_metallic",
            "ImageTexture",
            {"image_id": texture_image_id(set_id, "metallic"), "colorspace": "Non-Color"},
            layer=sub_layer,
        )
        b.link(tex_coords[0], tex_coords[1], mt_node, "Vector")
        sub_metal: tuple[str, str] = (mt_node, "Value")
        metal_is_const = False
    elif "metallic" in packed_wires:
        sub_metal = packed_wires["metallic"]
        metal_is_const = False
    else:
        m_in = b.add_input("Base Metallic", "FLOAT", 0.0, minimum=0.0, maximum=1.0, layer=sub_layer)
        sub_metal = ("input", m_in)
        metal_is_const = True

    # Normal map (explicit OpenGL vs DirectX convention; Blender compiler flips G for DirectX).
    if "normal" in maps:
        nmap = maps["normal"]
        conv = str(nmap.get("normal_convention") or normal_conv)
        if conv not in ("opengl", "directx"):
            raise MaterialGraphError(
                f"texture_set {set_id!r} normal map must declare 'opengl' or 'directx' convention"
            )
        n_tex = b.add_node(
            "tex_normal",
            "ImageTexture",
            {
                "image_id": texture_image_id(set_id, "normal"),
                "colorspace": "Non-Color",
                "normal_convention": conv,
            },
            layer=sub_layer,
        )
        b.link(tex_coords[0], tex_coords[1], n_tex, "Vector")
        ns_in = b.add_input("Normal Strength", "FLOAT", normal_strength, minimum=0.0, maximum=2.0, layer=sub_layer)
        n_map = b.add_node("tex_normal_map", "NormalMap", {"Strength": normal_strength}, layer=sub_layer)
        b.link("input", ns_in, n_map, "Strength")
        b.link(n_tex, "Color", n_map, "Color")
        sub_normal: tuple[str, str] = (n_map, "Normal")
        normal_is_const = False
    else:
        sub_normal = ("input", "ObjectNormal")
        normal_is_const = True

    # Optional height and AO maps.
    sub_height: tuple[str, str] | None = None
    height_is_const = True
    if "height" in maps:
        h_node = b.add_node(
            "tex_height",
            "ImageTexture",
            {"image_id": texture_image_id(set_id, "height"), "colorspace": "Non-Color"},
            layer=sub_layer,
        )
        b.link(tex_coords[0], tex_coords[1], h_node, "Vector")
        sub_height = (h_node, "Value")
        height_is_const = False

    ao_wire: tuple[str, str] = ("input", "AO")
    if "ao" in maps:
        ao_node = b.add_node(
            "tex_ao",
            "ImageTexture",
            {"image_id": texture_image_id(set_id, "ao"), "colorspace": "Non-Color"},
            layer=sub_layer,
        )
        b.link(tex_coords[0], tex_coords[1], ao_node, "Vector")
        ao_wire = (ao_node, "Value")
    elif "ao" in packed_wires:
        ao_wire = packed_wires["ao"]

    tex_digest = _canonical_digest({
        "id": set_id,
        "maps": {r: maps[r].get("sha256", "") for r in sorted(maps)},
        "selection": sel,
    })
    layer_digests: dict[str, str] = {"texture_set": tex_digest, "substrate": tex_digest}
    sub_state = (sub_color, sub_rough, sub_metal, sub_normal, sub_height)

    (
        cur_color,
        cur_rough,
        cur_metal,
        cur_normal,
        cur_height,
        coat_weight_sig,
        coat_rough_sig,
        coat_ior_val,
        coat_normal_sig,
        last_mask_sig,
        color_is_const,
        rough_is_const,
        metal_is_const,
        normal_is_const,
        height_is_const,
        const_color,
        const_rough,
        const_metal,
    ) = _apply_coatings(
        b,
        coatings,
        coords=coords,
        sub_state=sub_state,
        cur_state=sub_state,
        const_flags=(color_is_const, rough_is_const, metal_is_const, normal_is_const, height_is_const),
        const_vals=(const_color, const_rough, const_metal),
        layer_digests=layer_digests,
    )

    bsdf_id = b.add_node(
        "principled",
        "PrincipledBSDF",
        {
            "Base Color": list(const_color),
            "Roughness": const_rough,
            "Metallic": const_metal,
            "Coat IOR": coat_ior_val,
        },
        layer="output",
    )
    b.link(cur_color[0], cur_color[1], bsdf_id, "Base Color")
    b.link(cur_rough[0], cur_rough[1], bsdf_id, "Roughness")
    b.link(cur_metal[0], cur_metal[1], bsdf_id, "Metallic")
    if not normal_is_const:
        b.link(cur_normal[0], cur_normal[1], bsdf_id, "Normal")
    if coat_weight_sig is not None:
        b.link(coat_weight_sig[0], coat_weight_sig[1], bsdf_id, "Coat Weight")
    if coat_rough_sig is not None:
        b.link(coat_rough_sig[0], coat_rough_sig[1], bsdf_id, "Coat Roughness")
    if coat_normal_sig is not None:
        b.link(coat_normal_sig[0], coat_normal_sig[1], bsdf_id, "Coat Normal")

    b.add_node("output", "GroupOutput", {}, layer="output")
    b.link(bsdf_id, "BSDF", "output", "BSDF")

    graph_outputs: dict[str, OutputChannel] = {}
    channel_wires: dict[str, tuple[tuple[str, str], bool, Any]] = {
        "base_color": (cur_color, color_is_const, const_color),
        "roughness": (cur_rough, rough_is_const, const_rough),
        "metallic": (cur_metal, metal_is_const, const_metal),
        "normal": (cur_normal, normal_is_const, (0.0, 0.0, 1.0)),
        "height": (cur_height or ("input", "AO"), height_is_const, 0.0),
        "ao": (ao_wire, False, None),
        "curvature": (("input", "Curvature"), False, None),
        "mask": (last_mask_sig or ("input", "ObjectRandom"), last_mask_sig is None, 0.0),
    }

    for ch_name in outputs:
        spec = BAKE_OUTPUT_SPECS[ch_name]
        wire, is_const, const_val = channel_wires[ch_name]
        graph_outputs[ch_name] = OutputChannel(
            name=ch_name,
            socket_name=spec["socket_name"],
            socket_type=spec["socket_type"],
            colorspace=spec["colorspace"],
            units=spec["units"],
            linear_data=spec["linear_data"],
            is_constant=is_const,
            constant_value=const_val if is_const else None,
        )
        b.link(wire[0], wire[1], "output", spec["socket_name"])

    graph = MaterialGraph(
        id=mat_id,
        version=MATERIAL_GRAPH_VERSION,
        physical_scale_m=tile_w * scale_mult,
        coordinates=coordinates,
        inputs=tuple(b.inputs),
        nodes=tuple(b.nodes),
        links=tuple(b.links),
        outputs=graph_outputs,
        layer_digests=layer_digests,
        variation=variation,
        require_visible_pattern=require_visible_pattern,
        recipe={
            "kind": "texture_set",
            "texture_set_id": set_id,
            "selection": sel,
            "coatings": [c.to_dict() for c in coatings],
        },
    )
    validate_material_graph(graph)
    return graph


def compile_material_recipe(recipe: MaterialRecipe) -> MaterialGraph:
    """Compile a layered MaterialRecipe into a validated, editable MaterialGraph."""
    b = _GraphBuilder()
    sub = recipe.substrate

    # 1. Coordinates + physical scale + optional per-instance variation (shared node group).
    coords: tuple[str, str] = ("input", "Vector")
    scale_in = b.add_input(
        "Physical Scale", "FLOAT", recipe.physical_scale_m, minimum=0.001, maximum=100.0, layer="coords",
    )
    if recipe.physical_scale_m != 1.0:
        inv_id = b.add_node("coord_inv_scale", "Math", {"operation": "DIVIDE", "Value": 1.0}, layer="coords")
        b.link("input", scale_in, inv_id, "Value_001")
        sc_id = b.add_node("coord_scale", "VectorMath", {"operation": "SCALE"}, layer="coords")
        b.link(coords[0], coords[1], sc_id, "Vector")
        b.link(inv_id, "Value", sc_id, "Scale")
        coords = (sc_id, "Vector")

    if recipe.variation.enabled:
        v = recipe.variation
        var_offset = b.add_input("Variation Offset", "VECTOR", v.offset_range_m, layer="variation")
        # Offset = ObjectRandom * Variation Offset (distinct per instance without duplicating material!)
        rand_off = b.add_node("var_rand_offset", "VectorMath", {"operation": "SCALE"}, layer="variation")
        b.link("input", var_offset, rand_off, "Vector")
        b.link("input", "ObjectRandom", rand_off, "Scale")
        var_add = b.add_node("var_coord_add", "VectorMath", {"operation": "ADD"}, layer="variation")
        b.link(coords[0], coords[1], var_add, "Vector")
        b.link(rand_off, "Vector", var_add, "Vector_001")
        coords = (var_add, "Vector")
        if v.scale_jitter > 0.0:
            # factor = 1 + (ObjectRandom - 0.5) * 2 * scale_jitter
            sub_half = b.add_node(
                "var_scale_center", "Math", {"operation": "SUBTRACT", "Value_001": 0.5}, layer="variation",
            )
            b.link("input", "ObjectRandom", sub_half, "Value")
            mul_j = b.add_node(
                "var_scale_amp",
                "Math",
                {"operation": "MULTIPLY", "Value_001": 2.0 * v.scale_jitter},
                layer="variation",
            )
            b.link(sub_half, "Value", mul_j, "Value")
            add_one = b.add_node("var_scale_fac", "Math", {"operation": "ADD", "Value_001": 1.0}, layer="variation")
            b.link(mul_j, "Value", add_one, "Value")
            sc_var = b.add_node("var_scale_apply", "VectorMath", {"operation": "SCALE"}, layer="variation")
            b.link(coords[0], coords[1], sc_var, "Vector")
            b.link(add_one, "Value", sc_var, "Scale")
            coords = (sc_var, "Vector")

    # 2. Substrate layer (independent of coatings -> editing varnish never alters substrate nodes!).
    sub_layer = "substrate"
    sub_col_in = b.add_input("Base Color", "RGBA", srgb_to_linear(sub.base_color), layer=sub_layer)
    sub_rough_in = b.add_input("Base Roughness", "FLOAT", sub.roughness, minimum=0.0, maximum=1.0, layer=sub_layer)
    sub_metal_in = b.add_input("Base Metallic", "FLOAT", sub.metallic, minimum=0.0, maximum=1.0, layer=sub_layer)

    sub_color: tuple[str, str] = ("input", sub_col_in)
    sub_rough: tuple[str, str] = ("input", sub_rough_in)
    sub_metal: tuple[str, str] = ("input", sub_metal_in)
    sub_normal: tuple[str, str] = ("input", "ObjectNormal")
    sub_height: tuple[str, str] | None = None

    color_is_const = True
    rough_is_const = True
    metal_is_const = True
    normal_is_const = True
    height_is_const = True
    const_color = srgb_to_linear(sub.base_color)
    const_rough = sub.roughness
    const_metal = sub.metallic

    if sub.pattern != "uniform":
        sec_color = srgb_to_linear(sub.secondary_color or sub.base_color)
        sec_rough = sub.secondary_roughness if sub.secondary_roughness is not None else sub.roughness
        sub_sec_col_in = b.add_input("Secondary Color", "RGBA", sec_color, layer=sub_layer)
        sub_sec_rough_in = b.add_input(
            "Secondary Roughness", "FLOAT", sec_rough, minimum=0.0, maximum=1.0, layer=sub_layer,
        )

        # Build distinct physical pattern network per substrate family / pattern op.
        pattern_sig: tuple[str, str]
        if sub.pattern == "wood_grain" or (sub.kind == "wood" and sub.pattern == "bands"):
            # Anisotropic wood grain: stretched mapping along grain axis + warped Wave bands.
            ax_i = "xyz".index(sub.axis)
            inv_scale = [
                (0.2 / sub.scale_m[i]) if i == ax_i else (1.0 / sub.scale_m[i])
                for i in range(3)
            ]
            map_id = b.add_node("sub_wood_map", "Mapping", {"Scale": inv_scale}, layer=sub_layer)
            b.link(coords[0], coords[1], map_id, "Vector")
            wave_id = b.add_node(
                "sub_wood_wave",
                "Wave",
                {
                    "wave_type": "BANDS",
                    "bands_direction": _axis_band_dir(sub.axis),
                    "Scale": 1.0,
                    "Distortion": max(0.5, sub.distortion * 4.0),
                    "Detail": sub.detail,
                    "Detail Scale": 1.0,
                    "Detail Roughness": 0.55,
                },
                layer=sub_layer,
            )
            b.link(map_id, "Vector", wave_id, "Vector")
            pattern_sig = (wave_id, "Fac")
        elif sub.pattern == "brushed_metal":
            # Brushed metal: tight high-aspect micro-streaks along brush axis via Noise.
            ax_i = "xyz".index(sub.axis)
            inv_scale = [
                (0.1 / sub.scale_m[i]) if i == ax_i else (2.5 / sub.scale_m[i])
                for i in range(3)
            ]
            map_id = b.add_node("sub_brush_map", "Mapping", {"Scale": inv_scale}, layer=sub_layer)
            b.link(coords[0], coords[1], map_id, "Vector")
            noise_id = b.add_node(
                "sub_brush_noise",
                "Noise",
                {"Scale": 1.0, "Detail": max(4.0, sub.detail), "Roughness": 0.65, "Distortion": sub.distortion * 0.2},
                layer=sub_layer,
            )
            b.link(map_id, "Vector", noise_id, "Vector")
            pattern_sig = (noise_id, "Fac")
        elif sub.pattern == "weave":
            # Fabric weave: orthogonal dual Wave warp/weft interference.
            plane = {"x": ("Y", "Z"), "y": ("Z", "X"), "z": ("X", "Y")}[sub.axis]
            map_id = b.add_node(
                "sub_weave_map", "Mapping", {"Scale": [1.0 / s for s in sub.scale_m]}, layer=sub_layer,
            )
            b.link(coords[0], coords[1], map_id, "Vector")
            w1 = b.add_node(
                "sub_weave_warp",
                "Wave",
                {
                    "wave_type": "BANDS",
                    "bands_direction": plane[0],
                    "Scale": 1.0,
                    "Distortion": sub.distortion * 0.3,
                    "Detail": 1.0,
                },
                layer=sub_layer,
            )
            w2 = b.add_node(
                "sub_weave_weft",
                "Wave",
                {
                    "wave_type": "BANDS",
                    "bands_direction": plane[1],
                    "Scale": 1.0,
                    "Distortion": sub.distortion * 0.3,
                    "Detail": 1.0,
                },
                layer=sub_layer,
            )
            b.link(map_id, "Vector", w1, "Vector")
            b.link(map_id, "Vector", w2, "Vector")
            weave_mul = b.add_node("sub_weave_interlace", "Math", {"operation": "MULTIPLY"}, layer=sub_layer)
            b.link(w1, "Fac", weave_mul, "Value")
            b.link(w2, "Fac", weave_mul, "Value_001")
            pattern_sig = (weave_mul, "Value")
        elif sub.pattern == "voronoi":
            map_id = b.add_node(
                "sub_voronoi_map", "Mapping", {"Scale": [1.0 / s for s in sub.scale_m]}, layer=sub_layer,
            )
            b.link(coords[0], coords[1], map_id, "Vector")
            vor_id = b.add_node(
                "sub_voronoi", "Voronoi", {"Scale": 1.0, "Randomness": 0.9, "feature": "F1"}, layer=sub_layer,
            )
            b.link(map_id, "Vector", vor_id, "Vector")
            pattern_sig = (vor_id, "Distance")
        elif sub.pattern == "bands":
            map_id = b.add_node(
                "sub_bands_map", "Mapping", {"Scale": [1.0 / s for s in sub.scale_m]}, layer=sub_layer,
            )
            b.link(coords[0], coords[1], map_id, "Vector")
            wave_id = b.add_node(
                "sub_bands_wave",
                "Wave",
                {
                    "wave_type": "BANDS",
                    "bands_direction": _axis_band_dir(sub.axis),
                    "Scale": 1.0,
                    "Distortion": sub.distortion * 2.0,
                    "Detail": min(sub.detail, 4.0),
                },
                layer=sub_layer,
            )
            b.link(map_id, "Vector", wave_id, "Vector")
            pattern_sig = (wave_id, "Fac")
        else:  # noise
            map_id = b.add_node(
                "sub_noise_map", "Mapping", {"Scale": [1.0 / s for s in sub.scale_m]}, layer=sub_layer,
            )
            b.link(coords[0], coords[1], map_id, "Vector")
            noise_id = b.add_node(
                "sub_noise",
                "Noise",
                {"Scale": 1.0, "Detail": sub.detail, "Roughness": 0.55, "Distortion": sub.distortion},
                layer=sub_layer,
            )
            b.link(map_id, "Vector", noise_id, "Vector")
            pattern_sig = (noise_id, "Fac")

        cmix = b.add_node("sub_color_mix", "Mix", {"data_type": "RGBA"}, layer=sub_layer)
        b.link(pattern_sig[0], pattern_sig[1], cmix, "Factor")
        b.link("input", sub_col_in, cmix, "A")
        b.link("input", sub_sec_col_in, cmix, "B")
        sub_color = (cmix, "Result")
        color_is_const = False

        rmix = b.add_node("sub_rough_mix", "Mix", {"data_type": "FLOAT"}, layer=sub_layer)
        b.link(pattern_sig[0], pattern_sig[1], rmix, "Factor")
        b.link("input", sub_rough_in, rmix, "A")
        b.link("input", sub_sec_rough_in, rmix, "B")
        sub_rough = (rmix, "Result")
        rough_is_const = False

        sub_height = pattern_sig
        height_is_const = False

        if sub.relief_m > 0.0:
            bump_id = b.add_node(
                "sub_bump", "Bump", {"Strength": 1.0, "Distance": sub.relief_m}, layer=sub_layer,
            )
            b.link(pattern_sig[0], pattern_sig[1], bump_id, "Height")
            b.link(sub_normal[0], sub_normal[1], bump_id, "Normal")
            sub_normal = (bump_id, "Normal")
            normal_is_const = False

    # Keep snapshots of substrate AND previous layer so chip/wear truly reveal underlying properties!
    cur_color = sub_color
    cur_rough = sub_rough
    cur_metal = sub_metal
    cur_normal = sub_normal
    cur_height = sub_height
    sub_state = (sub_color, sub_rough, sub_metal, sub_normal, sub_height)

    coat_weight_sig: tuple[str, str] | None = None
    coat_rough_sig: tuple[str, str] | None = None
    coat_ior_val = 1.5
    coat_normal_sig: tuple[str, str] | None = None
    last_mask_sig: tuple[str, str] | None = None

    layer_digests: dict[str, str] = {"substrate": sub.digest()}

    # 3. Coating stack: primer -> paint -> varnish -> dirt -> wear / chip.
    (
        cur_color,
        cur_rough,
        cur_metal,
        cur_normal,
        cur_height,
        coat_weight_sig,
        coat_rough_sig,
        coat_ior_val,
        coat_normal_sig,
        last_mask_sig,
        color_is_const,
        rough_is_const,
        metal_is_const,
        normal_is_const,
        height_is_const,
        const_color,
        const_rough,
        const_metal,
    ) = _apply_coatings(
        b,
        recipe.coatings,
        coords=coords,
        sub_state=sub_state,
        cur_state=(cur_color, cur_rough, cur_metal, cur_normal, cur_height),
        const_flags=(color_is_const, rough_is_const, metal_is_const, normal_is_const, height_is_const),
        const_vals=(const_color, const_rough, const_metal),
        layer_digests=layer_digests,
    )

    # 4. Principled BSDF & GroupOutput with typed bake channels.
    bsdf_params: dict[str, Any] = {
        "Base Color": list(srgb_to_linear(sub.base_color)),
        "Roughness": sub.roughness,
        "Metallic": sub.metallic,
        "Coat IOR": coat_ior_val,
    }
    bsdf_id = b.add_node("principled", "PrincipledBSDF", bsdf_params, layer="output")
    b.link(cur_color[0], cur_color[1], bsdf_id, "Base Color")
    b.link(cur_rough[0], cur_rough[1], bsdf_id, "Roughness")
    b.link(cur_metal[0], cur_metal[1], bsdf_id, "Metallic")
    if not normal_is_const:
        b.link(cur_normal[0], cur_normal[1], bsdf_id, "Normal")
    if coat_weight_sig is not None:
        b.link(coat_weight_sig[0], coat_weight_sig[1], bsdf_id, "Coat Weight")
    if coat_rough_sig is not None:
        b.link(coat_rough_sig[0], coat_rough_sig[1], bsdf_id, "Coat Roughness")
    if coat_normal_sig is not None:
        b.link(coat_normal_sig[0], coat_normal_sig[1], bsdf_id, "Coat Normal")

    b.add_node("output", "GroupOutput", {}, layer="output")
    b.link(bsdf_id, "BSDF", "output", "BSDF")

    outputs: dict[str, OutputChannel] = {}
    channel_wires: dict[str, tuple[tuple[str, str], bool, Any]] = {
        "base_color": (cur_color, color_is_const, const_color),
        "roughness": (cur_rough, rough_is_const, const_rough),
        "metallic": (cur_metal, metal_is_const, const_metal),
        "normal": (cur_normal, normal_is_const, (0.0, 0.0, 1.0)),
        "height": (cur_height or ("input", "AO"), height_is_const, 0.0),
        "ao": (("input", "AO"), False, None),
        "curvature": (("input", "Curvature"), False, None),
        "mask": (last_mask_sig or ("input", "ObjectRandom"), last_mask_sig is None, 0.0),
    }

    for ch_name in recipe.outputs:
        spec = BAKE_OUTPUT_SPECS[ch_name]
        wire, is_const, const_val = channel_wires[ch_name]
        outputs[ch_name] = OutputChannel(
            name=ch_name,
            socket_name=spec["socket_name"],
            socket_type=spec["socket_type"],
            colorspace=spec["colorspace"],
            units=spec["units"],
            linear_data=spec["linear_data"],
            is_constant=is_const,
            constant_value=const_val if is_const else None,
        )
        b.link(wire[0], wire[1], "output", spec["socket_name"])

    graph = MaterialGraph(
        id=recipe.id,
        version=MATERIAL_GRAPH_VERSION,
        physical_scale_m=recipe.physical_scale_m,
        coordinates=recipe.coordinates,
        inputs=tuple(b.inputs),
        nodes=tuple(b.nodes),
        links=tuple(b.links),
        outputs=outputs,
        layer_digests=layer_digests,
        variation=recipe.variation,
        require_visible_pattern=recipe.require_visible_pattern,
        recipe=recipe.to_dict(),
    )
    validate_material_graph(graph)
    return graph


# --------------------------------------------------------------------------- Legacy PartMaterial conversion


def part_material_to_recipe(
    part: PartMaterial | Mapping[str, Any],
    *,
    material_id: str = "part_material",
    require_visible_pattern: bool = False,
) -> MaterialRecipe:
    """Convert an existing F01/F21 PartMaterial (uniform, noise, bands, weave) into a MaterialRecipe."""
    parsed = part if isinstance(part, PartMaterial) else parse_part_material(part)
    if parsed.texture is None:
        return MaterialRecipe(
            id=material_id,
            substrate=SubstrateLayer(
                kind="metal" if parsed.metallic >= 0.7 else "generic",
                base_color=parsed.base_color,
                roughness=parsed.roughness,
                metallic=parsed.metallic,
                pattern="uniform",
            ),
            require_visible_pattern=require_visible_pattern,
        )

    tex = parsed.texture
    pat = tex.pattern
    if isinstance(pat, Noise):
        substrate = SubstrateLayer(
            kind="metal" if parsed.metallic >= 0.7 else "stone",
            base_color=parsed.base_color,
            secondary_color=tex.color,
            roughness=parsed.roughness,
            secondary_roughness=tex.roughness,
            metallic=parsed.metallic,
            pattern="noise",
            scale_m=pat.scale_m,
            relief_m=tex.relief_m,
        )
    elif isinstance(pat, Bands):
        substrate = SubstrateLayer(
            kind="wood" if parsed.metallic < 0.2 else "metal",
            base_color=parsed.base_color,
            secondary_color=tex.color,
            roughness=parsed.roughness,
            secondary_roughness=tex.roughness,
            metallic=parsed.metallic,
            pattern="bands",
            scale_m=(pat.spacing_m, pat.spacing_m, pat.spacing_m),
            axis=pat.axis,
            distortion=pat.distortion,
            relief_m=tex.relief_m,
        )
    elif isinstance(pat, Weave):
        substrate = SubstrateLayer(
            kind="fabric",
            base_color=parsed.base_color,
            secondary_color=tex.color,
            roughness=parsed.roughness,
            secondary_roughness=tex.roughness,
            metallic=parsed.metallic,
            pattern="weave",
            scale_m=(pat.spacing_m, pat.spacing_m, pat.spacing_m),
            axis=pat.axis,
            relief_m=tex.relief_m,
        )
    else:
        raise MaterialGraphError(f"unsupported PartMaterial pattern {pat!r}")

    return MaterialRecipe(
        id=material_id,
        coordinates=tex.effective_coordinates,
        substrate=substrate,
        require_visible_pattern=require_visible_pattern,
    )


def part_material_to_graph(
    part: PartMaterial | Mapping[str, Any],
    *,
    material_id: str = "part_material",
    require_visible_pattern: bool = False,
) -> MaterialGraph:
    """Convert an existing PartMaterial losslessly into a validated MaterialGraph."""
    return compile_material_recipe(
        part_material_to_recipe(part, material_id=material_id, require_visible_pattern=require_visible_pattern)
    )


def _seed_offset_vec(seed: int) -> list[float]:
    h = hashlib.sha256(f"sf_micro_seed:{seed}".encode()).digest()
    vals = [((h[i] << 8) | h[i + 1]) / 65535.0 * 37.0 for i in (0, 2, 4)]
    return [round(v, 5) for v in vals]


def compile_micro_detail_material(
    recipe: MaterialRecipe,
    micro_layers: Sequence[Any] = (),
    *,
    intent: Any | None = None,
    frequency_map: Any | None = None,
    target_mode: str = "high_source",
    surface_diff_normal_image_id: str | None = None,
    micro_enabled: bool = True,
    strict_frequency_check: bool = False,
) -> MaterialGraph:
    """Compile an F22 MaterialRecipe with F24 procedural micro layers and frequency-band protection.

    * Enforces :class:`SurfaceIntent` so dirt/aging/scratches/wear cannot be
      assigned without explicit user intent.
    * Prevents double application: in ``high_source`` mode, any micro layer
      whose ID is already in geometry/displacement or whose frequency lies
      below ``frequency_map.mesh_cutoff_hz_m`` is stripped from the dense
      normal chain (or raises ``DoubleApplicationError`` when strict).
    * In ``render_target`` mode, wires ``surface_diff_normal_image_id`` (the
      baked high->low surface difference normal map) before fine micro bumps.
    * ``micro_enabled=False`` compiles an exact OFF baseline for close-up
      grazing-light ON/OFF verification without altering the substrate.
    """
    from .microdetail import (
        DoubleApplicationError,
        FrequencyBandMap,
        MicroLayerSpec,
        SurfaceIntent,
        validate_micro_layers_against_intent,
    )

    if target_mode not in ("high_source", "render_target"):
        raise MaterialGraphError("target_mode must be 'high_source' or 'render_target'")

    parsed_layers: list[MicroLayerSpec] = [
        layer if isinstance(layer, MicroLayerSpec) else MicroLayerSpec.from_dict(layer)
        for layer in micro_layers
    ]
    if intent is None:
        eff_intent = SurfaceIntent()
    elif isinstance(intent, SurfaceIntent):
        eff_intent = intent
    elif isinstance(intent, Mapping):
        eff_intent = SurfaceIntent(
            allow_dirt=bool(intent.get("allow_dirt", False)),
            allow_aging=bool(intent.get("allow_aging", False)),
            allow_wear=bool(intent.get("allow_wear", False)),
            allow_scratches=bool(intent.get("allow_scratches", False)),
            requested_effects=tuple(str(x) for x in intent.get("requested_effects", ())),
        )
    else:
        raise MaterialGraphError("intent must be SurfaceIntent or mapping")

    # Enforce intent guard for BOTH F24 micro layers AND F22 weathering coatings.
    validate_micro_layers_against_intent(parsed_layers, eff_intent)
    for coat in recipe.coatings:
        if coat.kind in ("dirt", "wear", "chip") and not eff_intent.authorizes(coat.kind):
            raise MaterialGraphError(
                f"coating {coat.id!r} (kind={coat.kind!r}) refused without matching surface intent"
            )

    fmap: FrequencyBandMap | None = None
    if frequency_map is not None:
        fmap = (
            frequency_map
            if isinstance(frequency_map, FrequencyBandMap)
            else FrequencyBandMap.from_dict(frequency_map)
        )
        fmap.validate_no_double_application()

    # Determine active micro layers after frequency-band anti-double-counting filter.
    active_layers: list[MicroLayerSpec] = []
    excluded_layers: dict[str, str] = {}
    if micro_enabled:
        for layer in parsed_layers:
            if target_mode == "high_source" and fmap is not None:
                assigned = fmap.detail_assignments.get(layer.id)
                layer_freq = float(layer.frequency_hz_m or (1.0 / layer.scale_m))
                if assigned in ("geometry", "displacement"):
                    reason = f"already represented by {assigned} in high_source"
                    if strict_frequency_check:
                        raise DoubleApplicationError(f"micro layer {layer.id!r}: {reason}")
                    excluded_layers[layer.id] = reason
                    continue
                if fmap.mesh_cutoff_hz_m > 0.0 and layer_freq < fmap.mesh_cutoff_hz_m - 1e-6:
                    reason = (
                        f"frequency {layer_freq:.2f} cyc/m is below high_source mesh cutoff "
                        f"{fmap.mesh_cutoff_hz_m:.2f} cyc/m"
                    )
                    if strict_frequency_check:
                        raise DoubleApplicationError(f"micro layer {layer.id!r}: {reason}")
                    excluded_layers[layer.id] = reason
                    continue
            active_layers.append(layer)

    # Start from standard F22 compiled base graph if no micro layers and no baked surface diff.
    if not active_layers and (target_mode != "render_target" or not surface_diff_normal_image_id):
        base = compile_material_recipe(recipe)
        meta = dict(base.metadata)
        meta.update({
            "target_mode": target_mode,
            "micro_enabled": micro_enabled,
            "applied_micro_layers": [],
            "excluded_micro_layers": excluded_layers,
            "frequency_map": fmap.to_dict() if fmap is not None else None,
        })
        return replace(base, metadata=meta)

    # Build extended graph preserving F22 substrate & coatings, then chain micro layers + optional surface diff.
    base_graph = compile_material_recipe(recipe)
    b = _GraphBuilder()
    b.inputs = list(base_graph.inputs)
    b._input_names = {spec.name for spec in b.inputs}
    b.nodes = [n for n in base_graph.nodes if n.id not in ("principled", "output")]
    b.links = [lk for lk in base_graph.links if lk.to_node not in ("principled", "output")]

    # Recover current color/roughness/metallic/normal/height wires feeding PrincipledBSDF.
    bsdf_in_links = {
        lk.to_socket: (lk.from_node, lk.from_socket) for lk in base_graph.links if lk.to_node == "principled"
    }
    out_in_links = {
        lk.to_socket: (lk.from_node, lk.from_socket) for lk in base_graph.links if lk.to_node == "output"
    }
    orig_bsdf = next(n for n in base_graph.nodes if n.id == "principled")

    cur_color = bsdf_in_links["Base Color"]
    cur_rough = bsdf_in_links["Roughness"]
    cur_metal = bsdf_in_links["Metallic"]
    cur_normal = bsdf_in_links.get("Normal", ("input", "ObjectNormal"))
    cur_height = out_in_links.get("Height")
    color_is_const = base_graph.outputs["base_color"].is_constant if "base_color" in base_graph.outputs else False
    rough_is_const = base_graph.outputs["roughness"].is_constant if "roughness" in base_graph.outputs else False
    metal_is_const = base_graph.outputs["metallic"].is_constant if "metallic" in base_graph.outputs else False
    normal_is_const = base_graph.outputs["normal"].is_constant if "normal" in base_graph.outputs else True
    height_is_const = base_graph.outputs["height"].is_constant if "height" in base_graph.outputs else True

    coords: tuple[str, str] = ("input", "Vector")
    if any(n.id == "var_scale_apply" for n in b.nodes):
        coords = ("var_scale_apply", "Vector")
    elif any(n.id == "var_coord_add" for n in b.nodes):
        coords = ("var_coord_add", "Vector")

    layer_digests = dict(base_graph.layer_digests)

    # Render-target surface-difference baked normal map (from high_source -> render_target).
    if target_mode == "render_target" and surface_diff_normal_image_id:
        _id(surface_diff_normal_image_id, "surface_diff_normal_image_id")
        diff_tex = b.add_node(
            "rt_surface_diff_tex",
            "ImageTexture",
            {
                "image_id": surface_diff_normal_image_id,
                "colorspace": "Non-Color",
                "normal_convention": "opengl",
            },
            layer="micro:surface_diff",
        )
        b.link(coords[0], coords[1], diff_tex, "Vector")
        diff_nrm = b.add_node("rt_surface_diff_nmap", "NormalMap", {"Strength": 1.0}, layer="micro:surface_diff")
        b.link(diff_tex, "Color", diff_nrm, "Color")
        cur_normal = (
            (diff_nrm, "Normal")
            if normal_is_const
            else _combine_normals(b, "rt_diff", cur_normal, (diff_nrm, "Normal"), 0.5, "micro:surface_diff")
        )
        normal_is_const = False
        layer_digests["micro:surface_diff"] = _canonical_digest({"image_id": surface_diff_normal_image_id})

    # Compile each authorized micro layer into bounded shader nodes.
    last_mask_sig = out_in_links.get("Mask")
    for ml in active_layers:
        safe = re.sub(r"[^A-Za-z0-9_]", "_", ml.id)
        mlayer = f"micro:{ml.id}"
        layer_digests[mlayer] = _canonical_digest(ml.to_dict())

        # Physical coordinate transform with direction, anisotropy & deterministic seed offset.
        aniso = ml.anisotropy
        if ml.kind == "fibers":
            aniso = max(aniso, 4.0)
        elif ml.kind == "scratches":
            aniso = max(aniso, 8.0)
        sx = 1.0 / (ml.scale_m * aniso)
        sy = 1.0 / ml.scale_m
        sz = 1.0 / ml.scale_m
        map_id = b.add_node(
            f"m_{safe}_map",
            "Mapping",
            {
                "Location": _seed_offset_vec(ml.seed),
                "Rotation": [0.0, 0.0, math.radians(ml.direction_deg)],
                "Scale": [sx, sy, sz],
            },
            layer=mlayer,
        )
        b.link(coords[0], coords[1], map_id, "Vector")

        sig: tuple[str, str]
        if ml.kind == "pores":
            vor = b.add_node(
                f"m_{safe}_vor", "Voronoi", {"Scale": 1.0, "Randomness": 0.9, "feature": "F1"}, layer=mlayer,
            )
            b.link(map_id, "Vector", vor, "Vector")
            hi_stop = max(0.08, min(0.55, 0.16 + 0.28 * ml.density))
            ramp = b.add_node(
                f"m_{safe}_ramp",
                "ColorRamp",
                {
                    "stops": [
                        {"position": 0.0, "color": [0.0, 0.0, 0.0, 0.0]},
                        {"position": hi_stop, "color": [1.0, 1.0, 1.0, 1.0]},
                    ]
                },
                layer=mlayer,
            )
            b.link(vor, "Distance", ramp, "Fac")
            sig = (ramp, "Alpha")
        elif ml.kind == "fibers":
            nz = b.add_node(
                f"m_{safe}_fib",
                "Noise",
                {"Scale": 1.0, "Detail": 6.0, "Roughness": 0.6, "Distortion": 0.25},
                layer=mlayer,
            )
            b.link(map_id, "Vector", nz, "Vector")
            sig = (nz, "Fac")
        elif ml.kind == "weave":
            w1 = b.add_node(
                f"m_{safe}_w1",
                "Wave",
                {"wave_type": "BANDS", "bands_direction": "X", "Scale": 1.0, "Detail": 1.0, "Distortion": 0.1},
                layer=mlayer,
            )
            w2 = b.add_node(
                f"m_{safe}_w2",
                "Wave",
                {"wave_type": "BANDS", "bands_direction": "Y", "Scale": 1.0, "Detail": 1.0, "Distortion": 0.1},
                layer=mlayer,
            )
            b.link(map_id, "Vector", w1, "Vector")
            b.link(map_id, "Vector", w2, "Vector")
            wmix = b.add_node(f"m_{safe}_wmix", "Mix", {"data_type": "FLOAT", "Factor": 0.5}, layer=mlayer)
            b.link(w1, "Fac", wmix, "A")
            b.link(w2, "Fac", wmix, "B")
            sig = (wmix, "Result")
        elif ml.kind == "scratches":
            vor = b.add_node(
                f"m_{safe}_scr",
                "Voronoi",
                {"Scale": 1.0, "Randomness": 0.95, "feature": "DISTANCE_TO_EDGE"},
                layer=mlayer,
            )
            b.link(map_id, "Vector", vor, "Vector")
            edge_w = max(0.015, min(0.2, 0.02 + 0.08 * ml.density))
            ramp = b.add_node(
                f"m_{safe}_ramp",
                "ColorRamp",
                {
                    "stops": [
                        {"position": 0.0, "color": [0.0, 0.0, 0.0, 0.0]},
                        {"position": edge_w, "color": [1.0, 1.0, 1.0, 1.0]},
                    ]
                },
                layer=mlayer,
            )
            b.link(vor, "Distance", ramp, "Fac")
            sig = (ramp, "Alpha")
        else:  # wear_scuffs, dirt, aging
            nz = b.add_node(
                f"m_{safe}_nz",
                "Noise",
                {"Scale": 1.0, "Detail": 5.0, "Roughness": 0.65, "Distortion": 0.3},
                layer=mlayer,
            )
            b.link(map_id, "Vector", nz, "Vector")
            lo_s = max(0.05, 0.7 - 0.45 * ml.density)
            hi_s = min(0.98, lo_s + 0.25)
            ramp = b.add_node(
                f"m_{safe}_ramp",
                "ColorRamp",
                {
                    "stops": [
                        {"position": lo_s, "color": [0.0, 0.0, 0.0, 0.0]},
                        {"position": hi_s, "color": [1.0, 1.0, 1.0, 1.0]},
                    ]
                },
                layer=mlayer,
            )
            b.link(nz, "Fac", ramp, "Fac")
            sig = (ramp, "Alpha")

        # Optional distribution / physical mask modulation.
        dist_mask: tuple[str, str] | None = None
        if ml.mask_kind is not None and ml.mask_kind in MASK_KINDS:
            dist_mask = _build_mask_nodes(b, f"m_{safe}_pm", MaskSpec(kind=ml.mask_kind), coords, mlayer)
        elif ml.distribution == "edge_biased":
            edge_in = b.add_input("EdgeDistance", "FLOAT", 0.0, minimum=0.0, maximum=1.0, layer="coords")
            dist_mask = ("input", edge_in)
        elif ml.distribution == "crevice_biased":
            acc_in = b.add_input("Accessibility", "FLOAT", 1.0, minimum=0.0, maximum=1.0, layer="coords")
            inv_acc = b.add_node(f"m_{safe}_crev", "Math", {"operation": "SUBTRACT", "Value": 1.0}, layer=mlayer)
            b.link("input", acc_in, inv_acc, "Value_001")
            dist_mask = (inv_acc, "Value")
        elif ml.distribution == "contact_biased":
            con_in = b.add_input("ContactMask", "FLOAT", 0.0, minimum=0.0, maximum=1.0, layer="coords")
            dist_mask = ("input", con_in)
        elif ml.distribution == "clustered":
            c_map = b.add_node(
                f"m_{safe}_cmap",
                "Mapping",
                {"Location": _seed_offset_vec(ml.seed + 71), "Scale": [0.2 / ml.scale_m] * 3},
                layer=mlayer,
            )
            b.link(coords[0], coords[1], c_map, "Vector")
            c_nz = b.add_node(f"m_{safe}_cnz", "Noise", {"Scale": 1.0, "Detail": 2.0}, layer=mlayer)
            b.link(c_map, "Vector", c_nz, "Vector")
            dist_mask = (c_nz, "Fac")

        if dist_mask is not None:
            m_mul = b.add_node(f"m_{safe}_mod", "Math", {"operation": "MULTIPLY"}, layer=mlayer)
            b.link(sig[0], sig[1], m_mul, "Value")
            b.link(dist_mask[0], dist_mask[1], m_mul, "Value_001")
            sig = (m_mul, "Value")
            last_mask_sig = dist_mask

        # Relief -> chained directional Bump (strictly obeying physical amplitude_m!).
        if ml.amplitude_m > 0.0:
            amp_in = b.add_input(
                f"{ml.id} Relief Distance", "FLOAT", ml.amplitude_m, minimum=0.0, maximum=MAX_RELIEF_M, layer=mlayer,
            )
            bmp = b.add_node(f"m_{safe}_bump", "Bump", {"Strength": 1.0}, layer=mlayer)
            b.link("input", amp_in, bmp, "Distance")
            b.link(sig[0], sig[1], bmp, "Height")
            b.link(cur_normal[0], cur_normal[1], bmp, "Normal")
            cur_normal = (bmp, "Normal")
            normal_is_const = False
            cur_height = sig
            height_is_const = False

        # Roughness modulation (clamped to [0, 1]).
        if abs(ml.roughness_delta) > 1e-6:
            r_sc = b.add_node(
                f"m_{safe}_rdelta", "Math", {"operation": "MULTIPLY", "Value_001": ml.roughness_delta}, layer=mlayer,
            )
            b.link(sig[0], sig[1], r_sc, "Value")
            r_add = b.add_node(
                f"m_{safe}_radd", "Math", {"operation": "ADD", "use_clamp": True}, layer=mlayer,
            )
            b.link(cur_rough[0], cur_rough[1], r_add, "Value")
            b.link(r_sc, "Value", r_add, "Value_001")
            cur_rough = (r_add, "Value")
            rough_is_const = False

        # Optional micro color tinting (e.g. darkened pores or edge scuff tint).
        if ml.color_tint is not None:
            tint_lin = srgb_to_linear(ml.color_tint)
            tint_in = b.add_input(f"{ml.id} Tint", "RGBA", tint_lin, layer=mlayer)
            cmix = b.add_node(f"m_{safe}_cmix", "Mix", {"data_type": "RGBA"}, layer=mlayer)
            b.link(sig[0], sig[1], cmix, "Factor")
            b.link(cur_color[0], cur_color[1], cmix, "A")
            b.link("input", tint_in, cmix, "B")
            cur_color = (cmix, "Result")
            color_is_const = False

    # Re-attach PrincipledBSDF and GroupOutput cleanly.
    bsdf_id = b.add_node("principled", "PrincipledBSDF", dict(orig_bsdf.params), layer="output")
    b.link(cur_color[0], cur_color[1], bsdf_id, "Base Color")
    b.link(cur_rough[0], cur_rough[1], bsdf_id, "Roughness")
    b.link(cur_metal[0], cur_metal[1], bsdf_id, "Metallic")
    if not normal_is_const:
        b.link(cur_normal[0], cur_normal[1], bsdf_id, "Normal")
    for extra_sock in ("Coat Weight", "Coat Roughness", "Coat Normal"):
        if extra_sock in bsdf_in_links:
            src_n, src_s = bsdf_in_links[extra_sock]
            b.link(src_n, src_s, bsdf_id, extra_sock)

    b.add_node("output", "GroupOutput", {}, layer="output")
    b.link(bsdf_id, "BSDF", "output", "BSDF")

    bc_const = base_graph.outputs["base_color"].constant_value if "base_color" in base_graph.outputs else None
    rg_const = base_graph.outputs["roughness"].constant_value if "roughness" in base_graph.outputs else None
    mt_const = base_graph.outputs["metallic"].constant_value if "metallic" in base_graph.outputs else None
    outputs: dict[str, OutputChannel] = {}
    channel_wires: dict[str, tuple[tuple[str, str], bool, Any]] = {
        "base_color": (cur_color, color_is_const, bc_const),
        "roughness": (cur_rough, rough_is_const, rg_const),
        "metallic": (cur_metal, metal_is_const, mt_const),
        "normal": (cur_normal, normal_is_const, (0.0, 0.0, 1.0)),
        "height": (cur_height or ("input", "AO"), height_is_const, 0.0),
        "ao": (("input", "AO"), False, None),
        "curvature": (("input", "Curvature"), False, None),
        "mask": (last_mask_sig or ("input", "ObjectRandom"), last_mask_sig is None, 0.0),
    }
    for ch_name in recipe.outputs:
        spec = BAKE_OUTPUT_SPECS[ch_name]
        wire, is_const, const_val = channel_wires[ch_name]
        outputs[ch_name] = OutputChannel(
            name=ch_name,
            socket_name=spec["socket_name"],
            socket_type=spec["socket_type"],
            colorspace=spec["colorspace"],
            units=spec["units"],
            linear_data=spec["linear_data"],
            is_constant=is_const,
            constant_value=const_val if is_const else None,
        )
        b.link(wire[0], wire[1], "output", spec["socket_name"])

    meta = dict(base_graph.metadata)
    meta.update({
        "target_mode": target_mode,
        "micro_enabled": micro_enabled,
        "applied_micro_layers": [ml.id for ml in active_layers],
        "excluded_micro_layers": excluded_layers,
        "frequency_map": fmap.to_dict() if fmap is not None else None,
        "surface_diff_normal_image_id": surface_diff_normal_image_id if target_mode == "render_target" else None,
    })
    graph = MaterialGraph(
        id=base_graph.id,
        version=base_graph.version,
        physical_scale_m=base_graph.physical_scale_m,
        coordinates=base_graph.coordinates,
        inputs=tuple(b.inputs),
        nodes=tuple(b.nodes),
        links=tuple(b.links),
        outputs=outputs,
        layer_digests=layer_digests,
        variation=base_graph.variation,
        require_visible_pattern=recipe.require_visible_pattern,
        recipe=base_graph.recipe,
        metadata=meta,
    )
    validate_material_graph(graph)
    return graph


# --------------------------------------------------------------------------- LLM layer-intent schema & parser


def layered_material_schema() -> dict[str, Any]:
    """Compact JSON Schema asking a small LLM for physical layers, never raw shader sockets."""
    color = {"type": "string", "pattern": "^#[0-9a-fA-F]{6}$"}
    unit = {"type": "number", "minimum": 0, "maximum": 1}
    length = {"type": "number", "minimum": MIN_SCALE_M, "maximum": MAX_SCALE_M}
    axes = {"enum": ["x", "y", "z"]}
    substrate = {
        "type": "object",
        "additionalProperties": False,
        "required": ["kind", "base_color", "roughness", "metallic", "pattern"],
        "properties": {
            "kind": {"enum": list(SUBSTRATE_KINDS)},
            "base_color": color,
            "secondary_color": {"anyOf": [color, {"type": "null"}]},
            "roughness": unit,
            "secondary_roughness": {"anyOf": [unit, {"type": "null"}]},
            "metallic": unit,
            "pattern": {"enum": list(SUBSTRATE_PATTERNS)},
            "scale_m": length,
            "axis": axes,
            "distortion": unit,
            "relief_m": {"type": "number", "minimum": 0, "maximum": MAX_RELIEF_M},
        },
    }
    coating = {
        "type": "object",
        "additionalProperties": False,
        "required": ["id", "kind", "roughness"],
        "properties": {
            "id": {"type": "string", "pattern": "^[A-Za-z][A-Za-z0-9_.:-]{0,31}$"},
            "kind": {"enum": list(COATING_KINDS)},
            "color": {"anyOf": [color, {"type": "null"}]},
            "roughness": unit,
            "metallic": unit,
            "opacity": unit,
            "coat_weight": unit,
            "relief_m": {"type": "number", "minimum": 0, "maximum": MAX_RELIEF_M},
            "expose_layer": {"anyOf": [{"enum": ["substrate", "previous"]}, {"type": "null"}]},
            "mask_kind": {"enum": list(MASK_KINDS)},
            "mask_scale_m": length,
            "mask_threshold": unit,
            "mask_strength": unit,
            "mask_invert": {"type": "boolean"},
        },
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["substrate"],
        "properties": {
            "physical_scale_m": {"type": "number", "minimum": 0.01, "maximum": 20.0},
            "coordinate_source": {"enum": ["local_meters", "profile", "uv", "planar", "triplanar"]},
            "substrate": substrate,
            "coatings": {"type": "array", "items": coating, "maxItems": MAX_COATINGS},
        },
    }


def recipe_from_llm_layers(
    payload: Mapping[str, Any],
    *,
    material_id: str,
    require_visible_pattern: bool = False,
) -> MaterialRecipe:
    """Parse a compact LLM layer-intent response into a strict MaterialRecipe."""
    if not isinstance(payload, Mapping):
        raise MaterialGraphError("LLM layered material payload must be an object")
    allowed_top = {"physical_scale_m", "coordinate_source", "substrate", "coatings"}
    unknown = set(payload) - allowed_top
    if unknown:
        raise MaterialGraphError(f"unexpected top-level field(s): {', '.join(sorted(unknown))}")
    raw_sub = payload.get("substrate")
    if not isinstance(raw_sub, Mapping):
        raise MaterialGraphError("substrate object is required")
    scale_val = raw_sub.get("scale_m", 0.1)
    substrate = SubstrateLayer(
        kind=raw_sub["kind"],
        base_color=raw_sub["base_color"],
        secondary_color=raw_sub.get("secondary_color"),
        roughness=raw_sub["roughness"],
        secondary_roughness=raw_sub.get("secondary_roughness"),
        metallic=raw_sub["metallic"],
        pattern=raw_sub["pattern"],
        scale_m=_scale3(scale_val, "substrate.scale_m"),
        axis=raw_sub.get("axis", "z"),
        distortion=raw_sub.get("distortion", 0.0),
        relief_m=raw_sub.get("relief_m", 0.0),
    )

    coatings: list[CoatingLayer] = []
    for raw_c in payload.get("coatings") or ():
        if not isinstance(raw_c, Mapping):
            raise MaterialGraphError("coatings entries must be objects")
        mask: MaskSpec | None = None
        if "mask_kind" in raw_c:
            mask = MaskSpec(
                kind=raw_c["mask_kind"],
                scale_m=_scale3(raw_c.get("mask_scale_m", 0.1), "coating.mask_scale_m"),
                threshold=raw_c.get("mask_threshold", 0.5),
                strength=raw_c.get("mask_strength", 1.0),
                invert=raw_c.get("mask_invert", False),
            )
        coatings.append(
            CoatingLayer(
                id=raw_c["id"],
                kind=raw_c["kind"],
                color=raw_c.get("color"),
                roughness=raw_c["roughness"],
                metallic=raw_c.get("metallic", 0.0),
                opacity=raw_c.get("opacity", 1.0),
                coat_weight=raw_c.get("coat_weight", 0.0),
                relief_m=raw_c.get("relief_m", 0.0),
                expose_layer=raw_c.get("expose_layer"),
                mask=mask,
            )
        )

    coord_src = payload.get("coordinate_source", "local_meters")
    return MaterialRecipe(
        id=material_id,
        physical_scale_m=payload.get("physical_scale_m", 1.0),
        coordinates=MaterialCoordinates(source=coord_src),
        substrate=substrate,
        coatings=tuple(coatings),
        require_visible_pattern=require_visible_pattern,
    )


# --------------------------------------------------------------------------- Serialization & canonical sidecar


def parse_material_recipe(value: object) -> MaterialRecipe:
    """Validate and reconstruct a MaterialRecipe from canonical JSON."""
    if isinstance(value, MaterialRecipe):
        return value
    if not isinstance(value, Mapping):
        raise MaterialGraphError("MaterialRecipe must be a JSON object")
    allowed = {
        "version",
        "id",
        "physical_scale_m",
        "coordinates",
        "substrate",
        "coatings",
        "variation",
        "outputs",
        "require_visible_pattern",
        "regions",
    }
    extra = set(value) - allowed
    if extra:
        raise MaterialGraphError(f"MaterialRecipe has unexpected field(s): {', '.join(sorted(extra))}")
    raw_sub = value.get("substrate")
    if not isinstance(raw_sub, Mapping):
        raise MaterialGraphError("MaterialRecipe.substrate must be an object")
    substrate = SubstrateLayer(
        kind=raw_sub["kind"],
        base_color=raw_sub["base_color"],
        roughness=raw_sub["roughness"],
        metallic=raw_sub["metallic"],
        pattern=raw_sub.get("pattern", "uniform"),
        secondary_color=raw_sub.get("secondary_color"),
        secondary_roughness=raw_sub.get("secondary_roughness"),
        scale_m=_scale3(raw_sub.get("scale_m", (0.1, 0.1, 0.1)), "substrate.scale_m"),
        axis=raw_sub.get("axis", "z"),
        distortion=raw_sub.get("distortion", 0.0),
        relief_m=raw_sub.get("relief_m", 0.0),
        detail=raw_sub.get("detail", 4.0),
    )
    coatings: list[CoatingLayer] = []
    for raw_c in value.get("coatings", ()):
        if not isinstance(raw_c, Mapping):
            raise MaterialGraphError("coating must be an object")
        raw_m = raw_c.get("mask")
        mask = None
        if raw_m is not None:
            if not isinstance(raw_m, Mapping):
                raise MaterialGraphError("coating.mask must be an object")
            mask = MaskSpec(
                kind=raw_m.get("kind", "uniform"),
                scale_m=_scale3(raw_m.get("scale_m", (0.1, 0.1, 0.1)), "mask.scale_m"),
                threshold=raw_m.get("threshold", 0.5),
                softness=raw_m.get("softness", 0.15),
                strength=raw_m.get("strength", 1.0),
                invert=raw_m.get("invert", False),
                axis=raw_m.get("axis"),
                image_id=raw_m.get("image_id"),
            )
        coatings.append(
            CoatingLayer(
                id=raw_c["id"],
                kind=raw_c["kind"],
                roughness=raw_c["roughness"],
                color=raw_c.get("color"),
                metallic=raw_c.get("metallic", 0.0),
                opacity=raw_c.get("opacity", 1.0),
                coat_weight=raw_c.get("coat_weight", 0.0),
                ior=raw_c.get("ior", 1.5),
                relief_m=raw_c.get("relief_m", 0.0),
                expose_layer=raw_c.get("expose_layer"),
                mask=mask,
            )
        )
    raw_var = value.get("variation") or {}
    if not isinstance(raw_var, Mapping):
        raise MaterialGraphError("variation must be an object")
    variation = VariationSpec(
        enabled=raw_var.get("enabled", False),
        offset_range_m=_vec3_nonneg(raw_var.get("offset_range_m", (0.0, 0.0, 0.0)), "variation.offset_range_m"),
        rotation_range_deg=raw_var.get("rotation_range_deg", 0.0),
        scale_jitter=raw_var.get("scale_jitter", 0.0),
        seed=raw_var.get("seed", 0),
    )
    coords = (
        parse_material_coordinates(value["coordinates"])
        if "coordinates" in value and value["coordinates"] is not None
        else MaterialCoordinates(source="local_meters")
    )
    regions = tuple(
        RegionAssignment(region=r["region"], material_id=r["material_id"])
        for r in value.get("regions", ())
    )
    try:
        return MaterialRecipe(
            version=value.get("version", MATERIAL_RECIPE_VERSION),
            id=value["id"],
            physical_scale_m=value.get("physical_scale_m", 1.0),
            coordinates=coords,
            substrate=substrate,
            coatings=tuple(coatings),
            variation=variation,
            outputs=tuple(value.get("outputs", tuple(BAKE_OUTPUT_SPECS))),
            require_visible_pattern=bool(value.get("require_visible_pattern", False)),
            regions=regions,
        )
    except (KeyError, PartMaterialError) as exc:
        raise MaterialGraphError(str(exc)) from exc


def parse_material_graph(value: object) -> MaterialGraph:
    """Validate and reconstruct a MaterialGraph from canonical JSON."""
    if isinstance(value, MaterialGraph):
        validate_material_graph(value)
        return value
    if not isinstance(value, Mapping):
        raise MaterialGraphError("MaterialGraph must be a JSON object")
    try:
        inputs = tuple(
            GroupInputSpec(
                name=inp["name"],
                socket_type=inp["socket_type"],
                default=tuple(inp["default"]) if isinstance(inp["default"], list) else inp["default"],
                minimum=inp.get("minimum"),
                maximum=inp.get("maximum"),
                layer=inp.get("layer"),
            )
            for inp in value["inputs"]
        )
        nodes = tuple(
            GraphNode(id=n["id"], type=n["type"], params=dict(n.get("params", {})), layer=n.get("layer"))
            for n in value["nodes"]
        )
        links = tuple(
            GraphLink(
                from_node=lnk["from_node"],
                from_socket=lnk["from_socket"],
                to_node=lnk["to_node"],
                to_socket=lnk["to_socket"],
            )
            for lnk in value["links"]
        )
        outputs = {
            name: OutputChannel(
                name=ch["name"],
                socket_name=ch["socket_name"],
                socket_type=ch["socket_type"],
                colorspace=ch["colorspace"],
                units=ch["units"],
                linear_data=bool(ch["linear_data"]),
                is_constant=bool(ch["is_constant"]),
                constant_value=ch.get("constant_value"),
            )
            for name, ch in value["outputs"].items()
        }
        raw_var = value.get("variation") or {}
        variation = VariationSpec(
            enabled=raw_var.get("enabled", False),
            offset_range_m=_vec3_nonneg(raw_var.get("offset_range_m", (0.0, 0.0, 0.0)), "variation.offset_range_m"),
            rotation_range_deg=raw_var.get("rotation_range_deg", 0.0),
            scale_jitter=raw_var.get("scale_jitter", 0.0),
            seed=raw_var.get("seed", 0),
        )
        coords = (
            parse_material_coordinates(value["coordinates"])
            if value.get("coordinates") is not None
            else MaterialCoordinates(source="local_meters")
        )
        graph = MaterialGraph(
            id=value["id"],
            version=value["version"],
            physical_scale_m=float(value.get("physical_scale_m", 1.0)),
            coordinates=coords,
            inputs=inputs,
            nodes=nodes,
            links=links,
            outputs=outputs,
            layer_digests=dict(value.get("layer_digests", {})),
            variation=variation,
            require_visible_pattern=bool(value.get("require_visible_pattern", False)),
            recipe=dict(value["recipe"]) if isinstance(value.get("recipe"), Mapping) else None,
            metadata=dict(value["metadata"]) if isinstance(value.get("metadata"), Mapping) else {},
        )
    except (KeyError, TypeError, PartMaterialError) as exc:
        raise MaterialGraphError(f"malformed MaterialGraph: {exc}") from exc
    validate_material_graph(graph)
    return graph


def save_material_sidecar(path: str | Path, graphs: Mapping[str, MaterialGraph]) -> Path:
    """Persist canonical MaterialGraph descriptions alongside a scene for offline rebuild."""
    payload = {
        "version": MATERIAL_GRAPH_VERSION,
        "materials": {mat_id: graph.to_dict() for mat_id, graph in sorted(graphs.items())},
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def load_material_sidecar(path: str | Path) -> dict[str, MaterialGraph]:
    """Read and strictly validate a canonical material graph sidecar file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, Mapping) or data.get("version") != MATERIAL_GRAPH_VERSION:
        raise MaterialGraphError("unsupported or malformed material sidecar")
    raw_mats = data.get("materials")
    if not isinstance(raw_mats, Mapping):
        raise MaterialGraphError("material sidecar missing materials mapping")
    return {str(mat_id): parse_material_graph(raw) for mat_id, raw in raw_mats.items()}
