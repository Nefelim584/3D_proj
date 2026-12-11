"""The abstraction layer: parametric structures described by measurements.

A *structure* is a dataclass whose fields are measurements (``width``,
``height``, ``shelves`` ...). Its :meth:`Structure.compose` method turns those
measurements into simple parts (meshes) and/or other structures. Structures
know nothing about Blender; a backend turns the resulting tree into objects.

Defining a new structure::

    @structure("bench")
    class Bench(Structure):
        length: float = length("1.2m", doc="Seat length")
        height: float = length("45cm", doc="Seat height")

        def compose(self):
            return [Part.block("seat", (-self.length / 2, -0.2, self.height - 0.04),
                               (self.length / 2, 0.2, self.height))]
"""

from __future__ import annotations

import difflib
import inspect
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass
from typing import Any, ClassVar, TypeVar, cast, dataclass_transform

from . import geometry
from .geometry import Mesh, Vec3
from .materials import PRESETS, Material, resolve_material
from .units import UnitError, default_unit, parse_angle, parse_length


class StructureError(ValueError):
    pass


# --------------------------------------------------------------------------- params


@dataclass(frozen=True)
class ParamSpec:
    kind: str
    doc: str = ""
    coerce: Callable[[Any], Any] | None = None
    min: float | None = None
    inclusive: bool = False
    max: float | None = None
    options: tuple[str, ...] = ()
    optional: bool = False


def _field(default: Any, spec: ParamSpec, default_factory: Any = MISSING) -> Any:
    if default_factory is not MISSING:
        return field(default_factory=default_factory, metadata={"sf": spec})
    return field(default=default, metadata={"sf": spec})


def length(
    default: Any = MISSING,
    *,
    doc: str = "",
    min: float | None = 0.0,
    allow_zero: bool = False,
    optional: bool = False,
) -> Any:
    """A length in meters. Accepts numbers or strings such as ``"80cm"``."""
    spec = ParamSpec("length", doc, parse_length, min, allow_zero, optional=optional)
    if isinstance(default, (int, float)) and not isinstance(default, bool):
        default = f"{default!r}m"
    # Defaults stay unit-tagged strings so a scene's default unit never rescales them.
    return _field(default, spec)


def angle(default: Any = 0.0, *, doc: str = "") -> Any:
    """An angle in degrees. Accepts numbers or strings such as ``"0.5rad"``."""
    return _field(parse_angle(default), ParamSpec("angle", doc, parse_angle))


def integer(default: Any = MISSING, *, doc: str = "", min: int | None = 1, max: int | None = None) -> Any:
    return _field(default, ParamSpec("integer", doc, _to_int, min, inclusive=True))


def number(default: Any = MISSING, *, doc: str = "", min: float | None = None) -> Any:
    return _field(default, ParamSpec("number", doc, float, min, inclusive=True))


def flag(default: bool | None = False, *, doc: str = "") -> Any:
    return _field(default, ParamSpec("flag", doc, _to_bool, optional=default is None))


def choice(default: str, options: Sequence[str], *, doc: str = "") -> Any:
    return _field(default, ParamSpec("choice", doc, str, options=tuple(options)))


def material(default: str | None = None, *, doc: str = "Material preset, #hex colour or table") -> Any:
    return _field(default, ParamSpec("material", doc, resolve_material, optional=True))


def text(default: str | None = None, *, doc: str = "") -> Any:
    return _field(default, ParamSpec("text", doc, str, optional=True))


def items(item_type: type, *, doc: str = "", default_factory: Any = list) -> Any:
    """A list of nested parameter objects (e.g. openings in a wall)."""

    def coerce(values: Any) -> list[Any]:
        if isinstance(values, dict):
            values = [values]
        return [v if isinstance(v, item_type) else item_type(**v) for v in values]

    return _field(MISSING, ParamSpec("items", doc, coerce), default_factory=default_factory)


def vector(*, doc: str = "") -> Any:
    return _field(MISSING, ParamSpec("vector", doc, _to_position), default_factory=lambda: (0.0, 0.0, 0.0))


def rotation(*, doc: str = "") -> Any:
    return _field(MISSING, ParamSpec("rotation", doc, _to_rotation), default_factory=lambda: (0.0, 0.0, 0.0))


def _to_int(value: Any) -> int:
    if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
        raise ValueError(f"expected a whole number, got {value!r}")
    return int(value)


def _to_bool(value: Any) -> bool:
    if isinstance(value, str):
        if value.lower() in ("true", "yes", "on", "1"):
            return True
        if value.lower() in ("false", "no", "off", "0"):
            return False
    if isinstance(value, (bool, int)):
        return bool(value)
    raise ValueError(f"expected true/false, got {value!r}")


def _to_position(value: Any) -> Vec3:
    values = list(value)
    if len(values) == 2:
        values.append(0)
    if len(values) != 3:
        raise ValueError(f"position needs 2 or 3 components, got {value!r}")
    return tuple(parse_length(v) for v in values)  # type: ignore[return-value]


def _to_rotation(value: Any) -> Vec3:
    if isinstance(value, (int, float, str)):
        return (0.0, 0.0, parse_angle(value))
    values = [parse_angle(v) for v in value]
    if len(values) != 3:
        raise ValueError(f"rotation needs one angle (around Z) or three (X, Y, Z), got {value!r}")
    return tuple(values)  # type: ignore[return-value]


@dataclass(kw_only=True)
class Params:
    """Base for any dataclass whose fields are declared with the helpers above."""

    def __post_init__(self) -> None:
        for f in fields(self):
            spec: ParamSpec | None = f.metadata.get("sf")
            if spec is None:
                continue
            value = getattr(self, f.name)
            if value is None and spec.optional:
                continue
            try:
                if spec.coerce is not None:
                    value = spec.coerce(value)
                if spec.options and value not in spec.options:
                    raise ValueError(f"must be one of {', '.join(spec.options)}, got {value!r}")
                if spec.min is not None and isinstance(value, (int, float)):
                    too_small = value < spec.min if spec.inclusive else value <= spec.min
                    if too_small:
                        op = ">=" if spec.inclusive else ">"
                        raise ValueError(f"must be {op} {spec.min:g}, got {value:g}")
                if spec.max is not None and isinstance(value, (int, float)):
                    too_large = value > spec.max if spec.inclusive else value >= spec.max
                    if too_large:
                        op = "<=" if spec.inclusive else "<"
                        raise ValueError(f"must be {op} {spec.max:g}, got {value:g}")
            except (ValueError, TypeError, UnitError) as exc:
                raise StructureError(f"{self._label()}: parameter '{f.name}' {exc}") from None
            setattr(self, f.name, value)
        try:
            # Fields now hold meters; nested objects built during validation must not be rescaled.
            with default_unit("m"):
                self.validate()
        except StructureError:
            raise
        except ValueError as exc:
            raise StructureError(f"{self._label()}: {exc}") from None

    def validate(self) -> None:
        """Check relations between parameters. Raise ``ValueError`` on problems."""

    def _label(self) -> str:
        return type(self).__name__

    @classmethod
    def params(cls) -> list[tuple[str, ParamSpec, Any]]:
        """(name, spec, default) for every declared parameter."""
        result = []
        for f in fields(cls):  # type: ignore[arg-type]
            spec = f.metadata.get("sf")
            if spec is None:
                continue
            if f.default is not MISSING:
                default = f.default
            elif f.default_factory is not MISSING:  # type: ignore[misc]
                default = f.default_factory()  # type: ignore[misc]
            else:
                default = MISSING
            result.append((f.name, spec, default))
        return result

    def to_dict(self) -> dict[str, Any]:
        return {f.name: _export(getattr(self, f.name)) for f in fields(self)}


def _export(value: Any) -> Any:
    if isinstance(value, Material):
        return value.name if PRESETS.get(value.name) == value else asdict(value)
    if isinstance(value, Params):
        return value.to_dict()
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, (list, tuple)):
        return [_export(v) for v in value]
    return value


# --------------------------------------------------------------------------- scene tree


@dataclass
class Transform:
    location: Vec3 = (0.0, 0.0, 0.0)
    rotation: Vec3 = (0.0, 0.0, 0.0)  # XYZ Euler, degrees

    def apply(self, point: Vec3) -> Vec3:
        """Transform a point from local to parent space (XYZ Euler order)."""
        x, y, z = point
        rx, ry, rz = (math.radians(a) for a in self.rotation)
        y, z = y * math.cos(rx) - z * math.sin(rx), y * math.sin(rx) + z * math.cos(rx)
        x, z = x * math.cos(ry) + z * math.sin(ry), -x * math.sin(ry) + z * math.cos(ry)
        x, y = x * math.cos(rz) - y * math.sin(rz), x * math.sin(rz) + y * math.cos(rz)
        lx, ly, lz = self.location
        return (x + lx, y + ly, z + lz)


@dataclass
class Part:
    """A single mesh object, positioned relative to the structure that owns it."""

    name: str
    mesh: Mesh
    material: Material | None = None
    transform: Transform = field(default_factory=Transform)
    smooth: bool = False
    role: str | None = None
    grain_axis: int = 0
    bevel: float = 0.0

    @classmethod
    def block(
        cls,
        name: str,
        min_corner: Sequence[float],
        max_corner: Sequence[float],
        material: Material | None = None,
    ) -> Part:
        """Axis-aligned box between two corners, with its origin at the bottom center."""
        (x0, y0, z0), (x1, y1, z1) = min_corner, max_corner
        if x1 <= x0 or y1 <= y0 or z1 <= z0:
            raise StructureError(f"part '{name}' has non-positive size")
        mesh = geometry.box(x1 - x0, y1 - y0, z1 - z0)
        return cls(name, mesh, material, Transform(((x0 + x1) / 2, (y0 + y1) / 2, z0)))


@dataclass
class Group:
    """A built structure: an empty in Blender that parents its parts and sub-structures."""

    name: str
    transform: Transform
    children: list[Part | Group]
    source: Structure

    def walk(self) -> Iterable[tuple[Part, list[Transform]]]:
        """Yield every part together with the chain of transforms leading to it (outermost first)."""
        yield from self._walk([self.transform])

    def _walk(self, chain: list[Transform]) -> Iterable[tuple[Part, list[Transform]]]:
        for child in self.children:
            if isinstance(child, Part):
                yield child, chain + [child.transform]
            else:
                yield from child._walk(chain + [child.transform])

    def world_bounds(self) -> tuple[Vec3, Vec3]:
        points = []
        for part, chain in self.walk():
            for v in part.mesh.vertices:
                for t in reversed(chain):
                    v = t.apply(v)
                points.append(v)
        xs, ys, zs = zip(*points)
        return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


# --------------------------------------------------------------------------- structures

REGISTRY: dict[str, type[Structure]] = {}

S = TypeVar("S", bound=type)


@dataclass_transform(
    kw_only_default=True,
    field_specifiers=(field, length, angle, integer, number, flag, choice, material, text, items, vector, rotation),
)
def structure(type_name: str) -> Callable[[S], S]:
    """Class decorator: make a keyword-only dataclass and register it under ``type_name``."""

    def decorate(cls: S) -> S:
        transformed = cast(S, dataclass(kw_only=True)(cls))
        transformed.type_name = type_name  # type: ignore[attr-defined]
        REGISTRY[type_name] = transformed  # type: ignore[assignment]
        return transformed

    return decorate


@dataclass_transform(
    kw_only_default=True,
    field_specifiers=(field, length, angle, integer, number, flag, choice, material, text, items, vector, rotation),
)
def nested[S: type](cls: S) -> S:
    """Class decorator for nested parameter objects (not structures)."""
    return dataclass(kw_only=True)(cls)  # type: ignore[return-value]


@dataclass(kw_only=True)
class Structure(Params):
    type_name: ClassVar[str] = "structure"
    category: ClassVar[str] = "Misc"

    name: str | None = text(doc="Object name in Blender")
    position: Vec3 = vector(doc="Location of the structure origin")
    rotation: Vec3 = rotation(doc="Rotation in degrees: one number turns around Z")

    def compose(self) -> list[Part | Structure]:
        raise NotImplementedError

    def info(self) -> dict[str, Any]:
        """Derived values worth reporting (e.g. computed step count)."""
        return {}

    @classmethod
    def description(cls) -> str:
        """The class docstring, ignoring the signature dataclasses generate when there is none."""
        doc = inspect.cleandoc(cls.__doc__ or "")
        return "" if doc.startswith(f"{cls.__name__}(") else doc

    def build(self) -> Group:
        children: list[Part | Group] = []
        with default_unit("m"):
            composed = self.compose()
        for item in composed:
            children.append(item.build() if isinstance(item, Structure) else item)
        return Group(
            name=self.name or self.type_name.replace("_", " ").title().replace(" ", ""),
            transform=Transform(self.position, self.rotation),
            children=children,
            source=self,
        )

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type_name, **super().to_dict()}

    def _label(self) -> str:
        return f"{self.type_name}" + (f" '{self.name}'" if getattr(self, "name", None) else "")


def create(spec: dict[str, Any] | Structure) -> Structure:
    """Build a structure from a plain dict such as ``{"type": "table", "width": "1.6m"}``."""
    if isinstance(spec, Structure):
        return spec
    data = dict(spec)
    type_name = data.pop("type", None)
    if type_name is None:
        raise StructureError(f"object is missing 'type': {spec!r}")
    cls = REGISTRY.get(type_name)
    if cls is None:
        hint = difflib.get_close_matches(type_name, REGISTRY, n=1)
        raise StructureError(
            f"unknown structure type {type_name!r}"
            + (f" (did you mean {hint[0]!r}?)" if hint else "")
            + f"; available: {', '.join(sorted(REGISTRY))}"
        )
    known = {f.name for f in fields(cls) if f.init}
    unknown = [k for k in data if k not in known]
    if unknown:
        hints = [
            f"{k!r}" + (f" (did you mean {m[0]!r}?)" if (m := difflib.get_close_matches(k, known, n=1)) else "")
            for k in unknown
        ]
        raise StructureError(f"{type_name}: unknown parameter(s) {', '.join(hints)}")
    try:
        return cls(**data)
    except TypeError as exc:
        raise StructureError(f"{type_name}: {exc}") from None
