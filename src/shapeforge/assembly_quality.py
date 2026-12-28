"""Check explicit requirements against the scene supplied to Blender, not the model's estimates."""

from __future__ import annotations

import math
from collections import defaultdict
from itertools import product
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from .assembly import Identifier, Length
from .assembly_constraints import (
    Axis,
    Check,
    Count,
    Exact,
    Forbidden,
    Preference,
    Range,
    Relative,
    Tolerance,
    validate_constraints,
)
from .assembly_export import AssemblyScene, Vec3
from .core import Transform
from .instance_geometry import realized

HexColor = Annotated[str, StringConstraints(pattern=r"^#[0-9a-fA-F]{6}$")]
CheckStatus = Literal["ok", "failed", "unverified"]
_CONTACT_TOL_M = 1e-6

#: F27 explicit verification method per check kind; methods are never auto-substituted.
CHECK_VERIFICATION_METHODS: dict[str, str] = {
    "size": "mesh_measurement",
    "exact": "mesh_measurement",
    "range": "mesh_measurement",
    "relative": "mesh_measurement",
    "thin_axis": "mesh_measurement",
    "support": "mesh_measurement",
    "joint": "mesh_measurement",
    "round": "mesh_measurement",
    "section_span": "mesh_measurement",
    "clearance": "mesh_measurement",
    "count": "analytic",
    "surface": "analytic",
    "forbidden": "analytic",
    "texture": "map_analysis",
    "unverified": "vlm_observation",
    "preference": "vlm_observation",
    "binding": "analytic",
}

CHECK_REPAIR_STAGES: dict[str, str] = {
    "size": "blockout",
    "exact": "blockout",
    "range": "blockout",
    "relative": "blockout",
    "count": "blockout",
    "thin_axis": "blockout",
    "support": "blockout",
    "joint": "blockout",
    "round": "primary",
    "clearance": "primary",
    "section_span": "secondary",
    "surface": "micro",
    "forbidden": "micro",
    "texture": "micro",
    "unverified": "secondary",
    "preference": "micro",
    "binding": "blockout",
}


def verification_method_for(kind: str) -> str:
    """Return the explicit verification method bound to ``kind``."""
    return CHECK_VERIFICATION_METHODS.get(kind, "vlm_observation")


class _Size(Check):
    kind: Literal["size"]
    part: Identifier | None = None  # Whole assembly if omitted.
    axis: Axis
    meters: Length
    tolerance_m: Tolerance = 0.005


class _ThinAxis(Check):
    kind: Literal["thin_axis"]
    part: Identifier
    axis: Axis


class _Support(Check):
    kind: Literal["support"]
    part: Identifier
    by: Identifier | None  # null denotes the ground plane (world Z=0).


class _Joint(Check):
    """Where two named designs actually meet, measured along one world axis."""

    kind: Literal["joint"]
    a: Identifier
    b: Identifier
    axis: Axis
    meters: Length
    tolerance_m: Tolerance = 0.005


class _Round(Check):
    """A circular cross-section, measured on the placed mesh in world space."""

    kind: Literal["round"]
    part: Identifier
    axis: Axis
    tolerance: Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)] = 0.10


class _SectionSpan(Check):
    """Span across a plane at a fraction of each instance's world-axis extent."""

    kind: Literal["section_span"]
    part: Identifier
    axis: Axis
    fraction: Annotated[float, Field(strict=True, gt=0, lt=1)]
    across: Axis
    meters: Length
    tolerance_m: Tolerance = 0.005

    @model_validator(mode="after")
    def _distinct_axes(self) -> Self:
        if self.axis == self.across:
            raise ValueError("span direction must lie in the section plane")
        return self


class _Clearance(Check):
    """An unobstructed cylinder through a part, centred on its transverse bounds."""

    kind: Literal["clearance"]
    part: Identifier
    axis: Axis
    min_radius_m: Length


class _Texture(Check):
    kind: Literal["texture"]
    part: Identifier
    min_rgb_delta: Annotated[int, Field(strict=True, ge=1, le=255)]
    min_relief_m: Tolerance


class _Surface(Check):
    kind: Literal["surface"]
    part: Identifier | None = None  # Every placed design if omitted.
    base_color: HexColor | None = None
    rgb_tolerance: Annotated[int, Field(strict=True, ge=0, le=255)] = 0
    pattern: Literal["uniform", "noise", "bands", "weave"] | None = None

    @model_validator(mode="after")
    def _has_requirement(self) -> Self:
        if self.base_color is None and self.pattern is None:
            raise ValueError("surface needs base_color or pattern")
        if self.base_color is None and self.rgb_tolerance:
            raise ValueError("rgb_tolerance needs base_color")
        return self


class _Unverified(Check):
    kind: Literal["unverified"]
    detail: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]


Requirement = Annotated[
    _Size | Count | _ThinAxis | _Support | _Surface | _Joint | _Round | _SectionSpan | _Clearance | _Texture
    | _Unverified | Exact | Range | Relative | Forbidden | Preference,
    Field(discriminator="kind"),
]


class AssemblyRequirements(BaseModel):
    """Independently authored checks; a text prompt alone is not evidence."""

    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1]
    checks: Annotated[list[Requirement], Field(min_length=1, max_length=128)]

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        if len({check.id for check in self.checks}) != len(self.checks):
            raise ValueError("requirement check IDs must be unique")
        validate_constraints(
            Exact(kind="exact", **item.model_dump(exclude={"kind"})) if isinstance(item, _Size) else item
            for item in self.checks
        )
        return self


def _spans(bounds: tuple[Vec3, Vec3]) -> Vec3:
    low, high = bounds
    return high[0] - low[0], high[1] - low[1], high[2] - low[2]


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def _length(value: Vec3) -> float:
    return math.sqrt(value[0] ** 2 + value[1] ** 2 + value[2] ** 2)


def _instance_bounds(vertices: list[Vec3]) -> tuple[Vec3, Vec3]:
    points = iter(vertices)
    x, y, z = next(points)
    lx = hx = x
    ly = hy = y
    lz = hz = z
    for x, y, z in points:
        lx, ly, lz = min(lx, x), min(ly, y), min(lz, z)
        hx, hy, hz = max(hx, x), max(hy, y), max(hz, z)
    return (lx, ly, lz), (hx, hy, hz)


def _section_span(points: list[Vec3], faces: list[list[int]], axis: int, plane: float, across: int) -> float:
    low, high = math.inf, -math.inf
    for a, b, c in faces:
        for i, j in ((a, b), (b, c), (c, a)):
            p, q = points[i], points[j]
            if p[axis] == plane:
                value = p[across]
            elif min(p[axis], q[axis]) < plane < max(p[axis], q[axis]):
                t = (plane - p[axis]) / (q[axis] - p[axis])
                value = p[across] + t * (q[across] - p[across])
            else:
                continue
            low, high = min(low, value), max(high, value)
    return max(0.0, high - low)


def _clearance(projected: list[tuple[float, float]], faces: list[list[int]]) -> float:
    """Minimum distance to projected triangles, including cap interiors and edge-on walls."""
    nearest_squared = math.inf
    for a, b, c in faces:
        left = right = False
        for i, j in ((a, b), (b, c), (c, a)):
            x, y = projected[i]
            u, v = projected[j]
            cross = x * v - y * u
            left |= cross > 0
            right |= cross < 0
            dx, dy = u - x, v - y
            length_squared = dx * dx + dy * dy
            t = min(1.0, max(0.0, -(x * dx + y * dy) / length_squared)) if length_squared else 0.0
            nearest_squared = min(nearest_squared, (x + t * dx) ** 2 + (y + t * dy) ** 2)
        if left != right:  # Consistent winding around origin; a face covers the bore.
            return 0.0
    return math.sqrt(nearest_squared)


class _Evidence:
    def __init__(self, scene: AssemblyScene) -> None:
        self.scene = scene
        sizes = {part.id: part.size_m for part in scene.plan.parts}
        self.meshes = {key: realized(part.geometry) for key, part in scene.parts.items()}
        self.by_part: dict[str, list[str]] = defaultdict(list)
        self.bounds: dict[str, tuple[Vec3, Vec3]] = {}
        self.points: dict[str, list[Vec3]] = {}
        for instance in scene.instances:
            self.by_part[instance.part].append(instance.id)
            cx, cy, cz = (dimension / 2 for dimension in sizes[instance.part])
            pose = Transform(instance.location, instance.rotation)
            vertices = self.meshes[instance.part]["vertices_m"]
            placed = [pose.apply((x - cx, y - cy, z - cz)) for x, y, z in vertices]
            self.points[instance.id] = placed
            self.bounds[instance.id] = _instance_bounds(placed)
        low, high = zip(*self.bounds.values(), strict=True)
        self.size: Vec3 = (
            max(p[0] for p in high) - min(p[0] for p in low),
            max(p[1] for p in high) - min(p[1] for p in low),
            max(p[2] for p in high) - min(p[2] for p in low),
        )
        self.joints = {
            frozenset((joint.parent.instance, joint.child.instance)) for joint in scene.plan.joints
        }

    def _touches_from_below(self, upper: str, lower: str) -> bool:
        if frozenset((upper, lower)) not in self.joints:
            return False
        upper_lo, upper_hi = self.bounds[upper]
        lower_lo, lower_hi = self.bounds[lower]
        return abs(upper_lo[2] - lower_hi[2]) <= _CONTACT_TOL_M and all(
            min(upper_hi[i], lower_hi[i]) - max(upper_lo[i], lower_lo[i]) > _CONTACT_TOL_M for i in (0, 1)
        )

    def _dimensions(self, part: str | None, axis: Axis) -> dict[str, float]:
        index = "xyz".index(axis)
        if part is None:
            return {"assembly": self.size[index]}
        return {key: _spans(self.bounds[key])[index] for key in self.by_part.get(part, ())}

    def check(self, item: Requirement) -> tuple[CheckStatus, str, dict[str, Any] | None]:
        if isinstance(item, (_Unverified, Preference)):
            return "unverified", item.detail, None
        if isinstance(item, (_Size, Exact, Range, Relative)):
            values = self._dimensions(item.part, item.axis)
            if not values:
                return "failed", f"part {item.part!r} has no placed instances", None
            if isinstance(item, Range):
                ok = all(item.min_m - 1e-9 <= value <= item.max_m + 1e-9 for value in values.values())
                return ("ok" if ok else "failed"), f"{item.axis}: expected [{item.min_m:g}, {item.max_m:g}] m", {
                    "axis": item.axis, "measured_m": values, "min_m": item.min_m, "max_m": item.max_m,
                }
            if isinstance(item, Relative):
                target = item.offset_m
                for term in item.terms:
                    reference = self._dimensions(term.part, term.axis)
                    if not reference:
                        return "failed", f"reference {term.part!r} has no placed instances", None
                    if max(reference.values()) - min(reference.values()) > 1e-9:
                        return "unverified", f"ambiguous reference {term.part}.{term.axis}: {reference}", None
                    target += term.factor * next(iter(reference.values()))
                if not 0 < target <= 1000:
                    return "failed", f"impossible measured target {target:g} m", None
                return _size_check(Exact(id=item.id, kind="exact", axis=item.axis, part=item.part,
                                         meters=target, tolerance_m=item.tolerance_m), values)
            return _size_check(item, values)
        if isinstance(item, Forbidden):
            parts = (item.part,) if item.part is not None else self.by_part
            if item.part is not None and item.part not in self.by_part:
                return "failed", f"part {item.part!r} has no placed instances", None
            patterns = {}
            for part in parts:
                texture = self.scene.parts[part].material.get("texture")
                patterns[part] = texture["pattern"]["op"] if texture else "uniform"
            failed = item.pattern in patterns.values()
            return ("failed" if failed else "ok"), f"forbidden {item.pattern}; measured {patterns}", None
        if isinstance(item, Count) and item.part is None:
            count = len(self.bounds)
            return ("ok" if count == item.count else "failed"), (
                f"assembly: expected {item.count}, measured {count} instances"
            ), None
        if isinstance(item, _Surface):
            return self._surface_check(item)
        if isinstance(item, _Joint):
            return self._joint_check(item)
        if isinstance(item, _Round):
            return self._round_check(item)

        assert item.part is not None

        instances = self.by_part.get(item.part, ())
        if not instances:
            return "failed", f"part {item.part!r} has no placed instances", None
        if isinstance(item, Count):
            ok = len(instances) == item.count
            detail = f"{item.part}: expected {item.count}, measured {len(instances)} instances"
        elif isinstance(item, (_SectionSpan, _Clearance)):
            axis = "xyz".index(item.axis)
            faces = self.meshes[item.part]["faces"]
            spans: dict[str, float] = {}
            for key in instances:
                lo, hi = self.bounds[key]
                if isinstance(item, _SectionSpan):
                    plane = lo[axis] + item.fraction * (hi[axis] - lo[axis])
                    spans[key] = _section_span(self.points[key], faces, axis, plane, "xyz".index(item.across))
                else:
                    u, v = (n for n in range(3) if n != axis)
                    cx, cy = (lo[u] + hi[u]) / 2, (lo[v] + hi[v]) / 2
                    spans[key] = _clearance([(p[u] - cx, p[v] - cy) for p in self.points[key]], faces)
            if isinstance(item, _SectionSpan):
                return _size_check(item, spans)
            ok = all(radius + 1e-9 >= item.min_radius_m for radius in spans.values())
            return ("ok" if ok else "failed"), f"clear radii {spans} m; minimum {item.min_radius_m:g} m", {
                "axis": item.axis, "radii_m": spans, "min_radius_m": item.min_radius_m,
            }
        elif isinstance(item, _Texture):
            material = self.scene.parts[item.part].material
            texture = material.get("texture")
            if texture is None:
                return "failed", f"{item.part}: no texture", None
            base, tint = (bytes.fromhex(color[1:]) for color in (material["base_color"], texture["color"]))
            contrast = max(abs(a - b) for a, b in zip(base, tint, strict=True))
            relief = texture["relief_m"]
            ok = contrast >= item.min_rgb_delta and relief >= item.min_relief_m
            return ("ok" if ok else "failed"), f"{item.part}: RGB delta {contrast}, relief {relief:g} m", {
                "rgb_delta": contrast, "relief_m": relief,
            }
        elif isinstance(item, _ThinAxis):
            axis = "xyz".index(item.axis)
            measured = {key: _spans(self.bounds[key]) for key in instances}
            ok = all(
                all(box[axis] + _CONTACT_TOL_M < box[i] for i in range(3) if i != axis)
                for box in measured.values()
            )
            detail = f"expected world {item.axis} to be thinnest; measured XYZ: {measured} m"
        elif isinstance(item, _Support):
            if item.by is None:
                missing = [key for key in instances if abs(self.bounds[key][0][2]) > _CONTACT_TOL_M]
                ok = not missing
                detail = f"{item.part}: ground contact" if ok else f"no ground contact: {', '.join(missing)}"
            else:
                supports = self.by_part.get(item.by, ())
                contacts = [(upper, lower) for upper, lower in product(instances, supports)
                            if self._touches_from_below(upper, lower)]
                ok = len({upper for upper, _ in contacts}) == len(instances) and (
                    bool(supports) and len({lower for _, lower in contacts}) == len(supports)
                )
                detail = f"expected {item.by} below {item.part} at joined box faces; matches: {contacts}"
        return ("ok" if ok else "failed"), detail, None

    def _joint_check(self, item: _Joint) -> tuple[CheckStatus, str, dict[str, Any] | None]:
        """Measure the contact plane between two designs along one world axis.

        The check is deliberately geometric: it reads the placed meshes, so a
        moved pose or a resized part changes the answer. The boxes must touch,
        not merely overlap or sit apart; requiring contact is what separates a
        butt joint at the requested coordinate from an interpenetration or a gap
        that happens to straddle it.
        """
        left, right = self.by_part.get(item.a, ()), self.by_part.get(item.b, ())
        if not left or not right:
            missing = item.a if not left else item.b
            return "failed", f"part {missing!r} has no placed instances", None
        axis = "xyz".index(item.axis)
        others = [index for index in range(3) if index != axis]
        planes: list[float] = []
        covered_left: set[str] = set()
        covered_right: set[str] = set()
        for one in left:
            for two in right:
                one_lo, one_hi = self.bounds[one]
                two_lo, two_hi = self.bounds[two]
                same_area = all(
                    min(one_hi[index], two_hi[index]) - max(one_lo[index], two_lo[index]) > _CONTACT_TOL_M
                    for index in others
                )
                if not same_area:
                    continue
                for upper, lower in ((one, two), (two, one)):
                    high = self.bounds[upper][1][axis]
                    low = self.bounds[lower][0][axis]
                    if abs(high - low) <= _CONTACT_TOL_M:
                        planes.append((high + low) / 2)
                        covered_left.add(one)
                        covered_right.add(two)
                        break
        if not planes:
            return "failed", f"{item.a} and {item.b} do not meet along world {item.axis}", None
        uncovered = [name for name in left if name not in covered_left]
        uncovered += [name for name in right if name not in covered_right]
        delta = min(planes, key=lambda plane: abs(plane - item.meters)) - item.meters
        within = all(abs(plane - item.meters) <= item.tolerance_m + 1e-9 for plane in planes)
        ok = within and not uncovered
        detail = (
            f"world {item.axis}: {len(planes)} contact plane(s) in "
            f"[{min(planes):.6g}, {max(planes):.6g}] m, expected {item.meters:g} ± {item.tolerance_m:g} m"
        )
        if uncovered:
            detail += f"; no contact for {', '.join(uncovered)}"
        return ("ok" if ok else "failed"), detail, {
            "axis": item.axis, "target_m": item.meters,
            "planes_m": [round(plane, 9) for plane in sorted(planes)],
            "delta_m": round(delta, 9), "tolerance_m": item.tolerance_m,
            "uncovered": sorted(uncovered),
        }

    def _round_check(self, item: _Round) -> tuple[CheckStatus, str, dict[str, Any] | None]:
        """Measure circularity of the placed cross-section perpendicular to ``axis``.

        Radius is sampled over vertices and side-face centroids, so a square
        section is caught too: its corners sit at ``R`` while its face centres
        sit at ``R/√2``. A non-uniform transform turns a circle into an ellipse
        and lowers the same ratio, so no scale factor can hide it.
        """
        instances = self.by_part.get(item.part, ())
        if not instances:
            return "failed", f"part {item.part!r} has no placed instances", None
        axis = "xyz".index(item.axis)
        others = [index for index in range(3) if index != axis]
        ratios: list[float] = []
        details: list[str] = []
        for instance_id in instances:
            geometry = self.meshes[item.part]
            points = self.points[instance_id]
            side_vertices: set[int] = set()
            samples: list[Vec3] = []
            for a, b, c in geometry["faces"]:
                pa, pb, pc = points[a], points[b], points[c]
                normal = _cross(_sub(pb, pa), _sub(pc, pa))
                if abs(normal[axis]) > 0.2 * _length(normal):
                    continue  # A cap faces the axis; it does not describe the section.
                side_vertices.update((a, b, c))
                samples.append(tuple((pa[index] + pb[index] + pc[index]) / 3 for index in range(3)))
            if not samples:
                return "failed", f"{instance_id} has no surface along world {item.axis}", None
            # Cap centres sit on the axis and would read as radius zero; only
            # vertices that also belong to a side face describe the section.
            samples.extend(points[index] for index in side_vertices)
            low = [min(point[index] for point in samples) for index in others]
            high = [max(point[index] for point in samples) for index in others]
            middle = [(low[0] + high[0]) / 2, (low[1] + high[1]) / 2]
            radii = [
                math.hypot(point[others[0]] - middle[0], point[others[1]] - middle[1])
                for point in samples
            ]
            largest = max(radii)
            smallest = min(radii)
            ratio = smallest / largest if largest > 0 else 0.0
            ratios.append(ratio)
            details.append(
                f"{instance_id}: radii {smallest:.4g}..{largest:.4g} m (ratio {ratio:.3f}), "
                f"section {high[0] - low[0]:.4g} x {high[1] - low[1]:.4g} m"
            )
        ok = all(ratio >= 1.0 - item.tolerance for ratio in ratios)
        return ("ok" if ok else "failed"), (
            f"world {item.axis} section: " + "; ".join(details)
        ), {"ratios": [round(ratio, 6) for ratio in ratios], "tolerance": item.tolerance}

    def _surface_check(self, item: _Surface) -> tuple[CheckStatus, str, None]:
        if item.part is not None and item.part not in self.by_part:
            return "failed", f"part {item.part!r} has no placed instances", None
        target = bytes.fromhex(item.base_color[1:]) if item.base_color else None
        parts = (item.part,) if item.part is not None else self.by_part
        matches = True
        measured = []
        for part in parts:
            material = self.scene.parts[part].material
            base = material["base_color"]
            texture = material.get("texture")
            pattern = texture["pattern"]["op"] if texture is not None else "uniform"
            color_ok = target is None or all(
                abs(a - b) <= item.rgb_tolerance
                for a, b in zip(bytes.fromhex(base[1:]), target, strict=True)
            )
            matches &= color_ok and (item.pattern is None or pattern == item.pattern)
            measured.append(f"{part}: base_color {base}, pattern {pattern}")
        return ("ok" if matches else "failed"), "; ".join(measured), None


def _size_check(
    item: _Size | _SectionSpan | Exact, measured: dict[str, float],
) -> tuple[CheckStatus, str, dict[str, Any]]:
    deltas = {key: value - item.meters for key, value in measured.items()}
    ok = all(abs(delta) <= item.tolerance_m + 1e-9 for delta in deltas.values())
    values = ", ".join(f"{key}={value:.6g}" for key, value in measured.items())
    axis = item.across if isinstance(item, _SectionSpan) else item.axis
    detail = f"world {axis}: expected {item.meters:g} ± {item.tolerance_m:g} m; measured {values} m"
    return ("ok" if ok else "failed"), detail, {
        "axis": axis, "target_m": item.meters, "tolerance_m": item.tolerance_m,
        "measured_m": {key: round(value, 9) for key, value in measured.items()},
        "delta_m": {key: round(delta, 9) for key, delta in deltas.items()},
    }


def bind_roles(requirements: AssemblyRequirements, role_map: dict[str, str]) -> AssemblyRequirements:
    """Resolve only declared aliases; do not infer identity from appearance, order or dimensions."""
    if not role_map:
        return requirements
    data = requirements.model_dump(mode="json")
    for item in data["checks"]:
        for node in [item, *item.get("terms", [])]:
            for key in ("part", "a", "b", "by"):
                if node.get(key) in role_map:
                    node[key] = role_map[node[key]]
    return AssemblyRequirements.model_validate(data)


def evaluate_requirements(
    scene: AssemblyScene | None, requirements: AssemblyRequirements | None, *, role_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    return _evaluate(_Evidence(scene) if scene else None, requirements, role_map or {})


def evaluate_design(
    scene: AssemblyScene | None, constraints: AssemblyRequirements | None,
    requirements: AssemblyRequirements | None, role_map: dict[str, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """One immutable measurement pass; project and independent verdicts never share a check list."""
    evidence = _Evidence(scene) if scene else None
    return _evaluate(evidence, constraints, role_map), _evaluate(evidence, requirements, role_map)


def _evaluate(
    evidence: _Evidence | None, requirements: AssemblyRequirements | None, role_map: dict[str, str],
) -> dict[str, Any]:
    scene = evidence.scene if evidence else None
    result: dict[str, Any] = {"status": "unverified", "checks": []}
    checks = result["checks"]
    if role_map:
        result["role_map"] = role_map
    if evidence is not None:
        available = sorted(evidence.by_part)
        result["available_designs"] = available
        for role, design in role_map.items():
            if design not in available or (role != design and role in available):
                checks.append({
                    "id": f"binding:{role}",
                    "kind": "binding",
                    "method": CHECK_VERIFICATION_METHODS["binding"],
                    "repair_stage": CHECK_REPAIR_STAGES["binding"],
                    "status": "failed",
                    "detail": f"missing or ambiguous role {role!r} -> {design!r}; available: {available}",
                })
    if requirements is None:
        result["reason"] = "no requirements supplied"
        if checks:
            result["status"] = "failed"
    else:
        mapped = bind_roles(requirements, role_map)
        for item in mapped.checks:
            status, detail, size = evidence.check(item) if evidence else ("unverified", "no assembled scene", None)
            check: dict[str, Any] = {
                "id": item.id,
                "kind": item.kind,
                "method": verification_method_for(item.kind),
                "repair_stage": CHECK_REPAIR_STAGES.get(item.kind, "primary"),
                "status": status,
                "detail": detail,
            }
            if size is not None:
                check["measurement"] = size
            checks.append(check)
        statuses = {check["status"] for check in checks if check["kind"] != "preference"} or {"unverified"}
        result["requirements"] = requirements.model_dump(mode="json")
        result["status"] = "failed" if "failed" in statuses else "unverified" if "unverified" in statuses else "ok"
    if evidence is not None:
        assert scene is not None
        result.update(
            measured_size_m=[round(value, 9) for value in evidence.size], planned_size_m=list(scene.plan.size_m),
            planner_size_delta_m=[
                round(measured - planned, 9)
                for measured, planned in zip(evidence.size, scene.plan.size_m, strict=True)
            ],
            plan_warnings=list(scene.warnings),
        )
    return result
