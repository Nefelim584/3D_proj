"""Check explicit requirements against the scene supplied to Blender, not the model's estimates."""

from __future__ import annotations

import math
from collections import defaultdict
from itertools import product
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from .assembly import Identifier, Length
from .assembly_export import AssemblyScene, SceneInstance, Vec3
from .core import Transform

Axis = Literal["x", "y", "z"]
Tolerance = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]
HexColor = Annotated[str, StringConstraints(pattern=r"^#[0-9a-fA-F]{6}$")]
CheckStatus = Literal["ok", "failed", "unverified"]
_CONTACT_TOL_M = 1e-6


class _Check(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: Identifier


class _Size(_Check):
    kind: Literal["size"]
    part: Identifier | None = None  # Whole assembly if omitted.
    axis: Axis
    meters: Length
    tolerance_m: Tolerance = 0.005


class _Count(_Check):
    kind: Literal["count"]
    part: Identifier | None = None  # Whole assembly if omitted.
    count: Annotated[int, Field(strict=True, ge=0)]


class _ThinAxis(_Check):
    kind: Literal["thin_axis"]
    part: Identifier
    axis: Axis


class _Support(_Check):
    kind: Literal["support"]
    part: Identifier
    by: Identifier | None  # null denotes the ground plane (world Z=0).


class _Joint(_Check):
    """Where two named designs actually meet, measured along one world axis."""

    kind: Literal["joint"]
    a: Identifier
    b: Identifier
    axis: Axis
    meters: Length
    tolerance_m: Tolerance = 0.005


class _Round(_Check):
    """A circular cross-section, measured on the placed mesh in world space."""

    kind: Literal["round"]
    part: Identifier
    axis: Axis
    tolerance: Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)] = 0.10


class _Surface(_Check):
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


class _Unverified(_Check):
    kind: Literal["unverified"]
    detail: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]


Requirement = Annotated[
    _Size | _Count | _ThinAxis | _Support | _Surface | _Joint | _Round | _Unverified,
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


def _instance_bounds(scene: AssemblyScene, instance: SceneInstance, size: Vec3) -> tuple[Vec3, Vec3]:
    cx, cy, cz = (dimension / 2 for dimension in size)
    pose = Transform(instance.location, instance.rotation)
    points = (
        pose.apply((x - cx, y - cy, z - cz))
        for x, y, z in scene.parts[instance.part].geometry["vertices_m"]
    )
    x, y, z = next(points)
    lx = hx = x
    ly = hy = y
    lz = hz = z
    for x, y, z in points:
        lx, ly, lz = min(lx, x), min(ly, y), min(lz, z)
        hx, hy, hz = max(hx, x), max(hy, y), max(hz, z)
    return (lx, ly, lz), (hx, hy, hz)


class _Evidence:
    def __init__(self, scene: AssemblyScene) -> None:
        self.scene = scene
        sizes = {part.id: part.size_m for part in scene.plan.parts}
        self.by_part: dict[str, list[str]] = defaultdict(list)
        self.bounds: dict[str, tuple[Vec3, Vec3]] = {}
        for instance in scene.instances:
            self.by_part[instance.part].append(instance.id)
            self.bounds[instance.id] = _instance_bounds(scene, instance, sizes[instance.part])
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

    def check(self, item: Requirement) -> tuple[CheckStatus, str, dict[str, Any] | None]:
        if isinstance(item, _Unverified):
            return "unverified", item.detail, None
        if isinstance(item, _Size) and item.part is None:
            return _size_check(item, {"assembly": self.size["xyz".index(item.axis)]})
        if isinstance(item, _Count) and item.part is None:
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
        if isinstance(item, _Count):
            ok = len(instances) == item.count
            detail = f"{item.part}: expected {item.count}, measured {len(instances)} instances"
        elif not instances:
            return "failed", f"part {item.part!r} has no placed instances", None
        elif isinstance(item, _Size):
            axis = "xyz".index(item.axis)
            return _size_check(item, {key: _spans(self.bounds[key])[axis] for key in instances})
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
            instance = next(entry for entry in self.scene.instances if entry.id == instance_id)
            part = next(part for part in self.scene.plan.parts if part.id == instance.part)
            pose = Transform(instance.location, instance.rotation)
            center = (part.size_m[0] / 2, part.size_m[1] / 2, part.size_m[2] / 2)
            geometry = self.scene.parts[instance.part].geometry
            local = geometry["vertices_m"]
            points = [pose.apply((x - center[0], y - center[1], z - center[2])) for x, y, z in local]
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


def _size_check(item: _Size, measured: dict[str, float]) -> tuple[CheckStatus, str, dict[str, Any]]:
    deltas = {key: value - item.meters for key, value in measured.items()}
    ok = all(abs(delta) <= item.tolerance_m + 1e-9 for delta in deltas.values())
    values = ", ".join(f"{key}={value:.6g}" for key, value in measured.items())
    detail = f"world {item.axis}: expected {item.meters:g} ± {item.tolerance_m:g} m; measured {values} m"
    return ("ok" if ok else "failed"), detail, {
        "axis": item.axis, "target_m": item.meters, "tolerance_m": item.tolerance_m,
        "measured_m": {key: round(value, 9) for key, value in measured.items()},
        "delta_m": {key: round(delta, 9) for key, delta in deltas.items()},
    }


def evaluate_requirements(scene: AssemblyScene | None, requirements: AssemblyRequirements | None) -> dict[str, Any]:
    evidence = _Evidence(scene) if scene else None
    result: dict[str, Any] = {"status": "unverified", "checks": []}
    if requirements is None:
        result["reason"] = "no requirements supplied"
    else:
        checks = result["checks"]
        for item in requirements.checks:
            status, detail, size = evidence.check(item) if evidence else ("unverified", "no assembled scene", None)
            check = {"id": item.id, "kind": item.kind, "status": status, "detail": detail}
            if size is not None:
                check["measurement"] = size
            checks.append(check)
        statuses = {check["status"] for check in checks}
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
