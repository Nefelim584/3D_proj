"""Check explicit requirements against the scene supplied to Blender, not the model's estimates."""

from __future__ import annotations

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
    part: Identifier
    count: Annotated[int, Field(strict=True, ge=0)]


class _ThinAxis(_Check):
    kind: Literal["thin_axis"]
    part: Identifier
    axis: Axis


class _Support(_Check):
    kind: Literal["support"]
    part: Identifier
    by: Identifier | None  # null denotes the ground plane (world Z=0).


class _Surface(_Check):
    kind: Literal["surface"]
    part: Identifier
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
    detail: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


Requirement = Annotated[_Size | _Count | _ThinAxis | _Support | _Surface | _Unverified, Field(discriminator="kind")]


class AssemblyRequirements(BaseModel):
    """Independently authored checks; a text prompt alone is not evidence."""

    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1]
    checks: Annotated[list[Requirement], Field(min_length=1)]

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        if len({check.id for check in self.checks}) != len(self.checks):
            raise ValueError("requirement check IDs must be unique")
        return self


def _spans(bounds: tuple[Vec3, Vec3]) -> Vec3:
    low, high = bounds
    return high[0] - low[0], high[1] - low[1], high[2] - low[2]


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

    def check(self, item: Requirement) -> tuple[CheckStatus, str]:
        if isinstance(item, _Unverified):
            return "unverified", item.detail
        if item.part is None:
            assert isinstance(item, _Size)
            return _size_check(item, {"assembly": self.size["xyz".index(item.axis)]})

        instances = self.by_part.get(item.part, ())
        if isinstance(item, _Count):
            ok = len(instances) == item.count
            detail = f"{item.part}: expected {item.count}, measured {len(instances)} instances"
        elif not instances:
            return "failed", f"part {item.part!r} has no placed instances"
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
        else:
            material = self.scene.parts[item.part].material
            base = material["base_color"]
            texture = material.get("texture")
            pattern = texture["pattern"]["op"] if texture is not None else "uniform"
            color_ok = item.base_color is None or all(
                abs(a - b) <= item.rgb_tolerance
                for a, b in zip(bytes.fromhex(base[1:]), bytes.fromhex(item.base_color[1:]), strict=True)
            )
            ok = color_ok and (item.pattern is None or pattern == item.pattern)
            detail = f"{item.part}: base_color {base}, pattern {pattern}"
        return ("ok" if ok else "failed"), detail


def _size_check(item: _Size, measured: dict[str, float]) -> tuple[CheckStatus, str]:
    ok = all(abs(value - item.meters) <= item.tolerance_m + 1e-9 for value in measured.values())
    values = ", ".join(f"{key}={value:.6g}" for key, value in measured.items())
    return ("ok" if ok else "failed"), (
        f"world {item.axis}: expected {item.meters:g} ± {item.tolerance_m:g} m; measured {values} m"
    )


def evaluate_requirements(scene: AssemblyScene | None, requirements: AssemblyRequirements | None) -> dict[str, Any]:
    if requirements is None:
        return {"status": "unverified", "reason": "no requirements supplied", "checks": []}
    evidence = _Evidence(scene) if scene else None
    checks = []
    for item in requirements.checks:
        status, detail = evidence.check(item) if evidence else ("unverified", "no assembled scene")
        checks.append({"id": item.id, "kind": item.kind, "status": status, "detail": detail})
    statuses = {check["status"] for check in checks}
    verdict = "failed" if "failed" in statuses else "unverified" if "unverified" in statuses else "ok"
    result: dict[str, Any] = {
        "status": verdict, "requirements": requirements.model_dump(mode="json"), "checks": checks,
    }
    if evidence is not None:
        assert scene is not None
        result.update(
            measured_size_m=[round(value, 9) for value in evidence.size], planned_size_m=list(scene.plan.size_m),
            plan_warnings=list(scene.warnings),
        )
    return result
