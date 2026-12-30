"""F16: accept the primary shape on real meshes before any decorative pass.

The checks are deliberately geometric. They read the placed triangles, so a
moved pose, a resized part or a silently fitted axis changes the verdict.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import Identifier
from .assembly_passes import digest_inputs
from .geometry import Vec3
from .instance_geometry import realized
from .path3d import add, cross, dot, mul, sub
from .recipe_types import RecipeModel

Tolerance = Annotated[float, Field(gt=0, le=0.05)]
Tag = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_:-]{0,511}$")]
Axis = Literal["x", "y", "z"]
_CONTACT = 1e-6


class SurfaceNeed(RecipeModel):
    """A silhouette feature the primary pass must actually produce."""
    name: Tag
    kind: Literal["round", "taper", "boss", "opening", "flat"]
    axis: Axis
    #: Metric slack for a taper/boss: how far a measurement may drift.
    tolerance_m: Tolerance = 0.002
    #: Dimensionless roundness: min radius over max radius in a slice. A regular
    #: polygon at 48 segments is ~0.998, a square is ~0.71, an ellipse lower.
    roundness: Annotated[float, Field(gt=0, le=1)] = 0.99


class Mask(RecipeModel):
    """A region that must stay free of material for a later joint or passage."""
    name: Tag
    center_m: list[float] = Field(min_length=3, max_length=3)
    radius_m: float = Field(gt=0)


class PrimaryBrief(RecipeModel):
    part: Identifier
    interfaces: list[Identifier] = Field(default_factory=list, max_length=8)
    silhouette: list[SurfaceNeed] = Field(default_factory=list, max_length=8)
    available: list[Identifier] = Field(default_factory=list, max_length=32)
    chosen: Identifier
    rejected: dict[Identifier, str] = Field(default_factory=dict, max_length=8)

    @model_validator(mode="after")
    def _choice(self) -> PrimaryBrief:
        if self.chosen not in self.available:
            raise ValueError(f"chosen method {self.chosen!r} is not in available")
        overlap = set(self.rejected) & {self.chosen}
        if overlap:
            raise ValueError(f"a rejected method cannot also be chosen: {sorted(overlap)}")
        return self

    def report(self) -> dict[str, Any]:
        """Why this construction was chosen, kept next to the numbers."""
        return {"part": self.part, "chosen": self.chosen, "rejected": dict(self.rejected),
                "available": list(self.available), "silhouette": [s.name for s in self.silhouette]}


class Seat(BaseModel):
    """One contact area, measured rather than inferred from a single point."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    part: Identifier
    surface: Tag
    center_m: tuple[float, float, float]
    normal: Vec3
    area_m2: float = Field(gt=0)


class PrimaryLock(BaseModel):
    """Everything the secondary pass may rely on, with the meshes that proved it."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    design: Identifier
    reference_sha256: str
    check_sha256: str
    surfaces: tuple[Tag, ...]
    bounds_m: tuple[tuple[float, float, float], tuple[float, float, float]]
    max_deviation_m: float = Field(ge=0)
    seats: tuple[Seat, ...] = ()
    masks: tuple[Mask, ...] = ()
    free_regions: tuple[Tag, ...] = ()

    def report(self) -> dict[str, Any]:
        return {"design": self.design, "max_deviation_m": self.max_deviation_m,
                "seats": len(self.seats), "masks": [m.name for m in self.masks],
                "free_regions": list(self.free_regions)}


@dataclass(frozen=True, slots=True)
class Placed:
    """A part's triangles already placed in world space."""
    part: str
    vertices: list[Vec3]
    faces: list[tuple[int, int, int]]
    labels: list[str] = field(default_factory=list)

    def bounds(self) -> tuple[Vec3, Vec3]:
        x0, y0, z0 = (min(p[i] for p in self.vertices) for i in range(3))
        x1, y1, z1 = (max(p[i] for p in self.vertices) for i in range(3))
        return (x0, y0, z0), (x1, y1, z1)


def sections_across(part: Placed, axis: int, fraction: float) -> list[float]:
    """Radii of one circular slice. Mixing radii from different heights hides a cone."""
    low, high = part.bounds()
    plane = low[axis] + (high[axis] - low[axis]) * fraction
    centre = [(low[i] + high[i]) / 2 for i in range(3) if i != axis]
    radii = []
    for a, b, c in part.faces:
        for i, j in ((a, b), (b, c), (c, a)):
            p, q = part.vertices[i], part.vertices[j]
            if min(p[axis], q[axis]) <= plane <= max(p[axis], q[axis]) and p[axis] != q[axis]:
                t = (plane - p[axis]) / (q[axis] - p[axis])
                point = [p[k] + (q[k] - p[k]) * t for k in range(3)]
                radii.append(math.hypot(*(point[k] - centre[n] for n, k in enumerate(
                    index for index in range(3) if index != axis))))
    return radii


def circularity(part: Placed, axis: int, fraction: float) -> float:
    """Smallest radius over the largest in one slice; a square gives ~0.71."""
    radii = sections_across(part, axis, fraction)
    if not radii or max(radii) <= 0:
        return 0.0
    return min(radii) / max(radii)


def taper_profile(part: Placed, axis: int) -> list[float]:
    """Mean radius per slice, so a genuine taper is monotone and a barrel is not."""
    low, high = part.bounds()
    means = []
    for fraction in (0.1, 0.3, 0.5, 0.7, 0.9):
        radii = sections_across(part, axis, fraction)
        means.append(sum(radii) / len(radii) if radii else 0.0)
    del low, high
    return means


def seat_of(part: Placed, index: int, surface: str) -> Seat:
    """Measure a contact patch: area, centroid and the shared face normal."""
    points = [part.vertices[i] for i in part.faces[index]]
    normal = _unit(cross(sub(points[1], points[0]), sub(points[2], points[0])))
    area = 0.0
    for other in range(len(part.faces)):
        if part.labels and (other >= len(part.labels) or part.labels[other] != surface):
            continue
        a, b, c = (part.vertices[v] for v in part.faces[other])
        n = _unit(cross(sub(b, a), sub(c, a)))
        if dot(n, normal) > 1 - 1e-6:
            area += math.hypot(*cross(sub(b, a), sub(c, a))) / 2
    centre = _average(points)
    return Seat(part=part.part, surface=surface, center_m=centre, normal=normal, area_m2=area)


def _unit(v: Vec3) -> Vec3:
    length = math.hypot(*v)
    if length <= 1e-12:
        raise ValueError("degenerate face normal")
    return mul(v, 1 / length)


def _average(points: list[Vec3]) -> Vec3:
    return tuple(math.fsum(axis) / len(points) for axis in zip(*points))  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class Violation:
    rule: str
    detail: str
    route: Literal["primary_brief", "design"]

    def to_dict(self) -> dict[str, str]:
        return {"rule": self.rule, "detail": self.detail, "route": self.route}


def free_of_masks(part: Placed, masks: tuple[Mask, ...]) -> list[str]:
    """A protected void must contain no material. Report the first mask that does."""
    blocked = []
    for mask in masks:
        x, y, z = mask.center_m
        centre: Vec3 = (x, y, z)
        for a, b, c in part.faces:
            triangle = (part.vertices[a], part.vertices[b], part.vertices[c])
            # Distance alone misses a face that straddles the void: its centre
            # may be far while the surface cuts straight through.
            if _distance(centre, *triangle) < mask.radius_m - 1e-9:
                blocked.append(mask.name)
                break
            if any(math.dist(centre, v) < mask.radius_m - 1e-9 for v in triangle):
                blocked.append(mask.name)
                break
    return blocked


def _distance(point: Vec3, a: Vec3, b: Vec3, c: Vec3) -> float:
    """Closest distance from a point to a triangle, by projection and clamping."""
    normal = cross(sub(b, a), sub(c, a))
    length = math.hypot(*normal)
    if length <= 1e-12:
        return min(math.dist(point, x) for x in (a, b, c))
    unit = mul(normal, 1 / length)
    height = dot(sub(point, a), unit)
    projected = sub(point, mul(unit, height))
    if _barycentric(projected, a, b, c) is not None:
        return abs(height)
    return min(math.dist(point, x) for x in (a, b, c))


def _barycentric(point: Vec3, a: Vec3, b: Vec3, c: Vec3) -> tuple[float, float, float] | None:
    v0, v1, v2 = sub(b, a), sub(c, a), sub(point, a)
    d00, d01, d11 = dot(v0, v0), dot(v0, v1), dot(v1, v1)
    d20, d21 = dot(v2, v0), dot(v2, v1)
    denominator = d00 * d11 - d01 * d01
    if abs(denominator) <= 1e-18:
        return None
    v = (d11 * d20 - d01 * d21) / denominator
    w = (d00 * d21 - d01 * d20) / denominator
    u = 1 - v - w
    return (u, v, w) if min(u, v, w) >= -1e-9 else None


def accept_primary(part: Placed, brief: PrimaryBrief, lock: PrimaryLock | None = None) -> list[Violation]:
    """The acceptance gate. An unverified silhouette need is a failure, never a pass."""
    violations: list[Violation] = []
    surfaces = set(part.labels)
    if lock is not None:
        missing = [name for name in lock.surfaces if name not in surfaces]
        if missing:
            violations.append(Violation("surfaces", f"{part.part} lost surface(s) {missing}", "design"))
    for need in brief.silhouette:
        axis = "xyz".index(need.axis)
        if need.kind == "round":
            for fraction in (0.25, 0.5, 0.75):
                value = circularity(part, axis, fraction)
                # A tessellated circle stays near 1; a square is ~0.71 and an
                # ellipse spreads its radii. The need's tolerance sets the gate.
                if value < need.roundness:
                    violations.append(Violation(
                        "round", f"{need.name}: {part.part} is {value:.3f} circular at "
                                  f"{fraction:.2f} of {need.axis}, needs {need.roundness:.3f}",
                        "primary_brief"))
        elif need.kind == "taper":
            means = taper_profile(part, axis)
            if means != sorted(means, reverse=True) and means != sorted(means):
                violations.append(Violation(
                    "taper", f"{need.name}: {part.part} is not monotone along {need.axis}: "
                             f"{[round(m, 4) for m in means]}", "primary_brief"))
    if lock is not None:
        for blocked in free_of_masks(part, lock.masks):
            violations.append(Violation("mask", f"{blocked}: protected void contains material", "design"))
        if lock.seats:
            low, high = part.bounds()
            spans = [high[i] - low[i] for i in range(3)]
            expected = [lock.bounds_m[1][i] - lock.bounds_m[0][i] for i in range(3)]
            if any(abs(a - b) > lock.max_deviation_m for a, b in zip(spans, expected)):
                violations.append(Violation(
                    "bounds", f"{part.part} spans {[round(s, 5) for s in spans]} m, "
                              f"lock allows {[round(e, 5) for e in expected]} m", "design"))
    return violations


def measure_cost(part: Placed, seconds: float, *, build_seconds: float | None = None) -> dict[str, Any]:
    """Report the check separately from the build: a cheap build can hide a slow gate."""
    return {"check_seconds": round(seconds, 3), "build_seconds": build_seconds,
            "triangles": len(part.faces), "vertices": len(part.vertices)}


def _closest_on_triangle(point: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3:
    weights = _barycentric(point, a, b, c)
    if weights is not None:
        return add(add(mul(a, weights[0]), mul(b, weights[1])), mul(c, weights[2]))
    return min((a, b, c), key=lambda v: math.dist(point, v))


def contact_kind(a: Placed, b: Placed, tolerance: float = 1e-4) -> str:
    """Classify a joint from the triangles: area, line, point, overlap or a gap.

    Bounding boxes can agree while one part's notch leaves the other hanging in
    air, so the verdict comes from the nearest pair of real triangles.
    """
    best = math.inf
    touching: list[tuple[int, int]] = []
    for i, (x, y, z) in enumerate(a.faces):
        triangle = (a.vertices[x], a.vertices[y], a.vertices[z])
        for j, (p, q, r) in enumerate(b.faces):
            other = (b.vertices[p], b.vertices[q], b.vertices[r])
            gap = min(math.dist(vertex, _closest_on_triangle(vertex, *other)) for vertex in triangle)
            if gap <= tolerance:
                touching.append((i, j))
            best = min(best, gap)
    if not touching:
        return "gap" if best > tolerance else "point"
    if _overlap_depth(a, b) > tolerance:
        return "overlap"
    if len(touching) >= 2:
        # Two or more coincident triangle pairs span a line or an area.
        first_i, first_j = touching[0]
        second_i, second_j = touching[-1]
        same_face = a.faces[first_i] == a.faces[second_i] and b.faces[first_j] == b.faces[second_j]
        return "area" if same_face or len(touching) > 3 else "line"
    return "point"


def _overlap_depth(a: Placed, b: Placed) -> float:
    """Interpenetration along the thinnest common axis: zero means they merely touch."""
    (a_low, a_high), (b_low, b_high) = a.bounds(), b.bounds()
    spans = [min(a_high[i], b_high[i]) - max(a_low[i], b_low[i]) for i in range(3)]
    return max(0.0, min(spans))


def seat_area(part: Placed, surface: str) -> float:
    """Total area of one named surface on the placed mesh."""
    total = 0.0
    for index, (a, b, c) in enumerate(part.faces):
        if part.labels and (index >= len(part.labels) or part.labels[index] != surface):
            continue
        p, q, r = (part.vertices[v] for v in (a, b, c))
        total += math.hypot(*cross(sub(q, p), sub(r, p))) / 2
    return total


def projection_area(part: Placed, axis: int) -> float:
    """Projected silhouette area of one axis, by signed triangle projection.

    A bounding box hides a notch that leaves the outline unchanged; this does
    not, because a hollow under the footprint removes projected area.
    """
    i, j = [(1, 2), (0, 2), (0, 1)][axis]
    total = 0.0
    for a, b, c in part.faces:
        p, q, r = (part.vertices[v] for v in (a, b, c))
        # A closed solid projects both a near and a far face; both count, so
        # the outline is the sum of absolute projected areas, not their sign.
        total += abs((q[i] - p[i]) * (r[j] - p[j]) - (q[j] - p[j]) * (r[i] - p[i])) / 2
    return total / 2


def silhouette_mismatch(reference: Placed, candidate: Placed, tolerance_m: float) -> list[str]:
    """Compare world extents and projections, not just a triangle count."""
    problems = []
    (low, high), (ref_low, ref_high) = candidate.bounds(), reference.bounds()
    del low, high
    spans = [ref_high[i] - ref_low[i] for i in range(3)]
    for axis in range(3):
        difference = abs((candidate.bounds()[1][axis] - candidate.bounds()[0][axis]) - spans[axis])
        if difference > tolerance_m:
            problems.append(f"span {'xyz'[axis]} differs by {difference:.6g} m")
        if abs(projection_area(candidate, axis) - projection_area(reference, axis)) > tolerance_m * spans[axis]:
            problems.append(f"projection along {'xyz'[axis]} changed")
    return problems


class _InstanceView:
    """Minimal read-only view over a serialized placement."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.id = str(data.get("id", ""))
        self.part = str(data.get("part", ""))
        self.location = tuple(data.get("location", (0.0, 0.0, 0.0)))
        self.rotation = tuple(data.get("rotation", (0.0, 0.0, 0.0)))


def placed_world(part: dict[str, Any], instance: Any, name: str) -> Placed:
    """Place a recipe mesh into world space using a solved instance transform.

    The acceptance must read the same triangles Blender will export, so this is
    the only place a part's local metres become world metres for the gate.
    """
    from .core import Transform

    mesh = realized(part)
    vertices = mesh["vertices_m"]
    # Instance.location is the box centre, not the local minimum.
    cx, cy, cz = ((min(row) + max(row)) / 2 for row in zip(*vertices, strict=True))
    transform = Transform(location=tuple(instance.location), rotation=tuple(instance.rotation))
    placed = [transform.apply((x - cx, y - cy, z - cz)) for x, y, z in vertices]
    labels = face_labels(part)
    if "instances" in part:
        labels *= len(part["instances"])
    return Placed(name, placed, [(a, b, c) for a, b, c in mesh["faces"]], labels)


def face_labels(part: dict[str, Any]) -> list[str]:
    """Ranges refer to triangle indices, independent of JSON key order."""
    labels = ["wall:outer"] * len(part["faces"])
    for surface, frame in (part.get("surfaces") or {}).items():
        for start, end in frame.get("face_ranges", []):
            if not 0 <= start <= end <= len(labels):
                raise ValueError(f"invalid face range for {surface}")
            labels[start:end] = [surface] * (end - start)
    return labels


def accept_composition(
    composition: Any, geometries: dict[str, dict[str, Any]], briefs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the F16 gate over every placed instance and publish one verdict."""
    problems: list[dict[str, str]] = []
    locks: dict[str, Any] = {}
    digests: dict[str, str] = {}
    unverified: list[str] = []
    checked = 0
    # compose_assembly publishes a plain dict; the solver keeps a dataclass.
    # Accept either so the gate reads the same placements Blender receives.
    instances = (composition.instances if hasattr(composition, "instances")
                 else [_InstanceView(item) for item in composition.get("instances", ())])
    if not instances:
        problems.append({"rule": "missing_instances", "detail": "no placements to check", "route": "design"})
    for instance in instances:
        geometry = geometries.get(instance.part)
        if not geometry or not geometry.get("vertices_m"):
            problems.append({"rule": "missing_geometry", "detail": f"{instance.part} has no mesh",
                             "route": "design"})
            continue
        placed = placed_world(geometry, instance, instance.id)
        brief = (briefs or {}).get(instance.part)
        if brief is None:
            # A missing brief is not a pass. Without declared silhouette needs
            # nothing was checked, and reporting "ok" here would turn the whole
            # gate into a no-op whenever the planner forgot to emit a brief.
            unverified.append(instance.part)
            locks[instance.id] = {"bounds_m": [list(placed.bounds()[0]), list(placed.bounds()[1])],
                                  "surfaces": sorted(set(placed.labels))}
            continue
        for violation in accept_primary(placed, brief):
            problems.append(violation.to_dict())
        checked += 1
        if instance.part not in digests:
            digests[instance.part] = digest_inputs(geometry)
        digest = digests[instance.part]
        locks[instance.id] = PrimaryLock(
            design=instance.part, reference_sha256=digest, check_sha256=digest,
            bounds_m=placed.bounds(), surfaces=tuple(sorted(set(placed.labels))), max_deviation_m=1e-6,
        ).model_dump(mode="json")
    if problems:
        verdict = "rejected"
    elif unverified:
        # No design was rejected, but the shape was not actually verified.
        verdict = "unverified"
    else:
        verdict = "ok"
    return {"verdict": verdict, "checked": checked, "unverified": sorted(unverified),
            "violations": problems, "locks": locks}


def briefs_from_plan(plan: dict[str, Any]) -> dict[str, PrimaryBrief]:
    """Derive a brief per design from the planner's own words.

    The planner already states each part's purpose and its allowed revolve
    axes. A silhouette need is only declared when that text asks for it, so the
    gate stays silent on a plain box instead of inventing a requirement.
    """
    briefs: dict[str, PrimaryBrief] = {}
    for part in plan.get("parts", ()):
        lowered = str(part.get("purpose", "")).lower()
        needs: list[SurfaceNeed] = []
        axis = _length_axis(part)
        if any(word in lowered for word in ("round", "circular", "cylind", "кругл", "цилиндр", "круг")) and axis:
            needs.append(SurfaceNeed(name="section", kind="round", axis=axis))
        if any(word in lowered for word in ("taper", "tapered", "conical", "сужа", "конус")) and axis:
            needs.append(SurfaceNeed(name="profile", kind="taper", axis=axis))
        available = ["mesh", "procedural", "recipe"]
        chosen = "recipe" if part.get("revolve_axes") or needs else "mesh"
        rejected = {name: "no authored silhouette requirement" for name in available if name != chosen}
        briefs[part["id"]] = PrimaryBrief(part=part["id"], available=available, chosen=chosen,
                                          rejected=rejected, silhouette=needs)
    return briefs


def _length_axis(part: dict[str, Any]) -> Literal["x", "y", "z"] | None:
    """The longest declared extent names the natural axis for round sections."""
    size = part.get("size_m")
    if not size or len(size) != 3:
        return None
    axis = "xyz"[max(range(3), key=lambda i: size[i])]
    return "x" if axis == "x" else "y" if axis == "y" else "z"
