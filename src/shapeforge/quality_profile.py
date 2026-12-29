"""Versioned quality profiles, tessellation policy and one shared resource budget.

Standard library only: Blender's bundled Python imports these hard caps. A
profile never raises the executor ceiling itself. Until F04/F16/F32 validate
the larger formats, ``standard`` and ``high`` are resolved to the current hard
caps and report every deferred ceiling, so a caller cannot mistake a target
for an enforced limit.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any

PROFILE_VERSION = 1
PROFILE_NAMES = ("preview", "standard", "high")

# Executor ceilings. These do not move until the format, validators and
# measurements that justify a larger value are accepted.
HARD_ASSEMBLY_TRIANGLES = 8192
HARD_DIRECT = (128, 252)
HARD_PROCEDURAL = (512, 1020)
HARD_REVOLVE = (1026, 2048)
HARD_SEGMENTS = (8, 12, 16, 24, 32, 48, 64)
HARD_OPERATIONS = 3
HARD_OUTLINE_POINTS = 64
HARD_LOFT_SECTIONS = 32
HARD_CURVE_POINTS = 128
HARD_CURVE_SEGMENTS = 16
HARD_CURVE_STEPS = 12
HARD_DESIGNS = 12
HARD_INSTANCES = 48
HARD_JOINTS = 96
HARD_ANCHORS = 16
HARD_BAKE_SIDE = 512
HARD_ARTIFACT_BYTES = 256 * 1024 * 1024
HARD_TEXELS = 16_000_000

_RESOURCE_KINDS = ("model_calls", "retries", "tokens", "seconds", "triangles", "texels", "bytes")
_VERBOSE = {"model_calls": "model calls", "retries": "retries", "tokens": "tokens", "seconds": "seconds",
            "triangles": "triangles", "texels": "texels", "bytes": "bytes"}


@dataclass(frozen=True, slots=True)
class MeshCaps:
    vertices: int
    triangles: int

    def __post_init__(self) -> None:
        if not 1 <= self.vertices <= 10_000_000 or not 1 <= self.triangles <= 10_000_000:
            raise ValueError("mesh caps must be positive and bounded")

    def to_dict(self) -> dict[str, int]:
        return {"vertices": self.vertices, "triangles": self.triangles}


@dataclass(frozen=True, slots=True)
class RecipeCaps:
    direct: MeshCaps = MeshCaps(*HARD_DIRECT)
    procedural: MeshCaps = MeshCaps(*HARD_PROCEDURAL)
    revolve: MeshCaps = MeshCaps(*HARD_REVOLVE)
    segments: tuple[int, ...] = HARD_SEGMENTS
    max_operations: int = HARD_OPERATIONS
    max_outline_points: int = HARD_OUTLINE_POINTS
    max_loft_sections: int = HARD_LOFT_SECTIONS
    max_curve_points: int = HARD_CURVE_POINTS
    max_curve_segments: int = HARD_CURVE_SEGMENTS
    max_curve_steps: int = HARD_CURVE_STEPS

    def __post_init__(self) -> None:
        if not self.segments or tuple(sorted(set(self.segments))) != self.segments or any(
            isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 10_000 for n in self.segments
        ):
            raise ValueError("recipe segments must be unique ascending positive integers")
        for name in ("max_operations", "max_outline_points", "max_loft_sections",
                     "max_curve_points", "max_curve_segments", "max_curve_steps"):
            if not 1 <= getattr(self, name) <= 100_000:
                raise ValueError(f"recipe {name} must be positive and bounded")

    def cap(self, operation: object) -> MeshCaps:
        return self.revolve if operation == "revolve" else self.procedural

    def revolve_profile_limit(self, segments: int) -> int:
        vertices, triangles = self.revolve.vertices, self.revolve.triangles
        return min(self.max_curve_points, (vertices - 2) // segments, triangles // (2 * segments))

    def to_dict(self) -> dict[str, Any]:
        return {
            "direct": self.direct.to_dict(), "procedural": self.procedural.to_dict(),
            "revolve": self.revolve.to_dict(), "segments": list(self.segments),
            "max_operations": self.max_operations, "max_outline_points": self.max_outline_points,
            "max_loft_sections": self.max_loft_sections, "max_curve_points": self.max_curve_points,
            "max_curve_segments": self.max_curve_segments, "max_curve_steps": self.max_curve_steps,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> RecipeCaps:
        _keys(value, {"direct", "procedural", "revolve", "segments", "max_operations", "max_outline_points",
                      "max_loft_sections", "max_curve_points", "max_curve_segments", "max_curve_steps"}, "recipe")
        return cls(
            direct=_mesh(value["direct"], "recipe.direct"), procedural=_mesh(value["procedural"], "recipe.procedural"),
            revolve=_mesh(value["revolve"], "recipe.revolve"), segments=_segments(value["segments"]),
            **{name: _positive_int(value[name], f"recipe.{name}") for name in (
                "max_operations", "max_outline_points", "max_loft_sections", "max_curve_points",
                "max_curve_segments", "max_curve_steps")},
        )


@dataclass(frozen=True, slots=True)
class AssemblyCaps:
    triangles: int = HARD_ASSEMBLY_TRIANGLES
    designs: int = HARD_DESIGNS
    instances: int = HARD_INSTANCES
    joints: int = HARD_JOINTS
    anchors: int = HARD_ANCHORS

    def __post_init__(self) -> None:
        if not 1 <= self.triangles <= 10_000_000:
            raise ValueError("assembly triangles must be positive and bounded")
        for name in ("designs", "instances", "joints", "anchors"):
            if not 1 <= getattr(self, name) <= 100_000:
                raise ValueError(f"assembly {name} must be positive and bounded")

    def to_dict(self) -> dict[str, int]:
        return {"triangles": self.triangles, "designs": self.designs, "instances": self.instances,
                "joints": self.joints, "anchors": self.anchors}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> AssemblyCaps:
        _keys(value, {"triangles", "designs", "instances", "joints", "anchors"}, "assembly caps")
        return cls(**{name: _positive_int(value[name], f"assembly.{name}") for name in (
            "triangles", "designs", "instances", "joints", "anchors")})


@dataclass(frozen=True, slots=True)
class BakeCaps:
    side: int = HARD_BAKE_SIDE
    channels: tuple[str, ...] = ("base_color", "roughness", "normal")
    margin_px: int = 4

    def __post_init__(self) -> None:
        # Target profiles may name a larger side; only the resolved profile is
        # clamped to the executor ceiling until F25/F32 validate larger maps.
        if not 1 <= self.side <= 8192:
            raise ValueError("bake side must be between 1 and 8192")
        if not self.channels or any(channel not in {"base_color", "roughness", "normal", "metallic", "ao"}
                                    for channel in self.channels):
            raise ValueError("bake channels must be a non-empty subset of known maps")
        if not 1 <= self.margin_px <= 64:
            raise ValueError("bake margin must be between 1 and 64 pixels")

    def texels(self) -> int:
        return self.side * self.side * len(self.channels)

    def to_dict(self) -> dict[str, Any]:
        return {"side": self.side, "channels": list(self.channels), "margin_px": self.margin_px,
                "texels_per_part": self.texels()}


@dataclass(frozen=True, slots=True)
class Tessellation:
    chord_error_m: float = 0.002
    min_segments: int = 8
    segments: tuple[int, ...] = HARD_SEGMENTS
    # ``preview`` keeps the authored ring count byte-for-byte. A target profile
    # derives the ring count from the chord tolerance measured on the real
    # section radius, so the same recipe at the same metre bounds is denser.
    derive_from_chord: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.chord_error_m) or not 0 < self.chord_error_m <= 1:
            raise ValueError("tessellation chord error must be in (0, 1] metres")
        if self.min_segments not in self.segments:
            raise ValueError("tessellation min_segments must be an allowed segment count")
        if self.derive_from_chord and self.min_segments != self.segments[0]:
            raise ValueError("an active tessellation policy must start at its minimum ring count")


@dataclass(frozen=True, slots=True)
class BudgetCaps:
    model_calls: int = 80
    retries: int = 16
    tokens: int = 200_000
    seconds: float = 1800.0
    triangles: int = HARD_ASSEMBLY_TRIANGLES
    texels: int = HARD_TEXELS
    bytes: int = HARD_ARTIFACT_BYTES
    workers: int = 1

    def __post_init__(self) -> None:
        for name in ("model_calls", "retries", "tokens", "triangles", "texels", "bytes", "workers"):
            if not 1 <= getattr(self, name) <= 10**12:
                raise ValueError(f"budget {name} must be positive and bounded")
        if not math.isfinite(self.seconds) or not 0 < self.seconds <= 10**7:
            raise ValueError("budget seconds must be finite and positive")

    def get(self, kind: str) -> float:
        if kind not in _RESOURCE_KINDS:
            raise KeyError(kind)
        return float(getattr(self, kind))

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in (*_RESOURCE_KINDS, "workers")}


@dataclass(frozen=True, slots=True)
class QualityProfile:
    version: int
    name: str
    recipe: RecipeCaps = RecipeCaps()
    assembly: AssemblyCaps = AssemblyCaps()
    bake: BakeCaps = BakeCaps()
    tessellation: Tessellation = Tessellation()
    budget: BudgetCaps = BudgetCaps()
    planning_depth: int = 4
    planning_nodes: int = 120

    def to_dict(self) -> dict[str, Any]:
        return {"version": self.version, "name": self.name, "recipe": self.recipe.to_dict(),
                "assembly": self.assembly.to_dict(), "bake": self.bake.to_dict(),
                "tessellation": {"chord_error_m": self.tessellation.chord_error_m,
                                 "min_segments": self.tessellation.min_segments,
                                 "segments": list(self.tessellation.segments),
                                 "derive_from_chord": self.tessellation.derive_from_chord},
                "budget": self.budget.to_dict()}


PREVIEW = QualityProfile(PROFILE_VERSION, "preview")
STANDARD_TARGET = QualityProfile(
    PROFILE_VERSION, "standard",
    recipe=replace(RecipeCaps(), procedural=MeshCaps(512, 12_000), revolve=MeshCaps(4096, 24_000),
                   segments=(8, 12, 16, 24, 32, 48, 64, 128), max_operations=16),
    assembly=AssemblyCaps(100_000, 32, HARD_INSTANCES, HARD_JOINTS, HARD_ANCHORS),
    bake=BakeCaps(2048), tessellation=Tessellation(0.001, 8, derive_from_chord=True),
    budget=BudgetCaps(160, 32, 500_000, 3600), planning_depth=6, planning_nodes=200,
)
HIGH_TARGET = QualityProfile(
    PROFILE_VERSION, "high",
    recipe=replace(RecipeCaps(), procedural=MeshCaps(16_384, 50_000), revolve=MeshCaps(16_386, 100_000),
                   segments=(8, 12, 16, 24, 32, 48, 64, 128, 256), max_operations=32),
    assembly=AssemblyCaps(500_000, 64, HARD_INSTANCES, HARD_JOINTS, HARD_ANCHORS),
    bake=BakeCaps(HARD_BAKE_SIDE), tessellation=Tessellation(0.0005, 8, derive_from_chord=True),
    budget=BudgetCaps(320, 64, 1_000_000, 7200), planning_depth=8, planning_nodes=360,
)
PROFILES: dict[str, QualityProfile] = {"preview": PREVIEW, "standard": STANDARD_TARGET, "high": HIGH_TARGET}


_ACTIVE: ContextVar[QualityProfile | None] = ContextVar("shapeforge_quality_profile", default=None)


def active_profile() -> QualityProfile:
    """The enforced profile of the current pipeline; the hard preview caps by default."""
    return _ACTIVE.get() or PREVIEW


@contextmanager
def use_profile(resolution: ProfileResolution) -> Iterator[QualityProfile]:
    """Lower or restore executor caps for one synchronous pipeline section."""
    token = _ACTIVE.set(resolution.effective)
    try:
        yield resolution.effective
    finally:
        _ACTIVE.reset(token)


class ProfileError(ValueError):
    """An unknown, unsupported or inconsistent quality profile."""


def _min_mesh(a: MeshCaps, b: MeshCaps) -> MeshCaps:
    return MeshCaps(min(a.vertices, b.vertices), min(a.triangles, b.triangles))


def _effective(profile: QualityProfile) -> QualityProfile:
    hard = PREVIEW
    recipe = replace(
        profile.recipe,
        direct=_min_mesh(profile.recipe.direct, hard.recipe.direct),
        procedural=_min_mesh(profile.recipe.procedural, hard.recipe.procedural),
        revolve=_min_mesh(profile.recipe.revolve, hard.recipe.revolve),
        segments=tuple(n for n in profile.recipe.segments if n in hard.recipe.segments),
        max_operations=min(profile.recipe.max_operations, hard.recipe.max_operations),
        max_outline_points=min(profile.recipe.max_outline_points, hard.recipe.max_outline_points),
        max_loft_sections=min(profile.recipe.max_loft_sections, hard.recipe.max_loft_sections),
        max_curve_points=min(profile.recipe.max_curve_points, hard.recipe.max_curve_points),
        max_curve_segments=min(profile.recipe.max_curve_segments, hard.recipe.max_curve_segments),
        max_curve_steps=min(profile.recipe.max_curve_steps, hard.recipe.max_curve_steps),
    )
    return replace(
        profile, recipe=recipe,
        assembly=AssemblyCaps(min(profile.assembly.triangles, hard.assembly.triangles),
                              min(profile.assembly.designs, hard.assembly.designs),
                              min(profile.assembly.instances, hard.assembly.instances),
                              min(profile.assembly.joints, hard.assembly.joints),
                              min(profile.assembly.anchors, hard.assembly.anchors)),
        bake=BakeCaps(min(profile.bake.side, hard.bake.side), profile.bake.channels, profile.bake.margin_px),
        tessellation=replace(profile.tessellation, segments=tuple(
            n for n in profile.tessellation.segments if n in hard.recipe.segments)),
        # Operational allowances belong to the profile; only memory/disk ceilings
        # follow the geometry hard caps until F32 measures the larger profile.
        budget=BudgetCaps(profile.budget.model_calls, profile.budget.retries, profile.budget.tokens,
                          profile.budget.seconds, min(profile.budget.triangles, hard.budget.triangles),
                          min(profile.budget.texels, hard.budget.texels),
                          min(profile.budget.bytes, hard.budget.bytes), profile.budget.workers),
    )


@dataclass(frozen=True, slots=True)
class ProfileResolution:
    requested: QualityProfile
    effective: QualityProfile
    deferred: tuple[str, ...]

    def enforced_name(self) -> str:
        """Geometry caps that actually apply: a partially deferred target is not 'standard'."""
        return self.effective.name if not self.deferred else PREVIEW.name

    def report(self) -> dict[str, Any]:
        return {"version": PROFILE_VERSION, "requested": self.requested.name,
                "enforced": self.enforced_name(), "deferred": list(self.deferred),
                "profile": self.effective.to_dict(),
                "note": ("new ceilings stay disabled until the F04 format, F16 validators and F32 "
                         "measurements accept them") if self.deferred else "all requested ceilings are enforced"}


def resolve_profile(name: str = "preview") -> ProfileResolution:
    if name not in PROFILES:
        raise ProfileError(f"unknown quality profile {name!r}; choose {', '.join(PROFILE_NAMES)}")
    requested = PROFILES[name]
    effective = _effective(requested)
    deferred: list[str] = []
    checks = (
        ("recipe.direct", requested.recipe.direct, effective.recipe.direct),
        ("recipe.procedural", requested.recipe.procedural, effective.recipe.procedural),
        ("recipe.revolve", requested.recipe.revolve, effective.recipe.revolve),
        ("recipe.segments", requested.recipe.segments, effective.recipe.segments),
        ("recipe.max_operations", requested.recipe.max_operations, effective.recipe.max_operations),
        ("assembly.triangles", requested.assembly.triangles, effective.assembly.triangles),
        ("assembly.designs", requested.assembly.designs, effective.assembly.designs),
        ("bake.side", requested.bake.side, effective.bake.side),
        ("budget.triangles", requested.budget.triangles, effective.budget.triangles),
        ("budget.texels", requested.budget.texels, effective.budget.texels),
    )
    for label, before, after in checks:
        if before != after:
            deferred.append(label)
    return ProfileResolution(requested, effective, tuple(deferred))


def profile_report(profile: QualityProfile) -> dict[str, Any]:
    return profile.to_dict()


def chord_error(radius_m: float, segments: int) -> float:
    """Maximum sagitta of a regular polygon around a circle of ``radius_m``."""
    if not math.isfinite(radius_m) or radius_m < 0 or segments < 3:
        raise ProfileError("chord error needs a finite non-negative radius and at least 3 segments")
    return radius_m * (1.0 - math.cos(math.pi / segments))


def choose_segments(radius_m: float, tessellation: Tessellation, requested: int | None = None) -> int:
    """Smallest allowed ring count meeting the chord tolerance, never below the request."""
    allowed = tessellation.segments
    needed = max(tessellation.min_segments, allowed[0])
    chosen = allowed[-1]
    for segments in allowed:
        if segments >= needed and chord_error(radius_m, segments) <= tessellation.chord_error_m:
            chosen = segments
            break
    if requested is not None:
        if requested not in allowed:
            raise ProfileError(f"segments must be one of {', '.join(map(str, allowed))}")
        chosen = max(chosen, requested)
    return chosen


@dataclass(frozen=True, slots=True)
class PartWeight:
    extent_m: tuple[float, float, float]
    anchors: int = 0
    priority: int = 1
    distance_m: float = 1.0
    screen_area: float | None = None


def allocate_triangles(parts: Mapping[str, PartWeight], total: int, *, floor: int = 24) -> dict[str, int]:
    """Deterministic per-design caps from silhouette, contacts, priority and view distance.

    Joints and explicit priorities get a floor independent of projected area, as
    required for accuracy that visibility cannot justify lowering.
    """
    if total < 1 or not parts:
        raise ProfileError("triangle allocation needs parts and a positive total")
    weights = {}
    minimums = {}
    for part_id, item in parts.items():
        if item.priority not in (1, 2, 3):
            raise ProfileError("part priority must be 1, 2 or 3")
        if min(item.extent_m) <= 0 or item.distance_m <= 0:
            raise ProfileError("part extents and view distance must be positive")
        area = item.screen_area if item.screen_area is not None else max(item.extent_m) * sum(item.extent_m) / 3
        weights[part_id] = area / item.distance_m**2 * (1 + 0.25 * item.anchors) * item.priority
        minimums[part_id] = floor * (2 if item.priority > 1 else 1) * (2 if item.anchors else 1)
    if sum(minimums.values()) > total:
        raise ProfileError(f"minimum accuracy for {len(parts)} parts needs {sum(minimums.values())} triangles; "
                           f"the assembly budget is {total}; lower the part count, priority or raise the profile")
    remaining = total - sum(minimums.values())
    scale = sum(weights.values())
    caps = {key: minimums[key] + int(remaining * weights[key] / scale) for key in weights}
    # Distribute integer residue deterministically by weight, then by ID.
    residue = total - sum(caps.values())
    for key in sorted(caps, key=lambda k: (-weights[k], k))[:residue]:
        caps[key] += 1
    return caps


class BudgetExceeded(ValueError):
    """A bounded resource would be exceeded before the work starts."""

    code = "budget_exceeded"

    def __init__(self, resource: str, requested: float, remaining: float, limit: float, options: Sequence[str]):
        self.resource, self.requested, self.remaining, self.limit = resource, requested, remaining, limit
        self.options = tuple(options)
        super().__init__(
            f"budget_exceeded: {_VERBOSE.get(resource, resource)} requested {requested:g}, "
            f"remaining {remaining:g} of {limit:g}. Options: {', '.join(self.options)}"
        )

    def detail(self) -> dict[str, Any]:
        return {"code": self.code, "resource": self.resource, "requested": self.requested,
                "remaining": self.remaining, "limit": self.limit, "options": list(self.options)}


@dataclass(frozen=True, slots=True)
class BudgetSnapshot:
    caps: dict[str, float]
    used: dict[str, float]
    reserved: dict[str, float]
    elapsed_s: float

    def to_dict(self) -> dict[str, Any]:
        return {"caps": self.caps, "used": self.used, "reserved": self.reserved, "elapsed_s": self.elapsed_s}


@contextmanager
def _settlement(budget: RunBudget, reservation: dict[str, float]) -> Iterator[dict[str, float]]:
    settlement = dict(reservation)
    try:
        yield settlement
    finally:
        budget._release(reservation, settlement)


@dataclass
class RunBudget:
    """Reserve before an expensive node; settle actuals; release on failure or cancellation."""

    caps: BudgetCaps = field(default_factory=BudgetCaps)
    started: float = field(default_factory=time.monotonic)
    used: dict[str, float] = field(default_factory=dict)
    reserved: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for kind in _RESOURCE_KINDS:
            self.used.setdefault(kind, 0.0)
            self.reserved.setdefault(kind, 0.0)

    def elapsed(self) -> float:
        return max(0.0, time.monotonic() - self.started)

    def remaining(self, kind: str) -> float:
        if kind == "seconds":
            return self.caps.seconds - self.elapsed()
        return self.caps.get(kind) - self.used[kind] - self.reserved[kind]

    def check_time(self) -> None:
        if self.elapsed() >= self.caps.seconds:
            raise BudgetExceeded("seconds", self.elapsed(), 0.0, self.caps.seconds,
                                 ("resume from a checkpoint", "raise the time budget explicitly"))

    def _reserve(self, amounts: Mapping[str, float]) -> dict[str, float]:
        self.check_time()
        reservation: dict[str, float] = {}
        for kind, amount in amounts.items():
            if kind not in _RESOURCE_KINDS:
                raise KeyError(kind)
            if amount < 0:
                raise ValueError("budget reservations cannot be negative")
            available = self.remaining(kind)
            if amount > available + 1e-9:
                raise BudgetExceeded(kind, amount, available, self.caps.get(kind), (
                    "reduce the requested complexity", "use a coarser quality profile",
                    "split the work into a smaller node",
                ))
            reservation[kind] = amount
        for kind, amount in reservation.items():
            self.reserved[kind] += amount
        return reservation

    def reserve(self, **amounts: float) -> Any:
        return _settlement(self, self._reserve(amounts))

    def charge(self, kind: str, amount: float) -> None:
        if amount < 0:
            raise ValueError("budget charges cannot be negative")
        self.check_time()
        if self.remaining(kind) + 1e-9 < amount:
            raise BudgetExceeded(kind, amount, self.remaining(kind), self.caps.get(kind), (
                "reduce the requested complexity", "use a coarser quality profile",
            ))
        self.used[kind] += amount

    def _release(self, reservation: Mapping[str, float], settlement: Mapping[str, float]) -> None:
        # Reserved capacity becomes consumed capacity; a partial settlement releases the rest.
        for kind, amount in reservation.items():
            self.reserved[kind] = max(0.0, self.reserved[kind] - amount)
            self.used[kind] += settlement.get(kind, 0.0)

    def snapshot(self) -> BudgetSnapshot:
        return BudgetSnapshot(
            caps={**self.caps.to_dict()},
            used={kind: round(value, 6) for kind, value in self.used.items()},
            reserved={kind: round(value, 6) for kind, value in self.reserved.items()},
            elapsed_s=round(self.elapsed(), 6),
        )


MAX_ARRAY_ELEMENTS = 10_000
MAX_SUBDIVISION_LEVELS = 6
MAX_UV_ISLANDS = 4096


def check_array(count: object, element_triangles: object, budget: int, caps: AssemblyCaps, *,
                internal: bool = False) -> int:
    """Reject an instance array before any geometry is duplicated."""
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= MAX_ARRAY_ELEMENTS:
        raise ValueError(f"array count must be an integer between 1 and {MAX_ARRAY_ELEMENTS}")
    if isinstance(element_triangles, bool) or not isinstance(element_triangles, int) or element_triangles < 1:
        raise ValueError("array element triangles must be a positive integer")
    total = count * element_triangles
    if total > budget:
        raise ValueError(f"array would need {total} triangles; the assembly budget is {budget}")
    # The placement cap counts independently jointed assembly instances, not
    # elements inside a recipe. Both share the full evaluated triangle limit.
    if not internal and count > caps.instances:
        raise ValueError(f"array count {count} exceeds the {caps.instances}-instance cap")
    return total


def check_subdivision(levels: object, base_faces: object, budget: int) -> int:
    """Catmull-Clark quadruples faces per level; reject before allocating the levels."""
    if isinstance(levels, bool) or not isinstance(levels, int) or not 0 <= levels <= MAX_SUBDIVISION_LEVELS:
        raise ValueError(f"subdivision levels must be an integer between 0 and {MAX_SUBDIVISION_LEVELS}")
    if isinstance(base_faces, bool) or not isinstance(base_faces, int) or base_faces < 1:
        raise ValueError("subdivision base faces must be a positive integer")
    total = base_faces * 4**levels
    if total > budget:
        raise ValueError(f"subdivision at level {levels} would need {total} faces; the budget is {budget}")
    return total


def check_texture_set(parts: object, bake: BakeCaps, budget_texels: int) -> int:
    """Size the whole map set before Blender allocates images or UV layers."""
    if isinstance(parts, bool) or not isinstance(parts, int) or not 1 <= parts <= MAX_UV_ISLANDS:
        raise ValueError(f"textured part count must be an integer between 1 and {MAX_UV_ISLANDS}")
    total = parts * bake.texels()
    if total > budget_texels:
        raise ValueError(f"{parts} baked parts need {total} texels; the budget is {budget_texels}")
    return total


def minimum_reservation(actions: Mapping[str, float]) -> dict[str, float]:
    """Validate a caller's per-node estimate before the budget is touched."""
    if not actions:
        raise ProfileError("a reservation needs at least one resource")
    result = {}
    for kind, amount in actions.items():
        if kind not in _RESOURCE_KINDS or not math.isfinite(amount) or amount < 0:
            raise ProfileError(f"invalid reservation for {kind!r}")
        result[kind] = amount
    return result


def scene_quality_report(resolution: ProfileResolution) -> dict[str, Any]:
    """Only enforced caps are recorded; a rebuild cannot raise the executor ceiling."""
    profile = resolution.effective
    return {
        "version": PROFILE_VERSION, "requested": resolution.requested.name, "profile": resolution.enforced_name(),
        "deferred": list(resolution.deferred),
        "recipe": profile.recipe.to_dict(), "assembly": profile.assembly.to_dict(),
        "bake": profile.bake.to_dict(),
        "tessellation": {"chord_error_m": profile.tessellation.chord_error_m,
                         "min_segments": profile.tessellation.min_segments,
                         "segments": list(profile.tessellation.segments),
                         "derive_from_chord": profile.tessellation.derive_from_chord},
        "budget": profile.budget.to_dict(),
    }


def resolution_from_scene(value: object) -> ProfileResolution:
    """Re-resolve a recorded scene: a stored profile may only reproduce, never raise, the ceiling."""
    validate_scene_quality(value)
    name = _object(value, "scene.quality")["requested"]
    return resolve_profile(str(name))


def validate_scene_quality(value: object) -> dict[str, Any]:
    """Validate recorded caps without trusting a scene to declare more than the executor allows."""
    data = _object(value, "scene.quality")
    allowed = {"version", "requested", "profile", "deferred", "recipe", "assembly", "bake",
               "tessellation", "budget"}
    _keys(data, allowed, "scene.quality")
    if data.get("version") != PROFILE_VERSION:
        raise ValueError(f"scene.quality version must be {PROFILE_VERSION}")
    if data.get("profile") not in PROFILES or data.get("requested") not in PROFILES:
        raise ValueError("scene.quality names an unknown profile")
    requested = PROFILES[data["requested"]]
    effective = _effective(requested)
    if RecipeCaps.from_dict(data["recipe"]) != effective.recipe:
        raise ValueError("scene.quality recipe caps do not match the resolved enforced profile")
    if AssemblyCaps.from_dict(data["assembly"]) != effective.assembly:
        raise ValueError("scene.quality assembly caps do not match the resolved enforced profile")
    bake = _object(data["bake"], "scene.quality.bake")
    _keys(bake, {"side", "channels", "margin_px", "texels_per_part"}, "scene.quality.bake")
    if bake["side"] != effective.bake.side:
        raise ValueError("scene.quality bake side does not match the resolved enforced profile")
    tessellation = _object(data["tessellation"], "scene.quality.tessellation")
    _keys(tessellation, {"chord_error_m", "min_segments", "segments", "derive_from_chord"},
          "scene.quality.tessellation")
    if tessellation != {"chord_error_m": effective.tessellation.chord_error_m,
                        "min_segments": effective.tessellation.min_segments,
                        "segments": list(effective.tessellation.segments),
                        "derive_from_chord": effective.tessellation.derive_from_chord}:
        raise ValueError("scene.quality tessellation does not match the resolved enforced profile")
    BudgetCaps(**{name: data["budget"][name] for name in (
        "model_calls", "retries", "tokens", "seconds", "triangles", "texels", "bytes", "workers")})
    return data


def _object(value: object, what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{what} must be an object")
    return value


def _keys(value: Mapping[str, Any], allowed: set[str], what: str) -> None:
    missing = allowed - set(value)
    if missing:
        raise ValueError(f"{what} is missing {', '.join(sorted(missing))}")
    unexpected = set(value) - allowed
    if unexpected:
        raise ValueError(f"{what} has unexpected field(s): {', '.join(sorted(unexpected))}")


def _mesh(value: object, what: str) -> MeshCaps:
    data = _object(value, what)
    _keys(data, {"vertices", "triangles"}, what)
    return MeshCaps(_positive_int(data["vertices"], f"{what}.vertices"),
                    _positive_int(data["triangles"], f"{what}.triangles"))


def _segments(value: object) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("recipe.segments must be a non-empty list")
    result = tuple(_positive_int(item, "recipe.segments[]") for item in value)
    if tuple(sorted(set(result))) != result:
        raise ValueError("recipe.segments must be unique ascending values")
    return result


def _positive_int(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{what} must be a positive integer")
    return value


def calibrated_hardware_report(name: str = "preview") -> dict[str, Any]:
    """Return profile resolution alongside real-hardware F32 calibration & honest F03 gap report."""
    from pathlib import Path

    resolution = resolve_profile(name)
    base = resolution.report()
    baseline_path = Path(__file__).resolve().parents[2] / "benchmarks" / "f32_m1_pro_baseline.json"
    calibration: dict[str, Any] | None = None
    if baseline_path.is_file():
        try:
            loaded = json.loads(baseline_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                profiles = loaded.get("profiles")
                if isinstance(profiles, dict) and name in profiles:
                    calibration = {
                        "hardware": loaded.get("hardware"),
                        "measured_at": loaded.get("measured_at"),
                        "profile": profiles[name],
                    }
        except (OSError, ValueError):
            calibration = None
    base["hardware_calibration"] = calibration
    return base


def dumps_profile(resolution: ProfileResolution) -> str:
    return json.dumps(resolution.report(), sort_keys=True, separators=(",", ":"), allow_nan=False)


__all__ = [
    "active_profile", "use_profile",
    "AssemblyCaps", "BakeCaps", "BudgetCaps", "BudgetExceeded", "BudgetSnapshot", "HARD_ARTIFACT_BYTES",
    "HARD_BAKE_SIDE", "HARD_TEXELS", "MeshCaps", "PROFILES", "PROFILE_NAMES", "PROFILE_VERSION", "PREVIEW",
    "PartWeight", "ProfileError", "ProfileResolution", "QualityProfile", "RecipeCaps", "RunBudget",
    "Tessellation", "allocate_triangles", "calibrated_hardware_report", "check_array", "check_subdivision",
    "check_texture_set", "chord_error", "choose_segments", "dumps_profile",
    "profile_report", "resolution_from_scene", "resolve_profile", "scene_quality_report", "validate_scene_quality",
]
