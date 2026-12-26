"""F17: plan, order and verify details on named surface regions.

A detail is authored against a region, not against the whole part. Each plan
records why it exists, where it applies, how it is built and what observable
effect it must have. The ledger then states what became geometry and what was
deferred, so a relief is never produced twice (mesh *and* normal map).
"""

from __future__ import annotations

import copy
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import Field, model_validator

from .assembly import DetailIntent
from .geometry import Vec3
from .recipe_types import RecipeModel

Tolerance = Annotated[float, Field(gt=0, le=0.05)]
Tag = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_:-]{0,39}$")]
Priority = Literal["requested", "necessary", "optional"]
Impact = Literal["body", "silhouette", "mesh_edit", "pattern", "micro", "color"]
Method = Literal["inset", "extrude_faces", "edge_bevel", "solidify", "tag"]

#: Lower sorts first: large cuts, then their rims, then small elements.
_METHOD_ORDER = {"solidify": 0, "extrude_faces": 1, "inset": 2, "edge_bevel": 3, "tag": 4}


class FeatureRegion(RecipeModel):
    """Where a detail may act, in the part's local metres."""
    surface: str = Field(min_length=1, max_length=511)
    origin_m: list[float] = Field(default_factory=lambda: [0., 0., 0.], min_length=3, max_length=3)
    normal: list[float] | None = Field(default=None, min_length=3, max_length=3)
    bounds_m: list[list[float]] | None = Field(default=None, min_length=2, max_length=2)
    tool_radius_m: float = Field(gt=0)
    keepout_m: float = Field(default=0., ge=0, le=.1)

    @model_validator(mode="after")
    def _bounds(self) -> FeatureRegion:
        if self.bounds_m is not None:
            low, high = self.bounds_m
            if len(low) != 3 or len(high) != 3 or any(a >= b for a, b in zip(low, high)):
                raise ValueError("bounds_m must be [low, high] with low < high on every axis")
        return self

    def contains(self, point: Vec3) -> bool:
        """The whole tool must fit: a centre inside a keep-out zone is not enough."""
        if self.bounds_m is None:
            return True
        low, high = self.bounds_m
        radius = self.tool_radius_m + self.keepout_m
        return all(low[i] + radius - 1e-12 <= point[i] <= high[i] - radius + 1e-12 for i in range(3))


class DetailPlan(RecipeModel):
    """One planned feature. ``depends_on`` names plans that must run first."""
    id: Tag
    purpose: str = Field(min_length=1, max_length=200)
    region: FeatureRegion
    size_m: Tolerance
    count: int = Field(default=1, ge=1, le=64)
    symmetry: Literal["none", "mirror_x", "mirror_y", "radial"] = "none"
    method: Method
    priority: Priority
    impact: Impact
    effect: str = Field(min_length=1, max_length=200)
    depends_on: list[Tag] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def _consistency(self) -> DetailPlan:
        if self.id in self.depends_on:
            raise ValueError(f"{self.id}: a feature cannot depend on itself")
        if self.method == "tag" and self.impact not in ("color", "micro"):
            raise ValueError(f"{self.id}: tag changes colour only, not {self.impact}")
        if self.impact in ("micro", "color") and self.method != "tag":
            raise ValueError(f"{self.id}: {self.impact} belongs to the map pass, not {self.method}")
        return self


class DetailLedger(RecipeModel):
    planned: list[Tag]
    geometry: list[Tag] = Field(default_factory=list)
    deferred: dict[Tag, str] = Field(default_factory=dict)
    skipped: dict[Tag, str] = Field(default_factory=dict)
    #: A required feature that could not be built is a design failure, not decor.
    required_failed: dict[Tag, str] = Field(default_factory=dict)
    #: F24 extended physical detail specs and applied frequency-band allocation.
    micro_specs: dict[Tag, dict[str, Any]] = Field(default_factory=dict)
    frequency_bands: dict[str, Any] = Field(default_factory=dict)

    def refuse(self, feature: str, priority: Priority, reason: str) -> None:
        self.skipped[feature] = reason
        if priority != "optional":
            self.required_failed[feature] = reason

    def report(self) -> dict[str, Any]:
        return {"planned": len(self.planned), "geometry": len(self.geometry),
                "deferred": dict(self.deferred), "skipped": dict(self.skipped),
                "required_failed": dict(self.required_failed),
                "duplicated": sorted(set(self.geometry) & set(self.deferred))}


@dataclass(frozen=True, slots=True)
class Conflict:
    a: str
    b: str
    reason: str


def order_plans[T: (DetailIntent, DetailPlan)](plans: list[T]) -> list[T]:
    """Requested, then necessary, then optional; large work before its rims."""
    rank = {"requested": 0, "necessary": 1, "optional": 2}

    def key(p: DetailIntent | DetailPlan) -> tuple[int, int, float, str]:
        if isinstance(p, DetailIntent):
            return rank[p.priority], {'bevel': 3, 'micro': 4, 'color': 4}.get(p.kind, 1), 0., p.id
        return rank[p.priority], _METHOD_ORDER[p.method], -p.size_m, p.id

    ordered = sorted(plans, key=key)
    by_id = {plan.id: plan for plan in ordered}
    if len(by_id) != len(plans):
        raise ValueError("duplicate detail ID")
    done: list[T] = []
    visiting: set[str] = set()

    def emit(plan: T) -> None:
        if plan.id in {done_plan.id for done_plan in done}:
            return
        if plan.id in visiting:
            raise ValueError(f"cyclic detail dependency at {plan.id}")
        visiting.add(plan.id)
        for dependency in plan.depends_on:
            if dependency not in by_id:
                raise ValueError(f"{plan.id} depends on unknown plan {dependency!r}")
            emit(by_id[dependency])
        visiting.discard(plan.id)
        done.append(plan)

    for plan in ordered:
        emit(plan)
    return done


def conflicts(plans: list[DetailPlan]) -> list[Conflict]:
    """Two independent details may not claim the same patch at the same time."""
    claims: dict[str, list[DetailPlan]] = defaultdict(list)
    for plan in plans:
        claims[plan.region.surface].append(plan)
    found: list[Conflict] = []
    for surface, group in claims.items():
        for i, first in enumerate(group):
            for second in group[i + 1:]:
                if second.id in first.depends_on or first.id in second.depends_on:
                    continue
                if _overlaps(first.region, second.region):
                    found.append(Conflict(first.id, second.id,
                                          f"both claim {surface!r} within keep-out distance"))
    return found


def _overlaps(a: FeatureRegion, b: FeatureRegion) -> bool:
    if a.bounds_m is None or b.bounds_m is None:
        distance = math.dist(a.origin_m, b.origin_m)
        return distance < a.tool_radius_m + b.tool_radius_m + max(a.keepout_m, b.keepout_m)
    (a_low, a_high), (b_low, b_high) = a.bounds_m, b.bounds_m
    gap = max(max(b_low[i] - a_high[i], a_low[i] - b_high[i]) for i in range(3))
    return gap < max(a.keepout_m, b.keepout_m)


def plan_details(requested: list[DetailPlan], surfaces: set[str],
                 known_contacts: dict[str, float] | None = None) -> DetailLedger:
    """Keep empty plans legal: a minimalist object needs no detail at all."""
    contacts = known_contacts or {}
    ledger = DetailLedger(planned=[p.id for p in requested])
    for plan in requested:
        if plan.region.surface not in surfaces:
            ledger.refuse(plan.id, plan.priority, f"surface {plan.region.surface!r} does not exist")
            continue
        if plan.impact in ("micro", "color"):
            ledger.deferred[plan.id] = "belongs to the map pass"
            continue
        if (clearance := contacts.get(plan.region.surface)) is not None:
            if plan.region.keepout_m > clearance - plan.size_m:
                ledger.refuse(plan.id, plan.priority,
                              f"keep-out {plan.region.keepout_m:g} m leaves less than {plan.size_m:g} m "
                              f"clear of the {clearance:g} m contact")
                continue
        if plan.priority == "optional" and plan.impact == "silhouette":
            ledger.refuse(plan.id, plan.priority, "optional silhouette change is not permitted")
    return ledger


def effect_measured(before: dict[str, Any], after: dict[str, Any], plan: DetailPlan) -> tuple[bool, str]:
    """Prove the feature actually appeared, not merely that the build succeeded."""
    key = plan.effect
    if key not in after:
        return False, f"{plan.id}: no recorded measurement for {key!r}"
    delta = abs(after[key] - before.get(key, 0.0))
    if not math.isfinite(delta):
        return False, f"{plan.id}: invalid measurement for {key}"
    if plan.impact == "pattern":
        expected = plan.count
        return (delta == expected, f"{plan.id}: {delta} elements, expected {expected}")
    if plan.impact == "body":
        return delta > 0, f"{plan.id}: area changed by {delta:.6g} m²"
    if delta < plan.size_m * 0.5:
        return False, f"{plan.id}: {key} changed by {delta:.6g} m, expected about {plan.size_m:g} m"
    return True, f"{plan.id}: {key} changed by {delta:.6g} m"


def intact(before: dict[str, Any], after: dict[str, Any], lock_tolerance: float) -> list[str]:
    """Anything outside the edit must survive; a lost opening rolls back the patch."""
    broken = []
    for key, value in before.items():
        if key not in after:
            broken.append(f"{key} disappeared")
        elif isinstance(value, (int, float)) and isinstance(after[key], (int, float)):
            if abs(after[key] - value) > lock_tolerance and not key.startswith("detail_"):
                broken.append(f"{key} moved by {after[key] - value:.6g}")
    return broken


def apply_plan[T](part: T, plans: list[DetailPlan], executor: Any, lock_check: Any = None,
                  *, ledger: DetailLedger | None = None) -> tuple[T, DetailLedger]:
    """Only a measured, lock-preserving candidate replaces the current branch."""
    if ledger is None:
        ledger = DetailLedger(planned=[p.id for p in plans])
        plans = order_plans(plans)
    current = part
    for plan in plans:
        if plan.id in ledger.geometry:
            raise ValueError(f'duplicate detail ID: {plan.id}')
        if plan.id in ledger.skipped or plan.id in ledger.deferred:
            continue
        missing = [key for key in plan.depends_on if key not in ledger.geometry]
        if missing:
            ledger.refuse(plan.id, plan.priority, f"unbuilt dependencies: {missing}")
            continue
        if plan.impact in ("micro", "color"):
            ledger.deferred[plan.id] = "belongs to the map pass"
            continue
        if plan.priority == "optional" and plan.impact == "silhouette":
            ledger.refuse(plan.id, plan.priority, "optional silhouette change is not permitted")
            continue
        before = getattr(current, "metrics")
        try:
            candidate = executor(copy.deepcopy(current), plan)
            after = candidate.metrics
            produced, why = effect_measured(before, after, plan)
            if not produced:
                raise ValueError(why)
            if broken := intact(before, after, plan.size_m):
                raise ValueError("patch broke " + ", ".join(broken))
            if lock_check is not None and (refusal := lock_check(candidate)):
                raise ValueError(f"primary lock: {refusal}")
        except (ValueError, RuntimeError) as exc:
            ledger.refuse(plan.id, plan.priority, f"{type(exc).__name__}: {exc}")
            continue
        current = candidate
        ledger.geometry.append(plan.id)
    return current, ledger
