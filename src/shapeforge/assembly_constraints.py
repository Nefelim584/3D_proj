"""User design constraints and independent checks share units, never their input data."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from .assembly import MAX_INSTANCES, Identifier, Length
from .assembly_limits import MAX_PART_LENGTH_M

Axis = Literal["x", "y", "z"]
Tolerance = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]
Description = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]


class Check(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: Identifier


class Dimension(Check):
    part: Identifier | None = None  # Whole assembly if absent; axes in the placed world frame.
    axis: Axis


class Exact(Dimension):
    kind: Literal["exact"]
    meters: Length
    tolerance_m: Tolerance = 0.0


class Range(Dimension):
    kind: Literal["range"]
    min_m: Length
    max_m: Length


class Term(BaseModel, extra="forbid"):
    part: Identifier | None = None
    axis: Axis
    factor: Annotated[float, Field(strict=True, gt=0, le=1000, allow_inf_nan=False)] = 1.0


class Relative(Dimension):
    """Target span equals the weighted sum of reference spans plus a signed offset."""

    kind: Literal["relative"]
    terms: Annotated[list[Term], Field(min_length=1, max_length=16)]
    offset_m: Annotated[float, Field(strict=True, allow_inf_nan=False, ge=-1000, le=1000)] = 0.0
    tolerance_m: Tolerance = 0.0


class Count(Check):
    kind: Literal["count"]
    part: Identifier | None = None
    count: Annotated[int, Field(strict=True, ge=0, le=MAX_INSTANCES)]


class Forbidden(Check):
    """A prohibited finish, checked on a present design, not absence inferred from a missing ID."""

    kind: Literal["forbidden"]
    part: Identifier | None = None
    pattern: Literal["uniform", "noise", "bands", "weave"]


class Preference(Check):
    kind: Literal["preference"]
    detail: Description


Constraint = Annotated[Exact | Range | Relative | Count | Forbidden | Preference, Field(discriminator="kind")]
Key = tuple[str | None, str]


def _label(key: Key) -> str:
    return f"{key[0] or 'assembly'}.{key[1]}"


def validate_constraints(checks: Iterable[Check]) -> None:
    """Propagate necessary bounds both ways. Never infer that a feasible interval proves a mesh fits."""
    bounds: dict[Key, tuple[float, float]] = {}
    reasons: dict[Key, set[str]] = defaultdict(set)
    counts: dict[str | None, Count] = {}
    equations: list[tuple[Relative, dict[Key, float]]] = []

    def tighten(key: Key, low: float, high: float, ids: set[str]) -> bool:
        previous = bounds.get(key, (0.0, float(MAX_PART_LENGTH_M)))
        low, high = max(low, previous[0]), min(high, previous[1])
        if low > high + 1e-9 or high <= 0:
            names = ', '.join(sorted(ids | reasons[key]))
            raise ValueError(f"conflicting dimensions for {_label(key)} ({names}): {low:g}..{high:g} m; "
                             "correct a size, range, reference or tolerance")
        if previous == (low, high):
            return False
        bounds[key] = low, high
        reasons[key].update(ids)
        return True

    # Row reduction on exact equations catches inconsistent cycles without guessing seed lengths
    # (e.g. X = 2Y and Y = X indirectly require a zero-sized part).
    pivots: dict[Key, tuple[dict[Key, float], float, set[str]]] = {}

    def reduce_exact(relation: Relative, terms: dict[Key, float]) -> None:
        row, rhs, ids = terms.copy(), relation.offset_m, {relation.id}
        while row:
            # Every substitution must eliminate a key permanently, even with reciprocal references.
            pivot = min(row, key=lambda key: (key[0] or "", key[1]))
            coefficient = row.pop(pivot)
            if pivot not in pivots:
                rest = {key: value / coefficient for key, value in row.items()}
                pivots[pivot] = rest, rhs / coefficient, ids
                if not rest:
                    tighten(pivot, rhs / coefficient, rhs / coefficient, ids)
                return
            previous, value, sources = pivots[pivot]
            ids.update(sources)
            rhs -= value * coefficient
            for key, factor in previous.items():
                remainder = row.get(key, 0) - coefficient * factor
                if abs(remainder) < 1e-12:
                    row.pop(key, None)
                else:
                    row[key] = remainder
        if abs(rhs) > 1e-9:
            raise ValueError(f"conflicting dimension chain {sorted(ids)}; correct terms or offset_m")

    for item in checks:
        if isinstance(item, Count):
            prior = counts.get(item.part)
            if prior and prior.count != item.count:
                raise ValueError(f"conflicting counts for {item.part or 'assembly'}: {prior.id}={prior.count}, "
                                 f"{item.id}={item.count}; specify one quantity")
            counts[item.part] = item
        elif isinstance(item, Exact):
            tighten((item.part, item.axis), item.meters - item.tolerance_m, item.meters + item.tolerance_m, {item.id})
        elif isinstance(item, Range):
            tighten((item.part, item.axis), item.min_m, item.max_m, {item.id})
        elif isinstance(item, Relative):
            coefficients: dict[Key, float] = defaultdict(float)
            coefficients[item.part, item.axis] = 1.0
            for term in item.terms:
                coefficients[term.part, term.axis] -= term.factor
            terms = {key: factor for key, factor in coefficients.items() if factor}
            if not terms and abs(item.offset_m) > item.tolerance_m:
                raise ValueError(f"{item.id}: impossible self-reference; correct offset_m or terms")
            if not item.tolerance_m:
                reduce_exact(item, terms)
            equations.append((item, terms))
            for key in terms:
                bounds.setdefault(key, (0.0, float(MAX_PART_LENGTH_M)))

    capacity = counts[None].count if None in counts else MAX_INSTANCES
    if not capacity or sum(entry.count for part, entry in counts.items() if part is not None) > capacity:
        fields = ', '.join(f"{entry.id}={entry.count}" for entry in counts.values())
        raise ValueError(f"conflicting counts ({fields}): revise the total or part counts (limit {capacity})")
    # One sweep per vertex suffices for acyclic chains; cap work on loose cyclic intervals.
    for _ in range(len(bounds) + 1):
        changed = False
        for relation, terms in equations:
            low_sum = high_sum = 0.0
            contributions = {}
            involved = {relation.id}
            for key, factor in terms.items():
                lo, hi = bounds[key]
                a, b = (factor * lo, factor * hi) if factor > 0 else (factor * hi, factor * lo)
                contributions[key] = a, b
                low_sum += a
                high_sum += b
                involved.update(reasons[key])
            for key, factor in terms.items():
                a, b = contributions[key]
                lo = (relation.offset_m - relation.tolerance_m - (high_sum - b)) / factor
                hi = (relation.offset_m + relation.tolerance_m - (low_sum - a)) / factor
                changed |= tighten(key, min(lo, hi), max(lo, hi), involved)
        for key in bounds:
            part, axis = key
            whole = (None, axis)
            if part is not None and whole in bounds:
                changed |= tighten(key, 0, bounds[whole][1], reasons[whole])
                changed |= tighten(whole, bounds[key][0], MAX_PART_LENGTH_M, reasons[key])
        if not changed:
            break
