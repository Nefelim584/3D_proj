"""Small deterministic optimizer for low-dimensional parametric families."""

from __future__ import annotations

from collections.abc import Callable, Mapping


def optimize_parameters(
    initial: Mapping[str, float],
    bounds: Mapping[str, tuple[float, float]],
    objective: Callable[[dict[str, float]], float],
    *,
    steps: int = 2,
) -> tuple[dict[str, float], float]:
    """Run bounded coordinate search, maximizing an objective such as silhouette IoU."""
    candidate = {
        name: max(bounds[name][0], min(bounds[name][1], float(value)))
        for name, value in initial.items()
        if name in bounds
    }
    best_score = float(objective(candidate))
    for _ in range(max(0, steps)):
        improved = False
        for name, value in list(candidate.items()):
            low, high = bounds[name]
            probes = [
                low + (high - low) * index / 20.0
                for index in range(21)
            ]
            local_best = (best_score, value)
            for probe in probes:
                trial = dict(candidate)
                trial[name] = probe
                score = float(objective(trial))
                if score > local_best[0]:
                    local_best = (score, probe)
            if local_best[1] != value:
                candidate[name] = local_best[1]
                best_score = local_best[0]
                improved = True
        if not improved:
            break
    return candidate, round(best_score, 6)
