"""Geometry limits resolved from the active quality profile.

The names remain for existing callers. A resolved profile may only lower the
executor ceilings; ``preview`` keeps the historical values byte-for-byte.
"""

from collections.abc import Mapping, Sequence

from .assembly import InstanceSpec
from .quality_profile import PROFILE_VERSION, QualityProfile, RecipeCaps, active_profile

# The direct-mesh reply is a control cell at its historical size. It never
# scales with the assembly allowance: a bigger total must not let one JSON
# reply publish dense geometry. Dense meshes belong to the executor.
DIRECT_LIMIT = (128, 252)

# With no active profile the remaining names are the historical preview limits.
# Inside ``use_profile`` every consumer below resolves the enforced caps instead.
_PROFILE = active_profile()
PROCEDURAL_LIMIT = (_PROFILE.recipe.procedural.vertices, _PROFILE.recipe.procedural.triangles)
RING_SEGMENTS = _PROFILE.recipe.segments
MAX_REVOLVE_PROFILE_POINTS = _PROFILE.recipe.max_curve_points
REVOLVE_LIMIT = (_PROFILE.recipe.revolve.vertices, _PROFILE.recipe.revolve.triangles)
MAX_OPERATIONS = _PROFILE.recipe.max_operations
MAX_ASSEMBLY_TRIANGLES = _PROFILE.assembly.triangles

__all__ = [
    "DIRECT_LIMIT", "MAX_ASSEMBLY_TRIANGLES", "MAX_OPERATIONS", "PROCEDURAL_LIMIT", "PROFILE_VERSION",
    "REVOLVE_LIMIT", "RING_SEGMENTS", "check_triangle_budget", "procedural_limit", "recipe_caps",
    "resolve_limits", "revolve_profile_limit",
]


def resolve_limits(profile: QualityProfile | None = None) -> tuple[RecipeCaps, int]:
    """Recipe caps and assembly triangle ceiling enforced for this call."""
    active = profile or active_profile()
    return active.recipe, active.assembly.triangles


def recipe_caps() -> RecipeCaps:
    return active_profile().recipe


def procedural_limit(operation: object, caps: RecipeCaps | None = None) -> tuple[int, int]:
    limits = caps or recipe_caps()
    return (limits.revolve.vertices, limits.revolve.triangles) if operation == "revolve" else (
        limits.procedural.vertices, limits.procedural.triangles
    )


def revolve_profile_limit(segments: int, caps: RecipeCaps | None = None) -> int:
    """How many profile points fit the revolve budget at this ring count."""
    limits = caps or recipe_caps()
    vertices, triangles = limits.revolve.vertices, limits.revolve.triangles
    return min(limits.max_curve_points, (vertices - 2) // segments, triangles // (2 * segments))


def check_triangle_budget(
    counts: Mapping[str, int], instances: Sequence[InstanceSpec], limit: int | None = None,
) -> int:
    ceiling = limit if limit is not None else active_profile().assembly.triangles
    total = sum(counts.get(instance.part, 0) for instance in instances)
    if total > ceiling:
        raise ValueError(f"assembled object needs {total} triangles; limit is {ceiling} including instances")
    return total
