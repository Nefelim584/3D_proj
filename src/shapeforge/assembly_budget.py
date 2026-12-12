"""Geometry limits shared by generation, composition and offline export."""

from collections.abc import Mapping, Sequence

from .assembly import InstanceSpec
from .assembly_limits import MAX_ASSEMBLY_TRIANGLES

DIRECT_LIMIT = (128, 252)  # Vertices, triangles in a model-authored mesh.
PROCEDURAL_LIMIT = (512, 1020)  # Tessellated locally from compact instructions.
RING_SEGMENTS = (8, 12, 16, 24, 32, 48, 64)
MAX_REVOLVE_PROFILE_POINTS = 128
_MIN_REVOLVE_RING_VERTICES = MAX_REVOLVE_PROFILE_POINTS * RING_SEGMENTS[0]
REVOLVE_LIMIT = (_MIN_REVOLVE_RING_VERTICES + 2, 2 * _MIN_REVOLVE_RING_VERTICES)


def procedural_limit(operation: object) -> tuple[int, int]:
    return REVOLVE_LIMIT if operation == "revolve" else PROCEDURAL_LIMIT


def revolve_profile_limit(segments: int) -> int:
    """How many profile points fit the revolve budget at this ring count."""
    vertices, triangles = REVOLVE_LIMIT
    return min(MAX_REVOLVE_PROFILE_POINTS, (vertices - 2) // segments, triangles // (2 * segments))


def check_triangle_budget(counts: Mapping[str, int], instances: Sequence[InstanceSpec]) -> int:
    total = sum(counts.get(instance.part, 0) for instance in instances)
    if total > MAX_ASSEMBLY_TRIANGLES:
        raise ValueError(
            f"assembled object needs {total} triangles; limit is {MAX_ASSEMBLY_TRIANGLES} including instances"
        )
    return total
