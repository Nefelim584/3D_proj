"""Geometry limits shared by generation, composition and offline export."""

from collections.abc import Mapping, Sequence

from .assembly import InstanceSpec

DIRECT_LIMIT = (128, 252)  # Vertices, triangles in a model-authored mesh.
PROCEDURAL_LIMIT = (512, 1020)  # Tessellated locally from compact instructions.
MAX_ASSEMBLY_TRIANGLES = 8192  # Includes every placed instance, not just distinct designs.


def check_triangle_budget(counts: Mapping[str, int], instances: Sequence[InstanceSpec]) -> int:
    total = sum(counts.get(instance.part, 0) for instance in instances)
    if total > MAX_ASSEMBLY_TRIANGLES:
        raise ValueError(
            f"assembled object needs {total} triangles; limit is {MAX_ASSEMBLY_TRIANGLES} including instances"
        )
    return total
