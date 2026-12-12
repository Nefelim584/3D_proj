"""Volumetric collision checks for composed assembly parts.

Each design mesh is authored in its own frame: its vertices span the planned
part box, so a design-local point is ``vertex - size / 2``. An instance is
placed with an affine rigid transform, ``matrix @ local + center``, where
``center`` is the planned box center.

Bounding boxes reject most instance pairs cheaply. Candidate pairs are then
intersected as closed solids by Manifold3D, because only the actual enclosed
volume proves a collision: touching faces, edges or points produce an empty
intersection, while containment, coincident copies, rotated overlaps and
concave overlaps produce a positive volume.

Meshes are converted with :class:`manifold3d.Mesh64` for full precision. Solid
construction is lazy: bounds only need the transformed vertices, and kernel
work is reserved for the candidate pairs that survive broad phase.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import manifold3d
import numpy as np

__all__ = [
    "Mat3",
    "MeshCollisionError",
    "MeshPose",
    "Vec3",
    "mesh_bounds_and_overlaps",
]

Vec3 = tuple[float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]

# A real overlap must enclose a volume larger than kernel noise. The threshold
# is relative to the smaller design so the check means the same for a millimeter
# part and for a meter-sized one; an absolute floor would let a coincident pair
# of two tiny solids pass as mere contact.
_CONTACT_VOLUME_FRACTION = 1e-9


class MeshCollisionError(ValueError):
    """Assembly meshes cannot be compared, or two of them interpenetrate."""


class MeshInterpenetration(MeshCollisionError):
    def __init__(self, first: str, second: str, volume: float, bounds: Mapping[str, tuple[Vec3, Vec3]]) -> None:
        self.instances = (first, second)
        self.bounds = {first: bounds[first], second: bounds[second]}
        super().__init__(
            f"instances {first!r} and {second!r} interpenetrate: their meshes "
            f"overlap by {volume:.6g} m^3; parts may touch but not overlap"
        )


@dataclass(frozen=True, slots=True)
class MeshPose:
    """An instance's design and its world placement.

    ``center`` is the planned part box center and ``matrix`` the instance's
    orthonormal 3x3 rotation, so ``matrix @ (vertex - size / 2) + center``
    yields the world vertex.
    """

    part: str
    center: Vec3
    matrix: Mat3


@dataclass(frozen=True, slots=True)
class _Design:
    """A design mesh recentered on its planned box, shared by all instances."""

    vertices: np.ndarray
    faces: np.ndarray


def mesh_bounds_and_overlaps(
    sizes: Mapping[str, Vec3],
    geometries: Mapping[str, Mapping[str, Any]],
    poses: Mapping[str, MeshPose],
) -> tuple[Vec3, Vec3]:
    """Return world mesh bounds, rejecting interpenetrating instance solids.

    ``sizes`` holds each design's planned box size in meters and ``geometries``
    the generated mesh for every design ID. Every pose is transformed into
    world space; bounding boxes select candidates, and only a verified positive
    Boolean intersection is reported as a collision.
    """
    if not poses:
        raise MeshCollisionError("assembly has no placed instances")

    designs: dict[str, _Design] = {}
    affines: dict[str, np.ndarray] = {}
    bounds: dict[str, tuple[Vec3, Vec3]] = {}
    for instance_id, pose in poses.items():
        design = designs.get(pose.part)
        if design is None:
            design = _design(pose.part, sizes, geometries)
            designs[pose.part] = design
        matrix = np.asarray(pose.matrix)
        affines[instance_id] = np.column_stack((matrix, np.asarray(pose.center)))
        world = design.vertices @ matrix.T + np.asarray(pose.center)
        bounds[instance_id] = (
            (float(world[:, 0].min()), float(world[:, 1].min()), float(world[:, 2].min())),
            (float(world[:, 0].max()), float(world[:, 1].max()), float(world[:, 2].max())),
        )

    _check_overlaps(poses, designs, affines, bounds)

    lows = [box[0] for box in bounds.values()]
    highs = [box[1] for box in bounds.values()]
    return (
        (min(point[0] for point in lows), min(point[1] for point in lows), min(point[2] for point in lows)),
        (max(point[0] for point in highs), max(point[1] for point in highs), max(point[2] for point in highs)),
    )


def _design(
    part: str, sizes: Mapping[str, Vec3], geometries: Mapping[str, Mapping[str, Any]],
) -> _Design:
    size = sizes.get(part)
    if size is None:
        raise MeshCollisionError(f"part {part!r} has no planned size")
    geometry = geometries.get(part)
    if geometry is None:
        raise MeshCollisionError(f"part {part!r} has no geometry")
    return _Design(
        np.asarray(geometry["vertices_m"], dtype=np.float64) - np.asarray(size) / 2.0,
        np.asarray(geometry["faces"], dtype=np.uint64),
    )


def _check_overlaps(
    poses: Mapping[str, MeshPose],
    designs: Mapping[str, _Design],
    affines: Mapping[str, np.ndarray],
    bounds: Mapping[str, tuple[Vec3, Vec3]],
) -> None:
    solids: dict[str, manifold3d.Manifold] = {}
    volumes: dict[str, float] = {}
    instance_solids: dict[str, manifold3d.Manifold] = {}

    def design_solid(part: str) -> manifold3d.Manifold:
        cached = solids.get(part)
        if cached is not None:
            return cached
        design = designs[part]
        try:
            solid = manifold3d.Manifold(manifold3d.Mesh64(design.vertices, design.faces))
            volume = solid.volume()
        except manifold3d.ManifoldError as exc:
            raise MeshCollisionError(
                f"geometry for part {part!r} is not a closed, oriented solid: {exc}"
            ) from exc
        if not math.isfinite(volume) or volume <= 0.0:
            raise MeshCollisionError(
                f"geometry for part {part!r} must be an outward-oriented solid with positive volume"
            )
        solids[part] = solid
        volumes[part] = volume
        return solid

    def instance_solid(instance_id: str) -> manifold3d.Manifold:
        cached = instance_solids.get(instance_id)
        if cached is not None:
            return cached
        try:
            solid = design_solid(poses[instance_id].part).transform(affines[instance_id])
        except manifold3d.ManifoldError as exc:
            raise MeshCollisionError(
                f"cannot place the mesh for instance {instance_id!r}: {exc}"
            ) from exc
        instance_solids[instance_id] = solid
        return solid

    instance_ids = list(poses)
    for first_index, first in enumerate(instance_ids):
        for second in instance_ids[first_index + 1:]:
            if not _boxes_overlap(bounds[first], bounds[second]):
                continue
            try:
                intersection = instance_solid(first) ^ instance_solid(second)
                if intersection.is_empty():
                    continue
                volume = intersection.volume()
            except manifold3d.ManifoldError as exc:
                raise MeshCollisionError(
                    f"cannot test instances {first!r} and {second!r} for interpenetration: {exc}"
                ) from exc
            if not math.isfinite(volume):
                raise MeshCollisionError(
                    f"intersection of instances {first!r} and {second!r} is not finite"
                )
            limit = _CONTACT_VOLUME_FRACTION * min(volumes[poses[first].part], volumes[poses[second].part])
            if volume > limit:
                raise MeshInterpenetration(first, second, volume, bounds)


def _boxes_overlap(first: tuple[Vec3, Vec3], second: tuple[Vec3, Vec3]) -> bool:
    """True when the boxes share positive volume on every axis."""
    return all(
        min(first[1][axis], second[1][axis]) - max(first[0][axis], second[0][axis]) > 0.0
        for axis in range(3)
    )
