"""Bounded metric triangle exchange for constructive solid geometry."""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .assembly_budget import PROCEDURAL_LIMIT, REVOLVE_LIMIT
from .assembly_limits import MAX_PART_LENGTH_M
from .geometry import Vec3
from .mesh_spec import Face, _signed_volume, fit_solid_to_unit_box, validate_solid_mesh
from .path3d import sub
from .recipe_types import RecipeModel

RESULT_BYTES = 192 * 1024
MAX_TOOLS = 16
Operator = Literal["union", "difference", "intersection"]
Components = Literal["single", "largest"]
Index = Annotated[int, Field(ge=0, lt=REVOLVE_LIMIT[0])]
Vertex = Annotated[list[float], Field(min_length=3, max_length=3)]
Triangle = Annotated[list[Index], Field(min_length=3, max_length=3)]


def checked_volume(vertices: list[Vec3], faces: list[Face]) -> float:
    """Only a validation copy is unitized. Never silently repair an operand's winding."""
    if any(abs(x) > MAX_PART_LENGTH_M for v in vertices for x in v):
        raise ValueError("boolean coordinates exceed the metric range")
    limits = {"max_vertices": REVOLVE_LIMIT[0], "max_triangles": REVOLVE_LIMIT[1]}
    points, triangles = fit_solid_to_unit_box(vertices, faces, **limits)
    _, oriented = validate_solid_mesh(points, triangles, **limits)
    if oriented != triangles:
        raise ValueError("boolean operand needs consistent outward orientation")
    spans = [max(axis) - min(axis) for axis in zip(*vertices)]
    if min(spans) < 1e-9 or max(spans) > MAX_PART_LENGTH_M or min(spans) < max(spans) * 1e-9:
        raise ValueError("boolean mesh scale is outside the supported metric range")
    origin = vertices[0]
    volume = _signed_volume(tuple(sub(p, origin) for p in vertices), triangles)
    if not math.isfinite(volume) or volume <= 0:
        raise ValueError("non-positive boolean volume")
    return volume


class Solid(RecipeModel):
    vertices: list[Vertex] = Field(min_length=4, max_length=REVOLVE_LIMIT[0])
    faces: list[Triangle] = Field(min_length=4, max_length=REVOLVE_LIMIT[1])

    def unpack(self) -> tuple[list[Vec3], list[Face]]:
        return [(x, y, z) for x, y, z in self.vertices], [(a, b, c) for a, b, c in self.faces]


class Request(RecipeModel):
    version: Literal[1]
    kind: Literal["boolean"]
    op: Operator
    components: Components
    body: Solid
    tools: list[Solid] = Field(min_length=1, max_length=MAX_TOOLS)
    max_vertices: int = Field(ge=4, le=PROCEDURAL_LIMIT[0])
    max_triangles: int = Field(ge=4, le=PROCEDURAL_LIMIT[1])

    @model_validator(mode="after")
    def _budget(self) -> Request:
        if self.op != "difference" and len(self.tools) != 1:
            raise ValueError("only difference accepts a series")
        if (sum(len(t.faces) for t in self.tools) > REVOLVE_LIMIT[1]
                or sum(len(t.vertices) for t in self.tools) > REVOLVE_LIMIT[0]):
            raise ValueError("boolean tool budget exceeded")
        return self


class Reply(RecipeModel):
    version: Literal[1]
    limits: dict[str, bool] = Field(max_length=4)
    mesh: Solid | None
    origins: list[Annotated[int, Field(ge=0, lt=2 * REVOLVE_LIMIT[1])]] = Field(max_length=PROCEDURAL_LIMIT[1])
    volumes: list[Annotated[float, Field(gt=0)]] = Field(max_length=PROCEDURAL_LIMIT[1] // 4)
    overlap_m3: list[Annotated[float, Field(ge=0)]] = Field(min_length=1, max_length=MAX_TOOLS)
    contact: Literal["separate", "touch", "coplanar", "overlap"]


class Failure(RecipeModel):
    version: Literal[1]
    error: str = Field(min_length=1, max_length=400)
