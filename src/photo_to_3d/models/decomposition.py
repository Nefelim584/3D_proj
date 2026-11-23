"""Data models representing structural decomposition of an object into 3D primitives."""

import re
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from photo_to_3d.models.common import PrimitiveShape
from photo_to_3d.models.scale import ScaleSpec

HEX_COLOR_REGEX = re.compile(r"^#?([0-9a-fA-F]{6})$")


class ColorSpec(BaseModel):
    """PBR material color specification."""
    model_config = ConfigDict(validate_assignment=True, allow_inf_nan=False)

    hex_color: str = "#808080"
    roughness: float = Field(default=0.5, ge=0.0, le=1.0)
    metallic: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("hex_color")
    @classmethod
    def validate_hex_color(cls, value: str) -> str:
        match = HEX_COLOR_REGEX.match(value.strip())
        if not match:
            raise ValueError(f"Invalid HEX color '{value}'. Must be 6 hex characters (e.g., '#RRGGBB').")
        hex_digits = match.group(1).upper()
        return f"#{hex_digits}"


class ComponentSpec(BaseModel):
    """Specification of an individual geometric component of the 3D object."""
    model_config = ConfigDict(validate_assignment=True, allow_inf_nan=False)

    name: str = Field(min_length=1, pattern=r"^[a-z0-9_]+$")
    shape: PrimitiveShape = PrimitiveShape.BOX
    dimensions: tuple[float, float, float] = Field(
        description=(
            "Normalized proportions: (width/X, depth/Y, height/Z); "
            "multiply by scale.meters_per_unit for meters."
        )
    )
    position: tuple[float, float, float] = Field(
        default=(0.0, 0.0, 0.0),
        description=(
            "World-absolute normalized center coordinate: (X, Y, Z). "
            "Parent-relative coordinates are not supported."
        )
    )
    rotation: tuple[float, float, float] = Field(
        default=(0.0, 0.0, 0.0),
        description="Euler rotation in degrees: (RX, RY, RZ)"
    )
    color: ColorSpec = Field(default_factory=ColorSpec)
    bevel_radius: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional bevel radius in normalized units."
    )
    parent: str | None = Field(
        default=None,
        description="Optional parent component name for hierarchical transformations.",
        pattern=r"^[a-z0-9_]+$",
    )

    @field_validator("dimensions")
    @classmethod
    def validate_positive_dimensions(
        cls, value: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        if len(value) != 3 or any(dim <= 0 for dim in value):
            raise ValueError("All three dimensions must be strictly positive floats.")
        return value


class BoundingBox(BaseModel):
    """Overall object bounds in normalized proportions (width/X, depth/Y, height/Z)."""

    model_config = ConfigDict(allow_inf_nan=False)

    width: float = Field(gt=0.0)
    depth: float = Field(gt=0.0)
    height: float = Field(gt=0.0)

    @property
    def dimensions(self) -> tuple[float, float, float]:
        return (self.width, self.depth, self.height)


class ParametricFamily(BaseModel):
    """Typed family selection and parameters produced by the family analyzer."""

    model_config = ConfigDict(allow_inf_nan=False)

    type: str = Field(min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    repaired: bool = False


class ObjectDecomposition(BaseModel):
    """Structured breakdown of an analyzed physical object."""

    category: str = Field(min_length=1, description="Semantic category (e.g., 'furniture/table')")
    description: str = Field(min_length=1, description="Concise geometric summary")
    bounding_box: BoundingBox
    components: list[ComponentSpec] = Field(min_length=1)
    estimated_symmetry: str | None = Field(
        default=None,
        description="Estimated axis of symmetry, e.g., 'radial_4', 'mirror_x', or None"
    )
    notes: list[str] = Field(default_factory=list)
    family: Optional["ParametricFamily"] = Field(
        default=None,
        description="Typed parametric family used to generate components; None means generic fallback.",
    )
    scale: ScaleSpec = Field(
        default_factory=ScaleSpec,
        description="Explicit conversion metadata from normalized proportions to meters.",
    )

    @model_validator(mode="after")
    def validate_component_identity(self) -> "ObjectDecomposition":
        names = [component.name for component in self.components]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"Duplicate component names: {', '.join(duplicates)}")
        name_set = set(names)
        missing = sorted({
            component.parent
            for component in self.components
            if component.parent and component.parent not in name_set
        })
        if missing:
            raise ValueError("Unknown component parent(s): " + ", ".join(missing))

        by_name = {component.name: component for component in self.components}
        acyclic: set[str] = set()
        for component in self.components:
            chain: list[str] = []
            seen: set[str] = set()
            cursor: str | None = component.name
            while cursor is not None and cursor not in acyclic:
                if cursor in seen:
                    loop = chain[chain.index(cursor):] + [cursor]
                    raise ValueError("Cyclic component parent chain: " + " -> ".join(loop))
                seen.add(cursor)
                chain.append(cursor)
                cursor = by_name[cursor].parent
            acyclic.update(seen)
        return self
