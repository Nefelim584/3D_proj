"""Explicit metric-scale metadata and evidence resolution."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class ScaleSource(StrEnum):
    """Evidence source for the conversion from normalized units to meters."""

    PROPORTION_ONLY = "proportion_only"
    USER_PROVIDED = "user_provided"
    EXIF_ESTIMATE = "exif_estimate"
    CATEGORY_PRIOR = "category_prior"
    FAMILY_PARAMETERS = "family_parameters"


class ScaleSpec(BaseModel):
    """Scale metadata; absent metric evidence is represented explicitly."""

    model_config = ConfigDict(allow_inf_nan=False)

    source: ScaleSource = ScaleSource.PROPORTION_ONLY
    meters_per_unit: float | None = Field(default=None, gt=0.0)
    reference_axis: str | None = None
    evidence: str | None = None


CATEGORY_HEIGHT_PRIORS_M: dict[str, float] = {
    "table": 0.75,
    "desk": 0.75,
    "chair": 0.9,
    "stool": 0.7,
    "shelf": 1.8,
    "bookcase": 1.8,
    "cabinet": 1.0,
    "wall": 2.5,
    "door": 2.0,
    "stairs": 2.7,
}


def _axis_value(
    width: float,
    depth: float,
    height: float,
    axis: str,
) -> float:
    values = {"width": width, "depth": depth, "height": height}
    if axis not in values:
        raise ValueError(f"reference_axis must be width, depth, or height; got {axis!r}")
    return values[axis]


def resolve_scale(
    category: str,
    *,
    width: float,
    depth: float,
    height: float,
    reference_dimension_m: float | None = None,
    reference_axis: str = "height",
    focal_length_mm: float | None = None,
    subject_distance_m: float | None = None,
    sensor_width_mm: float = 36.0,
) -> ScaleSpec:
    """Resolve metric scale from strongest available evidence."""
    if reference_dimension_m is not None:
        normalized_reference = _axis_value(width, depth, height, reference_axis)
        if reference_dimension_m <= 0 or normalized_reference <= 0:
            raise ValueError("reference dimension and normalized axis must be positive")
        return ScaleSpec(
            source=ScaleSource.USER_PROVIDED,
            meters_per_unit=reference_dimension_m / normalized_reference,
            reference_axis=reference_axis,
            evidence=f"user supplied {reference_dimension_m:g}m {reference_axis}",
        )

    if focal_length_mm is not None and subject_distance_m is not None:
        if focal_length_mm <= 0 or subject_distance_m <= 0 or sensor_width_mm <= 0:
            raise ValueError("EXIF focal length, distance, and sensor width must be positive")
        projected_width_m = subject_distance_m * sensor_width_mm / focal_length_mm
        normalized_reference = max(width, depth, height)
        return ScaleSpec(
            source=ScaleSource.EXIF_ESTIMATE,
            meters_per_unit=projected_width_m / normalized_reference,
            reference_axis="max_dimension",
            evidence=(
                f"EXIF estimate: focal_length={focal_length_mm:g}mm, "
                f"subject_distance={subject_distance_m:g}m"
            ),
        )

    category_lower = category.lower()
    for key, height_prior in CATEGORY_HEIGHT_PRIORS_M.items():
        if key in category_lower:
            return ScaleSpec(
                source=ScaleSource.CATEGORY_PRIOR,
                meters_per_unit=height_prior / height,
                reference_axis="height",
                evidence=f"category prior: {key} height approximately {height_prior:g}m",
            )

    return ScaleSpec(
        source=ScaleSource.PROPORTION_ONLY,
        evidence="No metric reference was provided or inferred.",
    )
