"""Pydantic data models and schemas for the Photo-to-3D pipeline."""

import importlib as _importlib
from typing import TYPE_CHECKING

from photo_to_3d.models.common import (
    BackgroundStyle,
    CameraProjection,
    PipelineStatus,
    PrimitiveShape,
    RenderEngine,
    ViewType,
)
from photo_to_3d.models.scale import ScaleSource, ScaleSpec

if TYPE_CHECKING:
    from photo_to_3d.models.decomposition import (
        BoundingBox,
        ColorSpec,
        ComponentSpec,
        ObjectDecomposition,
        ParametricFamily,
    )
    from photo_to_3d.models.input import (
        ImageInput,
        PipelineInput,
        RenderSettings,
    )
    from photo_to_3d.models.output import (
        PipelineOutput,
        RenderArtifact,
    )

__all__ = [
    "PrimitiveShape",
    "RenderEngine",
    "CameraProjection",
    "BackgroundStyle",
    "ViewType",
    "PipelineStatus",
    "ScaleSource",
    "ScaleSpec",
    "ImageInput",
    "RenderSettings",
    "PipelineInput",
    "ColorSpec",
    "ComponentSpec",
    "BoundingBox",
    "ObjectDecomposition",
    "ParametricFamily",
    "RenderArtifact",
    "PipelineOutput",
]

_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    "BoundingBox": ("photo_to_3d.models.decomposition", "BoundingBox"),
    "ColorSpec": ("photo_to_3d.models.decomposition", "ColorSpec"),
    "ComponentSpec": ("photo_to_3d.models.decomposition", "ComponentSpec"),
    "ObjectDecomposition": ("photo_to_3d.models.decomposition", "ObjectDecomposition"),
    "ParametricFamily": ("photo_to_3d.models.decomposition", "ParametricFamily"),
    "ImageInput": ("photo_to_3d.models.input", "ImageInput"),
    "PipelineInput": ("photo_to_3d.models.input", "PipelineInput"),
    "RenderSettings": ("photo_to_3d.models.input", "RenderSettings"),
    "PipelineOutput": ("photo_to_3d.models.output", "PipelineOutput"),
    "RenderArtifact": ("photo_to_3d.models.output", "RenderArtifact"),
}


def __getattr__(name: str):
    if name in _LAZY_IMPORTS:
        module_path, attr = _LAZY_IMPORTS[name]
        mod = _importlib.import_module(module_path)
        value = getattr(mod, attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
