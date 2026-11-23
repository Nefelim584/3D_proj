"""Vision Analyzer Agent deconstructing photographs into structured 3D decompositions."""

from pathlib import Path
import re
from typing import Any, Optional

from photo_to_3d.agents.analyzer_prompts import (
    DecompositionGranularity,
    build_analyzer_prompt,
    build_family_classifier_prompt,
    build_family_parameters_prompt,
)
from photo_to_3d.gateway.base import BaseModelProvider
from photo_to_3d.gateway.json_extractor import JSONExtractor
from photo_to_3d.gateway.protocol import ChatMessage, ModelRequest
from photo_to_3d.models.common import PrimitiveShape
from photo_to_3d.models.decomposition import (
    BoundingBox,
    ColorSpec,
    ComponentSpec,
    ObjectDecomposition,
)
from photo_to_3d.models.families import (
    classify_family,
    decomposition_from_family,
    supported_families,
)
from photo_to_3d.models.scale import resolve_scale


class VisionAnalyzerAgent:
    """Agent executing spatial reasoning and constructive decomposition from image sets."""

    def __init__(
        self,
        provider: BaseModelProvider,
        vision_model: str = "qwen2-vl:7b",
        granularity: DecompositionGranularity = DecompositionGranularity.MACRO,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.provider = provider
        self.vision_model = vision_model
        self.granularity = granularity
        self.timeout_seconds = timeout_seconds

    @classmethod
    def normalize_to_unit_scale(cls, raw_data: dict[str, Any]) -> dict[str, Any]:
        """Normalizes bounding box and components into unit proportions."""
        bbox_data = raw_data.get("bounding_box", {})
        w = float(bbox_data.get("width", 1.0))
        d = float(bbox_data.get("depth", 1.0))
        h = float(bbox_data.get("height", 1.0))

        max_dim = max(w, d, h)
        if max_dim <= 0.0:
            max_dim = 1.0

        scale_factor = 1.0 / max_dim

        raw_data["bounding_box"] = {
            "width": round(w * scale_factor, 4),
            "depth": round(d * scale_factor, 4),
            "height": round(h * scale_factor, 4),
        }

        components = raw_data.get("components", [])
        for comp in components:
            # Scale dimensions
            dims = comp.get("dimensions", [0.1, 0.1, 0.1])
            comp["dimensions"] = [round(float(v) * scale_factor, 4) for v in dims]

            # Scale positions
            pos = comp.get("position", [0.0, 0.0, 0.0])
            comp["position"] = [round(float(v) * scale_factor, 4) for v in pos]

            # Scale bevel radius if present
            if comp.get("bevel_radius") is not None:
                comp["bevel_radius"] = round(float(comp["bevel_radius"]) * scale_factor, 4)

        return raw_data

    @classmethod
    def sanitize_components(cls, raw_components: list[dict[str, Any]]) -> list[ComponentSpec]:
        """Validates component names, resolves duplicates, and enforces primitive shape types."""
        sanitized: list[ComponentSpec] = []
        seen_names: set[str] = set()
        name_map: dict[str, str] = {}

        for idx, item in enumerate(raw_components):
            raw_name = str(item.get("name", f"part_{idx + 1}")).strip().lower()
            clean_name = re.sub(r"[^a-z0-9]+", "_", raw_name).strip("_")
            if not clean_name:
                clean_name = f"part_{idx + 1}"

            # Ensure unique name
            unique_name = clean_name
            counter = 1
            while unique_name in seen_names:
                unique_name = f"{clean_name}_{counter}"
                counter += 1
            seen_names.add(unique_name)
            name_map[raw_name] = unique_name
            name_map[clean_name] = unique_name

            # Validate shape
            shape_val = str(item.get("shape", "box")).lower().strip()
            try:
                shape_enum = PrimitiveShape(shape_val)
            except ValueError:
                shape_enum = PrimitiveShape.BOX

            # Validate dimensions (strictly positive)
            dims = item.get("dimensions", [0.1, 0.1, 0.1])
            if len(dims) != 3 or any(d <= 0 for d in dims):
                dims = [max(0.01, float(d)) for d in (dims + [0.1, 0.1, 0.1])[:3]]

            # Validate position
            pos = item.get("position", [0.0, 0.0, 0.0])
            if len(pos) != 3:
                pos = (pos + [0.0, 0.0, 0.0])[:3]

            # Validate rotation
            rot = item.get("rotation", [0.0, 0.0, 0.0])
            if len(rot) != 3:
                rot = (rot + [0.0, 0.0, 0.0])[:3]

            # Validate color
            raw_color = item.get("color", {})
            if isinstance(raw_color, str):
                color_spec = ColorSpec(hex_color=raw_color)
            elif isinstance(raw_color, dict):
                color_spec = ColorSpec(
                    hex_color=raw_color.get("hex_color", "#808080"),
                    roughness=float(raw_color.get("roughness", 0.5)),
                    metallic=float(raw_color.get("metallic", 0.0)),
                )
            else:
                color_spec = ColorSpec()

            raw_parent = item.get("parent")
            if raw_parent is not None:
                raw_parent_clean = str(raw_parent).strip().lower()
                parent_name = name_map.get(raw_parent_clean)
                if parent_name is None:
                    parent_name = re.sub(r"[^a-z0-9]+", "_", raw_parent_clean).strip("_")
                    if parent_name not in seen_names:
                        parent_name = None
            else:
                parent_name = None

            sanitized.append(
                ComponentSpec(
                    name=unique_name,
                    shape=shape_enum,
                    dimensions=(float(dims[0]), float(dims[1]), float(dims[2])),
                    position=(float(pos[0]), float(pos[1]), float(pos[2])),
                    rotation=(float(rot[0]), float(rot[1]), float(rot[2])),
                    color=color_spec,
                    bevel_radius=item.get("bevel_radius"),
                    parent=parent_name,
                )
            )

        return sanitized

    async def analyze(
        self,
        contact_sheet_path: Path,
        primary_image_path: Optional[Path] = None,
        object_hint: Optional[str] = None,
        reference_dimension_m: Optional[float] = None,
        reference_axis: str = "height",
        focal_length_mm: Optional[float] = None,
        subject_distance_m: Optional[float] = None,
    ) -> ObjectDecomposition:
        """Deconstructs the object into structured parametric 3D components."""
        # Image input payload: Contact sheet + primary frontal photo (Option C)
        images = [contact_sheet_path]
        if primary_image_path and primary_image_path.is_file():
            images.append(primary_image_path)

        classification_request = ModelRequest(
            messages=[
                ChatMessage(
                    role="user",
                    content=build_family_classifier_prompt(object_hint or ""),
                    images=images,
                )
            ],
            model=self.vision_model,
            temperature=0.0,
            json_mode=True,
            timeout_seconds=self.timeout_seconds,
        )
        classification_response = await self.provider.generate(classification_request)
        classification = JSONExtractor.extract(classification_response.content)
        if isinstance(classification, list):
            classification = classification[0] if classification else {}

        family = None
        if isinstance(classification, dict) and "family" in classification:
            family = classification.get("family")
            if family not in supported_families():
                family = None

        # Preserve compatibility with legacy providers that return the old full
        # decomposition in the first response instead of the two-call contract.
        if family:
            parameter_request = ModelRequest(
                messages=[
                    ChatMessage(
                        role="user",
                        content=build_family_parameters_prompt(family, object_hint or ""),
                        images=images,
                    )
                ],
                model=self.vision_model,
                temperature=0.2,
                json_mode=True,
                timeout_seconds=self.timeout_seconds,
            )
            parameter_response = await self.provider.generate(parameter_request)
            parameters = JSONExtractor.extract(parameter_response.content)
            if isinstance(parameters, list):
                parameters = parameters[0] if parameters else {}
            if isinstance(parameters, dict):
                return decomposition_from_family(
                    family=family,
                    parameters=parameters,
                    confidence=float(classification.get("confidence", 1.0)),
                    reference_dimension_m=reference_dimension_m,
                    reference_axis=reference_axis,
                    focal_length_mm=focal_length_mm,
                    subject_distance_m=subject_distance_m,
                )

        prompt = build_analyzer_prompt(
            granularity=self.granularity,
            user_hint=object_hint or "",
        )
        legacy_request = ModelRequest(
            messages=[ChatMessage(role="user", content=prompt, images=images)],
            model=self.vision_model,
            temperature=0.2,
            json_mode=True,
            timeout_seconds=self.timeout_seconds,
        )
        legacy_response = (
            classification_response
            if isinstance(classification, dict) and "components" in classification
            else await self.provider.generate(legacy_request)
        )
        raw_data = JSONExtractor.extract(legacy_response.content)
        if isinstance(raw_data, list):
            raw_data = raw_data[0] if raw_data else {}

        # 1. Normalize all measurements to unit proportions; metric scale is
        # resolved separately from explicit evidence or a labelled prior.
        scaled_data = self.normalize_to_unit_scale(raw_data)

        # 2. Sanitize and validate components
        raw_components = scaled_data.get("components", [])
        if not raw_components:
            # Fallback single box if model returned empty components
            raw_components = [{
                "name": "body",
                "shape": "box",
                "dimensions": [1.0, 1.0, 1.0],
                "position": [0.0, 0.0, 0.5],
            }]

        components = self.sanitize_components(raw_components)

        bbox_data = scaled_data["bounding_box"]
        bounding_box = BoundingBox(
            width=bbox_data["width"],
            depth=bbox_data["depth"],
            height=bbox_data["height"],
        )
        scale = resolve_scale(
            str(scaled_data.get("category", "unclassified/prop")),
            width=bounding_box.width,
            depth=bounding_box.depth,
            height=bounding_box.height,
            reference_dimension_m=reference_dimension_m,
            reference_axis=reference_axis,
            focal_length_mm=focal_length_mm,
            subject_distance_m=subject_distance_m,
        )

        return ObjectDecomposition(
            category=str(scaled_data.get("category", "unclassified/prop")),
            description=str(scaled_data.get("description", "Procedural 3D model")),
            bounding_box=bounding_box,
            components=components,
            estimated_symmetry=scaled_data.get("estimated_symmetry"),
            notes=list(scaled_data.get("notes", [])),
            scale=scale,
        )
