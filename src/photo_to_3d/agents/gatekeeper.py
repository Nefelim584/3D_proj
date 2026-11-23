"""Two-stage Gatekeeper Agent for pre-generation screening and viewpoint assessment."""

from collections.abc import Sequence
from pathlib import Path

from photo_to_3d.agents.gatekeeper_prompts import (
    STAGE1_SUITABILITY_PROMPT,
    STAGE2_VIEWPOINTS_PROMPT,
)
from photo_to_3d.agents.gatekeeper_protocol import (
    GatekeeperAssessment,
    GatekeeperErrorCode,
    ObjectSuitabilityResult,
    ViewpointSufficiencyResult,
)
from photo_to_3d.gateway.base import BaseModelProvider
from photo_to_3d.gateway.json_extractor import JSONExtractor
from photo_to_3d.gateway.protocol import ChatMessage, ModelRequest


class GatekeeperAgent:
    """Performs two-stage pre-generation evaluation of input photographs."""

    def __init__(
        self,
        provider: BaseModelProvider,
        vision_model: str = "qwen2-vl:7b",
        timeout_seconds: float = 45.0,
    ) -> None:
        self.provider = provider
        self.vision_model = vision_model
        self.timeout_seconds = timeout_seconds

    async def evaluate_suitability(
        self, images: Sequence[Path]
    ) -> ObjectSuitabilityResult:
        """Stage 1: Validates object type (constructive solids vs organic/faces)."""
        req = ModelRequest(
            messages=[
                ChatMessage(
                    role="user",
                    content=STAGE1_SUITABILITY_PROMPT,
                    images=list(images),
                )
            ],
            model=self.vision_model,
            temperature=0.1,
            json_mode=True,
            timeout_seconds=self.timeout_seconds,
        )

        res = await self.provider.generate(req)
        data = JSONExtractor.extract(res.content)
        if isinstance(data, list):
            data = data[0] if data else {}

        # Resolve error code enum if string provided
        err_code_val = data.get("error_code")
        err_enum = None
        if err_code_val:
            try:
                err_enum = GatekeeperErrorCode(err_code_val)
            except ValueError:
                err_enum = GatekeeperErrorCode.ERR_UNSUPPORTED_TYPE

        return ObjectSuitabilityResult(
            is_supported=bool(data.get("is_supported", False)),
            detected_category=str(data.get("detected_category", "unknown")),
            is_organic=bool(data.get("is_organic", False)),
            approximation_allowed=bool(data.get("approximation_allowed", True)),
            error_code=err_enum,
            reason=data.get("reason"),
        )

    async def evaluate_viewpoints(
        self, images: Sequence[Path]
    ) -> ViewpointSufficiencyResult:
        """Stage 2: Assesses camera angles and coverage completeness."""
        req = ModelRequest(
            messages=[
                ChatMessage(
                    role="user",
                    content=STAGE2_VIEWPOINTS_PROMPT,
                    images=list(images),
                )
            ],
            model=self.vision_model,
            temperature=0.1,
            json_mode=True,
            timeout_seconds=self.timeout_seconds,
        )

        res = await self.provider.generate(req)
        data = JSONExtractor.extract(res.content)
        if isinstance(data, list):
            data = data[0] if data else {}

        raw_codes = data.get("error_codes", [])
        parsed_codes: list[GatekeeperErrorCode] = []
        for code in raw_codes:
            try:
                parsed_codes.append(GatekeeperErrorCode(code))
            except ValueError:
                pass

        return ViewpointSufficiencyResult(
            angles_sufficient=bool(data.get("angles_sufficient", False)),
            estimated_coverage_degrees=float(data.get("estimated_coverage_degrees", 180.0)),
            primary_front_index=int(data.get("primary_front_index", 0)),
            missing_angles=list(data.get("missing_angles", [])),
            error_codes=parsed_codes,
            reason=data.get("reason"),
        )

    async def assess(self, images: Sequence[Path]) -> GatekeeperAssessment:
        """Runs the two-stage gatekeeper screening sequence.

        Stage 2 is only executed if Stage 1 passes.
        """
        # --- Stage 1: Object Suitability ---
        suitability = await self.evaluate_suitability(images)
        suitability = self._apply_local_rejection(suitability)
        if not suitability.is_supported:
            primary_code = suitability.error_code or GatekeeperErrorCode.ERR_UNSUPPORTED_TYPE
            msg = suitability.reason or (
                f"Object is not supported for procedural modeling: {suitability.detected_category}"
            )
            return GatekeeperAssessment(
                passed=False,
                suitability=suitability,
                viewpoints=None,
                primary_error_code=primary_code,
                diagnostic_message=msg,
            )

        # --- Stage 2: Viewpoint Sufficiency ---
        viewpoints = await self.evaluate_viewpoints(images)
        if not viewpoints.angles_sufficient:
            recommendations = self._viewpoint_recommendations(viewpoints)
            detail = viewpoints.reason or "Available views provide limited geometric cues."
            return GatekeeperAssessment(
                passed=True,
                suitability=suitability,
                viewpoints=viewpoints,
                diagnostic_message=f"Suitability passed; viewpoint limitation is advisory: {detail}",
                viewpoint_advisory=True,
                recommendations=recommendations,
            )

        return GatekeeperAssessment(
            passed=True,
            suitability=suitability,
            viewpoints=viewpoints,
            primary_error_code=None,
            diagnostic_message="Object and camera angles passed pre-generation screening.",
        )

    @staticmethod
    def _apply_local_rejection(
        suitability: ObjectSuitabilityResult,
    ) -> ObjectSuitabilityResult:
        """Catch obvious organic categories even if the model returned an inconsistent flag."""
        category = suitability.detected_category.lower()
        local_codes = (
            (("face", "human", "person", "portrait", "body"), GatekeeperErrorCode.ERR_FACE_OR_BODY),
            (("animal", "dog", "cat", "bird", "pet", "creature"), GatekeeperErrorCode.ERR_ORGANIC_SHAPE),
            (("plant", "tree", "flower", "foliage"), GatekeeperErrorCode.ERR_ORGANIC_SHAPE),
            (("cloth", "fabric", "drape", "curtain"), GatekeeperErrorCode.ERR_CLOTH_OR_FLUID),
        )
        if suitability.is_supported and not suitability.is_organic:
            for tokens, code in local_codes:
                if any(token in category for token in tokens):
                    return suitability.model_copy(
                        update={
                            "is_supported": False,
                            "is_organic": code == GatekeeperErrorCode.ERR_ORGANIC_SHAPE,
                            "error_code": code,
                            "reason": (
                                suitability.reason
                                or f"Detected category '{suitability.detected_category}' "
                                "is not a rigid parametric reconstruction target."
                            ),
                        }
                    )
        return suitability

    @staticmethod
    def _viewpoint_recommendations(
        viewpoints: ViewpointSufficiencyResult,
    ) -> list[str]:
        """Turn missing-angle codes into actionable capture guidance."""
        recommendations: list[str] = []
        code_messages = {
            GatekeeperErrorCode.NEED_BACK_VIEW: "Add a rear view to expose hidden back geometry.",
            GatekeeperErrorCode.NEED_SIDE_VIEW: "Add a side or three-quarter view to constrain depth.",
            GatekeeperErrorCode.NEED_TOP_VIEW: "Add a top-down view to constrain upper surfaces.",
            GatekeeperErrorCode.NEED_PERSPECTIVE_VIEW: "Add a three-quarter perspective view for volume cues.",
            GatekeeperErrorCode.ERR_BLURRY_OR_DARK: "Capture a sharper, evenly lit image.",
            GatekeeperErrorCode.ERR_INSUFFICIENT_VIEWS: "Add a distinct side or three-quarter view.",
        }
        for code in viewpoints.error_codes:
            message = code_messages.get(code)
            if message and message not in recommendations:
                recommendations.append(message)
        return recommendations
