"""Visual Critic Agent evaluating rendered 3D models against source photographs."""

from pathlib import Path
import logging
from typing import Any, Optional

from photo_to_3d.agents.critic_prompts import (
    CRITIC_SYSTEM_PROMPT,
    build_critic_user_prompt,
)
from photo_to_3d.agents.critic_protocol import (
    CriticAspect,
    CriticFeedbackItem,
    CriticSeverity,
    ViewPair,
    VisualCriticEvaluation,
)
from photo_to_3d.gateway.base import BaseModelProvider
from photo_to_3d.gateway.json_extractor import JSONExtractor
from photo_to_3d.gateway.protocol import ChatMessage, ModelRequest
from photo_to_3d.models.decomposition import ObjectDecomposition

logger = logging.getLogger(__name__)


class VisualCriticAgent:
    """Evaluates 3D rendered projections against source photos and formulates targeted feedback."""

    def __init__(
        self,
        provider: BaseModelProvider,
        vision_model: str = "qwen2-vl:7b",
        timeout_seconds: float = 60.0,
    ) -> None:
        self.provider = provider
        self.vision_model = vision_model
        self.timeout_seconds = timeout_seconds

    @staticmethod
    def synthesize_coder_instructions(issues: list[CriticFeedbackItem]) -> str:
        """Formats critic issues into concise instructions for the Coder agent."""
        if not issues:
            return ""

        lines = ["VISUAL CRITIC REFINEMENT INSTRUCTIONS:"]
        for idx, item in enumerate(issues, start=1):
            comp_tag = f" on '{item.component_name}'" if item.component_name else ""
            lines.append(
                f"{idx}. [{item.aspect.value.upper()} - {item.severity.value.upper()}]{comp_tag}: "
                f"{item.suggested_action} (Observation: {item.observation})"
            )
        return "\n".join(lines)

    async def critique(
        self,
        pairs: list[ViewPair],
        decomposition: Optional[ObjectDecomposition] = None,
    ) -> VisualCriticEvaluation:
        """Compares paired 3D renders with source photos and returns visual critique."""
        if not pairs:
            return VisualCriticEvaluation(
                overall_score=1.0,
                proportions_score=1.0,
                color_fidelity_score=1.0,
                detail_score=1.0,
                needs_refinement=False,
                summary="No visual comparison pairs available; critique skipped.",
            )

        # Collect image paths for VLM
        images_to_send: list[Path] = []
        view_names: list[str] = []
        for pair in pairs:
            view_names.append(pair.view_name.value)
            if pair.comparison_image_path and pair.comparison_image_path.is_file():
                images_to_send.append(pair.comparison_image_path)
            else:
                if pair.source_photo_path.is_file():
                    images_to_send.append(pair.source_photo_path)
                if pair.render_image_path.is_file():
                    images_to_send.append(pair.render_image_path)

        # Summarize existing decomposition components
        comp_summary = "None provided"
        category = "general"
        if decomposition:
            category = decomposition.category
            comp_lines = [
                f"- {c.name}: shape={c.shape.value}, dimensions={c.dimensions}, "
                f"position={c.position}, color={c.color.hex_color if c.color else 'default'}"
                for c in decomposition.components
            ]
            comp_summary = "\n".join(comp_lines)

        user_prompt = build_critic_user_prompt(
            object_category=category,
            components_summary=comp_summary,
            view_names=view_names,
        )

        req = ModelRequest(
            messages=[
                ChatMessage(role="system", content=CRITIC_SYSTEM_PROMPT),
                ChatMessage(role="user", content=user_prompt, images=images_to_send),
            ],
            model=self.vision_model,
            temperature=0.1,
            timeout_seconds=self.timeout_seconds,
        )

        failure_reason = "critic returned invalid or empty evaluation"
        try:
            res = await self.provider.generate(req)
            parsed = JSONExtractor.extract(res.content)
            if isinstance(parsed, dict):
                evaluation = VisualCriticEvaluation.model_validate(parsed)
                if not evaluation.coder_instructions and evaluation.issues:
                    evaluation.coder_instructions = self.synthesize_coder_instructions(evaluation.issues)
                return evaluation
            logger.warning("Visual critic returned no valid evaluation object.")
        except Exception as exc:
            failure_reason = str(exc)
            logger.exception("Visual critic failed; marking critic unavailable: %s", exc)

        # Do not turn a failed critic into an approval-shaped score.
        return VisualCriticEvaluation(
            overall_score=0.0,
            proportions_score=0.0,
            color_fidelity_score=0.0,
            detail_score=0.0,
            needs_refinement=False,
            summary="Visual critic unavailable; no score was produced.",
            critic_unavailable=True,
            failure_reason=failure_reason,
        )
