"""Autonomous AI agents for screening, decomposition, coding, and critique."""

from photo_to_3d.agents.analyzer import DecompositionGranularity, VisionAnalyzerAgent
from photo_to_3d.agents.critic import VisualCriticAgent
from photo_to_3d.agents.critic_protocol import (
    CriticAspect,
    CriticFeedbackItem,
    CriticSeverity,
    ViewPair,
    VisualCriticEvaluation,
)
from photo_to_3d.agents.gatekeeper import GatekeeperAgent
from photo_to_3d.agents.gatekeeper_protocol import (
    GatekeeperAssessment,
    GatekeeperErrorCode,
    ObjectSuitabilityResult,
    ViewpointSufficiencyResult,
)

__all__ = [
    "GatekeeperAgent",
    "GatekeeperAssessment",
    "GatekeeperErrorCode",
    "ObjectSuitabilityResult",
    "ViewpointSufficiencyResult",
    "VisionAnalyzerAgent",
    "DecompositionGranularity",
    "VisualCriticAgent",
    "CriticAspect",
    "CriticFeedbackItem",
    "CriticSeverity",
    "ViewPair",
    "VisualCriticEvaluation",
]
