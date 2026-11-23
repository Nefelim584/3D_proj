"""Robust JSON payload extractor from LLM conversational responses."""

import json
import re
from typing import Any

MARKDOWN_JSON_PATTERN = re.compile(
    r"```(?:json)?\s*([\{\[].*?[\}\]])\s*```", re.DOTALL | re.IGNORECASE
)


class JSONExtractionError(ValueError):
    """Raised when JSON cannot be parsed or found in model text."""
    pass


def _reject_non_finite(constant: str) -> Any:
    """Refuse the NaN/Infinity literals that json accepts but JSON does not define."""
    raise ValueError(f"Non-finite JSON literal '{constant}' is not accepted.")


def _loads(payload: str) -> dict[str, Any] | list[Any]:
    return json.loads(payload, parse_constant=_reject_non_finite)


class JSONExtractor:
    """Extracts and validates structured JSON payloads from raw LLM responses."""

    @classmethod
    def extract(cls, raw_text: str) -> dict[str, Any] | list[Any]:
        """Finds and parses JSON object or array from markdown or plain conversational text.

        Args:
            raw_text: LLM generated string, potentially containing markdown code blocks.

        Returns:
            dict or list: The parsed JSON structure.

        Raises:
            JSONExtractionError: If no valid JSON payload could be extracted.
        """
        if not raw_text or not raw_text.strip():
            raise JSONExtractionError("Empty response received, cannot extract JSON.")

        text = raw_text.strip()

        # 1. Attempt direct parsing (clean json response)
        if (text.startswith("{") and text.endswith("}")) or (
            text.startswith("[") and text.endswith("]")
        ):
            try:
                return _loads(text)
            except ValueError:
                pass

        # 2. Extract from markdown code fences: ```json { ... } ```
        matches = MARKDOWN_JSON_PATTERN.findall(text)
        for match in matches:
            try:
                return _loads(match.strip())
            except ValueError:
                continue

        # 3. Fallback: Find outermost braces or brackets in arbitrary text
        first_brace = text.find("{")
        last_brace = text.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            candidate = text[first_brace : last_brace + 1]
            try:
                return _loads(candidate)
            except ValueError:
                pass

        first_bracket = text.find("[")
        last_bracket = text.rfind("]")
        if first_bracket != -1 and last_bracket > first_bracket:
            candidate = text[first_bracket : last_bracket + 1]
            try:
                return _loads(candidate)
            except ValueError:
                pass

        raise JSONExtractionError(
            f"Failed to extract valid JSON payload from response:\n{raw_text[:300]}..."
        )
