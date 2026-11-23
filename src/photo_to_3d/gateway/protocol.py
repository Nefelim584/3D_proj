"""Request and response contracts for the AI model gateway."""

import base64
import mimetypes
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


def encode_image_to_base64_uri(image_path: Path) -> str:
    """Encodes an image file on disk to a data URI string (data:image/png;base64,...)."""
    mime_type, _ = mimetypes.guess_type(str(image_path))
    if not mime_type:
        mime_type = "image/png"

    raw_bytes = image_path.read_bytes()
    b64_str = base64.b64encode(raw_bytes).decode("utf-8")
    return f"data:{mime_type};base64,{b64_str}"


def raw_bytes_to_base64_uri(image_bytes: bytes, mime_type: str = "image/png") -> str:
    """Encodes raw image bytes into a data URI string."""
    b64_str = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{mime_type};base64,{b64_str}"


class ChatMessage(BaseModel):
    """A single dialogue message in a model conversation."""

    role: str = Field(description="'system', 'user', or 'assistant'")
    content: str
    # Sequence rather than list: callers legitimately pass a list[Path], and list is
    # invariant, so a list parameter would reject it.
    images: Sequence[Path | bytes] = Field(
        default_factory=list, description="Optional images attached to this message"
    )


class ModelRequest(BaseModel):
    """Standardized invocation request passed to any LLM/VLM provider."""

    messages: list[ChatMessage]
    model: str
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, ge=128, le=32768)
    json_mode: bool = False
    timeout_seconds: float = Field(default=60.0, gt=0.0)


class ModelResponse(BaseModel):
    """Standardized response returned by a model provider."""

    content: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    raw_response: dict[str, Any] = Field(default_factory=dict)
