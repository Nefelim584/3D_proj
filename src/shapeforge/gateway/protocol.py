"""Protocol definitions for LLM communication."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """A single message in a chat conversation."""

    role: str = Field(pattern="^(system|user|assistant)$")
    content: str
    images: list[Path] = Field(default_factory=list)

    def model_dump(self, *args, **kwargs) -> dict[str, Any]:
        data = super().model_dump(*args, **kwargs)
        if self.images:
            data["images"] = [str(p) for p in self.images]
        return data


class ModelRequest(BaseModel):
    """Request to a model provider."""

    model: str
    messages: list[ChatMessage]
    temperature: float = 0.1
    max_tokens: int = 4096
    json_mode: bool = False
    timeout_seconds: int = 60


class ModelResponse(BaseModel):
    """Response from a model provider."""

    content: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None