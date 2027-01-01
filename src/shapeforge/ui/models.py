"""Pydantic request/response schemas for the ShapeForge local browser UI API.

Kept free of FastAPI/Starlette imports so schemas can be validated and reused
anywhere in core ShapeForge without requiring the optional ``[ui]`` extra.
"""

from __future__ import annotations

from typing import Any, Literal
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..assembly_limits import check_prompt_budget
from .runner import JobRecord

_SEED_MAX = 2**31 - 1
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def validate_bind_host(host: str, *, allow_remote: bool = False) -> str:
    """Enforce loopback-only binding unless ``allow_remote=True`` is explicitly passed."""
    cleaned = host.strip()
    if not cleaned:
        raise ValueError("Host must not be empty")
    if cleaned.lower() not in LOOPBACK_HOSTS and not allow_remote:
        raise ValueError(
            f"Refusing to bind ShapeForge UI to non-loopback host {cleaned!r} without --allow-remote. "
            "Use 127.0.0.1 (default) or pass --allow-remote explicitly."
        )
    return cleaned


class CreateJobRequest(BaseModel):
    """Payload accepted by ``POST /api/jobs``."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(..., description="Text description of the 3D object to assemble")
    quality: Literal["preview", "standard", "high"] = "preview"
    seed: int | None = None

    @field_validator("prompt")
    @classmethod
    def _validate_prompt(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Prompt must not be empty")
        check_prompt_budget(cleaned)
        return cleaned

    @field_validator("seed", mode="before")
    @classmethod
    def _validate_seed(cls, value: Any) -> int | None:
        if value is None or value == "":
            return None
        if isinstance(value, bool):
            raise ValueError("seed must be an integer, not a boolean")
        if isinstance(value, int):
            seed = value
        elif isinstance(value, str) and value.strip().isdigit():
            seed = int(value.strip())
        else:
            raise ValueError(f"seed must be an integer between 0 and {_SEED_MAX}")
        if not 0 <= seed <= _SEED_MAX:
            raise ValueError(f"seed must be between 0 and {_SEED_MAX}")
        return seed


class HealthResponse(BaseModel):
    """Response payload for ``GET /api/health``."""

    status: Literal["ok"] = "ok"
    mode: Literal["local_llm", "external"]
    active_job_id: str | None = None
    llm_available: bool
    blender_available: bool
    blender_path: str | None = None


class JobResponse(BaseModel):
    """Serialized view of a single UI job returned by ``/api/jobs`` endpoints."""

    job_id: str
    prompt: str
    quality: str
    seed: int | None = None
    status: str
    stage: str
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    elapsed_seconds: float | None = None
    exit_code: int | None = None
    error: str | None = None
    model: str | None = None
    publication_status: str | None = None
    verdicts: dict[str, str] | None = None
    warnings: list[str] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)
    file_urls: dict[str, str] = Field(default_factory=dict)
    progress: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_record(cls, record: JobRecord) -> JobResponse:
        data = record.to_dict()
        file_urls = {
            key: _job_file_url(record.job_id, rel_path)
            for key, rel_path in record.artifacts.items()
        }
        return cls(**data, file_urls=file_urls)


class JobListResponse(BaseModel):
    """Response payload for ``GET /api/jobs``."""

    active_job_id: str | None = None
    jobs: list[JobResponse] = Field(default_factory=list)


def _job_file_url(job_id: str, rel_path: str) -> str:
    encoded_job = quote(job_id, safe="")
    encoded_rel = "/".join(quote(part, safe="") for part in rel_path.split("/") if part)
    return f"/api/jobs/{encoded_job}/files/{encoded_rel}"
