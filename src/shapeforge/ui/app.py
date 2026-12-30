"""Local HTTP/SSE FastAPI application for the optional ShapeForge browser UI.

Only this module imports ``fastapi`` / ``starlette`` so base ``shapeforge``
remains usable without ``shapeforge[ui]``.
"""

from __future__ import annotations

import json
import shutil
import stat
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

from photo_to_3d.config import BlenderConfig

from .models import (
    LOOPBACK_HOSTS,
    CreateJobRequest,
    HealthResponse,
    JobListResponse,
    JobResponse,
    validate_bind_host,
)
from .runner import JobNotFoundError, JobSlotBusyError, JobSpec, RunnerConfig, UIJobManager

__all__ = [
    "ARTIFACT_MIME_TYPES",
    "LOOPBACK_HOSTS",
    "STATIC_DIR",
    "STATIC_MIME_TYPES",
    "create_app",
    "resolve_safe_file",
    "validate_bind_host",
]

STATIC_DIR = Path(__file__).resolve().parent / "static"

ARTIFACT_MIME_TYPES: dict[str, str] = {
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json",
    ".blend": "application/octet-stream",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".html": "text/html; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".jsonl": "application/x-ndjson; charset=utf-8",
    ".log": "text/plain; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
}

STATIC_MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".json": "application/json; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
}

_SSE_KEEPALIVE_SECONDS = 15.0


def resolve_safe_file(
    base_dir: Path,
    rel_path: str,
    *,
    allowed_mimes: dict[str, str],
) -> tuple[Path, str]:
    """Resolve ``rel_path`` strictly inside ``base_dir`` with symlink and MIME validation."""
    if not rel_path or "\x00" in rel_path or "\\" in rel_path or rel_path.startswith("/"):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid file path")

    posix_parts = PurePosixPath(rel_path).parts
    if not posix_parts or any(part in ("", ".", "..") for part in posix_parts):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Path traversal is not allowed")

    base_resolved = base_dir.resolve()
    raw_candidate = base_resolved.joinpath(*posix_parts)

    # Check lexical/symlink containment before exposing existence.
    try:
        resolved = raw_candidate.resolve(strict=False)
    except (OSError, RuntimeError):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid file path") from None

    if not resolved.is_relative_to(base_resolved):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Path escapes job directory")

    if not resolved.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not found")

    try:
        mode = resolved.stat().st_mode
    except OSError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not found") from None

    if not stat.S_ISREG(mode):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Not a regular file")

    mime = allowed_mimes.get(resolved.suffix.lower())
    if mime is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"File type {resolved.suffix or '(none)'} is not allowed",
        )
    return resolved, mime


def _format_sse_frame(seq: int, event: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"id: {seq}\nevent: {event}\ndata: {payload}\n\n"


def _parse_after_seq(request: Request, after_seq: int | None) -> int:
    if after_seq is not None and after_seq >= 0:
        return after_seq
    raw_header = request.headers.get("last-event-id", "").strip()
    if raw_header.isdigit():
        return int(raw_header)
    return 0


def create_app(
    manager: UIJobManager | None = None,
    *,
    config: RunnerConfig | None = None,
    static_dir: Path | None = None,
    keepalive_seconds: float = _SSE_KEEPALIVE_SECONDS,
) -> FastAPI:
    """Build the FastAPI application wired to ``manager`` (or a fresh one from ``config``)."""
    job_manager = manager if manager is not None else UIJobManager(config=config)
    assets_root = (static_dir if static_dir is not None else STATIC_DIR).resolve()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await job_manager.shutdown()

    app = FastAPI(
        title="ShapeForge Local UI",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.job_manager = job_manager

    @app.get("/", response_class=HTMLResponse)
    async def index() -> FileResponse:
        index_path = assets_root / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="UI index.html is missing")
        return FileResponse(
            index_path,
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )

    @app.get("/static/{asset_path:path}")
    async def static_asset(asset_path: str) -> FileResponse:
        resolved, mime = resolve_safe_file(assets_root, asset_path, allowed_mimes=STATIC_MIME_TYPES)
        headers = {"X-Content-Type-Options": "nosniff"}
        if asset_path.startswith("vendor/"):
            headers["Cache-Control"] = "public, max-age=86400"
        return FileResponse(
            resolved,
            media_type=mime,
            headers=headers,
        )

    @app.get("/api/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        cfg = job_manager.config
        if cfg.mode == "local_llm":
            llm_ok = (
                Path(cfg.llm_executable).is_file()
                if Path(cfg.llm_executable).is_absolute()
                else shutil.which(cfg.llm_executable) is not None
            )
        else:
            llm_ok = True
        blender_exe = BlenderConfig().resolve_executable()
        return HealthResponse(
            status="ok",
            mode=cfg.mode,
            active_job_id=job_manager.active_job_id,
            llm_available=llm_ok,
            blender_available=blender_exe is not None,
            blender_path=str(blender_exe) if blender_exe is not None else None,
        )

    @app.post("/api/jobs", response_model=JobResponse, status_code=status.HTTP_202_ACCEPTED)
    async def create_job(payload: CreateJobRequest) -> JobResponse | JSONResponse:
        try:
            spec = JobSpec(prompt=payload.prompt, quality=payload.quality, seed=payload.seed)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from None
        try:
            record = await job_manager.submit(spec)
        except JobSlotBusyError as exc:
            return JSONResponse(
                status_code=status.HTTP_409_CONFLICT,
                content={"detail": str(exc), "active_job_id": exc.active_job_id},
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from None
        return JobResponse.from_record(record)

    @app.get("/api/jobs", response_model=JobListResponse)
    async def list_jobs() -> JobListResponse:
        return JobListResponse(
            active_job_id=job_manager.active_job_id,
            jobs=[JobResponse.from_record(item) for item in job_manager.list_jobs()],
        )

    @app.get("/api/jobs/{job_id}", response_model=JobResponse)
    async def get_job(job_id: str) -> JobResponse:
        try:
            record = job_manager.get_job(job_id)
        except JobNotFoundError:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found") from None
        return JobResponse.from_record(record)

    @app.post("/api/jobs/{job_id}/cancel", response_model=JobResponse)
    async def cancel_job(job_id: str) -> JobResponse:
        try:
            record = await job_manager.cancel(job_id)
        except JobNotFoundError:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found") from None
        return JobResponse.from_record(record)

    @app.get("/api/jobs/{job_id}/events")
    async def job_events(
        job_id: str,
        request: Request,
        after_seq: int | None = Query(default=None, ge=0),
    ) -> StreamingResponse:
        try:
            job_manager.get_job(job_id)
        except JobNotFoundError:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found") from None

        cursor = _parse_after_seq(request, after_seq)

        async def _event_stream() -> AsyncIterator[str]:
            async for event in job_manager.subscribe_with_keepalive(
                job_id,
                after_seq=cursor,
                keepalive_seconds=keepalive_seconds,
            ):
                if event is None:
                    yield ": keepalive\n\n"
                    continue
                yield _format_sse_frame(event.seq, event.event, event.data)

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.get("/api/jobs/{job_id}/files/{rel_path:path}")
    async def job_file(
        job_id: str,
        rel_path: str,
        download: bool = Query(default=False),
    ) -> FileResponse:
        try:
            record = job_manager.get_job(job_id)
        except JobNotFoundError:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found") from None

        resolved, mime = resolve_safe_file(record.output_dir, rel_path, allowed_mimes=ARTIFACT_MIME_TYPES)
        headers = {"X-Content-Type-Options": "nosniff"}
        if download:
            safe_name = resolved.name.replace('"', "")
            headers["Content-Disposition"] = f'attachment; filename="{safe_name}"'
        return FileResponse(resolved, media_type=mime, headers=headers)

    return app
