"""Session and Context Store for ShapeForge.

Provides persistent storage for execution sessions, plans, and context
with JSON file-based storage and in-memory caching.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from shapeforge.types import (
    ExecutionContext,
    ExecutionPlan,
    PipelineBranch,
    PipelineStep,
    StepStatus,
)

logger = logging.getLogger("shapeforge.session")
CHECKPOINT_VERSION = 1
#: In-memory values above this size are replaced by a reference marker.
MAX_INLINE_CHARS = 4096


def _reference(value: Any) -> Any:
    """Keep small values inline; replace a heavy payload with a typed reference.

    A checkpoint is an index, not a copy: the payload already exists in the
    cache or the attempt directory, and duplicating it here would make
    ``.shapeforge_sessions`` grow with geometry.
    """
    try:
        encoded = json.dumps(value, cls=DataclassJSONEncoder)
    except (TypeError, ValueError):
        return {"$reference": "unserializable", "type": type(value).__name__}
    if len(encoded) <= MAX_INLINE_CHARS:
        return value
    return {"$reference": "cache", "type": type(value).__name__, "bytes": len(encoded)}


def _dereference(value: Any) -> Any:
    """Drop reference markers: the payload is owned by the cache, not the checkpoint."""
    if isinstance(value, dict):
        if "$reference" in value:
            return None
        return {name: _dereference(item) for name, item in value.items()}
    if isinstance(value, list):
        return [_dereference(item) for item in value]
    return value



class DataclassJSONEncoder(json.JSONEncoder):
    """JSON encoder that handles dataclasses and common types."""

    def default(self, obj: Any) -> Any:
        if is_dataclass(obj) and not isinstance(obj, type):
            return asdict(obj)
        if isinstance(obj, datetime):
            return obj.isoformat()
        if isinstance(obj, PipelineBranch):
            return obj.value
        if isinstance(obj, StepStatus):
            return obj.value
        if hasattr(obj, "__dict__"):
            return obj.__dict__
        return super().default(obj)


class SessionStore:
    """Persistent session storage with JSON files and in-memory cache."""

    def __init__(self, base_path: Path | str = ".shapeforge_sessions", cache_size: int = 100):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, dict[str, Any]] = {}
        self._cache_order: list[str] = []
        self._cache_size = cache_size
        self._lock = threading.RLock()

    def _session_file(self, session_id: str) -> Path:
        """Get path for session file."""
        return self.base_path / f"{session_id}.json"

    def _add_to_cache(self, session_id: str, data: dict[str, Any]) -> None:
        """Add session data to LRU cache."""
        with self._lock:
            if session_id in self._cache:
                self._cache_order.remove(session_id)
            elif len(self._cache) >= self._cache_size:
                # Evict LRU
                oldest = self._cache_order.pop(0)
                del self._cache[oldest]

            self._cache[session_id] = data
            self._cache_order.append(session_id)

    def _get_from_cache(self, session_id: str) -> dict[str, Any] | None:
        """Get session data from cache."""
        with self._lock:
            if session_id in self._cache:
                # Move to end (MRU)
                self._cache_order.remove(session_id)
                self._cache_order.append(session_id)
                return self._cache[session_id]
            return None

    def save_plan(self, plan: ExecutionPlan) -> None:
        """Save execution plan to disk and cache."""
        data = {
            "type": "plan",
            "session_id": plan.session_id,
            "user_prompt": plan.user_prompt,
            "branch": plan.branch.value,
            "steps": [
                {
                    "id": s.id,
                    "name": s.name,
                    "agent": s.agent,
                    "function": s.function,
                    "params": s.params,
                    "depends_on": s.depends_on,
                    "status": s.status.value,
                    "result": s.result,
                    "error": s.error,
                    "started_at": s.started_at.isoformat() if s.started_at else None,
                    "completed_at": s.completed_at.isoformat() if s.completed_at else None,
                    "pass_name": s.pass_name,
                    "key": s.key,
                    "executor": s.executor,
                    "outcome": s.outcome,
                }
                for s in plan.steps
            ],
            "created_at": plan.created_at.isoformat(),
            "metadata": plan.metadata,
        }
        self._write_session(plan.session_id, data)

    def save_context(self, context: ExecutionContext) -> None:
        """Save execution context to disk and cache."""
        data = {
            "type": "context",
            "session_id": context.session_id,
            "user_prompt": context.user_prompt,
            "branch": context.branch.value,
            "variables": context.variables,
            "artifacts": context.artifacts,
            "step_results": context.step_results,
            "metadata": context.metadata,
            "saved_at": datetime.now().isoformat(),
        }
        self._write_session(context.session_id, data)

    def _write_session(self, session_id: str, data: dict[str, Any]) -> None:
        """Write session data to disk and update cache."""
        path = self._session_file(session_id)
        # Write atomically using temp file
        temp_path = path.with_suffix(".tmp")
        temp_path.write_text(json.dumps(data, indent=2, cls=DataclassJSONEncoder))
        temp_path.replace(path)
        self._add_to_cache(session_id, data)
        logger.debug(f"Saved session {session_id}")

    def load(self, session_id: str) -> dict[str, Any] | None:
        """Load session data from cache or disk."""
        # Try cache first
        cached = self._get_from_cache(session_id)
        if cached is not None:
            return cached

        # Load from disk
        path = self._session_file(session_id)
        if path.exists():
            try:
                data = json.loads(path.read_text())
                self._add_to_cache(session_id, data)
                return data
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse session {session_id}: {e}")
                return None

        return None

    def load_plan(self, session_id: str) -> ExecutionPlan | None:
        """Load and reconstruct ExecutionPlan from session."""
        data = self.load(session_id)
        if not data or data.get("type") != "plan":
            return None

        steps = []
        for s_data in data.get("steps", []):
            step = PipelineStep(
                id=s_data["id"],
                name=s_data["name"],
                agent=s_data["agent"],
                function=s_data["function"],
                params=s_data.get("params", {}),
                depends_on=s_data.get("depends_on", []),
                status=StepStatus(s_data.get("status", "pending")),
                result=s_data.get("result"),
                error=s_data.get("error"),
                pass_name=s_data.get("pass_name"),
                key=s_data.get("key"),
                executor=s_data.get("executor"),
                outcome=s_data.get("outcome"),
            )
            if s_data.get("started_at"):
                step.started_at = datetime.fromisoformat(s_data["started_at"])
            if s_data.get("completed_at"):
                step.completed_at = datetime.fromisoformat(s_data["completed_at"])
            steps.append(step)

        return ExecutionPlan(
            session_id=data["session_id"],
            user_prompt=data["user_prompt"],
            branch=PipelineBranch(data["branch"]),
            steps=steps,
            created_at=datetime.fromisoformat(data["created_at"]),
            metadata=data.get("metadata", {}),
        )

    def load_context(self, session_id: str) -> ExecutionContext | None:
        """Load and reconstruct ExecutionContext from session."""
        data = self.load(session_id)
        if not data or data.get("type") != "context":
            return None

        return ExecutionContext(
            session_id=data["session_id"],
            user_prompt=data["user_prompt"],
            branch=PipelineBranch(data["branch"]),
            variables=data.get("variables", {}),
            artifacts=data.get("artifacts", {}),
            step_results=data.get("step_results", {}),
            metadata=data.get("metadata", {}),
        )

    def checkpoint(self, context: ExecutionContext, step_id: str) -> None:
        """Record a resumable position: references and small state, never payloads.

        A checkpoint must stay small (F06). Heavy artifacts already live in the
        cache or the attempt directory, so the checkpoint stores their keys and
        paths and replaces large in-memory values with a reference marker.
        """
        checkpoint_data = {
            "type": "checkpoint",
            "version": CHECKPOINT_VERSION,
            "session_id": context.session_id,
            "step_id": step_id,
            "timestamp": datetime.now().isoformat(),
            "codes": {
                "identity": context.metadata.get("code_identity"),
                "profile": context.variables.get("quality_profile") or "preview",
                "schema": context.metadata.get("cache_schema"),
            },
            "cache_keys": dict(context.metadata.get("cache_keys") or {}),
            "gates": dict(context.metadata.get("gates") or {}),
            "metadata": {
                name: _reference(value) for name, value in context.metadata.items()
                if name != "nodes" and (isinstance(value, (dict, list, str, int, float, bool)) or value is None)
            },
            "completed": [
                {"id": step.id, "key": step.key, "pass": step.pass_name}
                for step in context.metadata.get("_completed_steps", ())
            ],
            "artifacts": {
                name: _reference(value) for name, value in context.artifacts.items()
            },
            "variables": {
                name: _reference(value) for name, value in context.variables.items()
                if isinstance(value, (str, int, float, bool)) or value is None
            },
        }
        checkpoint_path = self.base_path / f"{context.session_id}_checkpoint_{step_id}.json"
        temporary = checkpoint_path.with_name(f".{checkpoint_path.name}.tmp")
        temporary.write_text(json.dumps(checkpoint_data, indent=2, cls=DataclassJSONEncoder))
        temporary.replace(checkpoint_path)
        logger.debug(f"Checkpoint saved for session {context.session_id} at step {step_id}")

    def list_checkpoints(self, session_id: str) -> list[dict[str, Any]]:
        """List all checkpoints for a session."""
        checkpoints = []
        for path in sorted(self.base_path.glob(f"{session_id}_checkpoint_*.json")):
            try:
                data = json.loads(path.read_text())
                checkpoints.append({
                    "step_id": data.get("step_id"),
                    "timestamp": data.get("timestamp"),
                    "file": str(path),
                })
            except Exception:
                pass
        return checkpoints

    def latest_checkpoint(self, session_id: str) -> dict[str, Any] | None:
        """The newest readable checkpoint for a session, or ``None``."""
        found: list[tuple[str, dict[str, Any]]] = []
        for path in self.base_path.glob(f"{session_id}_checkpoint_*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(data, dict) and data.get("type") == "checkpoint":
                found.append((str(data.get("timestamp") or ""), data))
        return max(found, key=lambda item: item[0])[1] if found else None

    def load_checkpoint(self, session_id: str, step_id: str) -> ExecutionContext | None:
        """Load context from a specific checkpoint."""
        checkpoint_path = self.base_path / f"{session_id}_checkpoint_{step_id}.json"
        if not checkpoint_path.exists():
            return None

        try:
            data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            # F06 writes the resumable keys at the top level; an older
            # checkpoint nested them under "context". Read both, never payloads.
            ctx_data = data.get("context", data)
            return ExecutionContext(
                session_id=str(ctx_data["session_id"]),
                user_prompt=str(ctx_data.get("user_prompt", "")),
                branch=PipelineBranch(ctx_data.get("branch", "generative")),
                variables=_dereference(ctx_data.get("variables", {})),
                artifacts=_dereference(ctx_data.get("artifacts", {})),
                step_results=ctx_data.get("step_results", {}),
                metadata=_dereference(ctx_data.get("metadata", {})),
            )
        except Exception as e:
            logger.error(f"Failed to load checkpoint: {e}")
            return None

    # ------------------------------------------------------------------ revisions

    def _revision_file(self, session_id: str) -> Path:
        return self.base_path / f"{session_id}_revisions.json"

    def record_revision(self, session_id: str, key: str, entry: dict[str, Any]) -> None:
        """Record a validated node revision by reference, never by value.

        Cache records already point at heavy data through F04 paths, so the index
        stays small. A revision is only written after its node was validated, and
        the file is replaced atomically so a crash cannot leave a half index.
        """
        if not isinstance(key, str) or not key:
            raise ValueError("revision key must be a non-empty string")
        if not isinstance(entry, dict):
            raise ValueError("revision entry must be an object")
        path = self._revision_file(session_id)
        data: dict[str, Any] = {"version": 1, "session_id": session_id, "revisions": {}}
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                raise ValueError("revision index is unreadable; move it aside to rebuild") from None
            if isinstance(loaded, dict) and isinstance(loaded.get("revisions"), dict):
                data = loaded
        data["revisions"][key] = entry
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(path)

    def revisions(self, session_id: str) -> dict[str, Any]:
        """The session's revision index; an absent index is simply empty."""
        path = self._revision_file(session_id)
        if not path.exists():
            return {}
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raise ValueError("revision index is unreadable") from None
        return loaded.get("revisions", {}) if isinstance(loaded, dict) else {}

    def list_sessions(self) -> list[str]:
        """List all session IDs."""
        return sorted([f.stem for f in self.base_path.glob("*.json") if "checkpoint" not in f.stem])

    def delete_session(self, session_id: str) -> bool:
        """Delete a session and its checkpoints."""
        deleted = False
        # Main session file
        path = self._session_file(session_id)
        if path.exists():
            path.unlink()
            deleted = True

        # Checkpoint files
        for cp_path in self.base_path.glob(f"{session_id}_checkpoint_*.json"):
            cp_path.unlink()
            deleted = True

        # Remove from cache
        with self._lock:
            if session_id in self._cache:
                del self._cache[session_id]
                self._cache_order.remove(session_id)

        return deleted

    def get_session_info(self, session_id: str) -> dict[str, Any] | None:
        """Get summary info about a session without loading full data."""
        path = self._session_file(session_id)
        if not path.exists():
            return None

        try:
            data = json.loads(path.read_text())
            return {
                "session_id": session_id,
                "type": data.get("type"),
                "user_prompt": data.get("user_prompt", "")[:100],
                "branch": data.get("branch"),
                "created_at": data.get("created_at") or data.get("saved_at"),
                "step_count": len(data.get("steps", [])),
                "checkpoint_count": len(self.list_checkpoints(session_id)),
            }
        except Exception:
            return None

    def cleanup_old_sessions(self, max_age_days: int = 30, max_sessions: int = 1000) -> int:
        """Clean up old sessions beyond retention limits."""
        sessions = []
        for path in self.base_path.glob("*.json"):
            if "checkpoint" in path.stem:
                continue
            try:
                stat = path.stat()
                sessions.append((path, stat.st_mtime))
            except Exception:
                pass

        # Sort by modification time (oldest first)
        sessions.sort(key=lambda x: x[1])

        deleted = 0
        now = time.time()
        max_age_seconds = max_age_days * 86400

        for path, mtime in sessions:
            # Delete if too old or too many sessions
            if (now - mtime) > max_age_seconds or len(sessions) - deleted > max_sessions:
                session_id = path.stem
                if self.delete_session(session_id):
                    deleted += 1
                    logger.info(f"Cleaned up old session: {session_id}")

        return deleted


# Global session store instance
_global_store: SessionStore | None = None


def get_session_store(base_path: Path | str | None = None) -> SessionStore:
    """Get or create global session store."""
    global _global_store
    if _global_store is None:
        _global_store = SessionStore(base_path or ".shapeforge_sessions")
    return _global_store


def set_session_store(store: SessionStore) -> None:
    """Set global session store (for testing)."""
    global _global_store
    _global_store = store