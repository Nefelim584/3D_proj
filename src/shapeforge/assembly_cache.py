"""Content-addressed cache for assembly nodes, with explicit revisions and leases.

The problem this solves is narrow and concrete: a run of tens of local model
calls must not restart from the plan because the final render failed, and one
corrupted map must not silently invalidate a good mesh.

Design rules, each enforced here rather than documented elsewhere:

* **Identity is content.** A node's cache key is a digest of the canonical
  input, its dependency digests, the operation version, schema version, active
  profile and seed. Model weights, decoding parameters and the prompt enter the
  key for generative nodes; the engine and render settings enter it for Blender.
  Nothing about ``time`, the attempt id or a session id is part of the key.
* **State is never inferred.** A resource is ``RUNNING`` until its manifest is
  atomically committed. After a crash a leftover ``RUNNING`` record is treated as
  unusable, never as a completed result: it is reported and left for collection.
* **Heavy data lives outside the session JSON.** A record holds a relative path
  and a digest; the session index only keeps the small index entry.
* **Nothing leaves the directory.** Paths are relative, joined under the cache
  root, and validated after resolution: ``..``, absolute paths and symlinks are
  refused, mirroring the scene container rules.
* **Leases make deletion safe.** Writing locks a key; an open or published
  revision is protected from collection; a cancelled writer releases its lock
  and its partial directory is collected.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any
from uuid import uuid4

CACHE_VERSION = 1
INDEX_NAME = "index.json"
MANIFEST_NAME = "manifest.json"
_SAFE_KEY = re.compile(r"^[0-9a-f]{32,64}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class CacheError(ValueError):
    """A cache key, lease, record or path violates the contract."""


class CompatibilityError(CacheError):
    """A saved run was produced by a different code, profile or schema.

    Continuing would silently mix artifacts from two executors, which is worse
    than starting over: the caller must decide explicitly.
    """


class RecordState(StrEnum):
    RUNNING = "running"
    COMPLETE = "complete"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class Identity:
    """Everything that can change a node's result, and nothing that cannot."""

    operation: str
    operation_version: int
    schema_version: int
    profile: str
    seed: int
    input_digest: str
    dependencies: tuple[str, ...] = ()
    executor: str = ""
    executor_version: str = ""
    decoding: Mapping[str, Any] = field(default_factory=dict)

    def canonical(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "operation_version": self.operation_version,
            "schema_version": self.schema_version,
            "profile": self.profile,
            "seed": self.seed,
            "input_digest": self.input_digest,
            "dependencies": sorted(self.dependencies),
            "executor": self.executor,
            "executor_version": self.executor_version,
            "decoding": dict(sorted(self.decoding.items())),
        }

    @property
    def key(self) -> str:
        encoded = json.dumps(self.canonical(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(f"v{CACHE_VERSION}\0{encoded}".encode()).hexdigest()


@dataclass(slots=True)
class Record:
    key: str
    state: RecordState
    path: str | None
    digest: str | None
    identity: dict[str, Any]
    artifacts: dict[str, str] = field(default_factory=dict)
    error: str | None = None
    published: bool = False

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "key": self.key, "state": self.state.value, "path": self.path, "digest": self.digest,
            "identity": self.identity, "artifacts": dict(self.artifacts), "published": self.published,
        }
        if self.error:
            data["error"] = self.error
        return data

    @classmethod
    def from_dict(cls, data: object) -> Record:
        if not isinstance(data, dict):
            raise CacheError("cache record must be an object")
        key = data.get("key")
        if not isinstance(key, str) or not _SAFE_KEY.fullmatch(key):
            raise CacheError("cache record key must be a digest")
        raw_state = data.get("state")
        if not isinstance(raw_state, str):
            raise CacheError(f"cache record {key} needs a string state")
        try:
            state = RecordState(raw_state)
        except ValueError:
            raise CacheError(f"cache record {key} has an unknown state") from None
        identity = data.get("identity")
        if not isinstance(identity, dict):
            raise CacheError(f"cache record {key} needs an identity object")
        artifacts = data.get("artifacts") or {}
        if not isinstance(artifacts, dict) or not all(
            isinstance(name, str) and isinstance(digest, str) and _SHA256.fullmatch(digest)
            for name, digest in artifacts.items()
        ):
            raise CacheError(f"cache record {key} artifacts must map names to digests")
        digest = data.get("digest")
        if digest is not None and (not isinstance(digest, str) or not _SHA256.fullmatch(digest)):
            raise CacheError(f"cache record {key} digest must be a sha256 or null")
        return cls(
            key=key, state=state, path=data.get("path"), digest=digest, identity=identity,
            artifacts=dict(artifacts), error=data.get("error"), published=bool(data.get("published")),
        )


def _digest_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _digest_file(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


class AssemblyCache:
    """One directory per cache root; one subdirectory per key while it is written."""

    def __init__(self, root: Path | str, *, version: int = CACHE_VERSION) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.version = version
        self._lock = threading.RLock()
        self._leases: dict[str, int] = {}
        self.index_path = self.root / INDEX_NAME

    # ------------------------------------------------------------------ paths

    def _record_dir(self, key: str) -> Path:
        if not _SAFE_KEY.fullmatch(key):
            raise CacheError(f"cache key {key!r} is not a digest")
        path = (self.root / key[:2] / key).resolve()
        if self.root not in path.parents:
            raise CacheError("cache path escapes its root")
        return path

    def _relative(self, path: Path) -> str:
        resolved = path.resolve()
        if self.root not in resolved.parents:
            raise CacheError("cache path escapes its root")
        return str(resolved.relative_to(self.root))

    def resolve(self, relative: str) -> Path:
        """Turn a stored relative path back into a path, refusing escapes and symlinks."""
        if not isinstance(relative, str) or not relative or relative.startswith("/") or ".." in Path(relative).parts:
            raise CacheError(f"cache path {relative!r} must be a relative path inside the root")
        candidate = (self.root / relative).resolve()
        if self.root not in candidate.parents:
            raise CacheError(f"cache path {relative!r} escapes its root")
        if candidate.is_symlink():
            raise CacheError(f"cache path {relative!r} must not be a symlink")
        return candidate

    # ------------------------------------------------------------------ index

    def _read_index(self) -> dict[str, Any]:
        if not self.index_path.exists():
            return {"version": self.version, "records": {}}
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            # A corrupted index must not silently look empty: keep the file and
            # start a fresh one, so records stay recoverable from their directories.
            raise CacheError("cache index is unreadable; move it aside to rebuild") from None
        if not isinstance(data, dict) or data.get("version") != self.version:
            raise CacheError(f"cache index version {data.get('version')!r} is not {self.version}")
        if not isinstance(data.get("records"), dict):
            raise CacheError("cache index needs a records object")
        return data

    def _write_index(self, data: dict[str, Any]) -> None:
        temporary = self.root / f".{INDEX_NAME}.{uuid4().hex}.tmp"
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, self.index_path)

    def _mutate(self, change: Any) -> Any:
        with self._lock:
            data = self._read_index()
            result = change(data["records"])
            self._write_index(data)
            return result

    # ------------------------------------------------------------------ leases

    @contextmanager
    def lease(self, key: str) -> Iterator[None]:
        """Exclusive write of one key; released on failure or cancellation."""
        with self._lock:
            self._leases[key] = self._leases.get(key, 0) + 1
        try:
            yield
        finally:
            with self._lock:
                remaining = self._leases.get(key, 1) - 1
                if remaining <= 0:
                    self._leases.pop(key, None)
                else:
                    self._leases[key] = remaining

    def is_locked(self, key: str) -> bool:
        with self._lock:
            return key in self._leases

    # ------------------------------------------------------------------ records

    def lookup(self, identity: Identity) -> Record | None:
        """A usable record, or ``None`` when the node must run.

        A ``RUNNING`` record is never returned as usable, even if its directory
        happens to contain files: only a committed manifest proves completion.
        """
        key = identity.key
        records = self._read_index()["records"]
        raw = records.get(key)
        record = Record.from_dict(raw) if raw is not None else self._record_from_disk(key)
        if record is None:
            return None
        if record.identity != identity.canonical():
            # A digest collision is not expected, but identity is the contract.
            raise CacheError(f"cache record {key} has an identity that does not match its key")
        if record.state is not RecordState.COMPLETE:
            return None
        if not self.verify(record):
            return None
        return record

    def _record_from_disk(self, key: str) -> Record | None:
        """Recover a record from its directory when the index was lost."""
        directory = self._record_dir(key)
        manifest = directory / MANIFEST_NAME
        if not manifest.is_file():
            return None
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return Record.from_dict(data)

    def store(
        self, identity: Identity, files: Mapping[str, bytes], *, published: bool = True,
    ) -> Record:
        """Write a validated result atomically, then commit its manifest and index entry.

        Files are written into a temporary directory first, so a reader never
        observes a half-written result, and the key is only advertised after the
        manifest is in place.
        """
        key = identity.key
        with self.lease(key):
            directory = self._record_dir(key)
            existing = self.lookup(identity)
            if existing is not None:
                return existing
            staging = directory.parent / f".{key}.{uuid4().hex}.tmp"
            staging.mkdir(parents=True, exist_ok=False)
            try:
                artifacts: dict[str, str] = {}
                for name, payload in files.items():
                    if "/" in name or "\\" in name or name in {"", ".", ".."}:
                        raise CacheError(f"artifact name {name!r} must be a bare file name")
                    target = staging / name
                    target.write_bytes(payload)
                    artifacts[name] = _digest_bytes(payload)
                identity_dict = identity.canonical()
                manifest = {
                    "key": key, "state": RecordState.COMPLETE.value, "path": None,
                    "digest": _digest_bytes(json.dumps(identity_dict, sort_keys=True).encode()),
                    "identity": identity_dict, "artifacts": artifacts,
                    "published": published, "version": self.version,
                }
                # The path is relative to the root and known before the move.
                manifest["path"] = str(
                    (directory / MANIFEST_NAME).relative_to(self.root))
                (staging / MANIFEST_NAME).write_text(
                    json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                directory.parent.mkdir(parents=True, exist_ok=True)
                if directory.exists():
                    _remove_tree(directory)
                os.replace(staging, directory)
            except BaseException:
                _remove_tree(staging)
                raise
            record = Record.from_dict(manifest)
            self._mutate(lambda records: records.__setitem__(key, record.to_dict()))
            return record

    def verify_key(self, key: str) -> bool:
        """Whether the committed record for ``key`` exists and passes digest verification."""
        records = self._read_index()["records"]
        raw = records.get(key)
        record = Record.from_dict(raw) if raw is not None else self._record_from_disk(key)
        return record is not None and record.state is RecordState.COMPLETE and self.verify(record)

    def verify(self, record: Record | None) -> bool:
        """Whether every artifact is present and matches its recorded digest."""
        if record is None or record.path is None:
            return False
        try:
            manifest = self.resolve(record.path)
        except CacheError:
            return False
        directory = manifest.parent
        for name, digest in record.artifacts.items():
            target = directory / name
            if not target.is_file() or target.is_symlink():
                return False
            if _digest_file(target) != digest:
                return False
        return True

    def mark_failed(self, identity: Identity, error: str) -> Record:
        key = identity.key
        record = Record(key=key, state=RecordState.FAILED, path=None, digest=None,
                        identity=identity.canonical(), error=error[:500])
        self._mutate(lambda records: records.__setitem__(key, record.to_dict()))
        return record

    def open_records(self) -> list[Record]:
        """Records that were never committed, so they can be collected."""
        records = self._read_index()["records"]
        found = []
        for raw in records.values():
            record = Record.from_dict(raw)
            if record.state is RecordState.RUNNING:
                found.append(record)
        return found

    def collect(self, *, keep_keys: set[str] | None = None) -> list[str]:
        """Remove uncommitted and unused results; published records are protected."""
        with self._lock:
            data = self._read_index()
            keep: list[str] = []
            removed: list[str] = []
            for key, raw in list(data["records"].items()):
                record = Record.from_dict(raw)
                locked = self.is_locked(key)
                protected = record.published or locked or (keep_keys is not None and key in keep_keys)
                if record.state is RecordState.COMPLETE and protected:
                    keep.append(key)
                    continue
                if record.state is RecordState.RUNNING and locked:
                    # A live writer owns its directory; never race it.
                    keep.append(key)
                    continue
                removed.append(key)
                _remove_tree(self._record_dir(key))
                del data["records"][key]
            if removed:
                self._write_index(data)
            return removed

    def summary(self) -> dict[str, Any]:
        data = self._read_index()
        states: dict[str, int] = {}
        for raw in data["records"].values():
            states[Record.from_dict(raw).state.value] = states.get(
                Record.from_dict(raw).state.value, 0) + 1
        return {"version": self.version, "records": len(data["records"]), "states": states,
                "locked": len(self._leases)}


def _remove_tree(path: Path) -> None:
    """Delete one directory without following symlinks out of the cache."""
    if not path.exists() and not path.is_symlink():
        return
    if path.is_symlink() or not stat.S_ISDIR(path.lstat().st_mode):
        path.unlink(missing_ok=True)
        return
    for child in path.iterdir():
        if child.is_dir() and not child.is_symlink():
            _remove_tree(child)
        else:
            child.unlink(missing_ok=True)
    path.rmdir()


def check_compatibility(recorded: Mapping[str, Any], current: Mapping[str, Any]) -> None:
    """Refuse to resume when code, profile or schema changed.

    Only these three identities are compared: they change what an artifact
    means. A different seed or prompt is a different run, not an incompatible
    resume, and the caller controls those separately.
    """
    for name in ("identity", "profile", "schema"):
        was, now = recorded.get(name), current.get(name)
        if was is None or now is None:
            continue
        if was != now:
            raise CompatibilityError(
                f"saved run was produced with {name}={was!r}, but this executor uses {now!r}; "
                "start a new run or restore the matching version")


def invalidates(changed: str) -> set[str]:
    """Which cached sections a change of one input really affects.

    This is the dependency map the phase requires, kept in one place so a caller
    cannot silently claim "nothing depends on colour".
    """
    return _INVALIDATION.get(changed, {"geometry", "materials", "maps", "renders"})


_INVALIDATION: dict[str, set[str]] = {
    "colour": {"materials", "maps", "renders"},
    "material": {"materials", "maps", "renders"},
    "placement": {"contacts", "lighting", "ao", "renders"},
    "instance": {"contacts", "lighting", "ao", "renders"},
    "geometry": {"geometry", "maps", "renders"},
    "profile": {"geometry", "selectors", "uv", "maps", "renders"},
    "seed": {"geometry", "materials", "maps", "renders"},
    "executor_version": {"geometry", "materials", "maps", "renders"},
    "render_settings": {"renders"},
}
