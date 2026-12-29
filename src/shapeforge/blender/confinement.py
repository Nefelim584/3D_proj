"""OS-level confinement and resource limits for the Blender worker process.

This module builds a launch plan (an optional sandbox wrapper, a clean
environment, and ``setrlimit`` values) and is intentionally free of ``bpy`` so
the host can inspect it before spawning Blender and the daemon can re-derive
the same numbers for a direct launch. Paths interpolated into a Seatbelt
profile are escaped and control characters rejected, because the profile is
itself an authority boundary.

Two mechanisms are supported explicitly:

* macOS: ``sandbox-exec`` with a generated Seatbelt profile that allows writes
  only below the attempt root (plus its private TMPDIR), denies network access,
  and restricts reads to system/Blender locations, the shared per-user caches
  Blender needs, the project source tree and the attempt root, so the home
  directory and other users' data stay unreadable.
* Linux: ``bwrap`` or ``unshare -n`` where available. ``unshare -n`` only
  removes network access, so it is reported as partial, never as fully
  confined.

Limits travel to the worker as environment values and are applied by the
daemon before it reads any request, so a launcher never needs ``preexec_fn``
(which is unsafe in a threaded host such as an asyncio application).

If neither mechanism is usable the worker still runs with the clean
environment and resource limits, and the caller must report it as
``unconfined`` rather than claim isolation.
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

# CPU seconds for a single render/export attempt. Long legitimate renders get
# their own wall deadline from the client; the CPU cap only stops a runaway
# native loop from pinning a core forever.
DEFAULT_CPU_SECONDS = 900
# A single artifact (BLEND/GLB/PNG) may not grow past the artifact budget.
DEFAULT_FILE_BYTES = 512 * 1024 * 1024
DEFAULT_ADDRESS_BYTES = 8 * 1024 * 1024 * 1024
DEFAULT_CORE_BYTES = 0

logger = logging.getLogger("shapeforge.blender.confinement")

MACOS = sys.platform == "darwin"
LINUX = sys.platform.startswith("linux")

ENV_CPU_SECONDS = "SHAPEFORGE_WORKER_CPU_SECONDS"
ENV_FILE_BYTES = "SHAPEFORGE_WORKER_FILE_BYTES"
ENV_ADDRESS_BYTES = "SHAPEFORGE_WORKER_ADDRESS_BYTES"
ENV_CORE_BYTES = "SHAPEFORGE_WORKER_CORE_BYTES"

_MACOS_SYSTEM_READ = (
    "/System", "/Library", "/usr", "/bin", "/sbin", "/private/etc",
    "/private/var/db", "/private/var/select", "/dev", "/opt/homebrew",
)
# Blender reads shared per-user caches below /private/var/folders (font,
# shader and kernel caches). Allowing only that subtree keeps the home
# directory and other users' data unreadable while avoiding a crash.
_MACOS_TEMP_READ = ("/private/var/folders",)
_LINUX_SYSTEM_READ = (
    "/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/etc", "/opt",
)
# Never expose an entire shared root directory just because an executable sits
# directly inside it; fall back to binding only the executable file itself.
_LINUX_NEVER_BIND_DIR = frozenset({
    Path("/"), Path("/home"), Path("/root"), Path("/tmp"), Path("/var"), Path("/var/tmp"),
})


class IsolationUnavailable(RuntimeError):
    """Strict isolation was requested but no supported mechanism is usable."""


class UnsafeProfilePath(ValueError):
    """A path cannot be represented safely in an OS confinement profile."""


@dataclass(frozen=True)
class ResourceLimits:
    cpu_seconds: int = DEFAULT_CPU_SECONDS
    file_bytes: int = DEFAULT_FILE_BYTES
    address_bytes: int = DEFAULT_ADDRESS_BYTES
    core_bytes: int = DEFAULT_CORE_BYTES

    def to_dict(self) -> dict[str, int]:
        return {
            "cpu_seconds": self.cpu_seconds,
            "file_bytes": self.file_bytes,
            "address_bytes": self.address_bytes,
            "core_bytes": self.core_bytes,
        }

    def to_env(self) -> dict[str, str]:
        return {
            ENV_CPU_SECONDS: str(self.cpu_seconds),
            ENV_FILE_BYTES: str(self.file_bytes),
            ENV_ADDRESS_BYTES: str(self.address_bytes),
            ENV_CORE_BYTES: str(self.core_bytes),
        }


@dataclass
class LaunchPlan:
    """The exact argv/env/limits to spawn one confined worker."""

    command: list[str]
    env: dict[str, str]
    limits: ResourceLimits
    mode: str
    confinement: str
    detail: str
    confined: bool
    partial: bool
    root: Path | None = None
    profile_file: Path | None = None
    read_roots: tuple[Path, ...] = field(default_factory=tuple)

    def status(self, *, strict: bool = False) -> dict[str, object]:
        return {
            "mode": self.mode,
            "confinement": self.confinement,
            "enforced": self.confined,
            "partial": self.partial,
            "strict": strict,
            "detail": self.detail,
            "root": str(self.root) if self.root is not None else None,
            "limits": self.limits.to_dict(),
        }


def _project_source_roots() -> tuple[Path, ...]:
    """Read-only code the daemon and its imports need at runtime."""
    here = Path(__file__).resolve()
    # .../src/shapeforge/blender/confinement.py -> .../src
    return (here.parents[2],)


def _executable_read_roots(command: list[str]) -> tuple[Path, ...]:
    """Read-only install directories needed to execute ``command[0]``.

    Portable Blender installs (e.g. extracted tarballs under CI temp dirs or a
    user folder) live outside ``/usr`` and ``/opt`` and carry bundled ``lib/``
    and versioned data directories beside the binary.
    """
    if not command:
        return ()
    raw = command[0]
    candidate = Path(raw)
    if not candidate.is_absolute():
        found = shutil.which(raw)
        if not found:
            return ()
        candidate = Path(found)
    try:
        home_dir: Path | None = Path.home().resolve()
    except RuntimeError:
        home_dir = None
    never_bind = set(_LINUX_NEVER_BIND_DIR)
    for blocked in _LINUX_NEVER_BIND_DIR:
        if blocked.exists():
            never_bind.add(blocked.resolve())
    if home_dir is not None:
        never_bind.add(home_dir)
    roots: list[Path] = []
    for target in (candidate, candidate.resolve()):
        parent = target.parent
        if not parent.exists():
            continue
        if parent in never_bind or parent.resolve() in never_bind:
            if target.exists():
                roots.append(target)
        else:
            roots.append(parent)
    return tuple(dict.fromkeys(roots))


def _path_is_covered(path: Path, roots: tuple[Path, ...]) -> bool:
    """Return True when ``path`` equals or lies inside any already-bound root."""
    return any(path == base or path.is_relative_to(base) for base in roots)


def clean_environment(*, home: Path | None, temp: Path | None, project_src: Path | None) -> dict[str, str]:
    """Rebuild the worker environment instead of inheriting caller secrets."""
    env = {
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONHASHSEED": "0",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TZ": "UTC",
    }
    if home is not None:
        env["HOME"] = str(home)
    if temp is not None:
        env["TMPDIR"] = str(temp)
        env["TMP"] = str(temp)
        env["TEMP"] = str(temp)
    if project_src is not None:
        env["PYTHONPATH"] = str(project_src)
    libgl_software = os.environ.get("LIBGL_ALWAYS_SOFTWARE")
    if libgl_software is not None and libgl_software.strip().lower() in {"0", "1", "true", "false"}:
        env["LIBGL_ALWAYS_SOFTWARE"] = libgl_software.strip()
    return env


def _seatbelt_string(value: object) -> str:
    """Escape a path for a Seatbelt string literal, or reject it.

    The profile is a code-like authority boundary: an interpolated path must
    not be able to close its own literal and add a rule. Seatbelt accepts
    ``\\`` and ``\"`` escapes, so those two characters are escaped and every
    other control character (including newlines) is rejected outright rather
    than relying on parser behaviour.
    """
    text = str(value)
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in text):
        raise UnsafeProfilePath(f"path contains a control character: {text!r}")
    return text.replace("\\", "\\\\").replace('"', '\\"')


def macos_profile(root: Path, read_roots: tuple[Path, ...], temp: Path | None = None) -> str:
    """Seatbelt profile: writable only below ``root``, network denied.

    Raises :class:`UnsafeProfilePath` when an interpolated path cannot be
    quoted safely; the caller must then report confinement as unavailable
    instead of writing a profile that grants more than intended.
    """
    write_paths: list[Path] = [root]
    if temp is not None:
        write_paths.append(temp)
    reads = list(_MACOS_SYSTEM_READ) + list(_MACOS_TEMP_READ)
    reads.extend(str(path) for path in read_roots)
    reads.extend(str(path) for path in write_paths)
    read_rules = "\n".join(f'    (subpath "{_seatbelt_string(path)}")' for path in reads)
    write_rules = "\n".join(f'    (subpath "{_seatbelt_string(path)}")' for path in write_paths)
    return (
        "(version 1)\n"
        "(allow default)\n"
        "(deny network*)\n"
        "(deny file-write*)\n"
        "(allow file-write*\n"
        f"{write_rules}\n"
        ")\n"
        "(deny file-read*\n"
        '    (subpath "/Users")\n'
        '    (subpath "/private/var/root")\n'
        '    (subpath "/Volumes")\n'
        ")\n"
        "(allow file-read*\n"
        f"{read_rules}\n"
        ")\n"
    )


def plan_launch(
    command: list[str],
    *,
    root: Path | None,
    require_isolation: bool = False,
    limits: ResourceLimits | None = None,
    env: dict[str, str] | None = None,
) -> LaunchPlan:
    """Build a confined launch plan for ``command``.

    ``root`` is the only writable location when confinement works. Without a
    root the profile is not an assembly workspace, so no sandbox is claimed.
    """
    limits = limits or ResourceLimits()
    if env is None:
        home = root / "home" if root is not None else None
        temp = root / "tmp" if root is not None else None
        env = clean_environment(home=home, temp=temp, project_src=_project_source_roots()[0])

    if root is None:
        return LaunchPlan(
            command=list(command), env=env, limits=limits, mode="default",
            confinement="disabled", confined=False, partial=False,
            detail="no assembly workspace; the worker is not confined",
        )

    read_roots = _project_source_roots()
    temp = root / "tmp"
    profile_error: str | None = None
    if MACOS:
        if shutil.which("sandbox-exec") is not None:
            try:
                profile_text = macos_profile(root, read_roots, temp)
            except UnsafeProfilePath as exc:
                # A profile we cannot write safely is not a profile: never fall
                # through to a weaker sandbox silently. Record why and let the
                # strict check below decide whether to fail closed.
                profile_error = f"sandbox profile could not be written safely: {exc}"
                logger.warning("%s", profile_error)
            else:
                profile_path = root / "sandbox.sb"
                profile_path.write_text(profile_text, encoding="utf-8")
                return LaunchPlan(
                    command=["sandbox-exec", "-f", str(profile_path), *command],
                    env=env, limits=limits, mode="assembly",
                    confinement="macos-sandbox-exec", confined=True, partial=False,
                    detail=(
                        "sandbox-exec: network denied; writes allowed only under the attempt root "
                        "and its private TMPDIR; reads limited to system/Blender paths, shared "
                        "per-user caches under /private/var/folders, project source and the "
                        "attempt root, so the home directory and other users' data are unreadable"
                    ),
                    root=root, profile_file=profile_path, read_roots=read_roots,
                )
    elif LINUX:
        if shutil.which("bwrap") is not None:
            bwrap = ["bwrap", "--unshare-all", "--die-with-parent", "--dev", "/dev", "--proc", "/proc"]
            bound: list[Path] = []
            for sys_path in _LINUX_SYSTEM_READ:
                p = Path(sys_path)
                if p.exists():
                    bwrap.extend(["--ro-bind", sys_path, sys_path])
                    bound.append(p)
            exe_roots = _executable_read_roots(command)
            extra_bound: list[Path] = []
            for root_path in (*read_roots, *exe_roots):
                if root_path == root or root_path.is_relative_to(root):
                    continue
                if _path_is_covered(root_path, tuple(bound)):
                    continue
                bwrap.extend(["--ro-bind", str(root_path), str(root_path)])
                bound.append(root_path)
                extra_bound.append(root_path)
            bwrap.extend(["--bind", str(root), str(root), "--chdir", str(root)])
            if command and not Path(command[0]).is_absolute() and exe_roots:
                exe_dir = str(exe_roots[0] if exe_roots[0].is_dir() else exe_roots[0].parent)
                path_entries = env.get("PATH", "").split(os.pathsep) if env.get("PATH") else []
                if exe_dir not in path_entries:
                    env = {**env, "PATH": os.pathsep.join([*path_entries, exe_dir])}
            mounted_read_roots = tuple(dict.fromkeys((*read_roots, *extra_bound)))
            return LaunchPlan(
                command=[*bwrap, *command], env=env, limits=limits, mode="assembly",
                confinement="bwrap", confined=True, partial=False,
                detail="bwrap: new network/user/mount namespaces, read-only system, writable attempt root",
                root=root, read_roots=mounted_read_roots,
            )
        if shutil.which("unshare") is not None:
            return LaunchPlan(
                command=["unshare", "-n", *command], env=env, limits=limits, mode="assembly",
                confinement="unshare-net", confined=False, partial=True,
                detail=(
                    "unshare -n: network namespaces only; the filesystem is NOT confined "
                    "and this is not reported as isolated"
                ),
                root=root, read_roots=read_roots,
            )

    if require_isolation:
        reason = profile_error or (
            "no supported OS confinement is available; install bwrap or run on macOS "
            "with sandbox-exec"
        )
        raise IsolationUnavailable(f"{reason}; refusing to run without strict isolation")

    return LaunchPlan(
        command=list(command), env=env, limits=limits, mode="assembly",
        confinement="unconfined", confined=False, partial=False,
        detail=profile_error or (
            "no supported OS confinement (sandbox-exec/bwrap/unshare) is available; "
            "the worker runs with a clean environment and resource limits only"
        ),
        root=root, read_roots=read_roots,
    )
