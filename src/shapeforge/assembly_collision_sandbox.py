"""OS confinement for the short-lived native collision worker.

A separate process with lowered ``rlimit`` values is a resource boundary, not a
security boundary: the worker still inherits the orchestrator's user, its file
system visibility and its network access. This module adds the confinement the
platform can actually enforce, and reports the exact mode so a run is never
mistaken for sandboxed when it is not.

Modes, strongest first:

``macos-sandbox-exec``
    ``/usr/bin/sandbox-exec`` denies network access, confines writes to the
    workspace (plus ``/dev/null``), and blocks file data reads in user homes,
    mounted volumes and temporary directories outside the interpreter,
    source and workspace. Metadata and OS runtime reads remain available.

``linux-bwrap``
    ``bwrap`` with an unshared network namespace, read-only interpreter and
    source binds, and a writable workspace. Used only after a probe proves the
    kernel accepts the namespace setup on this host.

``process``
    No OS confinement, resource limits only. Reported explicitly: it is not an
    isolated run.

Modes other than ``process`` are probe-gated once per process, so an
environment that refuses namespaces or a sandbox profile falls back to
``process`` with a warning instead of failing every collision check. The
selected mode is logged, and :func:`native_isolation_status` exposes it for a
run report.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "IsolationProfile",
    "isolation_profile",
    "log_isolation",
    "native_isolation_status",
    "worker_command",
]

logger = logging.getLogger("shapeforge.assembly_collision")

MACOS_SANDBOX = "macos-sandbox-exec"
LINUX_BUBBLEWRAP = "linux-bwrap"
PROCESS_ONLY = "process"

_PROBE_DEADLINE_SECONDS = 10.0
_logged: set[str] = set()
_probed: IsolationProfile | None = None


@dataclass(frozen=True, slots=True)
class IsolationProfile:
    """What the OS enforces for one collision worker run."""

    mode: str
    detail: str

    @property
    def network_denied(self) -> bool:
        return self.mode in (MACOS_SANDBOX, LINUX_BUBBLEWRAP)

    @property
    def filesystem_confined(self) -> bool:
        return self.mode in (MACOS_SANDBOX, LINUX_BUBBLEWRAP)

    @property
    def os_sandboxed(self) -> bool:
        """True only when the OS, not ``rlimit`` values, constrains the worker."""
        return self.network_denied and self.filesystem_confined

    def describe(self) -> str:
        if self.os_sandboxed:
            return (
                f"OS-confined native collision worker ({self.mode}); network denied, "
                f"writes confined, user data reads restricted: {self.detail}"
            )
        return (
            f"native collision worker is NOT OS-confined ({self.mode}); "
            f"only process separation and resource limits apply: {self.detail}"
        )


def native_isolation_status() -> IsolationProfile:
    """The confinement this process would use, probed once and cached."""
    global _probed
    if _probed is None:
        _probed = _probe_best()
    return _probed


def isolation_profile(workspace: Path) -> IsolationProfile:
    """The confinement for this workspace, keeping a probed mode if it applies.

    A probed ``process`` mode is final; a probed confined mode still needs a
    workspace whose path is safe to embed in a profile.
    """
    status = native_isolation_status()
    if status.mode != MACOS_SANDBOX:
        return status
    if _profile_path_safe(workspace):
        return status
    return IsolationProfile(
        PROCESS_ONLY, "workspace path cannot be embedded in a sandbox-exec profile"
    )


def worker_command(profile: IsolationProfile, workspace: Path) -> list[str]:
    """Build the worker command line for the selected confinement mode."""
    if not sys.executable:
        raise RuntimeError("collision worker interpreter is unavailable")
    # Keep the virtualenv path: ``-I`` derives site-packages from it, and the
    # symlinked target alone would not see the installed native wheels.
    python = sys.executable
    worker = str(Path(__file__).with_name("assembly_collision_worker.py").resolve())
    if profile.mode == MACOS_SANDBOX:
        return ["/usr/bin/sandbox-exec", "-f", _write_macos_profile(workspace), python, "-I", worker]
    if profile.mode == LINUX_BUBBLEWRAP:
        return ["bwrap", *_bwrap_arguments(workspace), python, "-I", worker]
    return [python, "-I", worker]


def log_isolation(profile: IsolationProfile) -> None:
    """Report each mode once per process: silence must not imply confinement."""
    if profile.mode in _logged:
        return
    _logged.add(profile.mode)
    if profile.os_sandboxed:
        logger.info("collision worker isolation: %s", profile.describe())
    else:
        logger.warning("collision worker isolation: %s", profile.describe())


def _probe_best() -> IsolationProfile:
    """Pick and prove the strongest mode this host accepts."""
    if sys.platform == "darwin":
        candidate = _probe_macos()
        if candidate is not None:
            return candidate
        return IsolationProfile(PROCESS_ONLY, "sandbox-exec profile probe failed on this macOS host")
    if sys.platform.startswith("linux"):
        candidate = _probe_bwrap()
        if candidate is not None:
            return candidate
        return IsolationProfile(PROCESS_ONLY, "bubblewrap namespaces are unavailable on this host")
    return IsolationProfile(PROCESS_ONLY, f"no OS confinement is implemented for {sys.platform}")


def _probe_macos() -> IsolationProfile | None:
    sandbox = Path("/usr/bin/sandbox-exec")
    if not (sandbox.is_file() and os.access(sandbox, os.X_OK)):
        return None
    workspace = Path(tempfile.mkdtemp(prefix="shapeforge-collision-probe-"))
    try:
        profile = _write_macos_profile(workspace)
        if not _probe_runs([str(sandbox), "-f", profile], workspace):
            return None
    except (OSError, RuntimeError):
        return None
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
    return IsolationProfile(
        MACOS_SANDBOX, "sandbox-exec denies network and confines file data reads and writes"
    )


def _probe_bwrap() -> IsolationProfile | None:
    if not shutil.which("bwrap"):
        return None
    workspace = Path(tempfile.mkdtemp(prefix="shapeforge-collision-probe-"))
    try:
        if not _probe_runs(["bwrap", *_bwrap_arguments(workspace)], workspace):
            return None
    except (OSError, RuntimeError):
        return None
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
    return IsolationProfile(
        LINUX_BUBBLEWRAP, "bwrap unshares the network and confines writes to the workspace"
    )


def _probe_runs(prefix: list[str], workspace: Path) -> bool:
    """Prove the confinement launches the interpreter and prints a marker."""
    command = [*prefix, sys.executable, "-I", "-c", "print('shapeforge-isolation-probe')"]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=_PROBE_DEADLINE_SECONDS,
            env=_probe_env(workspace),
            cwd=workspace,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return completed.returncode == 0 and "shapeforge-isolation-probe" in completed.stdout


def _probe_env(workspace: Path) -> dict[str, str]:
    env = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL") if os.environ.get(key)}
    env["HOME"] = str(workspace)
    env["TMPDIR"] = str(workspace)
    return env


def _profile_path_safe(path: Path) -> bool:
    """A profile is S-expression source: refuse paths that could alter it."""
    text = str(path)
    return not any(character in text for character in '"\\\n\r') and text.isprintable()


def _write_macos_profile(workspace: Path) -> str:
    """Write the sandbox-exec profile and return its path."""
    if not _profile_path_safe(workspace):
        raise RuntimeError("workspace path cannot be embedded in a sandbox profile")
    real = Path(os.path.realpath(workspace))
    readable = {
        real,
        Path(sys.prefix).resolve(),
        Path(sys.base_prefix).resolve(),
        Path(__file__).resolve().parents[1],
        Path("/System/Library"),
        Path("/Library/Apple/System/Library"),
        Path("/usr/lib"),
        Path("/usr/share"),
        Path("/private/var/db/dyld"),
    }
    if not all(_profile_path_safe(path) for path in readable):
        raise RuntimeError("an interpreter path cannot be embedded in a sandbox profile")
    read_roots = " ".join(f'(subpath "{path}")' for path in sorted(readable))
    profile = workspace / "isolation.sb"
    profile.write_text(
        "\n".join(
            (
                "(version 1)",
                "(allow default)",
                "(deny network*)",
                "(deny file-write*)",
                f'(allow file-write* (literal "/dev/null") (subpath "{real}"))',
                '(deny file-read-data (subpath "/Users") (subpath "/Volumes") (subpath "/private/var/root") '
                '(subpath "/private/tmp") (subpath "/private/var/folders"))',
                f'(allow file-read-data {read_roots} (literal "/dev/null") '
                '(literal "/dev/random") (literal "/dev/urandom") (literal "/private/etc/localtime"))',
                "",
            )
        ),
        encoding="utf-8",
    )
    return str(profile)


def _bwrap_arguments(workspace: Path) -> list[str]:
    """Network isolation, read-only system binds and a writable workspace."""
    real = str(Path(os.path.realpath(workspace)))
    arguments = ["--unshare-net", "--die-with-parent", "--new-session"]
    bound: set[str] = set()
    candidates = ["/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32"]
    candidates.append(str(Path(sys.prefix).resolve()))
    base_prefix = Path(sys.base_prefix).resolve()
    if str(base_prefix) not in candidates:
        candidates.append(str(base_prefix))
    candidates.append(str(Path(__file__).resolve().parents[1]))
    for path in candidates:
        if path in bound or not Path(path).exists():
            continue
        arguments += ["--ro-bind", path, path]
        bound.add(path)
    if not bound:
        raise RuntimeError("bubblewrap cannot bind the paths this install needs")
    arguments += [
        "--tmpfs", "/tmp",
        "--proc", "/proc",
        "--dev", "/dev",
        "--bind", real, real,
        "--chdir", real,
    ]
    return arguments
