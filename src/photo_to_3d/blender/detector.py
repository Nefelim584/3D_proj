"""Blender detection and executable validation."""

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Optional

VERSION_REGEX = re.compile(r"Blender\s+(\d+\.\d+(?:\.\d+)?)", re.IGNORECASE)


class BlenderDetector:
    """Discovers and validates Blender executable installations."""

    @classmethod
    def find_executable(cls, custom_path: Optional[Path] = None) -> Optional[Path]:
        """Finds the Blender binary across custom path, env vars, PATH, and standard OS dirs."""
        if custom_path:
            cand = Path(custom_path).expanduser()
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand

        # Environment variable overrides
        for env_var in ["PHOTO3D_BLENDER", "SHAPEFORGE_BLENDER", "BLENDER_PATH"]:
            val = os.environ.get(env_var)
            if val:
                cand = Path(val).expanduser()
                if cand.is_file() and os.access(cand, os.X_OK):
                    return cand

        # System PATH
        which_path = shutil.which("blender")
        if which_path:
            cand = Path(which_path)
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand

        # Standard macOS locations
        macos_candidates = [
            Path("/opt/homebrew/bin/blender"),
            Path("/Applications/Blender.app/Contents/MacOS/Blender"),
            Path.home() / "Applications/Blender.app/Contents/MacOS/Blender",
        ]
        for cand in macos_candidates:
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand

        # Standard Linux locations
        linux_candidates = [
            Path("/usr/bin/blender"),
            Path("/usr/local/bin/blender"),
            Path("/snap/bin/blender"),
        ]
        for cand in linux_candidates:
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand

        return None

    @classmethod
    def validate_executable(cls, executable: Path) -> tuple[bool, str]:
        """Runs executable with --version and verifies Blender presence and version string."""
        if not executable.is_file():
            return False, f"File does not exist: {executable}"
        if not os.access(executable, os.X_OK):
            return False, f"File is not executable: {executable}"

        try:
            res = subprocess.run(
                [str(executable), "--version"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            combined = (res.stdout or "") + (res.stderr or "")
            match = VERSION_REGEX.search(combined)
            if match:
                version_str = match.group(1)
                return True, f"Blender {version_str}"
            if "Blender" in combined:
                return True, "Blender (version unidentified)"
            return False, f"Executable did not report Blender version: {combined[:200]}"
        except subprocess.TimeoutExpired:
            return False, "Validation timed out after 10s"
        except Exception as exc:
            return False, f"Failed to execute binary: {str(exc)}"
