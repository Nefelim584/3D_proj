"""Blender detection and executable validation."""

import os
import re
import subprocess
from pathlib import Path
from typing import Optional

from photo_to_3d.config import BlenderConfig

VERSION_REGEX = re.compile(r"Blender\s+(\d+\.\d+(?:\.\d+)?)", re.IGNORECASE)


class BlenderDetector:
    """Discovers and validates Blender executable installations."""

    @classmethod
    def find_executable(cls, custom_path: Optional[Path] = None) -> Optional[Path]:
        """Finds the Blender binary across custom path, env vars, PATH, and standard OS dirs."""
        return BlenderConfig(executable=Path(custom_path).expanduser() if custom_path else None).resolve_executable()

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
