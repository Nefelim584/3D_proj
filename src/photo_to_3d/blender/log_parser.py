"""Parser and error classifier for Blender execution logs."""

import re
from enum import Enum
from typing import Optional

TRACEBACK_PATTERN = re.compile(
    r"(Traceback \(most recent call last\):.*?(?:\n\s*[A-Za-z0-9_.]*(?:Error|Exception):[^\n]*))",
    re.DOTALL,
)

SYNTAX_ERROR_PATTERN = re.compile(r"\s*SyntaxError:[^\n]*")
SEGFAULT_SIGNALS = {139, -11, 134, -6}  # SIGSEGV, SIGABRT

IGNORABLE_LOG_LINES = [
    "ALSA lib",
    "Color management:",
    "Writing: ",
    "Blender quit",
    "Read blend:",
]


class BlenderErrorCategory(str, Enum):
    SYNTAX_ERROR = "syntax_error"
    RUNTIME_EXCEPTION = "runtime_exception"
    TIMEOUT = "timeout"
    CRASH = "crash"
    UNKNOWN = "unknown"


class BlenderLogParser:
    """Parses Blender console outputs, extracts tracebacks, and classifies failure modes."""

    @classmethod
    def extract_traceback(cls, combined_text: str) -> Optional[str]:
        """Extracts the innermost Python traceback from Blender log output."""
        matches = list(TRACEBACK_PATTERN.finditer(combined_text))
        if matches:
            return matches[-1].group(1).strip()
        syntax_match = SYNTAX_ERROR_PATTERN.search(combined_text)
        if syntax_match:
            return syntax_match.group(0).strip()
        return None

    @classmethod
    def classify_error(
        cls, stdout: str, stderr: str, exit_code: int, timed_out: bool = False
    ) -> tuple[BlenderErrorCategory, str]:
        """Determines the failure category and extracts an informative error message."""
        if timed_out:
            return (
                BlenderErrorCategory.TIMEOUT,
                f"Process exceeded allowed timeout (exit code {exit_code})",
            )

        combined = f"{stdout}\n{stderr}"
        tb = cls.extract_traceback(combined)

        if tb:
            if "SyntaxError" in tb:
                return BlenderErrorCategory.SYNTAX_ERROR, tb
            return BlenderErrorCategory.RUNTIME_EXCEPTION, tb

        if exit_code in SEGFAULT_SIGNALS or "Segmentation fault" in combined:
            return (
                BlenderErrorCategory.CRASH,
                f"Blender process crashed with segmentation fault (exit code {exit_code})",
            )

        if exit_code != 0:
            lines = [
                line.strip()
                for line in stderr.splitlines()
                if line.strip() and not any(ign in line for ign in IGNORABLE_LOG_LINES)
            ]
            msg = lines[-1] if lines else f"Process exited with non-zero exit code {exit_code}"
            return BlenderErrorCategory.UNKNOWN, msg

        return BlenderErrorCategory.UNKNOWN, "Unknown error with zero exit code"

    @classmethod
    def clean_logs(cls, text: str) -> str:
        """Removes low-level driver noise from the log output."""
        cleaned_lines = []
        for line in text.splitlines():
            if any(ign in line for ign in IGNORABLE_LOG_LINES):
                continue
            cleaned_lines.append(line)
        return "\n".join(cleaned_lines).strip()
