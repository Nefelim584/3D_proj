"""Parser and error classifier for Blender execution logs."""

import re
from enum import StrEnum

TRACEBACK_PATTERN = re.compile(
    r"(Traceback \(most recent call last\):.*?(?:\n\s*[A-Za-z0-9_.]*(?:Error|Exception):[^\n]*))",
    re.DOTALL,
)

SYNTAX_ERROR_PATTERN = re.compile(r"\s*SyntaxError:[^\n]*")
SEGFAULT_CODES = {139, -11}
ABORT_CODES = {134, -6}

IGNORABLE_LOG_LINES = [
    "ALSA lib",
    "Color management:",
    "Writing: ",
    "Blender quit",
    "Read blend:",
]


class BlenderErrorCategory(StrEnum):
    SYNTAX_ERROR = "syntax_error"
    RUNTIME_EXCEPTION = "runtime_exception"
    TIMEOUT = "timeout"
    CRASH = "crash"
    UNKNOWN = "unknown"


class BlenderLogParser:
    """Parses Blender console outputs, extracts tracebacks, and classifies failure modes."""

    @classmethod
    def extract_traceback(cls, combined_text: str) -> str | None:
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

        aborted = exit_code in ABORT_CODES
        if aborted or exit_code in SEGFAULT_CODES or "Segmentation fault" in combined:
            reason = "aborted (SIGABRT)" if aborted else "crashed with segmentation fault"
            message = f"Blender process {reason} (exit code {exit_code})"
            detail = cls.clean_logs(f"{stdout[-1024:]}\n{stderr[-1024:]}")
            return BlenderErrorCategory.CRASH, f"{message}:\n{detail}" if detail else message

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
