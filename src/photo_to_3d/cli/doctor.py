"""Environment diagnostics, hardware/driver detection, and dependency verification."""

import os
import platform
import shutil
import subprocess
import sys
import tempfile
from enum import Enum
from pathlib import Path
from typing import Optional

import httpx
from pydantic import BaseModel, Field

from photo_to_3d.blender.detector import BlenderDetector
from photo_to_3d.config import AppConfig


class CheckStatus(str, Enum):
    PASSED = "passed"
    WARNING = "warning"
    FAILED = "failed"


class DiagnosticItem(BaseModel):
    """Result of a single environmental health check."""

    name: str
    category: str
    status: CheckStatus
    message: str
    details: Optional[str] = None
    remedy: Optional[str] = None


class DoctorReport(BaseModel):
    """Aggregate health status of the Photo-to-3D environment."""

    all_passed: bool
    checks: list[DiagnosticItem] = Field(default_factory=list)
    summary: str = ""


class EnvironmentDoctor:
    """Verifies Python runtime, dependencies, Blender headless execution, and AI gateway access."""

    @classmethod
    def check_python(cls) -> DiagnosticItem:
        ver = sys.version_info
        ver_str = f"{ver.major}.{ver.minor}.{ver.micro}"
        if ver >= (3, 12):
            return DiagnosticItem(
                name="Python Runtime",
                category="Runtime",
                status=CheckStatus.PASSED,
                message=f"Python {ver_str} on {platform.system()} ({platform.machine()})",
            )
        return DiagnosticItem(
            name="Python Runtime",
            category="Runtime",
            status=CheckStatus.FAILED,
            message=f"Python {ver_str} is below recommended minimum (>=3.12)",
            remedy="Please upgrade to Python 3.12 or newer.",
        )

    @classmethod
    def check_dependencies(cls) -> DiagnosticItem:
        missing = []
        for pkg in ("pydantic", "PIL", "httpx"):
            try:
                __import__(pkg)
            except ImportError:
                missing.append(pkg)

        if not missing:
            return DiagnosticItem(
                name="Core Dependencies",
                category="Dependencies",
                status=CheckStatus.PASSED,
                message="All required packages available (pydantic, pillow, httpx)",
            )
        return DiagnosticItem(
            name="Core Dependencies",
            category="Dependencies",
            status=CheckStatus.FAILED,
            message=f"Missing required packages: {', '.join(missing)}",
            remedy="Run 'pip install -e .' or 'uv sync' to install project dependencies.",
        )

    @classmethod
    def check_blender(cls, config: Optional[AppConfig] = None) -> DiagnosticItem:
        cfg_exec = config.blender.executable if config and config.blender else None
        blender_bin = cfg_exec or BlenderDetector.find_executable()

        if not blender_bin or not Path(blender_bin).is_file():
            return DiagnosticItem(
                name="Blender 3D Engine",
                category="Engines",
                status=CheckStatus.FAILED,
                message="Blender executable not found on system PATH or default locations",
                remedy="Install Blender (>=4.0) or set PHOTO3D_BLENDER=/path/to/blender.",
            )

        # Validate executable permission
        is_exec, msg = BlenderDetector.validate_executable(Path(blender_bin))
        if not is_exec:
            return DiagnosticItem(
                name="Blender 3D Engine",
                category="Engines",
                status=CheckStatus.FAILED,
                message=f"Blender at {blender_bin} is not executable: {msg}",
                remedy="Ensure executable permissions: chmod +x /path/to/blender.",
            )

        # Test headless version call
        try:
            res = subprocess.run(
                [str(blender_bin), "--background", "--version"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            first_line = res.stdout.strip().splitlines()[0] if res.stdout else "Blender"
            return DiagnosticItem(
                name="Blender 3D Engine",
                category="Engines",
                status=CheckStatus.PASSED,
                message=f"Headless Blender detected: {first_line} ({blender_bin})",
            )
        except Exception as exc:
            return DiagnosticItem(
                name="Blender 3D Engine",
                category="Engines",
                status=CheckStatus.WARNING,
                message=f"Blender found at {blender_bin}, but headless check reported: {exc}",
                details=str(exc),
                remedy="Check GPU drivers, permissions, or terminal sandbox restrictions.",
            )

    @classmethod
    def check_ai_gateways(cls, config: Optional[AppConfig] = None) -> list[DiagnosticItem]:
        results: list[DiagnosticItem] = []

        # 1. Local Ollama check
        ollama_url = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        if not ollama_url.startswith("http"):
            ollama_url = f"http://{ollama_url}"
        try:
            with httpx.Client(timeout=1.0) as client:
                resp = client.get(f"{ollama_url}/api/version")
                if resp.status_code == 200:
                    ver_data = resp.json().get("version", "running")
                    results.append(
                        DiagnosticItem(
                            name="Local Ollama Gateway",
                            category="AI Models",
                            status=CheckStatus.PASSED,
                            message=f"Ollama server reachable at {ollama_url} (v{ver_data})",
                        )
                    )
                else:
                    results.append(
                        DiagnosticItem(
                            name="Local Ollama Gateway",
                            category="AI Models",
                            status=CheckStatus.WARNING,
                            message=f"Ollama responded with HTTP {resp.status_code} at {ollama_url}",
                        )
                    )
        except Exception:
            results.append(
                DiagnosticItem(
                    name="Local Ollama Gateway",
                    category="AI Models",
                    status=CheckStatus.WARNING,
                    message=f"Local Ollama server not responding at {ollama_url}",
                    remedy="Run 'ollama serve' if you intend to use local offline vision/coding models.",
                )
            )

        # 2. Cloud API Keys
        openai_key = os.environ.get("OPENAI_API_KEY")
        gemini_key = os.environ.get("GEMINI_API_KEY")
        anthropic_key = os.environ.get("ANTHROPIC_API_KEY")

        cloud_configured = []
        if openai_key:
            cloud_configured.append("OpenAI")
        if gemini_key:
            cloud_configured.append("Gemini")
        if anthropic_key:
            cloud_configured.append("Anthropic")

        if cloud_configured:
            results.append(
                DiagnosticItem(
                    name="Cloud AI Providers",
                    category="AI Models",
                    status=CheckStatus.PASSED,
                    message=f"Configured API keys: {', '.join(cloud_configured)}",
                )
            )
        else:
            results.append(
                DiagnosticItem(
                    name="Cloud AI Providers",
                    category="AI Models",
                    status=CheckStatus.WARNING,
                    message="No cloud API keys detected in environment (OPENAI_API_KEY, GEMINI_API_KEY)",
                    remedy="Export OPENAI_API_KEY or GEMINI_API_KEY if using cloud AI providers.",
                )
            )

        return results

    @classmethod
    def check_storage_permissions(cls, config: Optional[AppConfig] = None) -> DiagnosticItem:
        base_dir = config.storage.base_dir if config and config.storage else Path("out/sessions")
        try:
            base_dir.mkdir(parents=True, exist_ok=True)
            test_file = base_dir / ".doctor_write_test"
            test_file.write_text("OK", encoding="utf-8")
            test_file.unlink()
            return DiagnosticItem(
                name="Storage Access",
                category="Storage",
                status=CheckStatus.PASSED,
                message=f"Storage directory writable: {base_dir.resolve()}",
            )
        except Exception as exc:
            return DiagnosticItem(
                name="Storage Access",
                category="Storage",
                status=CheckStatus.FAILED,
                message=f"Cannot write to storage path '{base_dir}': {exc}",
                remedy="Verify write permissions for the output directory.",
            )

    @classmethod
    def run_diagnostics(cls, config: Optional[AppConfig] = None) -> DoctorReport:
        """Executes full diagnostic suite and returns DoctorReport."""
        checks: list[DiagnosticItem] = []

        checks.append(cls.check_python())
        checks.append(cls.check_dependencies())
        checks.append(cls.check_blender(config))
        checks.extend(cls.check_ai_gateways(config))
        checks.append(cls.check_storage_permissions(config))

        has_failed = any(c.status == CheckStatus.FAILED for c in checks)
        summary = (
            "Environment is healthy and ready for 3D generation."
            if not has_failed
            else "One or more critical dependencies failed verification."
        )

        return DoctorReport(
            all_passed=not has_failed,
            checks=checks,
            summary=summary,
        )

    @classmethod
    def format_terminal(cls, report: DoctorReport, use_color: bool = True) -> str:
        """Formats the diagnostic report into an attractive terminal output."""
        lines = [
            "============================================================",
            "             Photo-to-3D Studio Doctor Diagnostic          ",
            "============================================================",
            "",
        ]

        icons = {
            CheckStatus.PASSED: "\033[92m[✓]\033[0m" if use_color else "[✓]",
            CheckStatus.WARNING: "\033[93m[!]\033[0m" if use_color else "[!]",
            CheckStatus.FAILED: "\033[91m[✗]\033[0m" if use_color else "[✗]",
        }

        current_category = ""
        for item in report.checks:
            if item.category != current_category:
                current_category = item.category
                lines.append(f"-- {current_category} --")

            icon = icons[item.status]
            lines.append(f"  {icon} {item.name}: {item.message}")
            if item.remedy and item.status != CheckStatus.PASSED:
                indent = "      -> Remedy: "
                lines.append(f"{indent}{item.remedy}")
            lines.append("")

        lines.append("------------------------------------------------------------")
        status_banner = "OVERALL STATUS: READY" if report.all_passed else "OVERALL STATUS: ACTION REQUIRED"
        lines.append(status_banner)
        lines.append(f"Summary: {report.summary}")
        lines.append("============================================================")

        return "\n".join(lines)
