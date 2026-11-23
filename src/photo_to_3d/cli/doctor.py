"""Environment diagnostics, hardware/driver detection, and dependency verification."""

import os
import platform
import subprocess
import sys
from enum import StrEnum
from pathlib import Path

import httpx
from pydantic import BaseModel, Field

from photo_to_3d.blender.detector import BlenderDetector
from photo_to_3d.config import AppConfig


class CheckStatus(StrEnum):
    PASSED = "passed"
    WARNING = "warning"
    FAILED = "failed"


class DiagnosticItem(BaseModel):
    """Result of a single environmental health check."""

    name: str
    category: str
    status: CheckStatus
    message: str
    details: str | None = None
    remedy: str | None = None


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
    def check_blender(cls, config: AppConfig | None = None) -> DiagnosticItem:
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
    def check_ai_gateways(cls, config: AppConfig | None = None) -> list[DiagnosticItem]:
        results: list[DiagnosticItem] = []
        config = config or AppConfig.from_env()
        provider = config.models.provider.lower().strip()

        if provider in {"local", "ollama"}:
            ollama_url = config.models.base_url or os.environ.get(
                "OLLAMA_HOST", "http://localhost:11434"
            )
            ollama_url = ollama_url.removesuffix("/v1").rstrip("/")
            try:
                with httpx.Client(timeout=1.0) as client:
                    version = client.get(f"{ollama_url}/api/version")
                    tags = client.get(f"{ollama_url}/api/tags")
                if version.status_code == 200 and tags.status_code == 200:
                    names = {
                        item.get("name")
                        for item in tags.json().get("models", [])
                        if item.get("name")
                    }
                    # Only the vision model is ever requested; compilation is deterministic.
                    requested = {config.models.vision_model}
                    missing = sorted(requested - names) if names else sorted(requested)
                    status = CheckStatus.WARNING if missing else CheckStatus.PASSED
                    results.append(
                        DiagnosticItem(
                            name="Configured AI Gateway",
                            category="AI Models",
                            status=status,
                            message=(
                                f"Ollama reachable at {ollama_url}; "
                                f"requested vision model: {config.models.vision_model}"
                            ),
                            remedy=(
                                f"Pull missing Ollama models: {', '.join(missing)}."
                                if missing
                                else None
                            ),
                        )
                    )
                else:
                    raise RuntimeError(
                        f"version={version.status_code}, tags={tags.status_code}"
                    )
            except Exception as exc:
                results.append(
                    DiagnosticItem(
                        name="Configured AI Gateway",
                        category="AI Models",
                        # The gateway is the only source of analysis: without it no
                        # session can run, so this is a blocker rather than a warning.
                        status=CheckStatus.FAILED,
                        message=f"Ollama gateway check failed: {exc}",
                        remedy="Run 'ollama serve' and pull the configured vision model.",
                    )
                )
        elif provider in {"openai", "gemini"}:
            try:
                config.models.resolve_vision_model()
            except ValueError as exc:
                results.append(
                    DiagnosticItem(
                        name="Configured Vision Model",
                        category="AI Models",
                        status=CheckStatus.FAILED,
                        message=str(exc),
                        remedy="Set PHOTO3D_VISION_MODEL or pass --vision-model.",
                    )
                )
            if not config.models.api_key:
                results.append(
                    DiagnosticItem(
                        name="Configured AI Gateway",
                        category="AI Models",
                        status=CheckStatus.FAILED,
                        message=f"Provider '{provider}' has no API key.",
                        remedy=(
                            "Set OPENAI_API_KEY or GEMINI_API_KEY, or use PHOTO3D_API_KEY."
                        ),
                    )
                )
            else:
                try:
                    with httpx.Client(timeout=3.0) as client:
                        if provider == "openai":
                            base_url = (
                                config.models.base_url or "https://api.openai.com/v1"
                            ).rstrip("/")
                            response = client.get(
                                f"{base_url}/models",
                                headers={"Authorization": f"Bearer {config.models.api_key}"},
                            )
                        else:
                            response = client.get(
                                "https://generativelanguage.googleapis.com/v1beta/models",
                                params={"key": config.models.api_key},
                            )
                    if response.status_code >= 400:
                        raise RuntimeError(f"provider returned HTTP {response.status_code}")
                    results.append(
                        DiagnosticItem(
                            name="Configured AI Gateway",
                            category="AI Models",
                            status=CheckStatus.PASSED,
                            message=(
                                f"Provider '{provider}' reachable; requested vision model: "
                                f"{config.models.vision_model}."
                            ),
                        )
                    )
                except Exception as exc:
                    results.append(
                        DiagnosticItem(
                            name="Configured AI Gateway",
                            category="AI Models",
                            status=CheckStatus.FAILED,
                            message=f"Provider '{provider}' credential probe failed: {exc}",
                            remedy="Verify the API key, endpoint, and requested vision model identifier.",
                        )
                    )
        else:
            results.append(
                DiagnosticItem(
                    name="Configured AI Gateway",
                    category="AI Models",
                    status=CheckStatus.PASSED if provider == "mock" else CheckStatus.FAILED,
                    message=f"Configured provider: {provider}",
                    remedy="Choose local, ollama, openai, gemini, or mock.",
                )
            )

        return results

    @classmethod
    def check_storage_permissions(cls, config: AppConfig | None = None) -> DiagnosticItem:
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
    def run_diagnostics(cls, config: AppConfig | None = None) -> DoctorReport:
        """Executes full diagnostic suite and returns DoctorReport."""
        checks: list[DiagnosticItem] = []

        checks.append(cls.check_python())
        checks.append(cls.check_dependencies())
        checks.append(cls.check_blender(config))
        checks.extend(cls.check_ai_gateways(config))
        checks.append(cls.check_storage_permissions(config))

        has_failed = any(c.status == CheckStatus.FAILED for c in checks)
        has_warnings = any(c.status == CheckStatus.WARNING for c in checks)
        if has_failed:
            summary = "One or more critical dependencies failed verification."
        elif has_warnings:
            summary = "Environment is usable, but some checks reported warnings."
        else:
            summary = "Environment is healthy and ready for 3D generation."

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
