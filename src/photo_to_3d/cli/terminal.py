"""Terminal formatting, step indicators, and execution summary banners."""

import os
import sys
from typing import Optional

from photo_to_3d.models.common import PipelineStatus
from photo_to_3d.models.output import PipelineOutput


class TerminalUI:
    """Provides formatted colored output, progress steps, and summary banners."""

    def __init__(self, use_color: Optional[bool] = None) -> None:
        if use_color is None:
            # Auto-detect terminal color support
            self.use_color = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
        else:
            self.use_color = use_color

    def color(self, text: str, color_code: str) -> str:
        if not self.use_color:
            return text
        return f"\033[{color_code}m{text}\033[0m"

    def green(self, text: str) -> str:
        return self.color(text, "92")

    def yellow(self, text: str) -> str:
        return self.color(text, "93")

    def red(self, text: str) -> str:
        return self.color(text, "91")

    def cyan(self, text: str) -> str:
        return self.color(text, "96")

    def bold(self, text: str) -> str:
        return self.color(text, "1")

    def header(self, title: str) -> None:
        bar = "=" * 60
        print(f"\n{self.cyan(bar)}")
        print(f"  {self.bold(title)}")
        print(f"{self.cyan(bar)}\n")

    def step_start(self, step_num: int, total_steps: int, stage_name: str, description: str) -> None:
        badge = f"[{step_num}/{total_steps}]"
        print(f"{self.cyan(badge)} {self.bold(stage_name)}: {description}...")

    def step_done(self, stage_name: str, elapsed_seconds: float, status: str = "ok") -> None:
        icon = self.green("✓") if status == "ok" else self.yellow("⚠")
        print(f"  {icon} {stage_name} done in {elapsed_seconds:.2f}s\n")

    def print_result_summary(self, output: PipelineOutput, report_path: Optional[str] = None) -> None:
        bar = "------------------------------------------------------------"
        print(bar)

        status_str = output.status.value.upper()
        if output.status == PipelineStatus.SUCCESS:
            badge = self.green(f"[✓ SUCCESS]")
        elif output.status == PipelineStatus.REJECTED:
            badge = self.yellow(f"[⚠ REJECTED]")
        elif output.status == PipelineStatus.CANCELLED:
            badge = self.yellow(f"[⚠ CANCELLED]")
        else:
            badge = self.red(f"[✗ FAILED]")

        print(f"Session:   {output.session_id}")
        print(f"Status:    {badge}")
        print(f"Duration:  {output.execution_time_seconds:.2f}s")

        if output.error_message:
            print(f"Reason:    {self.red(output.error_message)}")

        if output.model_path and output.model_path.is_file():
            print(f"3D Model:  {self.green(str(output.model_path.resolve()))}")

        if output.blend_path and output.blend_path.is_file():
            print(f"Blend:     {str(output.blend_path.resolve())}")

        if output.renders:
            print(f"Renders:   {len(output.renders)} image(s) generated")
            for r in output.renders[:3]:
                print(f"           - {r.view_name.value}: {r.path.name}")
            if len(output.renders) > 3:
                print(f"           - ... and {len(output.renders) - 3} more")

        if report_path:
            print(f"Report:    {self.cyan(report_path)}")

        if output.manifest_path and output.manifest_path.is_file():
            print(f"Manifest:  {str(output.manifest_path.resolve())}")

        print(bar)
