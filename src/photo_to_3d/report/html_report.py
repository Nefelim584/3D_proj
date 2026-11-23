"""Interactive HTML summary report generator for Photo-to-3D session inspection."""

import html
import json
import math
from pathlib import Path
from typing import Any


def format_metric(value: Any, digits: int = 2, fallback: str = "N/A") -> str:
    """Format a manifest number defensively.

    Manifests are read from disk and may legitimately carry nulls, or text written
    by an older version, so a missing metric must not abort report generation.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return fallback
    if not math.isfinite(value):
        return fallback
    return f"{value:.{digits}f}"


def _mapping(value: Any) -> dict[str, Any]:
    """Return a manifest field as a mapping, tolerating unexpected shapes."""
    return value if isinstance(value, dict) else {}


class HtmlReportGenerator:
    """Generates a standalone, interactive HTML inspection report for a generation session."""

    @classmethod
    def generate(
        cls,
        session_dir: Path,
        output_file: Path | None = None,
    ) -> Path:
        """Reads session manifest and artifacts, producing an interactive HTML report."""
        if not session_dir.is_dir():
            raise FileNotFoundError(f"Session directory does not exist: {session_dir}")

        manifest_file = session_dir / "session_manifest.json"
        manifest_data: dict[str, Any] = {}
        if manifest_file.is_file():
            try:
                manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
            except Exception:
                pass

        session_id = str(manifest_data.get("session_id") or session_dir.name)
        status = str(manifest_data.get("status") or "unknown").upper()
        exec_time = manifest_data.get("execution_time_seconds", 0.0)
        error_msg = manifest_data.get("error_message")
        stage_timings = _mapping(manifest_data.get("stage_timings"))
        stages_executed = manifest_data.get("stages_executed") or []
        metadata = _mapping(manifest_data.get("metadata"))
        degradations = manifest_data.get("degradations") or []
        silhouette_iou = manifest_data.get("silhouette_iou")
        silhouette_iou_by_view = _mapping(manifest_data.get("silhouette_iou_by_view"))

        # Status badge color
        badge_class = "badge-success"
        if status in ("REJECTED", "CANCELLED"):
            badge_class = "badge-warning"
        elif status == "FAILED":
            badge_class = "badge-danger"

        # Locate assets relative to session directory
        model_rel = "model.glb" if (session_dir / "model.glb").is_file() else None
        renders_dir = session_dir / "renders"
        render_images = []
        if renders_dir.is_dir():
            for f in sorted(renders_dir.iterdir()):
                if f.is_file() and f.suffix.lower() in {".png", ".jpg", ".webp", ".gif"}:
                    render_images.append(f"renders/{f.name}")

        # Input photos
        inputs_dir = session_dir / "inputs"
        input_images = []
        if inputs_dir.is_dir():
            for f in sorted(inputs_dir.iterdir()):
                if f.is_file() and f.suffix.lower() in {".png", ".jpg", ".webp"}:
                    input_images.append(f"inputs/{f.name}")

        # Critic details
        critic_eval = _mapping(metadata.get("critic_evaluation")) or None
        critic_comparisons = []
        critic_dir = session_dir / "artifacts" / "critic"
        if critic_dir.is_dir():
            for f in sorted(critic_dir.iterdir()):
                if f.is_file() and f.suffix.lower() in {".png", ".jpg", ".webp"}:
                    critic_comparisons.append(f"artifacts/critic/{f.name}")

        # Python script code
        script_file = session_dir / "artifacts" / "scene_refined.py"
        if not script_file.is_file():
            script_file = session_dir / "artifacts" / "scene.py"
        code_str = ""
        if script_file.is_file():
            try:
                code_str = script_file.read_text(encoding="utf-8")
            except Exception:
                pass

        # Pipeline log
        log_file = session_dir / "logs" / "pipeline.log"
        log_content = ""
        if log_file.is_file():
            try:
                log_content = log_file.read_text(encoding="utf-8")
            except Exception:
                pass

        # Build HTML content
        dest_file = output_file or (session_dir / "report.html")

        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Photo-to-3D Studio Report - {html.escape(session_id)}</title>
    <!-- Google Model Viewer component for interactive 3D inspection -->
    <script type="module" src="https://ajax.googleapis.com/ajax/libs/model-viewer/3.4.0/model-viewer.min.js"></script>
    <style>
        :root {{
            --bg: #0f1117;
            --surface: #1a1d27;
            --surface-hover: #232736;
            --border: #2e3447;
            --text-primary: #f0f3f8;
            --text-secondary: #9aa3b8;
            --accent: #3b82f6;
            --success: #10b981;
            --warning: #f59e0b;
            --danger: #ef4444;
            --font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            background-color: var(--bg);
            color: var(--text-primary);
            font-family: var(--font-family);
            line-height: 1.5;
            padding: 2rem 1rem;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
        }}
        header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding-bottom: 1.5rem;
            border-bottom: 1px solid var(--border);
            margin-bottom: 2rem;
            flex-wrap: wrap;
            gap: 1rem;
        }}
        h1 {{ font-size: 1.75rem; font-weight: 700; }}
        .badge {{
            display: inline-block;
            padding: 0.35rem 0.85rem;
            border-radius: 9999px;
            font-size: 0.875rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}
        .badge-success {{ background: rgba(16, 185, 129, 0.2); color: var(--success);
                          border: 1px solid var(--success); }}
        .badge-warning {{ background: rgba(245, 158, 11, 0.2); color: var(--warning);
                          border: 1px solid var(--warning); }}
        .badge-danger {{ background: rgba(239, 68, 68, 0.2); color: var(--danger); border: 1px solid var(--danger); }}
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
            margin-bottom: 2rem;
        }}
        .card {{
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 1.25rem;
        }}
        .card h2 {{
            font-size: 1.15rem;
            margin-bottom: 1rem;
            color: var(--accent);
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }}
        .metric-title {{ font-size: 0.8rem; color: var(--text-secondary); text-transform: uppercase; }}
        .metric-val {{ font-size: 1.5rem; font-weight: 700; margin-top: 0.25rem; }}
        .alert-error {{
            background: rgba(239, 68, 68, 0.15);
            border: 1px solid var(--danger);
            color: #fca5a5;
            padding: 1rem;
            border-radius: 8px;
            margin-bottom: 2rem;
        }}
        .section-grid {{
            display: grid;
            grid-template-columns: 1fr;
            gap: 2rem;
            margin-bottom: 2rem;
        }}
        @media(min-width: 900px) {{
            .viewer-layout {{ display: grid; grid-template-columns: 1.4fr 1fr; gap: 1.5rem; }}
        }}
        model-viewer {{
            width: 100%;
            height: 480px;
            background: #141722;
            border-radius: 6px;
            border: 1px solid var(--border);
        }}
        .gallery {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
            gap: 0.75rem;
        }}
        .gallery-item {{
            background: #141722;
            border: 1px solid var(--border);
            border-radius: 6px;
            overflow: hidden;
            text-align: center;
        }}
        .gallery-item img {{
            width: 100%;
            height: 140px;
            object-fit: cover;
            display: block;
        }}
        .gallery-item span {{
            display: block;
            padding: 0.4rem;
            font-size: 0.75rem;
            color: var(--text-secondary);
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.9rem;
        }}
        th, td {{
            padding: 0.75rem;
            text-align: left;
            border-bottom: 1px solid var(--border);
        }}
        th {{ color: var(--text-secondary); font-weight: 600; }}
        pre {{
            background: #13151f;
            border: 1px solid var(--border);
            border-radius: 6px;
            padding: 1rem;
            font-size: 0.825rem;
            overflow-x: auto;
            max-height: 400px;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        }}
        .comparison-img {{
            width: 100%;
            border-radius: 6px;
            border: 1px solid var(--border);
            margin-bottom: 1rem;
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <div>
                <h1>Photo-to-3D Studio</h1>
                <p style="color: var(--text-secondary); font-size: 0.9rem; margin-top: 0.25rem;">
                    Session: <code>{html.escape(session_id)}</code>
                </p>
            </div>
            <div>
                <span class="badge {badge_class}">{html.escape(status)}</span>
            </div>
        </header>
"""

        # Error notification banner if failed or rejected
        if error_msg:
            html_content += f"""
        <div class="alert-error">
            <strong>Pipeline Notification:</strong> {html.escape(error_msg)}
        </div>
"""

        if degradations:
            degradation_items = "".join(
                f"<li>{html.escape(str(item))}</li>" for item in degradations
            )
            html_content += f"""
        <div class="alert-error" style="border-color: var(--warning); color: #fcd34d;">
            <strong>Stage degradations:</strong>
            <ul>{degradation_items}</ul>
        </div>
"""

        # Top Key Metrics
        total_renders_count = len(render_images)
        critic_score_str = format_metric(critic_eval.get("overall_score")) if critic_eval else "N/A"
        silhouette_iou_str = format_metric(silhouette_iou)

        html_content += f"""
        <div class="metrics-grid">
            <div class="card">
                <div class="metric-title">Execution Time</div>
                <div class="metric-val">{format_metric(exec_time, digits=3, fallback="—")}s</div>
            </div>
            <div class="card">
                <div class="metric-title">Stages Executed</div>
                <div class="metric-val">{len(stages_executed)} / 6</div>
            </div>
            <div class="card">
                <div class="metric-title">Render Projections</div>
                <div class="metric-val">{total_renders_count}</div>
            </div>
            <div class="card">
                <div class="metric-title">Silhouette IoU</div>
                <div class="metric-val">{silhouette_iou_str}</div>
            </div>
            <div class="card">
                <div class="metric-title">Categorical Critic</div>
                <div class="metric-val">{critic_score_str}</div>
            </div>
        </div>
"""

        # Section 1: 3D Model Viewer & Preview Renders
        if model_rel or render_images:
            html_content += """
        <div class="card" style="margin-bottom: 2rem;">
            <h2>Interactive 3D Inspection & Renders</h2>
            <div class="viewer-layout">
"""
            if model_rel:
                html_content += f"""
                <div>
                    <model-viewer
                        src="{html.escape(model_rel)}"
                        alt="3D Reconstructed Model"
                        auto-rotate
                        camera-controls
                        shadow-intensity="1"
                        exposure="1.0"
                    ></model-viewer>
                    <p style="text-align: center; margin-top: 0.5rem; font-size: 0.8rem; color: var(--text-secondary);">
                        Left click: Orbit | Right click: Pan | Scroll: Zoom
                    </p>
                </div>
"""
            else:
                html_content += """
                <div style="display:flex; align-items:center; justify-content:center;
                            height:300px; background:#141722; border-radius:6px;">
                    <p style="color:var(--text-secondary)">No 3D GLB model file was generated for this session.</p>
                </div>
"""

            # Render gallery column
            html_content += """
                <div>
                    <h3 style="font-size: 0.9rem; color: var(--text-secondary);
                               margin-bottom: 0.75rem;">Rendered Views</h3>
                    <div class="gallery">
"""
            for r_path in render_images:
                label = Path(r_path).stem.replace("render_", "").replace("_", " ").title()
                safe_path = html.escape(r_path)
                safe_label = html.escape(label)
                html_content += f"""
                        <div class="gallery-item">
                            <img src="{safe_path}" alt="{safe_label}" loading="lazy">
                            <span>{safe_label}</span>
                        </div>
"""
            html_content += """
                    </div>
                </div>
            </div>
        </div>
"""

        # Section 2: Visual Critic Feedback & Side-by-Side Comparisons
        if critic_eval or critic_comparisons:
            html_content += """
        <div class="card" style="margin-bottom: 2rem;">
            <h2>Visual Critic Evaluation</h2>
"""
            if critic_eval:
                summary = str(critic_eval.get("summary") or "")
                prop_s = format_metric(critic_eval.get("proportions_score"))
                col_s = format_metric(critic_eval.get("color_fidelity_score"))
                det_s = format_metric(critic_eval.get("detail_score"))
                ref_applied = metadata.get("refinement_applied", False)

                html_content += f"""
            <div style="background: #141722; padding: 1rem; border-radius: 6px; margin-bottom: 1.25rem;">
                <p><strong>Critic Summary:</strong> {html.escape(summary)}</p>
                <div style="display: flex; gap: 1.5rem; margin-top: 0.75rem; font-size: 0.85rem;">
                    <span>Proportions: <strong>{prop_s}</strong></span>
                    <span>Color Fidelity: <strong>{col_s}</strong></span>
                    <span>Detail: <strong>{det_s}</strong></span>
                    <span>Refinement Applied: <strong>{'Yes' if ref_applied else 'No'}</strong></span>
                </div>
            </div>
"""
                if silhouette_iou_by_view:
                    view_rows = "".join(
                        f"<li>{html.escape(str(view))}: {format_metric(score, digits=3)}</li>"
                        for view, score in sorted(silhouette_iou_by_view.items())
                    )
                    html_content += f"""
            <div style="font-size: 0.85rem; color: var(--text-secondary);">
                <strong>Objective silhouette IoU by view:</strong>
                <ul>{view_rows}</ul>
            </div>
"""
            # Comparisons gallery
            if critic_comparisons:
                html_content += """
            <h3 style="font-size: 0.9rem; color: var(--text-secondary);
                       margin-bottom: 0.75rem;">Side-by-Side Photo vs 3D Comparisons</h3>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 1rem;">
"""
                for c_path in critic_comparisons:
                    html_content += f"""
                <div>
                    <img class="comparison-img" src="{html.escape(c_path)}" alt="Comparison" loading="lazy">
                </div>
"""
                html_content += """
            </div>
"""
            html_content += """
        </div>
"""

        # Section 3: Input Photographs Gallery
        if input_images:
            html_content += """
        <div class="card" style="margin-bottom: 2rem;">
            <h2>Source Input Photographs</h2>
            <div class="gallery" style="grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));">
"""
            for in_path in input_images:
                safe_path = html.escape(in_path)
                safe_label = html.escape(Path(in_path).name)
                html_content += f"""
                <div class="gallery-item">
                    <img src="{safe_path}" alt="{safe_label}" loading="lazy" style="height: 180px;">
                    <span>{safe_label}</span>
                </div>
"""
            html_content += """
            </div>
        </div>
"""

        # Section 4: Stage Timings & Diagnostics Table
        if stage_timings:
            html_content += """
        <div class="card" style="margin-bottom: 2rem;">
            <h2>Execution Breakdown & Stage Timings</h2>
            <table>
                <thead>
                    <tr>
                        <th>Stage</th>
                        <th>Duration</th>
                        <th>Order</th>
                    </tr>
                </thead>
                <tbody>
"""
            for idx, (st_name, st_time) in enumerate(stage_timings.items(), start=1):
                html_content += f"""
                    <tr>
                        <td><strong>{html.escape(str(st_name))}</strong></td>
                        <td>{format_metric(st_time, digits=3)}s</td>
                        <td>#{idx}</td>
                    </tr>
"""
            html_content += """
                </tbody>
            </table>
        </div>
"""

        # Section 5: Python DSL Code
        if code_str:
            html_content += f"""
        <div class="card" style="margin-bottom: 2rem;">
            <h2>Generated SceneBuilder Python Script</h2>
            <pre><code>{html.escape(code_str)}</code></pre>
        </div>
"""

        # Section 6: Execution Log
        if log_content:
            html_content += f"""
        <div class="card" style="margin-bottom: 2rem;">
            <h2>Pipeline Execution Log</h2>
            <pre><code>{html.escape(log_content)}</code></pre>
        </div>
"""

        html_content += """
        <footer style="text-align: center; color: var(--text-secondary); font-size: 0.8rem; padding: 2rem 0;">
            Generated by AI Photo-to-3D Studio &bull; Parametric 3D Mesh Reconstruction Pipeline
        </footer>
    </div>
</body>
</html>
"""
        dest_file.parent.mkdir(parents=True, exist_ok=True)
        dest_file.write_text(html_content, encoding="utf-8")
        return dest_file
