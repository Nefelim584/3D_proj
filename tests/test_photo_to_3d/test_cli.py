"""Unit and integration tests for CLI argument parsing, doctor diagnostics, and HTML reports (Phase 15)."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from photo_to_3d.cli import doctor as doctor_module
from photo_to_3d.cli.doctor import CheckStatus, DoctorReport, EnvironmentDoctor
from photo_to_3d.cli.main import create_parser, main, parse_image_spec
from photo_to_3d.config import AppConfig, ModelGatewayConfig
from photo_to_3d.models.common import PipelineStatus, ViewType
from photo_to_3d.models.output import PipelineOutput
from photo_to_3d.report.html_report import HtmlReportGenerator

# ---------------------------------------------------------------------------
# 15.1. CLI Argument Parsing Tests
# ---------------------------------------------------------------------------

def test_cli_parser_build_args():
    parser = create_parser()

    args = parser.parse_args([
        "build",
        "photo1.jpg",
        "photo2.png",
        "-o", "custom/out",
        "--prompt", "vintage coffee table",
        "--engine", "EEVEE",
        "--provider", "ollama",
        "--vision-model", "qwen2-vl:7b",
        "--coder-model", "qwen2.5-coder:7b",
        "--enable-critic",
        "--no-report",
        "--json",
    ])

    assert args.command == "build"
    assert [p.name for p in args.images] == ["photo1.jpg", "photo2.png"]
    assert str(args.output_dir) == "custom/out"
    assert args.prompt == "vintage coffee table"
    assert args.engine == "EEVEE"
    assert args.provider == "ollama"
    assert args.vision_model == "qwen2-vl:7b"
    assert args.coder_model == "qwen2.5-coder:7b"
    assert args.enable_critic is True
    assert args.no_report is True
    assert args.json is True


def test_cli_accepts_view_labels_in_image_specs(tmp_path):
    parser = create_parser()
    args = parser.parse_args(["build", str(tmp_path / "front.jpg:front")])
    assert str(args.images[0]).endswith("front.jpg:front")


class TestImageSpecParsing:
    def test_view_suffix_is_recognized(self):
        path, view, error = parse_image_spec("photos/front.jpg:front")
        assert path == Path("photos/front.jpg")
        assert view == ViewType.FRONT
        assert error is None

    def test_view_suffix_is_case_insensitive(self):
        _, view, error = parse_image_spec("photos/side.jpg:RIGHT")
        assert view == ViewType.RIGHT
        assert error is None

    def test_plain_path_has_no_view_hint(self):
        path, view, error = parse_image_spec("photos/front.jpg")
        assert path == Path("photos/front.jpg")
        assert view == ViewType.UNKNOWN
        assert error is None

    def test_windows_drive_letter_is_not_a_view(self):
        path, view, error = parse_image_spec(r"C:\photos\front.jpg")
        assert path == Path(r"C:\photos\front.jpg")
        assert view == ViewType.UNKNOWN
        assert error is None

    def test_windows_drive_letter_with_view_suffix(self):
        path, view, error = parse_image_spec(r"C:\photos\front.jpg:front")
        assert path == Path(r"C:\photos\front.jpg")
        assert view == ViewType.FRONT
        assert error is None

    def test_colon_inside_a_directory_name_is_preserved(self, tmp_path):
        directory = tmp_path / "shoot: 2026"
        directory.mkdir()
        photo = directory / "front.jpg"
        Image.new("RGB", (8, 8), "white").save(photo)

        path, view, error = parse_image_spec(str(photo))

        assert path == photo
        assert view == ViewType.UNKNOWN
        assert error is None

    def test_mistyped_view_on_an_existing_file_is_reported(self, tmp_path):
        photo = tmp_path / "front.jpg"
        Image.new("RGB", (8, 8), "white").save(photo)

        _, _, error = parse_image_spec(f"{photo}:frnt")

        assert error is not None
        assert "Unknown view 'frnt'" in error
        assert "front" in error


def test_cli_build_accepts_a_path_containing_a_colon(tmp_path, capsys):
    directory = tmp_path / "shoot: 2026"
    directory.mkdir()
    photo = directory / "front.jpg"
    Image.new("RGB", (16, 16), "white").save(photo)

    # Fails later for lack of a model backend, but must get past argument parsing.
    ret = main(["build", str(photo), "--provider", "mock", "--no-report"])

    assert ret != 1 or "does not exist" not in capsys.readouterr().out


def test_cli_parser_inspect_args():
    parser = create_parser()

    args = parser.parse_args(["inspect", "out/sessions/session_123", "--open", "--json"])
    assert args.command == "inspect"
    assert str(args.session) == "out/sessions/session_123"
    assert args.open is True
    assert args.json is True


def test_cli_parser_doctor_args():
    parser = create_parser()

    args = parser.parse_args(["doctor", "--json"])
    assert args.command == "doctor"
    assert args.json is True


# ---------------------------------------------------------------------------
# 15.4. Environment Diagnostics (Doctor) Tests
# ---------------------------------------------------------------------------

def test_doctor_diagnostics_execution():
    report = EnvironmentDoctor.run_diagnostics()

    assert isinstance(report, DoctorReport)
    assert len(report.checks) >= 5

    categories = {c.category for c in report.checks}
    assert "Runtime" in categories
    assert "Dependencies" in categories
    assert "Engines" in categories
    assert "Storage" in categories

    # Python & dependencies checks should pass in test environment
    py_check = next(c for c in report.checks if c.name == "Python Runtime")
    assert py_check.status == CheckStatus.PASSED

    dep_check = next(c for c in report.checks if c.name == "Core Dependencies")
    assert dep_check.status == CheckStatus.PASSED

    # Test terminal report formatting
    formatted = EnvironmentDoctor.format_terminal(report, use_color=False)
    assert "Photo-to-3D Studio Doctor Diagnostic" in formatted
    assert "[✓] Python Runtime" in formatted
    assert "OVERALL STATUS" in formatted


def test_build_rejects_cloud_provider_without_an_explicit_vision_model(tmp_path, capsys):
    photo = tmp_path / "front.jpg"
    Image.new("RGB", (64, 64), "white").save(photo)

    ret = main(["build", str(photo), "--provider", "openai"])

    assert ret == 1
    assert "has no default vision model" in capsys.readouterr().out


class _FakeResponse:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


class _FakeOllamaClient:
    """Minimal stand-in for httpx.Client covering the two endpoints the doctor probes."""

    def __init__(self, installed_models):
        self._installed = installed_models

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def get(self, url, **kwargs):
        if url.endswith("/api/version"):
            return _FakeResponse(200, {"version": "0.1.0"})
        return _FakeResponse(200, {"models": [{"name": n} for n in self._installed]})


def _ollama_config(installed, vision_model="qwen2-vl:7b"):
    return AppConfig(
        models=ModelGatewayConfig(
            provider="ollama",
            vision_model=vision_model,
            coder_model="absent-coder:7b",
        )
    )


def test_doctor_does_not_require_the_deprecated_coder_model(monkeypatch):
    monkeypatch.setattr(
        doctor_module.httpx,
        "Client",
        lambda **kwargs: _FakeOllamaClient(["qwen2-vl:7b"]),
    )

    results = EnvironmentDoctor.check_ai_gateways(_ollama_config(["qwen2-vl:7b"]))
    gateway = next(c for c in results if c.name == "Configured AI Gateway")

    assert gateway.status == CheckStatus.PASSED
    assert "absent-coder" not in (gateway.message or "")
    assert "absent-coder" not in (gateway.remedy or "")


def test_doctor_still_reports_a_missing_vision_model(monkeypatch):
    monkeypatch.setattr(
        doctor_module.httpx,
        "Client",
        lambda **kwargs: _FakeOllamaClient(["some-other-model:7b"]),
    )

    results = EnvironmentDoctor.check_ai_gateways(_ollama_config([]))
    gateway = next(c for c in results if c.name == "Configured AI Gateway")

    assert gateway.status == CheckStatus.WARNING
    assert "qwen2-vl:7b" in gateway.remedy


class _UnreachableClient:
    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def get(self, url, **kwargs):
        raise OSError("[Errno 61] Connection refused")


def test_unreachable_gateway_is_a_blocker_not_a_warning(monkeypatch):
    """Without a model backend no session can run, so doctor must not report READY."""
    monkeypatch.setattr(doctor_module.httpx, "Client", lambda **kwargs: _UnreachableClient())

    results = EnvironmentDoctor.check_ai_gateways(_ollama_config([]))
    gateway = next(c for c in results if c.name == "Configured AI Gateway")

    assert gateway.status == CheckStatus.FAILED


@pytest.fixture
def healthy_blender(monkeypatch):
    monkeypatch.setattr(
        EnvironmentDoctor,
        "check_blender",
        lambda config: doctor_module.DiagnosticItem(
            name="Blender 3D Engine",
            category="Engines",
            status=CheckStatus.PASSED,
            message="Blender available",
        ),
    )


def test_doctor_report_is_not_ready_when_the_gateway_is_unreachable(monkeypatch, healthy_blender):
    monkeypatch.setattr(doctor_module.httpx, "Client", lambda **kwargs: _UnreachableClient())

    report = EnvironmentDoctor.run_diagnostics(_ollama_config([]))

    assert report.all_passed is False
    assert "healthy" not in report.summary
    assert "ACTION REQUIRED" in EnvironmentDoctor.format_terminal(report, use_color=False)


def test_doctor_flags_a_cloud_provider_without_an_explicit_vision_model():
    config = AppConfig(models=ModelGatewayConfig(provider="openai", api_key="secret"))

    results = EnvironmentDoctor.check_ai_gateways(config)
    model_check = next(c for c in results if c.name == "Configured Vision Model")

    assert model_check.status == CheckStatus.FAILED
    assert "has no default vision model" in model_check.message


def test_doctor_summary_distinguishes_warnings_from_failures(monkeypatch, healthy_blender):
    monkeypatch.setattr(
        doctor_module.httpx,
        "Client",
        lambda **kwargs: _FakeOllamaClient(["some-other-model:7b"]),
    )

    report = EnvironmentDoctor.run_diagnostics(_ollama_config([]))

    assert report.all_passed is True
    assert "warnings" in report.summary


def test_doctor_command_json_output(capsys):
    ret = main(["doctor", "--json"])
    assert ret in (0, 1)

    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert "all_passed" in data
    assert "checks" in data
    assert isinstance(data["checks"], list)


# ---------------------------------------------------------------------------
# 15.3. HTML Inspection Report Generator Tests
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_session_dir(tmp_path):
    session_dir = tmp_path / "test_session_dir"
    session_dir.mkdir(parents=True, exist_ok=True)

    # 1. Manifest
    manifest = {
        "session_id": "session_test_99",
        "status": "success",
        "start_time": 1000.0,
        "end_time": 1005.5,
        "execution_time_seconds": 5.5,
        "stage_timings": {
            "PreprocessingStage": 0.5,
            "GatekeeperStage": 0.8,
            "AnalyzerStage": 1.2,
            "CoderStage": 0.7,
            "SandboxStage": 2.3,
        },
        "stages_executed": [
            "PreprocessingStage",
            "GatekeeperStage",
            "AnalyzerStage",
            "CoderStage",
            "SandboxStage",
        ],
        "metadata": {
            "critic_evaluation": {
                "overall_score": 0.89,
                "summary": "High fidelity table",
                "proportions_score": 0.90,
                "color_fidelity_score": 0.88,
                "detail_score": 0.90,
            },
            "refinement_applied": True,
        },
    }
    (session_dir / "session_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # 2. GLB Model
    (session_dir / "model.glb").write_bytes(b"GLB_DATA")

    # 3. Renders
    renders_dir = session_dir / "renders"
    renders_dir.mkdir()
    Image.new("RGB", (100, 100), color="blue").save(renders_dir / "render_front.png")
    Image.new("RGB", (100, 100), color="green").save(renders_dir / "render_isometric.png")

    # 4. Inputs
    inputs_dir = session_dir / "inputs"
    inputs_dir.mkdir()
    Image.new("RGB", (100, 100), color="red").save(inputs_dir / "photo_front.png")

    # 5. Script
    artifacts_dir = session_dir / "artifacts"
    artifacts_dir.mkdir()
    (artifacts_dir / "scene.py").write_text("builder = SceneBuilder()\nbuilder.add_box('cube', (1, 1, 1))\n")

    # 6. Logs
    logs_dir = session_dir / "logs"
    logs_dir.mkdir()
    (logs_dir / "pipeline.log").write_text("[2026-11-22] Pipeline started\n[2026-11-22] Success\n")

    return session_dir


def test_html_report_generator_success_session(mock_session_dir):
    report_file = HtmlReportGenerator.generate(mock_session_dir)

    assert report_file.is_file()
    assert report_file.name == "report.html"

    content = report_file.read_text(encoding="utf-8")

    # Verify structural components in HTML
    assert "<!DOCTYPE html>" in content
    assert "model-viewer" in content
    assert "model.glb" in content
    assert "session_test_99" in content
    assert "SUCCESS" in content
    assert "5.500s" in content
    assert "render_front.png" in content
    assert "photo_front.png" in content
    assert "PreprocessingStage" in content
    assert "SceneBuilder" in content
    assert "Pipeline started" in content
    assert "High fidelity table" in content


def test_html_report_generator_rejected_session(tmp_path):
    session_dir = tmp_path / "rejected_session"
    session_dir.mkdir()

    manifest = {
        "session_id": "reject_42",
        "status": "rejected",
        "execution_time_seconds": 1.2,
        "error_message": "[ERR_ORGANIC_SHAPE] Human body detected",
        "stages_executed": ["PreprocessingStage", "GatekeeperStage"],
        "stage_timings": {"PreprocessingStage": 0.4, "GatekeeperStage": 0.8},
    }
    (session_dir / "session_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    report_file = HtmlReportGenerator.generate(session_dir)
    assert report_file.is_file()

    content = report_file.read_text(encoding="utf-8")
    assert "REJECTED" in content
    assert "ERR_ORGANIC_SHAPE" in content
    assert "Human body detected" in content


def test_html_report_tolerates_null_and_non_numeric_metrics(tmp_path):
    """A manifest may carry nulls; a missing metric must not abort report generation."""
    session_dir = tmp_path / "partial_session"
    session_dir.mkdir()
    manifest = {
        "session_id": "partial_1",
        "status": None,
        "execution_time_seconds": None,
        "silhouette_iou": None,
        "silhouette_iou_by_view": {"front": None, "right": "n/a"},
        "stage_timings": {"PreprocessingStage": None, "SandboxStage": "slow"},
        "metadata": {
            "critic_evaluation": {
                "overall_score": None,
                "summary": None,
                "proportions_score": "high",
            }
        },
    }
    (session_dir / "session_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    content = HtmlReportGenerator.generate(session_dir).read_text(encoding="utf-8")

    assert "UNKNOWN" in content
    assert "N/A" in content


def test_html_report_escapes_filenames(tmp_path):
    """Input filenames reach HTML attributes and must not be able to break out of them."""
    session_dir = tmp_path / "escaping_session"
    session_dir.mkdir()
    (session_dir / "session_manifest.json").write_text(
        json.dumps({"session_id": "esc_1", "status": "success"}), encoding="utf-8"
    )
    inputs_dir = session_dir / "inputs"
    inputs_dir.mkdir()
    hostile_name = 'a" onerror="alert(1)" x="<b>.png'
    Image.new("RGB", (8, 8), "red").save(inputs_dir / hostile_name)

    content = HtmlReportGenerator.generate(session_dir).read_text(encoding="utf-8")

    assert 'onerror="alert(1)"' not in content
    assert "&quot; onerror=&quot;" in content
    assert "&lt;b&gt;" in content


def test_cli_inspect_reports_a_corrupt_manifest(tmp_path, capsys):
    session_dir = tmp_path / "corrupt_session"
    session_dir.mkdir()
    (session_dir / "session_manifest.json").write_text("{not valid json", encoding="utf-8")

    ret = main(["inspect", str(session_dir)])

    assert ret == 1
    assert "Cannot read session manifest" in capsys.readouterr().out


def test_cli_inspect_tolerates_a_null_duration(tmp_path, capsys):
    session_dir = tmp_path / "null_duration_session"
    session_dir.mkdir()
    (session_dir / "session_manifest.json").write_text(
        json.dumps({"session_id": "s", "status": "success", "execution_time_seconds": None}),
        encoding="utf-8",
    )

    ret = main(["inspect", str(session_dir)])

    assert ret == 0
    assert "Duration:     N/As" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 15.1 & 15.2. CLI Inspect & Build Command Execution Tests
# ---------------------------------------------------------------------------

def test_cli_inspect_command_json(mock_session_dir, capsys):
    ret = main(["inspect", str(mock_session_dir), "--json"])
    assert ret == 0

    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["session_id"] == "session_test_99"
    assert data["status"] == "success"


def test_cli_inspect_command_terminal(mock_session_dir, capsys):
    ret = main(["inspect", str(mock_session_dir)])
    assert ret == 0

    captured = capsys.readouterr()
    assert "Session Inspection: test_session_dir" in captured.out
    assert "SUCCESS" in captured.out
    assert "report.html" in captured.out


def test_cli_inspect_missing_session(tmp_path, capsys):
    ret = main(["inspect", str(tmp_path / "non_existent")])
    assert ret == 1

    captured = capsys.readouterr()
    assert "Error:" in captured.out


def test_cli_build_missing_image_fails(tmp_path, capsys):
    fake_img = tmp_path / "does_not_exist.png"
    ret = main(["build", str(fake_img)])
    assert ret == 1

    captured = capsys.readouterr()
    assert "does not exist" in captured.out


def test_cli_build_command_mocked_execution(tmp_path, capsys):
    # Create valid dummy image
    test_img = tmp_path / "input.png"
    Image.new("RGB", (200, 200), color="white").save(test_img)

    session_dir = tmp_path / "cli_session_out"

    # Mock PhotoTo3DPipeline.run_sync
    mock_output = PipelineOutput(
        session_id="mock_session_cli",
        status=PipelineStatus.SUCCESS,
        model_path=session_dir / "model.glb",
        manifest_path=session_dir / "session_manifest.json",
        execution_time_seconds=2.1,
    )

    # Pre-create manifest so report generation succeeds
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "session_manifest.json").write_text(
        json.dumps({"session_id": "mock_session_cli", "status": "success", "execution_time_seconds": 2.1})
    )

    with patch("photo_to_3d.pipeline.agent_pipeline.AgentReconstructionPipeline.run_sync", return_value=mock_output):
        ret = main([
            "build",
            str(test_img),
            "-o", str(session_dir),
            "--prompt", "white minimalist chair",
            "--json",
        ])

        assert ret == 0
        captured = capsys.readouterr()
        result_json = json.loads(captured.out)
        assert result_json["session_id"] == "mock_session_cli"
        assert result_json["status"] == "success"
        assert "report_path" in result_json
        assert Path(result_json["report_path"]).is_file()
