"""Unit and integration tests for the headless Blender runner, detector, and protocol."""

import stat
from pathlib import Path

from photo_to_3d.blender.detector import BlenderDetector
from photo_to_3d.blender.log_parser import BlenderErrorCategory, BlenderLogParser
from photo_to_3d.blender.protocol import BlenderJobInput
from photo_to_3d.blender.runner import BlenderRunner
from photo_to_3d.models.common import RenderEngine
from photo_to_3d.models.input import RenderSettings


def test_detector_validate_executable_invalid(tmp_path):
    non_existent = tmp_path / "no_blender"
    ok, msg = BlenderDetector.validate_executable(non_existent)
    assert ok is False
    assert "does not exist" in msg


def test_detector_validate_executable_non_executable(tmp_path):
    not_exec = tmp_path / "not_exec.txt"
    not_exec.write_text("hello")
    ok, msg = BlenderDetector.validate_executable(not_exec)
    assert ok is False
    assert "not executable" in msg


def test_log_parser_extract_traceback():
    sample_log = """
    Blender 5.2.0 LTS
    Color management: using default
    Traceback (most recent call last):
      File "/app/scene.py", line 12, in <module>
        builder.create_box(name="top", size=(1, 2, 3))
    AttributeError: 'SceneBuilder' object has no attribute 'create_box'
    Blender quit
    """
    tb = BlenderLogParser.extract_traceback(sample_log)
    assert tb is not None
    assert "AttributeError: 'SceneBuilder' object has no attribute 'create_box'" in tb

    cat, msg = BlenderLogParser.classify_error(sample_log, "", exit_code=1)
    assert cat == BlenderErrorCategory.RUNTIME_EXCEPTION
    assert "AttributeError" in msg


def test_log_parser_syntax_error():
    sample_log = "File 'script.py', line 5\n    def invalid syntax:\nSyntaxError: invalid syntax"
    cat, msg = BlenderLogParser.classify_error("", sample_log, exit_code=1)
    assert cat == BlenderErrorCategory.SYNTAX_ERROR
    assert "SyntaxError: invalid syntax" in msg


def test_log_parser_segfault():
    cat, msg = BlenderLogParser.classify_error("Segmentation fault: 11", "", exit_code=139)
    assert cat == BlenderErrorCategory.CRASH
    assert "segmentation fault" in msg


def test_log_parser_reports_abort_reason():
    cat, msg = BlenderLogParser.classify_error(
        "could not initialize EGL", "Fatal renderer error", exit_code=-6,
    )
    assert cat == BlenderErrorCategory.CRASH
    assert "SIGABRT" in msg
    assert "could not initialize EGL" in msg
    assert "Fatal renderer error" in msg


def test_log_parser_clean_logs():
    raw = "ALSA lib pcm.c\nActual log line 1\nColor management: sRGB\nActual log line 2\nBlender quit"
    cleaned = BlenderLogParser.clean_logs(raw)
    assert "ALSA" not in cleaned
    assert "Color management" not in cleaned
    assert cleaned == "Actual log line 1\nActual log line 2"


def test_protocol_json_roundtrip(tmp_path):
    job_input = BlenderJobInput(
        session_id="sess_001",
        script_path=tmp_path / "scene.py",
        result_json_path=tmp_path / "result.json",
        output_glb_path=tmp_path / "model.glb",
        render_output_dir=tmp_path / "renders",
        render_settings=RenderSettings(
            resolution=(800, 600),
            engine=RenderEngine.CYCLES,
        ),
        extra_params={"samples": 32},
    )
    saved_path = job_input.save_to_json(tmp_path / "job.json")
    loaded = BlenderJobInput.load_from_json(saved_path)

    assert loaded.session_id == job_input.session_id
    assert loaded.output_glb_path == job_input.output_glb_path
    assert loaded.render_settings.resolution == (800, 600)
    assert loaded.render_settings.engine == RenderEngine.CYCLES
    assert loaded.extra_params["samples"] == 32


def make_executable(script_path: Path, content: str) -> Path:
    script_path.write_text(content)
    script_path.chmod(script_path.stat().st_mode | stat.S_IEXEC)
    return script_path


def test_runner_execution_success(tmp_path):
    # Create mock executable simulating Blender with success
    mock_bin = tmp_path / "mock_blender"
    make_executable(
        mock_bin,
        """#!/usr/bin/env python3
import sys, json
from pathlib import Path

# Parse custom args after '--'
raw = sys.argv
idx = raw.index("--")
args = raw[idx+1:]
input_idx = args.index("--input-json") + 1
result_idx = args.index("--result-json") + 1

input_file = Path(args[input_idx])
result_file = Path(args[result_idx])

data = json.loads(input_file.read_text())
glb_path = Path(data["output_glb_path"])
glb_path.parent.mkdir(parents=True, exist_ok=True)
glb_path.write_bytes(b"FAKE_GLB_BYTES")

res = {
    "success": True,
    "exit_code": 0,
    "model_path": str(glb_path),
    "renders": []
}
result_file.write_text(json.dumps(res))
print("MOCK_BLENDER_FINISHED")
sys.exit(0)
""",
    )

    runner = BlenderRunner(executable=mock_bin)
    job = BlenderJobInput(
        session_id="test_run",
        script_path=tmp_path / "dummy_script.py",
        result_json_path=tmp_path / "out" / "result.json",
        output_glb_path=tmp_path / "out" / "model.glb",
    )

    result = runner.run(job, timeout=10)
    assert result.success is True
    assert result.exit_code == 0
    assert result.model_path == tmp_path / "out" / "model.glb"
    assert result.model_path.is_file()
    assert "MOCK_BLENDER_FINISHED" in result.stdout


def test_runner_timeout_and_partial_salvage(tmp_path):
    # Simulates a script that generates a partial model and render, then hangs
    mock_bin = tmp_path / "hanging_blender"
    make_executable(
        mock_bin,
        """#!/usr/bin/env python3
import sys, json, time
from pathlib import Path

raw = sys.argv
idx = raw.index("--")
args = raw[idx+1:]
input_file = Path(args[args.index("--input-json") + 1])
data = json.loads(input_file.read_text())

# Create partial assets
glb_path = Path(data["output_glb_path"])
glb_path.parent.mkdir(parents=True, exist_ok=True)
glb_path.write_bytes(b"PARTIAL_GLB")

blend_path = Path(data["output_blend_path"])
blend_path.parent.mkdir(parents=True, exist_ok=True)
blend_path.write_bytes(b"PARTIAL_BLEND")

render_dir = Path(data["render_output_dir"])
render_dir.mkdir(parents=True, exist_ok=True)
(render_dir / "preview_front.png").write_bytes(b"FAKE_PNG_DATA")

# Now hang / sleep beyond runner timeout
time.sleep(10)
sys.exit(0)
""",
    )

    render_dir = tmp_path / "session" / "renders"
    job = BlenderJobInput(
        session_id="timeout_sess",
        script_path=tmp_path / "dummy.py",
        result_json_path=tmp_path / "session" / "result.json",
        output_glb_path=tmp_path / "session" / "model.glb",
        output_blend_path=tmp_path / "session" / "scene.blend",
        render_output_dir=render_dir,
    )

    runner = BlenderRunner(executable=mock_bin, grace_period_seconds=0.2)
    result = runner.run(job, timeout=1)

    assert result.timed_out is True
    assert result.success is False
    assert result.salvaged_partial_results is True
    assert result.model_path == tmp_path / "session" / "model.glb"
    assert result.blend_path == tmp_path / "session" / "scene.blend"
    assert len(result.renders) == 1
    assert result.renders[0].name == "preview_front.png"
    assert "partial assets were salvaged" in (result.error_message or "")


def test_runner_error_capture(tmp_path):
    mock_bin = tmp_path / "failing_blender"
    make_executable(
        mock_bin,
        """#!/usr/bin/env python3
import sys
print("Starting blender scene build...", file=sys.stdout)
print("Traceback (most recent call last):\\n  File 'build.py', line 10\\nValueError: Bad dimensions", file=sys.stderr)
sys.exit(1)
""",
    )

    runner = BlenderRunner(executable=mock_bin)
    job = BlenderJobInput(
        session_id="error_sess",
        script_path=tmp_path / "fail.py",
        result_json_path=tmp_path / "result.json",
    )

    result = runner.run(job, timeout=5)
    assert result.success is False
    assert result.exit_code == 1
    assert result.error_category == BlenderErrorCategory.RUNTIME_EXCEPTION.value
    assert "ValueError: Bad dimensions" in (result.error_message or "")


def test_runner_environment_excludes_api_credentials(tmp_path, monkeypatch):
    executable = tmp_path / "blender"
    executable.write_text("")
    executable.chmod(0o755)
    monkeypatch.setenv("PHOTO3D_API_KEY", "secret")
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    captured = {}

    class FakeProcess:
        returncode = 0

        def communicate(self, timeout=None):
            return "", ""

        def poll(self):
            return 0

    def fake_popen(cmd, **kwargs):
        captured.update(kwargs["env"])
        return FakeProcess()

    monkeypatch.setattr("photo_to_3d.blender.runner.subprocess.Popen", fake_popen)
    job = BlenderJobInput(
        session_id="env-test",
        script_path=tmp_path / "scene.py",
        result_json_path=tmp_path / "result.json",
    )
    result = BlenderRunner(executable=executable).run(job)
    assert result.success is False
    assert "PHOTO3D_API_KEY" not in captured
    assert "OPENAI_API_KEY" not in captured
