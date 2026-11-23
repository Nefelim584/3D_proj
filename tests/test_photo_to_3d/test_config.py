"""Unit tests for configuration management and session layout."""

from pathlib import Path

import pytest

from photo_to_3d.config import AppConfig, BlenderConfig, ModelGatewayConfig, StorageConfig


def test_default_config():
    config = AppConfig()
    assert config.storage.base_dir == Path("out/sessions")
    assert config.blender.timeout_seconds == 120
    assert config.models.provider == "local"


def test_session_paths_creation(tmp_path):
    config = AppConfig(storage=StorageConfig(base_dir=tmp_path))
    paths = config.create_session_paths(session_id="session_abc")

    assert paths.session_id == "session_abc"
    assert paths.session_dir == tmp_path / "session_abc"
    assert paths.inputs_dir == tmp_path / "session_abc" / "inputs"
    assert paths.artifacts_dir == tmp_path / "session_abc" / "artifacts"
    assert paths.renders_dir == tmp_path / "session_abc" / "renders"
    assert paths.model_file == tmp_path / "session_abc" / "model.glb"
    assert paths.script_file == tmp_path / "session_abc" / "artifacts" / "scene.py"

    # Verify directories do not exist yet
    assert not paths.session_dir.exists()

    # Call ensure_directories
    paths.ensure_directories()
    assert paths.session_dir.is_dir()
    assert paths.inputs_dir.is_dir()
    assert paths.artifacts_dir.is_dir()
    assert paths.renders_dir.is_dir()


def test_custom_output_dir(tmp_path):
    config = AppConfig()
    custom_dir = tmp_path / "custom_output"
    paths = config.create_session_paths(session_id="session_xyz", custom_output_dir=custom_dir)

    assert paths.session_dir == custom_dir
    assert paths.model_file == custom_dir / "model.glb"


def test_blender_resolve_explicit(tmp_path):
    fake_blender = tmp_path / "fake_blender"
    fake_blender.touch(mode=0o755)

    config = BlenderConfig(executable=fake_blender)
    assert config.resolve_executable() == fake_blender


def test_blender_resolve_from_env(tmp_path, monkeypatch):
    fake_blender = tmp_path / "env_blender"
    fake_blender.touch(mode=0o755)

    monkeypatch.setenv("PHOTO3D_BLENDER", str(fake_blender))
    config = BlenderConfig()
    assert config.resolve_executable() == fake_blender


def test_config_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("PHOTO3D_STORAGE_DIR", str(tmp_path / "custom_sessions"))
    monkeypatch.setenv("PHOTO3D_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("PHOTO3D_VISION_MODEL", "gpt-4o")
    monkeypatch.setenv("PHOTO3D_CODER_MODEL", "gpt-4o")
    monkeypatch.setenv("PHOTO3D_API_KEY", "sk-secret-test-key")

    with pytest.warns(DeprecationWarning, match="PHOTO3D_CODER_MODEL"):
        config = AppConfig.from_env()
    assert config.storage.base_dir == tmp_path / "custom_sessions"
    assert config.models.provider == "openai"
    assert config.models.vision_model == "gpt-4o"
    assert config.models.coder_model == "gpt-4o"
    assert config.models.api_key == "sk-secret-test-key"


@pytest.mark.parametrize("provider", ["openai", "gemini", "OpenAI", " GEMINI "])
def test_cloud_provider_rejects_the_local_default_vision_model(provider):
    config = ModelGatewayConfig(provider=provider)
    with pytest.raises(ValueError, match="has no default vision model"):
        config.resolve_vision_model()


@pytest.mark.parametrize("provider", ["openai", "gemini"])
def test_cloud_provider_accepts_an_explicit_vision_model(provider):
    config = ModelGatewayConfig(provider=provider, vision_model="gpt-4o")
    assert config.resolve_vision_model() == "gpt-4o"


@pytest.mark.parametrize("provider", ["local", "ollama", "llamacpp", "mock"])
def test_local_providers_keep_the_default_vision_model(provider):
    config = ModelGatewayConfig(provider=provider)
    assert config.resolve_vision_model() == "qwen2-vl:7b"


def test_coder_model_env_var_is_deprecated(monkeypatch):
    monkeypatch.setenv("PHOTO3D_CODER_MODEL", "qwen2.5-coder:7b")
    with pytest.warns(DeprecationWarning, match="deterministic compiler"):
        AppConfig.from_env()


def test_unset_coder_model_env_var_does_not_warn(monkeypatch, recwarn):
    monkeypatch.delenv("PHOTO3D_CODER_MODEL", raising=False)
    config = AppConfig.from_env()
    assert config.models.coder_model == "qwen2.5-coder:7b"
    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]


def test_config_uses_provider_specific_key(monkeypatch):
    monkeypatch.delenv("PHOTO3D_API_KEY", raising=False)
    monkeypatch.setenv("PHOTO3D_MODEL_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")

    config = AppConfig.from_env()

    assert config.models.api_key == "gemini-test-key"
    assert config.models.requires_api_key() is True
