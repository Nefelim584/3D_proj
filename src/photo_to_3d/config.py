"""Application configuration and session directory management."""

import os
import shutil
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


class BlenderConfig(BaseModel):
    """Configuration for headless Blender execution."""

    executable: Optional[Path] = None
    timeout_seconds: int = Field(default=120, gt=0)

    def resolve_executable(self) -> Optional[Path]:
        """Locates the Blender executable across settings, env vars, and standard OS paths."""
        if self.executable and self.executable.is_file() and os.access(self.executable, os.X_OK):
            return self.executable

        # Check environment variables
        env_vars = ["PHOTO3D_BLENDER", "SHAPEFORGE_BLENDER", "BLENDER_PATH"]
        for env_var in env_vars:
            val = os.environ.get(env_var)
            if val:
                candidate = Path(val).expanduser()
                if candidate.is_file() and os.access(candidate, os.X_OK):
                    return candidate

        # Check system PATH
        path_which = shutil.which("blender")
        if path_which:
            candidate = Path(path_which)
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate

        # Standard macOS application paths
        macos_candidates = [
            Path("/opt/homebrew/bin/blender"),
            Path("/Applications/Blender.app/Contents/MacOS/Blender"),
            Path.home() / "Applications/Blender.app/Contents/MacOS/Blender",
        ]
        for candidate in macos_candidates:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate

        linux_candidates = [
            Path("/usr/bin/blender"),
            Path("/usr/local/bin/blender"),
            Path("/snap/bin/blender"),
        ]
        for candidate in linux_candidates:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate

        return None


class StorageConfig(BaseModel):
    """Configuration for file system storage and session layouts."""

    base_dir: Path = Path("out/sessions")
    clean_intermediate_on_success: bool = False


class ModelGatewayConfig(BaseModel):
    """Configuration for AI model inference (local and cloud APIs)."""

    provider: str = "local"  # "local", "ollama", "openai", "gemini", "mock"
    vision_model: str = "qwen2-vl:7b"
    coder_model: str = "qwen2.5-coder:7b"
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    timeout_seconds: int = Field(default=60, gt=0)

    def requires_api_key(self) -> bool:
        """Return whether the selected provider needs a credential."""
        return self.provider.lower().strip() in {"openai", "gemini"}


class SessionPaths(BaseModel):
    """Encapsulates all standard file paths for a single execution session."""

    session_id: str
    session_dir: Path
    inputs_dir: Path
    artifacts_dir: Path
    renders_dir: Path
    model_file: Path
    blend_file: Path
    script_file: Path
    decomposition_file: Path
    logs_dir: Optional[Path] = None
    manifest_file: Optional[Path] = None
    log_file: Optional[Path] = None

    def ensure_directories(self) -> None:
        """Creates the session directory hierarchy if it does not exist."""
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.inputs_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.renders_dir.mkdir(parents=True, exist_ok=True)
        target_logs = self.logs_dir or (self.session_dir / "logs")
        target_logs.mkdir(parents=True, exist_ok=True)


class AppConfig(BaseModel):
    """Global application configuration."""

    blender: BlenderConfig = Field(default_factory=BlenderConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    models: ModelGatewayConfig = Field(default_factory=ModelGatewayConfig)

    def create_session_paths(
        self, session_id: str, custom_output_dir: Optional[Path] = None
    ) -> SessionPaths:
        """Computes standardized paths for a given session."""
        root_dir = custom_output_dir or (self.storage.base_dir / session_id)
        logs_dir = root_dir / "logs"
        manifest_file = root_dir / "session_manifest.json"
        log_file = logs_dir / "pipeline.log"
        return SessionPaths(
            session_id=session_id,
            session_dir=root_dir,
            inputs_dir=root_dir / "inputs",
            artifacts_dir=root_dir / "artifacts",
            renders_dir=root_dir / "renders",
            model_file=root_dir / "model.glb",
            blend_file=root_dir / "scene.blend",
            script_file=root_dir / "artifacts" / "scene.py",
            decomposition_file=root_dir / "artifacts" / "decomposition.json",
            logs_dir=logs_dir,
            manifest_file=manifest_file,
            log_file=log_file,
        )

    @classmethod
    def from_env(cls) -> "AppConfig":
        """Constructs an AppConfig instance populated from environment variables."""
        blender_exec = os.environ.get("PHOTO3D_BLENDER") or os.environ.get("BLENDER_PATH")
        base_storage = os.environ.get("PHOTO3D_STORAGE_DIR", "out/sessions")
        provider = os.environ.get("PHOTO3D_MODEL_PROVIDER", "local")
        vision_model = os.environ.get("PHOTO3D_VISION_MODEL", "qwen2-vl:7b")
        coder_model = os.environ.get("PHOTO3D_CODER_MODEL", "qwen2.5-coder:7b")
        api_key = (
            os.environ.get("PHOTO3D_API_KEY")
            or (
                os.environ.get("OPENAI_API_KEY")
                if provider.lower().strip() == "openai"
                else os.environ.get("GEMINI_API_KEY")
                if provider.lower().strip() == "gemini"
                else None
            )
        )
        base_url = os.environ.get("PHOTO3D_BASE_URL")

        return cls(
            blender=BlenderConfig(
                executable=Path(blender_exec) if blender_exec else None
            ),
            storage=StorageConfig(base_dir=Path(base_storage)),
            models=ModelGatewayConfig(
                provider=provider,
                vision_model=vision_model,
                coder_model=coder_model,
                api_key=api_key,
                base_url=base_url,
            ),
        )
