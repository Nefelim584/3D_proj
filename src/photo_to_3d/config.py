"""Application configuration and session directory management."""

import os
import shutil
import warnings
from pathlib import Path

from pydantic import BaseModel, Field


class BlenderConfig(BaseModel):
    """Configuration for headless Blender execution."""

    executable: Path | None = None
    timeout_seconds: int = Field(default=120, gt=0)

    def resolve_executable(self) -> Path | None:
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


CLOUD_PROVIDERS = frozenset({"openai", "gemini"})
DEFAULT_LOCAL_VISION_MODEL = "qwen2-vl:7b"


class ModelGatewayConfig(BaseModel):
    """Configuration for AI model inference (local and cloud APIs)."""

    provider: str = "local"  # "local", "ollama", "openai", "gemini", "mock"
    vision_model: str = DEFAULT_LOCAL_VISION_MODEL
    #: Deprecated. Scene scripts come from the deterministic compiler, so no coder
    #: model is ever requested. Kept so existing configs and manifests keep loading.
    coder_model: str = "qwen2.5-coder:7b"
    api_key: str | None = None
    base_url: str | None = None
    timeout_seconds: int = Field(default=60, gt=0)

    def requires_api_key(self) -> bool:
        """Return whether the selected provider needs a credential."""
        return self.provider.lower().strip() in CLOUD_PROVIDERS

    def resolve_vision_model(self) -> str:
        """Return the vision model, refusing a local tag on a cloud provider.

        The default is an Ollama tag. Sending it to OpenAI or Gemini produces an
        opaque 404 from the provider, so reject it here with an actionable message.
        """
        if (
            self.provider.lower().strip() in CLOUD_PROVIDERS
            and self.vision_model == DEFAULT_LOCAL_VISION_MODEL
        ):
            raise ValueError(
                f"Provider '{self.provider}' has no default vision model: "
                f"'{DEFAULT_LOCAL_VISION_MODEL}' is an Ollama tag and will not resolve. "
                "Set PHOTO3D_VISION_MODEL or pass --vision-model "
                "(for example 'gpt-4o' for openai, or 'gemini-2.0-flash' for gemini)."
            )
        return self.vision_model


CODER_MODEL_DEPRECATION = (
    "The coder model setting is deprecated and ignored: scene scripts are produced by "
    "the deterministic compiler, so no coder model is ever requested."
)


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
    logs_dir: Path | None = None
    manifest_file: Path | None = None
    log_file: Path | None = None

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
        self, session_id: str, custom_output_dir: Path | None = None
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
        vision_model = os.environ.get("PHOTO3D_VISION_MODEL", DEFAULT_LOCAL_VISION_MODEL)
        coder_model = os.environ.get("PHOTO3D_CODER_MODEL", "qwen2.5-coder:7b")
        if "PHOTO3D_CODER_MODEL" in os.environ:
            warnings.warn(
                f"PHOTO3D_CODER_MODEL is set but unused. {CODER_MODEL_DEPRECATION}",
                DeprecationWarning,
                stacklevel=2,
            )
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
