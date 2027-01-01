"""Optional local browser UI package for ShapeForge.

Core job orchestration in ``shapeforge.ui.runner`` depends only on the standard
library and core ShapeForge modules so base imports and tests never require the
optional ``shapeforge[ui]`` web dependencies (``fastapi`` / ``uvicorn``).
"""

from .runner import (
    JobEvent,
    JobNotFoundError,
    JobRecord,
    JobSlotBusyError,
    JobSpec,
    JobStatus,
    RunnerConfig,
    UIJobManager,
)

__all__ = [
    "JobEvent",
    "JobNotFoundError",
    "JobRecord",
    "JobSlotBusyError",
    "JobSpec",
    "JobStatus",
    "RunnerConfig",
    "UIJobManager",
]
