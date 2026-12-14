"""Core types for ShapeForge - shared between orchestrator and session."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class PipelineBranch(Enum):
    """Pipeline branches the orchestrator can route to."""
    RECONSTRUCTION = "reconstruction"
    GENERATIVE = "generative"
    ASSEMBLY = "assembly"
    KITBASH = "kitbash"
    SDF = "sdf"
    GEOMETRY_NODES = "geometry_nodes"
    CODE_SANDBOX = "code_sandbox"
    UNKNOWN = "unknown"


class StepStatus(Enum):
    """Status of a pipeline step."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class PipelineStep:
    """A single step in the execution DAG."""
    id: str
    name: str
    agent: str  # Agent/function to call
    function: str  # Function name
    params: dict[str, Any] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)  # Step IDs this depends on
    status: StepStatus = StepStatus.PENDING
    result: Any = None
    error: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    # Assembly DAG metadata (F05). Defaults keep other branches unchanged.
    pass_name: str | None = None
    key: str | None = None
    executor: str | None = None
    outcome: str | None = None


@dataclass
class ExecutionContext:
    """Execution context passed between steps."""
    session_id: str
    user_prompt: str
    branch: PipelineBranch
    variables: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)  # step_id -> result
    step_results: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def get_artifact(self, step_id: str) -> Any:
        """Get artifact from a previous step."""
        return self.artifacts.get(step_id)

    def set_artifact(self, step_id: str, value: Any) -> None:
        """Store artifact from a step."""
        self.artifacts[step_id] = value
        self.step_results[step_id] = value


@dataclass
class ExecutionPlan:
    """Complete execution plan (DAG of steps)."""
    session_id: str
    user_prompt: str
    branch: PipelineBranch
    steps: list[PipelineStep] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def get_step(self, step_id: str) -> PipelineStep | None:
        for step in self.steps:
            if step.id == step_id:
                return step
        return None

    def get_ready_steps(self, completed: set[str]) -> list[PipelineStep]:
        """Get steps that are ready to execute (dependencies satisfied)."""
        ready = []
        for step in self.steps:
            if step.status != StepStatus.PENDING:
                continue
            if all(dep in completed for dep in step.depends_on):
                ready.append(step)
        return ready

    def topological_order(self) -> list[PipelineStep]:
        """Return steps in topological order."""
        # Kahn's algorithm
        in_degree = {step.id: len(step.depends_on) for step in self.steps}
        adj: dict[str, list[str]] = {step.id: [] for step in self.steps}
        for step in self.steps:
            for dep in step.depends_on:
                adj[dep].append(step.id)

        queue = [sid for sid, deg in in_degree.items() if deg == 0]
        result = []

        while queue:
            sid = queue.pop(0)
            current = self.get_step(sid)
            if current is not None:
                result.append(current)
            for neighbor in adj[sid]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if len(result) != len(self.steps):
            raise ValueError("Cycle detected in execution plan")

        return result