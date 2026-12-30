"""Assembly trace metrics, local content policy, and credential redaction."""

from __future__ import annotations

import asyncio
import base64
import json
import sys
from copy import deepcopy
from io import BytesIO
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

import shapeforge.tracing as tracing
from shapeforge.llm_clients import LLMClient
from shapeforge.orchestrator import Orchestrator
from shapeforge.types import PipelineBranch
from tests.planning_replies import planning_reply


class FakeSpan:
    def __init__(self, name: str, inputs: Any, client: Any, **kwargs: Any) -> None:
        self.name = name
        self.inputs = inputs
        self.kwargs = kwargs
        self.output: Any = None
        self.details: dict[str, Any] = {}
        self.client = client

    def update(self, **kwargs: Any) -> None:
        self.details.update(kwargs)
        if "output" in kwargs:
            self.output = kwargs["output"]
        if "level" in kwargs:
            self.client.error_levels.append((self.name, kwargs["level"]))


class FakeClient:
    def __init__(self) -> None:
        self.spans: list[FakeSpan] = []
        self.error_levels: list[tuple[str, Any]] = []
        self.flushed = 0
        self.sdk_exceptions: list[Any] = []

    def start_as_current_observation(self, name: str, input: Any, **kwargs: Any):
        span = FakeSpan(name, input, self, **kwargs)
        self.spans.append(span)
        return _Context(span)

    def flush(self) -> None:
        self.flushed += 1


class _Context:
    def __init__(self, span: FakeSpan) -> None:
        self.span = span

    def __enter__(self) -> FakeSpan:
        return self.span

    def __exit__(self, *exc: Any) -> bool:
        if exc and exc[0] is not None:
            self.span.client.sdk_exceptions.append(exc[1])
        return False


_PLAN = {
    # The pad stacks on the base, so the assembled envelope is the two thicknesses.
    "name": "plaque", "size_m": [0.2, 0.1, 0.12], "root": "base",
    "parts": [
        {"id": "base", "purpose": "plank", "size_m": [0.2, 0.1, 0.03], "up": "+z", "front": "-y"},
        {"id": "pad", "purpose": "pad", "size_m": [0.14, 0.06, 0.02], "up": "+z", "front": "-y"},
    ],
    "instances": [{"id": "base", "part": "base"}, {"id": "pad", "part": "pad"}],
    "joints": [{
        "a": {"instance": "base", "uv": [0.5, 0.5], "normal": "+z"},
        "b": {"instance": "pad", "uv": [0.5, 0.5], "normal": "-z"},
    }],
}
_MATERIALS = {
    "base": {"base_color": "#8b4513", "roughness": 0.6, "metallic": 0.0},
    "pad": {"base_color": "#cc0000", "roughness": 0.7, "metallic": 0.0},
}
_UNIT_BOX = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
             [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
_FACES = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
          [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
          [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]


class PipelineModel(LLMClient):
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def chat_with_functions(
        self, messages: list[dict[str, Any]], functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto",
    ) -> dict[str, Any]:
        system = messages[0]["content"]
        request = json.loads(messages[1]["content"])
        if system.startswith("A1 "):
            self.calls.append(system.split(":")[0])
            payload = planning_reply(_PLAN, messages)
        elif system.startswith("Generate geometry"):
            part_id = request["part"]["id"]
            self.calls.append(f"geometry:{part_id}")
            payload = {"part": part_id, "method": "mesh", "vertices": _UNIT_BOX, "faces": _FACES}
        elif system.startswith("Place the already designed parts"):
            self.calls.append("composition")
            payload = {"joints": [{"child": "pad", "roll_deg": 0}]}
        else:
            part_id = request["part"]["id"]
            self.calls.append(f"material:{part_id}")
            payload = {"part": part_id, "material": _MATERIALS[part_id]}
        return {"choices": [{"message": {"content": json.dumps(payload)}}]}


@pytest.fixture
def fake_tracing(monkeypatch: pytest.MonkeyPatch) -> FakeClient:
    client = FakeClient()
    monkeypatch.setattr(tracing, "_client", tracing.ContextVar("langfuse_client", default=None))
    token = tracing._client.set(client)
    yield client
    tracing._client.reset(token)


def test_each_assembly_step_span_contains_its_validation_trace(fake_tracing: FakeClient) -> None:
    execution = asyncio.run(Orchestrator(llm_client=PipelineModel()).run(
        "plaque", branch=PipelineBranch.ASSEMBLY, context={"assembly_stage": "compose"},
    ))

    assert "error" not in execution.metadata
    geometry = [span.output for span in fake_tracing.spans if span.name == "Part Geometry"]
    material = [span.output for span in fake_tracing.spans if span.name == "Part Material"]
    assert len(geometry) == len(material) == 2
    for data in geometry:
        assert data["trace"]["attempts"] == 1
        assert data["trace"]["validation_errors_count"] == 0
        assert data["trace"]["method"] == "mesh"
        assert "result" not in data
    for data in material:
        assert data["trace"]["attempts"] == 1
        assert data["trace"]["pattern"] == "uniform"
    composition = next(span.output for span in fake_tracing.spans if span.name == "Assembly Composition")
    assert composition["trace"]["attempts"] == 1
    assert composition["trace"]["instances"] == 2


def test_planner_span_contains_result_and_attempt_evidence(fake_tracing: FakeClient) -> None:
    asyncio.run(Orchestrator(llm_client=PipelineModel()).run(
        "plaque", branch=PipelineBranch.ASSEMBLY, context={"assembly_stage": "compose"},
    ))

    planner = next(span for span in fake_tracing.spans if span.name == "Assembly Planning")
    # Decision nodes plus one independent critic each; a relation per joint; one
    # interface per design; one proportion per group; and FIX-09's class and method
    # for each of the two designs. Every call is counted, including the interface
    # and shape decisions that used to run outside the shared path.
    assert planner.output == {"trace": {"attempts": 17, "validation_errors_count": 0}}
    assert all("input" not in span.inputs for span in fake_tracing.spans if span.name.startswith("A1 "))


def test_every_a1_decision_keeps_its_own_label() -> None:
    """A new A1 node must not collapse into a generic pipeline label in the report."""
    for name in ("A1 proportions", "A1 interface", "A1 relations", "A1 dimensions", "A1 contact",
                 "A1 shape_class", "A1 shape_method", "A1 detail_method"):
        assert tracing._label(name) == name
        # The scoped form is what the span actually carries: "A1 dimensions: base".
        assert tracing._label(f"{name}: base") == name
        assert tracing._label(f"{name}: root") == name
    # An unknown A1 node still falls back rather than inventing a label.
    assert tracing._label("A1 unreviewed: root") == "Pipeline step"


def test_failed_step_span_is_marked_as_an_error(fake_tracing: FakeClient) -> None:
    class Broken(PipelineModel):
        async def chat_with_functions(self, messages, functions, function_call="auto"):
            if messages[0]["content"].startswith("Generate geometry"):
                part_id = json.loads(messages[1]["content"])["part"]["id"]
                return {"choices": [{"message": {"content": json.dumps({
                    "part": part_id, "method": "mesh", "vertices": [[0, 0, 0]], "faces": [],
                })}}]}
            return await super().chat_with_functions(messages, functions, function_call)

    execution = asyncio.run(Orchestrator(llm_client=Broken()).run(
        "plaque", branch=PipelineBranch.ASSEMBLY, context={"assembly_stage": "compose", "visual_review": True},
    ))

    assert execution.metadata["failed_step"] in {"Part Geometry: base", "Part Geometry: pad"}
    assert any(name == "Part Geometry" for name, _ in fake_tracing.error_levels)
    geometry = next(span for span in fake_tracing.spans if span.name == "Part Geometry")
    assert geometry.output["trace"]["attempts"] == 2
    assert geometry.output["trace"]["validation_errors_count"] > 0
    assert geometry.details["status_message"] == "pipeline_step_failed"
    assert not fake_tracing.sdk_exceptions
    assert not any(span.name == "Assembly Visual Layout Review" for span in fake_tracing.spans)


def test_trace_pipeline_publishes_the_run_root(fake_tracing: FakeClient) -> None:
    with tracing.observation("Text → 3D", {"prompt": "plaque"}) as span:
        assert span is not None
        span.update(output={"status": "ok"})
    assert fake_tracing.spans[-1].name == "Text → 3D"
    assert fake_tracing.spans[-1].output == {"status": "ok"}


@pytest.mark.parametrize("converges", [True, False])
def test_visual_review_traces_preview_and_bounded_return_to_planner(
    fake_tracing: FakeClient, tmp_path, monkeypatch: pytest.MonkeyPatch, converges: bool,
) -> None:
    class ReviewingModel(PipelineModel):
        def __init__(self) -> None:
            super().__init__()
            self.draft = deepcopy(_PLAN)
            self.draft["parts"][1]["size_m"][2] = .09
            self.images = []

        async def chat_with_functions(self, messages, functions, function_call="auto"):
            system = messages[0]["content"]
            user = messages[1]["content"]
            if system.startswith("Describe only what you can see"):
                payload = {"subject": "a plaque", "components": ["base", "pad"],
                           "arrangement": "the pad rests on the base"}
            elif system.startswith("You are given what the image was recognised as"):
                payload = {"matches": True, "discrepancies": [], "unobservable": []}
            elif system.startswith("Describe the expected spatial arrangement"):
                payload = {"expected_layout": "Total height below 0.06m"}
            elif system.startswith("Review a proposed part layout"):
                too_tall = json.loads(user[0]["text"])["zero_roll_size_m"][2] > .06
                self.images.append(user[1]["image_url"]["url"])
                payload = {
                    "verdict": "revise" if too_tall else "approve",
                    "observed_layout": "Too tall" if too_tall else "Height fits",
                    "instances": ["pad"] if too_tall else [],
                    "diagnostic": "Reduce the pad height" if too_tall else None,
                }
            elif system.startswith("A1 "):
                if system.startswith("A1 dimensions:") and (repair := json.loads(user).get("repair")):
                    assert "previous_plan" not in repair
                    height = self.draft["parts"][1]["size_m"]
                    height[2] = .02 if converges else height[2] - .01
                payload = planning_reply(self.draft, messages)
            else:
                return await super().chat_with_functions(messages, functions, function_call)
            return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    monkeypatch.chdir(tmp_path)
    model = ReviewingModel()
    # Five rejected rounds do not fit preview's 40-call ledger once each round
    # re-checks the plan; this scenario measures the review loop, not the budget.
    result = asyncio.run(Orchestrator(llm_client=model).run(
        "Low plaque", branch=PipelineBranch.ASSEMBLY,
        context={"assembly_stage": "compose", "visual_review": True, "quality_profile": "standard"},
    ))
    reviews = [span for span in fake_tracing.spans if span.name == "Assembly Visual Layout Review"]
    returned = [span for span in fake_tracing.spans if span.name == "Assembly Return to Planner"]
    rounds = [span for span in fake_tracing.spans if span.name == "Assembly Round"]
    planners = [span for span in fake_tracing.spans if span.name == "Assembly Planning"]
    assert all("layout_preview" not in span.output for span in reviews)
    with Image.open(BytesIO(base64.b64decode(model.images[0].split(",", 1)[1]))) as image:
        assert image.format == "PNG"
    assert reviews[0].output["trace"]["verdict"] == "revise"
    assert "preview_png" not in reviews[0].output["trace"]
    first_review = fake_tracing.spans.index(reviews[0])
    assert sum(span.name == "Part Material" for span in fake_tracing.spans[:first_review]) == 2
    assert "repair" not in planners[1].inputs
    assert all(span.inputs["target"] == "dimensions/contact" for span in returned)
    assert [span.output["remaining"] for span in returned] == ([4] if converges else [4, 3, 2, 1, 0])
    assert [span.inputs["replan_budget"]["used"] for span in rounds] == ([0, 1] if converges else list(range(6)))
    if converges:
        assert "error" not in result.metadata
        assert rounds[-1].output["route"]["action"] == "complete"
        assert reviews[-1].output["trace"]["verdict"] == "approve"
        assert reviews[-1].output["trace"]["attempts"] == 1
    else:
        assert result.metadata["failed_step"] == "Assembly Visual Layout Review"
        assert rounds[-1].output["route"]["action"] == "budget_exhausted"
        assert "composition" not in model.calls
        assert model.calls.count("geometry:base") == 1


@pytest.mark.parametrize(
    ("content_flag", "retention", "raw"),
    [
        (None, None, True),
        ("1", "", True),
        ("1", "7", True),
        ("0", None, False),
        ("false", "7", False),
        ("off", None, False),
        ("1", "30", False),
        ("bogus", None, False),
    ],
)
def test_local_loopback_traces_content_by_default_with_opt_out_and_redaction(
    monkeypatch: pytest.MonkeyPatch, content_flag: str | None, retention: str | None, raw: bool,
) -> None:
    client = FakeClient()
    monkeypatch.setitem(sys.modules, "langfuse", SimpleNamespace(Langfuse=lambda **_kwargs: client))
    monkeypatch.setattr(tracing, "getproxies", dict)
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://127.0.0.1:3000")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test-sensitive")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test-sensitive")
    if content_flag is None:
        monkeypatch.delenv("SHAPEFORGE_TRACE_CONTENT", raising=False)
    else:
        monkeypatch.setenv("SHAPEFORGE_TRACE_CONTENT", content_flag)
    if retention is None:
        monkeypatch.delenv("SHAPEFORGE_TRACE_RETENTION_DAYS", raising=False)
    else:
        monkeypatch.setenv("SHAPEFORGE_TRACE_RETENTION_DAYS", retention)
    with pytest.raises(RuntimeError, match="private exception"):
        with tracing.trace_pipeline("private prompt", secrets=("explicit-secret",)) as span:
            assert span is not None
            assert span.include_content is raw
            span.update(
                output={"status": "failed", "render": "/tmp/private/assembly_render.png",
                        "layout_preview": "data:image/png;base64,cGl4ZWxz",
                        "Authorization": "Basic header-token", "diagnostic": "key was explicit-secret"},
                status_message="https://login:pw@127.0.0.1:3000 rejected sk-test-sensitive",
            )
            raise RuntimeError("private exception")
    [stored] = client.spans
    if raw:
        assert stored.inputs == {"prompt": "private prompt"}
        assert stored.output["layout_preview"] == "data:image/png;base64,cGl4ZWxz"
        assert stored.output["Authorization"] == "[REDACTED]"
        assert "[REDACTED]" in stored.output["diagnostic"]
    else:
        assert stored.inputs == {}
        assert stored.output == {"status": "failed", "render": "assembly_render.png"}
    assert stored.details["metadata"]["trace_schema_version"] == 1
    assert client.sdk_exceptions == []
    assert client.flushed == 1
    snapshot = json.dumps(stored.details)
    for secret in ("explicit-secret", "header-token", "sk-test-sensitive", "login:pw", "private exception"):
        assert secret not in snapshot


def test_trace_pipeline_still_blocks_non_loopback_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[Any] = []
    monkeypatch.setitem(sys.modules, "langfuse", SimpleNamespace(Langfuse=lambda **kwargs: created.append(kwargs)))
    monkeypatch.setattr(tracing, "getproxies", dict)
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.delenv("SHAPEFORGE_TRACE_CONTENT", raising=False)
    with tracing.trace_pipeline("chair") as span:
        assert span is None
    assert created == []


def test_default_loopback_trace_records_scoped_steps_and_full_model_io(monkeypatch: pytest.MonkeyPatch) -> None:
    client = FakeClient()
    monkeypatch.setitem(sys.modules, "langfuse", SimpleNamespace(Langfuse=lambda **_kwargs: client))
    monkeypatch.setattr(tracing, "getproxies", dict)
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://127.0.0.1:3000")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-local")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-local")
    monkeypatch.delenv("SHAPEFORGE_TRACE_CONTENT", raising=False)
    monkeypatch.delenv("SHAPEFORGE_TRACE_RETENTION_DAYS", raising=False)

    class EchoClient(LLMClient):
        model = "qwen3.5-4b-local"

        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            return {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "Check shares against parent extent.",
                        "content": '{"proportions": [{"name": "leg", "share": [0.1, 0.1, 0.5]}]}',
                    },
                }],
                "usage": {"prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165},
            }

    messages = [
        {"role": "system", "content": "A1 proportions: return shares."},
        {"role": "user", "content": '{"group": {"id": "root"}}'},
    ]
    schema = {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}

    with tracing.trace_pipeline("wooden chair") as root:
        assert root is not None
        with tracing.observation("A1 proportions: root", {"node": "proportions", "scope_id": "root"}) as step:
            assert step is not None
            asyncio.run(tracing.trace_completion(EchoClient(), "A1 proportions", messages, response_format=schema))
            step.update(output={"result": {"proportions": []}, "trace": {"validation_errors": ["bad share"]}})

    assert [s.name for s in client.spans] == ["Text → 3D", "A1 proportions: root", "A1 proportions"]
    step_span = client.spans[1]
    assert step_span.inputs == {"node": "proportions", "scope_id": "root"}
    assert step_span.output["trace"]["validation_errors"] == ["bad share"]
    gen_span = client.spans[2]
    assert gen_span.kwargs["as_type"] == "generation"
    assert gen_span.kwargs["model"] == "qwen3.5-4b-local"
    assert gen_span.inputs == messages
    assert gen_span.details["metadata"] == {"response_format": schema}
    assert gen_span.output["choices"][0]["message"]["reasoning_content"] == "Check shares against parent extent."
    assert gen_span.output["choices"][0]["message"]["content"].startswith('{"proportions"')
    assert gen_span.details["usage_details"] == {
        "prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165,
    }
