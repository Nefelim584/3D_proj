"""The A2 JSON Schema must match the local geometry rules it front-runs."""

from __future__ import annotations

import asyncio
import json
import math
from typing import Any

import pytest

from shapeforge.assembly_agent import _ask
from shapeforge.assembly_budget import RING_SEGMENTS, revolve_profile_limit
from shapeforge.assembly_schema import geometry_schema
from shapeforge.llm_clients import LLMClient
from shapeforge.part_operations import PartOperationsError, build_part_operations, prepare_assembly_operations


def _variants(part_id: str = "handle") -> list[dict[str, Any]]:
    return geometry_schema(part_id)["anyOf"]


def _bases() -> list[tuple[dict[str, Any], str, int]]:
    """Every procedural variant as (properties, operation, pinned count)."""
    rows = []
    for variant in _variants():
        properties = variant["properties"]
        base = properties.get("base")
        if not isinstance(base, dict):
            continue
        spec = base["properties"]
        name = spec["op"]["const"]
        pinned = spec.get("segments", {}).get("const") or spec.get("steps", {}).get("const")
        rows.append((properties, name, pinned))
    return rows


def _circle(count: int) -> list[list[float]]:
    return [
        [0.5 + 0.4 * math.cos(2 * math.pi * i / count), 0.5 + 0.4 * math.sin(2 * math.pi * i / count)]
        for i in range(count)
    ]


def _edge(properties: dict[str, Any]) -> list[dict[str, Any]]:
    edge = properties.get("edge")
    if not edge:
        return []
    spec = edge["properties"]
    return [{"op": spec["op"]["const"], "amount": 0.02,
             **({"steps": spec["steps"]["const"]} if "steps" in spec else {})}]


def _recipe(properties: dict[str, Any], count: int) -> list[dict[str, Any]]:
    """A valid operation list using exactly ``count`` profile/outline/section entries."""
    base = properties["base"]["properties"]
    name = base["op"]["const"]
    if name == "extrude":
        operations = [{"op": "extrude", "axis": "z", "outline": _circle(count)}]
    elif name == "revolve":
        profile = [[0.2 + 0.001 * i, i / (count - 1)] for i in range(count)]
        data = {"radii": [r for r, _ in profile]} if "radii" in base else {"profile": profile}
        operations = [{"op": "revolve", "axis": "z", "segments": base["segments"]["const"], **data}]
    elif name == "loft":
        sections = [[i / (count - 1), 0.8, 0.8] for i in range(count)]
        operations = [{"op": "loft", "axis": "z", "segments": base["segments"]["const"],
                       "sections": sections, "power": 2}]
    else:
        raise AssertionError(f"unexpected operation {name!r}")
    return operations + _edge(properties)


@pytest.mark.parametrize(
    ("properties", "name", "pinned"),
    [(properties, name, pinned) for properties, name, pinned in _bases()
     if name in {"extrude", "revolve", "loft"}],
    ids=lambda value: str(value)[:60],
)
def test_each_cap_is_the_largest_count_the_builder_accepts(
    properties: dict[str, Any], name: str, pinned: int,
) -> None:
    spec = properties["base"]["properties"]
    key = next(field for field in ("outline", "profile", "radii", "sections") if field in spec)
    cap = spec[key]["maxItems"]
    # A reply at the advertised cap must build; the grammar may not promise more.
    build_part_operations(prepare_assembly_operations(_recipe(properties, cap)))
    # And one entry past it must fail; the cap may not hide a fitting recipe.
    with pytest.raises(PartOperationsError):
        build_part_operations(prepare_assembly_operations(_recipe(properties, cap + 1)))


def test_curve_extrude_never_promises_more_samples_than_the_builder_takes() -> None:
    for properties, name, _ in _bases():
        if name != "curve_extrude":
            continue
        spec = properties["base"]["properties"]
        # curves * steps is the sample count, which JSON Schema cannot compare;
        # pinning the product below the limit keeps every reply buildable.
        assert spec["curves"]["maxItems"] * spec["steps"]["maximum"] <= 128


def test_every_revolve_variant_caps_the_profile_at_the_tessellation_budget() -> None:
    capped = {}
    for properties, name, pinned in _bases():
        if name == "revolve":
            spec = properties["base"]["properties"]
            key = "radii" if "radii" in spec else "profile"
            capped[pinned] = spec[key]["maxItems"]
            assert capped[pinned] == revolve_profile_limit(pinned)
    # 980-point profiles in the failed run came from a cap that ignored segments.
    assert capped == {segments: revolve_profile_limit(segments) for segments in RING_SEGMENTS}


def test_edge_treatment_is_offered_only_where_the_builder_allows_it() -> None:
    for properties, name, _ in _bases():
        # A plain extrusion without rounding is legal too, so edge implies
        # extrusion, not the reverse.
        if "edge" in properties:
            assert name in {"extrude", "curve_extrude"}, name


def test_no_variant_accepts_fields_outside_its_declared_shape() -> None:
    for variant in _variants():
        assert variant["additionalProperties"] is False
    # A lifted `segments` and a string pair are the two shapes that broke the run.
    assert "segments" not in {key for variant in _variants() for key in variant["properties"]}


def test_coordinate_arrays_hold_numbers_not_strings() -> None:
    pair = {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number"}}
    seen = 0
    for properties, _, _ in _bases():
        spec = properties["base"]["properties"]
        for key in ("profile", "outline"):
            if key in spec:
                assert spec[key]["items"] == pair, key
                seen += 1
    assert seen


class _RecordingModel(LLMClient):
    def __init__(self, *, supports_json_schema: bool) -> None:
        self.supports_json_schema = supports_json_schema
        self.formats: list[dict[str, Any] | None] = []

    async def chat_with_functions(
        self, messages: list[dict[str, Any]], functions: list[dict[str, Any]],
        function_call: str | dict[str, Any] | None = "auto",
        *, response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.formats.append(response_format)
        return {"choices": [{"message": {"content": json.dumps({"part": "handle"})}}]}


@pytest.mark.parametrize(("supported", "sent_expected"), [(True, True), (False, False)])
def test_schema_is_sent_only_to_a_client_that_can_enforce_it(
    supported: bool, sent_expected: bool,
) -> None:
    model = _RecordingModel(supports_json_schema=supported)
    asyncio.run(_ask(model, "A2 Geometry handle", "prompt", {"part": "handle"}, 1024,
                     schema=geometry_schema("handle")))
    sent = model.formats[0]
    assert (sent is not None) is sent_expected
    if sent is not None:
        assert sent["type"] == "json_schema"
        assert sent["json_schema"]["schema"] == geometry_schema("handle")


@pytest.mark.parametrize(("content", "limit", "error"), [
    ('{"part":"a","part":"b"}', 1024, "duplicate keys"),
    ('{"x":1e999}', 1024, "must be finite"),
    ('{"x":NaN}', 1024, "must be finite"),
    (r'{"x":"\ud800"}', 1024, "unpaired Unicode surrogate"),
    ('{"x":' + "[" * 40 + "0" + "]" * 40 + "}", 1024, "nesting"),
    ('{"x":"ююю"}', 12, "exceeds 12 bytes"),
])
def test_assembly_rejects_bad_wire_json_from_a_client_without_grammar(content, limit, error):
    class Reply(_RecordingModel):
        async def chat_with_functions(self, *args, **kwargs):
            return {"choices": [{"message": {"content": content}}]}

    with pytest.raises(RuntimeError, match=error):
        asyncio.run(_ask(Reply(supports_json_schema=False), "A2 Geometry", "prompt", {}, limit))


def test_mesh_grammar_keeps_fractional_coordinates_expressible():
    mesh = next(spec["properties"] for spec in _variants() if "vertices" in spec["properties"])
    assert mesh["vertices"]["items"]["items"]["type"] == "number"
    assert mesh["faces"]["items"]["items"]["type"] == "integer"


def test_geometry_fragment_and_placements_schemas_support_method_narrowing_and_no_refusal() -> None:
    """FIX-30: A2/A4 schemas can drop refusal branches and narrow geometry variants to decided_method."""
    from shapeforge.assembly_schema import fragment_schema, placements_schema
    from shapeforge.geometry_recipe import Feature

    rev = geometry_schema("handle", revolve_axes=["z"], decided_method="revolve", allow_refusal=False)["anyOf"]
    assert not any("refusal" in v["properties"] for v in rev)
    base_ops = {v["properties"]["base"]["properties"]["op"]["const"] for v in rev if "base" in v["properties"]}
    assert base_ops == {"revolve"}
    assert any(v["properties"].get("method") == {"const": "features"} for v in rev)

    ext = geometry_schema("head", revolve_axes=["z"], decided_method="extrude", allow_refusal=False)["anyOf"]
    assert not any("refusal" in v["properties"] for v in ext)
    ext_ops = {v["properties"]["base"]["properties"]["op"]["const"] for v in ext if "base" in v["properties"]}
    assert ext_ops == {"extrude", "curve_extrude"}

    frag = fragment_schema(Feature(id="core", op="extrude", inputs={}, result="body"), [], allow_refusal=False)
    assert "anyOf" not in frag and "params" in frag["properties"]

    place = placements_schema(["handle"], {}, allow_refusal=False)
    assert "anyOf" not in place and "joints" in place["properties"]
