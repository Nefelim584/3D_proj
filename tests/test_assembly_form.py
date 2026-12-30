"""FIX-10 acceptance: the primary form is proved on the real mesh, not the brief."""

from __future__ import annotations

import json

import pytest

from shapeforge.assembly_form import (
    asymmetry_margin,
    check_primary_form,
    failing,
    measured_extents,
    requires_asymmetry,
    thinnest_extent,
)
from shapeforge.llm_clients import LLMClient


def box(width: float, depth: float, height: float) -> dict:
    """A closed box mesh with the exact extents asked for."""
    vertices = [
        [0, 0, 0], [width, 0, 0], [width, depth, 0], [0, depth, 0],
        [0, 0, height], [width, 0, height], [width, depth, height], [0, depth, height],
    ]
    faces = [
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
        [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
    ]
    return {"method": "mesh", "vertices_m": vertices, "faces": faces}


def wedge(width: float, depth: float, height: float) -> dict:
    """A prism whose top edge is cut back: genuinely asymmetric across Y."""
    vertices = [
        [0, 0, 0], [width, 0, 0], [width, depth, 0], [0, depth, 0],
        [0, 0, height], [width, 0, height], [width, depth * 0.4, height], [0, depth * 0.4, height],
    ]
    faces = [
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
        [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
    ]
    return {"method": "mesh", "vertices_m": vertices, "faces": faces}


def part(width: float = 0.1, depth: float = 0.1, height: float = 0.05, purpose: str = "panel") -> dict:
    return {"id": "p", "purpose": purpose, "size_m": [width, depth, height]}


def test_two_identical_bars_do_not_pass_as_an_asymmetric_panel() -> None:
    """Acceptance: a box cannot satisfy a brief that promises a shaped face."""
    flat = check_primary_form(part(purpose="irregular carved panel"), box(0.1, 0.1, 0.05),
                              asymmetry_needed=True)
    assert [item.name for item in failing(flat)] == ["asymmetry"]
    assert asymmetry_margin(box(0.1, 0.1, 0.05)["vertices_m"]) == 0.0
    # The same extents with a real cut face passes: shape, not size, decides.
    shaped = check_primary_form(part(purpose="irregular carved panel"), wedge(0.1, 0.1, 0.05),
                                asymmetry_needed=True)
    assert failing(shaped) == []
    assert asymmetry_margin(wedge(0.1, 0.1, 0.05)["vertices_m"]) > 0.01


def test_a_plain_part_is_not_asked_for_a_shape_it_never_promised() -> None:
    """The check measures only what the brief requires, so it cannot invent work."""
    plain = check_primary_form(part(purpose="flat mounting plate"), box(0.1, 0.1, 0.05))
    assert failing(plain) == []
    assert not requires_asymmetry(None, "flat mounting plate")
    assert requires_asymmetry("hand-carved panel")
    # A box is accepted for a body that never claimed a shaped face.
    assert failing(check_primary_form(part(purpose="plain block"), box(0.1, 0.1, 0.05))) == []


def test_real_extents_are_measured_from_vertices_not_declared() -> None:
    """A mesh that disagrees with its plan fails here, before detail work."""
    short = check_primary_form(part(0.1, 0.1, 0.05), box(0.1, 0.1, 0.02))
    assert [item.name for item in failing(short)] == ["measured_extents"]
    # The diagnostic carries both numbers, so a repair knows which side is wrong.
    assert "0.02" in failing(short)[0].detail and "0.05" in failing(short)[0].detail


def test_a_degenerate_body_is_refused_before_it_reaches_a_scene() -> None:
    """Zero thickness is a modelling fault, not a tolerance question."""
    flat = {"method": "mesh", "vertices_m": [[x, y, 0] for x, y in
                                             ((0, 0), (0.1, 0), (0.1, 0.1), (0, 0.1))],
            "faces": [[0, 2, 1], [0, 3, 2]]}
    checks = check_primary_form(part(0.1, 0.1, 0.05), flat)
    names = {item.name for item in failing(checks)}
    assert "solid_body" in names and "measured_extents" in names
    assert thinnest_extent(flat["vertices_m"]) == 0.0
    assert measured_extents(flat["vertices_m"]) == pytest.approx((0.1, 0.1, 0.0))


def test_the_shape_critic_sees_only_views_and_one_property() -> None:
    """FIX-10: the critic cannot be led by the brief, plan or a previous verdict."""
    from shapeforge.assembly_form import SHAPE_CRITIC_PROMPT, render_part_views, shape_critic_request

    request = shape_critic_request("the front face is cut back on one side", "aGVsbG8=")
    assert set(request) == {"property", "image_png_base64"}
    # The brief, the plan and the author's reasoning have no way in.
    assert "purpose" not in json.dumps(request) and "construction" not in json.dumps(request)
    # The prompt forbids guessing intent and forbids redesigning.
    assert "Do not guess" in SHAPE_CRITIC_PROMPT
    assert "do not propose a redesign" in SHAPE_CRITIC_PROMPT
    # An unobservable property is a failed check, never a silent pass.
    assert "unobservable" in SHAPE_CRITIC_PROMPT
    # The views are real images of the real mesh, so they show form and not a label.
    png = render_part_views(wedge(0.1, 0.1, 0.05))
    assert png[:4] == b"\x89PNG"


def test_an_instanced_body_is_measured_after_realization() -> None:
    """A repeated solid is measured as it will be exported, offsets included."""
    unit = box(0.05, 0.05, 0.05)
    identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    pair = {"method": "features", "vertices_m": unit["vertices_m"], "faces": unit["faces"],
            "instances": [identity, [[1, 0, 0], [0, 1, 0], [0, 0, 1]]],
            "offsets": [[0, 0, 0], [0.05, 0, 0]]}
    extent = measured_extents(pair["vertices_m"])
    assert extent == pytest.approx((0.05, 0.05, 0.05))
    # The check reads the realized vertices of the actual body, so a unit box whose
    # declared design matches it passes, and one that disagrees does not.
    assert failing(check_primary_form(part(0.05, 0.05, 0.05, "plain block"), unit)) == []
    assert failing(check_primary_form(part(0.1, 0.05, 0.05, "plain block"), unit))


def test_a_surface_is_decided_as_three_separate_questions() -> None:
    """FIX-11: colour, pattern and coating are separate artistic choices."""
    import asyncio

    from shapeforge.assembly_agent import assign_surface
    from shapeforge.part_materials import parse_part_material

    class Surface(LLMClient):
        model = "surface"
        supports_json_schema = True

        def __init__(self, texture):
            self.texture = texture
            self.calls: list[str] = []

        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            system = messages[0]["content"]
            self.calls.append({
                "Choose only the colour": "colour",
                "Choose only the surface character": "texture",
            }.get(next((key for key in ("Choose only the colour", "Choose only the surface character")
                          if system.startswith(key)), ""), "finish"))
            if system.startswith("Choose only the colour"):
                payload = {"color": "#AA3322", "reason": "the request states red"}
            elif system.startswith("Choose only the surface character"):
                payload = {"texture": self.texture}
            elif system.startswith("Choose only the coating"):
                payload = {"roughness": 0.4, "metallic": 0.0}
            else:
                raise AssertionError(system[:40])
            return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    part = {"id": "duvet", "purpose": "red duvet", "surface": {"description": "red wool"}}
    trace: dict = {}
    texture = {"pattern": {"op": "noise", "scale_m": [.01, .01, .01]},
               "color": "#aa3322", "roughness": 0.5, "relief_m": 0.0005}
    model = Surface(texture)
    material = asyncio.run(assign_surface(model, part, trace))
    # Three calls, one per artistic question, and the answer is a typed material.
    assert model.calls == ["colour", "texture", "finish"]
    assert material["base_color"] == "#aa3322" and material["roughness"] == 0.4
    assert parse_part_material(material).to_dict() == material
    assert trace["decisions"]["colour"]["color"] == "#aa3322"
    # Without a pattern the same surface is still a complete material.
    plain = asyncio.run(assign_surface(Surface(None), part, {}))
    assert "texture" not in plain and plain["base_color"] == "#aa3322"


def test_an_invalid_texture_is_refused_before_the_material_is_built() -> None:
    """A pattern without its required fields fails at the texture question."""
    import asyncio

    from shapeforge.assembly_agent import assign_surface

    class BadTexture(LLMClient):
        model = "bad-texture"
        supports_json_schema = True

        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            system = messages[0]["content"]
            if system.startswith("Choose only the colour"):
                payload = {"color": "#112233", "reason": "x"}
            elif system.startswith("Choose only the surface character"):
                payload = {"texture": {"op": "noise", "scale_m": [.01, .01, .01]}}
            else:
                payload = {"roughness": 0.5, "metallic": 0.0}
            return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    with pytest.raises(Exception, match="texture.pattern|missing required field"):
        asyncio.run(assign_surface(BadTexture(), {"id": "p", "purpose": "p"}, {}))


def test_an_artistic_surface_takes_the_three_question_path() -> None:
    """FIX-11: a surface that still needs a choice is decided locally, in three steps."""
    import asyncio

    from shapeforge.assembly_agent import generate_assembly_material

    class Artistic(LLMClient):
        model = "artistic"
        supports_json_schema = True

        def __init__(self):
            self.calls: list[str] = []

        async def chat_with_functions(self, messages, functions, function_call="auto", *, response_format=None):
            system = messages[0]["content"]
            if system.startswith("Choose only the colour"):
                self.calls.append("colour")
                payload = {"color": "#3366aa", "reason": "a calm blue"}
            elif system.startswith("Choose only the surface character"):
                self.calls.append("texture")
                payload = {"texture": None}
            elif system.startswith("Choose only the coating"):
                self.calls.append("finish")
                payload = {"roughness": 0.6, "metallic": 0.0}
            else:
                self.calls.append("material")
                payload = {"part": "p", "material": {"base_color": "#000000", "roughness": 0.5,
                                                     "metallic": 0.0}}
            return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    plan = {"name": "object", "parts": [
        {"id": "p", "purpose": "a panel", "size_m": [0.1, 0.1, 0.05], "up": "+z", "front": "-y",
         "surface": {"description": "", "visible_pattern": False, "artistic_choice": True}},
    ]}
    model = Artistic()
    trace: dict = {}
    material = asyncio.run(generate_assembly_material(
        model, "object", plan, "p", {"method": "mesh", "vertices_m": [], "faces": []}, trace))
    # The three artistic questions, and never the single material call.
    assert model.calls == ["colour", "texture", "finish"]
    assert material["base_color"] == "#3366aa"
    # A surface with a stated finish keeps its one call instead.
    plan["parts"][0]["surface"] = {"description": "red wool", "visible_pattern": False}
    stated = Artistic()
    asyncio.run(generate_assembly_material(
        stated, "object", plan, "p", {"method": "mesh", "vertices_m": [], "faces": []}, {}))
    assert stated.calls == ["material"]


def test_transverse_symmetry_catches_run_gek4txha_skewed_extrude_y_and_allows_side_profile_x() -> None:
    """FIX-30: extrude(axis='y') with an X-Z wedge fails transverse_symmetry; axis='x' Y-Z profile passes."""
    from shapeforge.assembly_agent import _validate_geometry

    head = {
        "id": "head_body",
        "purpose": "solid upper body",
        "size_m": [0.06, 0.24, 0.16],
        "up": "+z",
        "front": "-y",
        "anchors": [{"id": "a0", "position": [0.5, 0.5, 0.0], "normal": "-z"}],
    }
    # Exact run-gek4txha/a2 skewed X-Z trapezoid under extrude(axis="y").
    skewed_y = _validate_geometry(
        {"part": "head_body", "method": "procedural",
         "base": {"op": "extrude", "axis": "y", "outline": [[0, 0], [0.125, 0], [0.375, 0.25], [0, 0.25]]}},
        head,
    )
    checks_y = check_primary_form(head, skewed_y, brief=head["purpose"])
    failed_y = failing(checks_y)
    assert [c.name for c in failed_y] == ["transverse_symmetry"]
    assert "axis='x'" in failed_y[0].detail and "[Z_height, X_width]" in failed_y[0].detail

    # Same tapered profile placed along axis="x" ([Y_depth, Z_height]) is left-right symmetric across X.
    profile_x = _validate_geometry(
        {"part": "head_body", "method": "procedural",
         "base": {"op": "extrude", "axis": "x", "outline": [[0, 0], [1, 0], [1, 0.4], [0, 1]]}},
        head,
    )
    assert failing(check_primary_form(head, profile_x, brief=head["purpose"])) == []

    # Handed / side-anchored parts are exempted from unintended X-symmetry rejection.
    left_part = {**head, "id": "left_bracket", "purpose": "left side bracket"}
    assert failing(check_primary_form(left_part, skewed_y, brief=left_part["purpose"])) == []
    off_center = {**head, "anchors": [{"id": "a0", "position": [0.1, 0.5, 0.0], "normal": "-z"}]}
    assert failing(check_primary_form(off_center, skewed_y, brief=off_center["purpose"])) == []
