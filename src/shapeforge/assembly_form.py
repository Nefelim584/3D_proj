"""FIX-10: prove the primary form on the mesh that will actually be used.

The blockout reasons about proxy boxes; this module reads the real vertices and
answers only what geometry can settle — the measured extents, the thinnest wall,
and whether the shape is actually asymmetric rather than asymmetric only in its
description. A part whose brief calls it a hand-carved panel but whose mesh is a
plain box fails here, before any detail work spends a call.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from io import BytesIO
from typing import Any

from .instance_geometry import realized

__all__ = [
    "FormCheck",
    "allows_transverse_asymmetry",
    "asymmetry_margin",
    "check_primary_form",
    "check_transverse_symmetry",
    "failing",
    "measured_extents",
    "render_part_views",
    "requires_asymmetry",
    "SHAPE_CRITIC_PROMPT",
    "shape_critic_request",
    "thinnest_extent",
]

Vec3 = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class FormCheck:
    """One measurable property of a part's own mesh."""

    name: str
    passed: bool
    detail: str
    route: str = "geometry"

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "detail": self.detail, "route": self.route}


def _vertices(mesh: Mapping[str, Any]) -> list[Vec3]:
    source = _instanced(mesh) if "instances" in mesh else mesh["vertices_m"]
    return [(float(point[0]), float(point[1]), float(point[2])) for point in source]


def _instanced(mesh: Mapping[str, Any]) -> list[Sequence[float]]:
    from .instance_geometry import points

    return list(points(mesh))


def measured_extents(vertices: Sequence[Vec3]) -> Vec3:
    """The real span of the mesh on each axis, in metres."""
    lows = [min(point[axis] for point in vertices) for axis in range(3)]
    highs = [max(point[axis] for point in vertices) for axis in range(3)]
    return (highs[0] - lows[0], highs[1] - lows[1], highs[2] - lows[2])


def thinnest_extent(vertices: Sequence[Vec3]) -> float:
    """The smallest measured span: the number that exposes a degenerate body."""
    return min(measured_extents(vertices))


def asymmetry_margin(vertices: Sequence[Vec3], axis: int = 1) -> float:
    """How far the mesh differs from its own 3D mirror across ``axis``.

    Measured in full normalized 3D coordinates rather than a 1D projection, so
    both cut-back profiles (e.g. a wedge across Y) and sheared transverse
    trapezoids whose 1D projection still covers [0, 1] are accurately detected.
    """
    if not vertices:
        return 0.0
    lows = tuple(min(point[i] for point in vertices) for i in range(3))
    spans = tuple(max(point[i] for point in vertices) - lows[i] for i in range(3))
    if spans[axis] <= 0:
        return 0.0
    unique_norm = list({
        tuple(round((point[i] - lows[i]) / spans[i], 6) if spans[i] > 0 else 0.0 for i in range(3))
        for point in vertices
    })
    own = set(unique_norm)
    mirrored = [
        tuple(round(1.0 - pt[i], 6) if i == axis else pt[i] for i in range(3))
        for pt in unique_norm
    ]
    if own == set(mirrored):
        return 0.0
    return max(
        min(math.dist(target, pt) for pt in unique_norm)
        for target in mirrored
    )


def allows_transverse_asymmetry(part: Mapping[str, Any], brief: str | None = None) -> bool:
    """Whether left-right (X) asymmetry is plausibly intended for this part."""
    if requires_asymmetry(brief, part.get("purpose")):
        return True
    for anchor in part.get("anchors") or ():
        pos = anchor.get("position") if isinstance(anchor, Mapping) else None
        if isinstance(pos, (list, tuple)) and len(pos) == 3 and abs(float(pos[0]) - 0.5) > 1e-3:
            return True
    text = f"{part.get('id') or ''} {part.get('purpose') or ''} {brief or ''}".casefold()
    markers = (
        "left", "right", "side", "corner", "l-shape", "slant", "hook", "spout",
        "wing", "arm", "ear", "latch", "lever", "bracket", "curved", "bend",
    )
    return any(marker in text for marker in markers)


def check_transverse_symmetry(
    part: Mapping[str, Any],
    geometry: Mapping[str, Any],
    *,
    brief: str | None = None,
    asymmetry_needed: bool = False,
    threshold: float = 0.05,
) -> FormCheck | None:
    """Catch unintended left-right (X) skew such as drawing a Y-Z profile in extrude(axis='y')."""
    if asymmetry_needed or allows_transverse_asymmetry(part, brief):
        return None
    ops = geometry.get("operations") if isinstance(geometry, Mapping) else None
    base = ops[0] if isinstance(ops, list) and ops and isinstance(ops[0], Mapping) else None
    if base is None or base.get("op") not in ("extrude", "curve_extrude") or base.get("axis") != "y":
        return None
    vertices = _vertices(realized(geometry))
    margin = asymmetry_margin(vertices, axis=0)
    if margin <= threshold:
        return FormCheck(
            "transverse_symmetry",
            True,
            f"left-right X mirror margin is {margin:.4f} (within {threshold:.2f})",
            route="geometry",
        )
    return FormCheck(
        "transverse_symmetry",
        False,
        f"unintended left-right X asymmetry (mirror margin {margin:.4f} > {threshold:.2f}); "
        "extrude(axis='y') uses outline [u, v] = [Z_height, X_width]; for a front-to-back Y-Z "
        "side profile use axis='x' with outline [Y_depth, Z_height], otherwise make the X-Z profile symmetric.",
        route="geometry",
    )


def render_part_views(geometry: Mapping[str, Any], *, size: int = 256) -> bytes:
    """Render one design's own mesh from four directions as a PNG.

    The views are the evidence a shape critic is given: nothing about the plan,
    the brief or previous verdicts, so a review cannot be led to its conclusion.
    """
    import numpy as np
    from PIL import Image, ImageDraw

    from .assembly_preview import _HEADER, _SIZE, _VIEWS, _render_view

    body = realized(geometry)
    vertices = np.asarray(body["vertices_m"], dtype=float)
    faces = np.asarray(body["faces"], dtype=int)
    image = Image.new("RGB", (2 * _SIZE, 2 * (_SIZE + _HEADER)), "white")
    draw = ImageDraw.Draw(image)
    for index, (name, basis) in enumerate(_VIEWS):
        x, y = (index % 2) * _SIZE, (index // 2) * (_SIZE + _HEADER)
        draw.text((x + 8, y + 6), name, fill="#182235")
        image.paste(_render_view([(vertices.copy(), faces)], basis), (x, y + _HEADER))
    with BytesIO() as data:
        image.save(data, format="PNG")
        return data.getvalue()


def check_primary_form(
    part: Mapping[str, Any], geometry: Mapping[str, Any], *,
    brief: str | None = None, asymmetry_needed: bool = False,
) -> list[FormCheck]:
    """Checks that only the real mesh can answer, for one design.

    ``brief`` and ``asymmetry_needed`` say what the design promises; the mesh
    decides whether it delivered. Everything else in the assembly keeps its own
    node, so this check never re-opens the plan.
    """
    vertices = _vertices(realized(geometry))
    extents = measured_extents(vertices)
    declared = tuple(float(value) for value in part["size_m"])
    checks = [
        FormCheck(
            "measured_extents",
            all(abs(measured - want) <= 1e-6 for measured, want in zip(extents, declared)),
            f"measured {tuple(round(value, 6) for value in extents)} m against the declared "
            f"{declared}; a deviation means the mesh is not the planned body",
        ),
    ]
    thinnest = thinnest_extent(vertices)
    checks.append(FormCheck(
        "solid_body",
        thinnest > 1e-4,
        f"the thinnest measured span is {thinnest:.6f} m"
        + ("" if thinnest > 1e-4 else "; this is a degenerate body, not a part"),
    ))
    if asymmetry_needed:
        margin = asymmetry_margin(vertices)
        checks.append(FormCheck(
            "asymmetry",
            margin > 0.01,
            f"the mesh differs from its own mirror by {margin:.4f} of its depth"
            + ("" if margin > 0.01 else f"; {brief or part.get('purpose')!r} needs a shape a box cannot give"),
            route="geometry",
        ))
    elif (sym_check := check_transverse_symmetry(part, geometry, brief=brief, asymmetry_needed=False)) is not None:
        checks.append(sym_check)
    return checks


def failing(checks: Sequence[FormCheck]) -> list[FormCheck]:
    """Only the checks that failed, in the order they were made."""
    return [item for item in checks if not item.passed]


SHAPE_CRITIC_PROMPT = """Look at the image and answer one question about the shape it shows.
You are given the image and the one property the part must have. Do not guess what the object is,
do not infer intent from a name, and do not propose a redesign. Return only
{"passed":true,"observed":"what you can actually see"} or
{"passed":false,"observed":"what you see","discrepancy":"the concrete difference"}.
If the image does not let you judge the property, return {"passed":false,"observed":"unobservable",
"discrepancy":"the property cannot be seen in this view"}."""


def shape_critic_request(property_text: str, image: str) -> dict[str, Any]:
    """The critic's whole input: the views and one checkable property, nothing else.

    No brief, plan, name or previous verdict goes in, so the verdict cannot be
    talked into agreeing with the generator that produced the mesh.
    """
    return {"property": property_text, "image_png_base64": image}


def requires_asymmetry(brief: str | None, purpose: str | None = None) -> bool:
    """Whether a design's own description promises a non-box shape.

    This is a wording test on the *author's* brief, used only to decide whether to
    measure; the verdict itself is the geometry margin, never the wording.
    """
    text = f"{brief or ''} {purpose or ''}".casefold()
    markers = ("carv", "asymmetr", "irregular", "sculpt", "hand-", "organic", "one-sided", "angled")
    return any(marker in text for marker in markers)


