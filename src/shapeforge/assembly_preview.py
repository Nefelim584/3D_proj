"""Depth-tested views of generated meshes in their provisional zero-roll poses."""

import math
from collections.abc import Mapping
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .assembly import AssemblyPlan
from .assembly_budget import check_triangle_budget
from .composition import draft_poses
from .instance_geometry import realized, triangle_count

_PALETTE = ((73, 132, 205), (214, 125, 64), (73, 164, 120), (156, 106, 187), (196, 99, 135), (90, 159, 169))
_S2, _S3, _S6 = (math.sqrt(n) for n in (2, 3, 6))
_VIEWS = (
    ("FRONT X/Z", ((1, 0, 0), (0, 0, 1), (0, -1, 0))),
    ("SIDE Y/Z", ((0, 1, 0), (0, 0, 1), (1, 0, 0))),
    ("TOP X/Y", ((1, 0, 0), (0, 1, 0), (0, 0, 1))),
    ("THREE-QUARTER", ((1 / _S2, 1 / _S2, 0), (-1 / _S6, 1 / _S6, 2 / _S6), (1 / _S3, -1 / _S3, 1 / _S3))),
)
_SIZE = 256
_HEADER = 22
_BACKGROUND = (241, 244, 249)


def _render_view(
    world_meshes: list[tuple[np.ndarray, np.ndarray]], basis: tuple[tuple[float, ...], ...],
) -> Image.Image:
    projection = np.asarray(basis).T
    projected = [(world @ projection, faces) for world, faces in world_meshes]
    low = np.min([vertices.min(axis=0) for vertices, _ in projected], axis=0)
    high = np.max([vertices.max(axis=0) for vertices, _ in projected], axis=0)
    scale = (_SIZE - 32) / max((high - low)[:2])
    center = (low + high) / 2
    rgb = np.empty((_SIZE, _SIZE, 3), dtype=np.uint8)
    rgb[:] = _BACKGROUND
    depth = np.full((_SIZE, _SIZE), -np.inf)
    labels = np.zeros((_SIZE, _SIZE), dtype=np.int32)

    for label, (vertices, faces) in enumerate(projected, 1):
        triangles = vertices[faces]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        visible = normals[:, 2] > 0
        normals = normals[visible]
        # Lighting is in view space; nearby triangles still occlude farther ones.
        brightness = 0.62 + 0.38 * np.maximum(
            (normals @ (-0.36, 0.48, 0.8)) / np.linalg.norm(normals, axis=1), 0,
        )
        colors = (brightness[:, None] * _PALETTE[(label - 1) % len(_PALETTE)]).astype(np.uint8)
        vertices[:, :2] = (vertices[:, :2] - center[:2]) * (scale, -scale) + _SIZE / 2
        for indices, color in zip(faces[visible], colors, strict=True):
            a, b, c = vertices[indices]
            x0, y0 = np.floor(np.minimum(np.minimum(a, b), c)[:2]).astype(int)
            x1, y1 = np.ceil(np.maximum(np.maximum(a, b), c)[:2]).astype(int)
            if x0 == x1 or y0 == y1:
                continue
            x = np.arange(x0, x1) + 0.5 - a[0]
            y = np.arange(y0, y1)[:, None] + 0.5 - a[1]
            ab, ac = b - a, c - a
            area = ab[0] * ac[1] - ab[1] * ac[0]
            if area == 0:
                continue
            u = (x * ac[1] - y * ac[0]) / area
            v = (ab[0] * y - ab[1] * x) / area
            z = a[2] + u * ab[2] + v * ac[2]
            window = np.s_[y0:y1, x0:x1]
            front = (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8) & (z > depth[window])
            depth[window][front] = z[front]
            rgb[window][front] = color
            labels[window][front] = label

    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    for label in np.unique(labels):
        if label == 0:
            continue
        ys, xs = np.nonzero(labels == label)
        # Anchor the label to a visible pixel even when the centroid falls in a hole.
        i = np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2)
        draw.text(
            (int(xs[i]), int(ys[i])), str(label), anchor="mm", fill="#182235", stroke_fill="white", stroke_width=2,
        )
    return image


def preview_layout(
    plan: AssemblyPlan, geometries: Mapping[str, Mapping[str, Any]],
) -> tuple[bytes, dict[str, Any]]:
    """Render actual triangles without Blender, materials, or collision solving."""
    check_triangle_budget({part: triangle_count(mesh) for part, mesh in geometries.items()}, plan.instances)
    sizes = {part.id: part.size_m for part in plan.parts}
    designs = {
        part: (np.asarray(mesh["vertices_m"], dtype=float) - np.asarray(sizes[part]) / 2, np.asarray(mesh["faces"]))
        for part, source in geometries.items() for mesh in (realized(source),)
    }
    poses = draft_poses(plan)
    world_meshes = []
    labels = []
    lows, highs = [], []
    for label, instance in enumerate(plan.instances, 1):
        pose = poses[instance.id]
        local, faces = designs[pose.part]
        world = local @ np.asarray(pose.matrix).T + pose.center
        world_meshes.append((world, faces))
        low, high = world.min(axis=0), world.max(axis=0)
        lows.append(low)
        highs.append(high)
        labels.append({
            "label": label, "instance": instance.id, "min_m": low.round(6).tolist(), "max_m": high.round(6).tolist(),
        })

    image = Image.new("RGB", (2 * _SIZE, 2 * (_SIZE + _HEADER)), "white")
    draw = ImageDraw.Draw(image)
    for i, (name, basis) in enumerate(_VIEWS):
        x, y = (i % 2) * _SIZE, (i // 2) * (_SIZE + _HEADER)
        draw.text((x + 8, y + 6), name, fill="#182235")
        image.paste(_render_view(world_meshes, basis), (x, y + _HEADER))
    with BytesIO() as data:
        image.save(data, format="PNG")
        png = data.getvalue()
    size = (np.max(highs, axis=0) - np.min(lows, axis=0)).round(6).tolist()
    return png, {"zero_roll_size_m": size, "mesh_instances": labels}


def preview_review_bundle(
    plan: AssemblyPlan,
    geometries: Mapping[str, Mapping[str, Any]],
    output_dir: Any,
    *,
    solved_instances: list[dict[str, Any]] | None = None,
    camera_lock: Any | None = None,
    detail_ledger: Mapping[str, Any] | None = None,
    resolution: tuple[int, int] = (256, 256),
    bundle_id: str = "blockout_preview",
) -> Any:
    """Build an F26 Blockout ReviewBundle with locked cameras and separate passes (zero Blender)."""
    from pathlib import Path

    from .review_bundle import render_blockout_bundle

    check_triangle_budget({part: triangle_count(mesh) for part, mesh in geometries.items()}, plan.instances)
    parts_doc = []
    for part in plan.parts:
        mesh = realized(geometries[part.id])
        parts_doc.append({
            "part_id": part.id,
            "geometry": {
                "vertices_m": mesh["vertices_m"],
                "faces": mesh["faces"],
                **({"seams": geometries[part.id]["seams"]} if "seams" in geometries[part.id] else {}),
            },
            "material": {},
        })
    if solved_instances is not None:
        instances_doc = list(solved_instances)
    else:
        poses = draft_poses(plan)
        instances_doc = []
        for instance in plan.instances:
            pose = poses[instance.id]
            instances_doc.append({
                "id": instance.id,
                "part": pose.part,
                "location": [float(c) for c in pose.center],
                "rotation": [0.0, 0.0, 0.0],
            })
    scene_doc = {
        "plan": plan.model_dump(mode="json"),
        "parts": parts_doc,
        "instances": instances_doc,
    }
    return render_blockout_bundle(
        scene_doc,
        Path(output_dir),
        bundle_id=bundle_id,
        camera_lock=camera_lock,
        detail_ledger=detail_ledger,
        resolution=resolution,
    )
