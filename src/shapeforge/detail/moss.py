"""Moss instancing on vertical surfaces via Geometry Nodes."""

from __future__ import annotations

import bpy


def add_moss_on_vertical(
    obj: bpy.types.Object,
    density: float = 50.0,
    max_height: float = 2.0,
    scale: float = 1.0,
    normal_threshold: float = 0.7,
) -> None:
    """Add moss instancing on near-vertical faces (|normal.z| < threshold)."""
    if obj.type != "MESH":
        return
    
    # This would use Geometry Nodes with normal-based selection
    # Placeholder for now - full implementation needs GN node group
    pass