"""SDF (Signed Distance Function) Library for ShapeForge.

Provides a composable library of SDF primitives, operations, and transforms
that can be combined to create complex implicit surfaces.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# Type alias for SDF functions
SDF = Callable[[float, float, float], float]


# ─── Primitive SDFs ─────────────────────────────────────────────────────────


def sphere(radius: float = 1.0) -> SDF:
    """Sphere SDF centered at origin."""
    def sdf(x: float, y: float, z: float) -> float:
        return math.sqrt(x * x + y * y + z * z) - radius
    return sdf


def box(size: tuple[float, float, float]) -> SDF:
    """Axis-aligned box SDF centered at origin."""
    sx, sy, sz = size
    def sdf(x: float, y: float, z: float) -> float:
        qx = abs(x) - sx
        qy = abs(y) - sy
        qz = abs(z) - sz
        return math.sqrt(
            max(qx, 0) ** 2 + max(qy, 0) ** 2 + max(qz, 0) ** 2
        ) + min(max(qx, max(qy, qz)), 0)
    return sdf


def cylinder(radius: float, height: float) -> SDF:
    """Infinite cylinder along Z-axis, capped at height."""
    def sdf(x: float, y: float, z: float) -> float:
        d = math.sqrt(x * x + y * y) - radius
        d = max(d, abs(z) - height)
        return d
    return sdf


def cone(radius: float, height: float) -> SDF:
    """Cone along Z-axis, point at +height, base at -height."""
    def sdf(x: float, y: float, z: float) -> float:
        r = math.sqrt(x * x + y * y)
        q = r / radius
        k = height / radius
        return max(q * k - z * k - height, z - height)
    return sdf


def torus(major_radius: float, minor_radius: float) -> SDF:
    """Torus in XY plane."""
    def sdf(x: float, y: float, z: float) -> float:
        qx = math.sqrt(x * x + y * y) - major_radius
        return math.sqrt(qx * qx + z * z) - minor_radius
    return sdf


def plane(normal: tuple[float, float, float], distance: float = 0.0) -> SDF:
    """Infinite plane SDF."""
    nx, ny, nz = normal
    length = math.sqrt(nx * nx + ny * ny + nz * nz)
    nx, ny, nz = nx / length, ny / length, nz / length

    def sdf(x: float, y: float, z: float) -> float:
        return x * nx + y * ny + z * nz - distance
    return sdf


def hex_prism(radius: float, height: float) -> SDF:
    """Hexagonal prism along Z-axis."""
    def sdf(x: float, y: float, z: float) -> float:
        # Hexagon in XY
        k = (math.sqrt(3), 1.0)
        px = abs(x)
        py = abs(y)
        d = max(
            (px * k[0] + py * k[1]) * 0.5,
            py
        ) - radius
        d = max(d, abs(z) - height)
        return d
    return sdf


def capsule(radius: float, height: float) -> SDF:
    """Capsule (cylinder with hemispherical ends) along Z-axis."""
    def sdf(x: float, y: float, z: float) -> float:
        r = math.sqrt(x * x + y * y)
        h = height - radius
        d = max(r - radius, abs(z) - h)
        return d - min(max(r - radius, 0), max(abs(z) - h, 0))
    return sdf


def ellipsoid(rx: float, ry: float, rz: float) -> SDF:
    """Ellipsoid SDF."""
    def sdf(x: float, y: float, z: float) -> float:
        k0 = math.sqrt((x / rx) ** 2 + (y / ry) ** 2 + (z / rz) ** 2)
        k1 = math.sqrt((x / (rx * rx)) ** 2 + (y / (ry * ry)) ** 2 + (z / (rz * rz)) ** 2)
        return k0 * (k0 - 1.0) / k1
    return sdf


# ─── Boolean Operations ─────────────────────────────────────────────────────


def union(a: SDF, b: SDF) -> SDF:
    """Boolean union (minimum)."""
    def sdf(x: float, y: float, z: float) -> float:
        return min(a(x, y, z), b(x, y, z))
    return sdf


def difference(a: SDF, b: SDF) -> SDF:
    """Boolean difference (a - b)."""
    def sdf(x: float, y: float, z: float) -> float:
        return max(a(x, y, z), -b(x, y, z))
    return sdf


def intersection(a: SDF, b: SDF) -> SDF:
    """Boolean intersection (maximum)."""
    def sdf(x: float, y: float, z: float) -> float:
        return max(a(x, y, z), b(x, y, z))
    return sdf


def smooth_union(a: SDF, b: SDF, k: float = 0.2) -> SDF:
    """Smooth union with blending parameter k."""
    def sdf(x: float, y: float, z: float) -> float:
        da = a(x, y, z)
        db = b(x, y, z)
        h = max(k - abs(da - db), 0) / k
        return min(da, db) - h * h * h * k / 6.0
    return sdf


def smooth_difference(a: SDF, b: SDF, k: float = 0.2) -> SDF:
    """Smooth difference with blending parameter k."""
    def sdf(x: float, y: float, z: float) -> float:
        da = a(x, y, z)
        db = -b(x, y, z)
        h = max(k - abs(da - db), 0) / k
        return max(da, db) + h * h * h * k / 6.0
    return sdf


def smooth_intersection(a: SDF, b: SDF, k: float = 0.2) -> SDF:
    """Smooth intersection with blending parameter k."""
    def sdf(x: float, y: float, z: float) -> float:
        da = a(x, y, z)
        db = b(x, y, z)
        h = max(k - abs(da - db), 0) / k
        return max(da, db) + h * h * h * k / 6.0
    return sdf


# ─── Transforms ─────────────────────────────────────────────────────────────


def translate(sdf: SDF, dx: float, dy: float, dz: float) -> SDF:
    """Translate SDF."""
    def transformed(x: float, y: float, z: float) -> float:
        return sdf(x - dx, y - dy, z - dz)
    return transformed


def scale(sdf: SDF, sx: float, sy: float, sz: float) -> SDF:
    """Non-uniform scale SDF (approximate - exact requires distance correction)."""
    def transformed(x: float, y: float, z: float) -> float:
        return sdf(x / sx, y / sy, z / sz) * min(sx, sy, sz)
    return transformed


def uniform_scale(sdf: SDF, s: float) -> SDF:
    """Uniform scale SDF."""
    def transformed(x: float, y: float, z: float) -> float:
        return sdf(x / s, y / s, z / s) * s
    return transformed


def rotate_x(sdf: SDF, angle: float) -> SDF:
    """Rotate SDF around X-axis (radians)."""
    c = math.cos(angle)
    s = math.sin(angle)
    def transformed(x: float, y: float, z: float) -> float:
        return sdf(x, y * c - z * s, y * s + z * c)
    return transformed


def rotate_y(sdf: SDF, angle: float) -> SDF:
    """Rotate SDF around Y-axis (radians)."""
    c = math.cos(angle)
    s = math.sin(angle)
    def transformed(x: float, y: float, z: float) -> float:
        return sdf(x * c + z * s, y, -x * s + z * c)
    return transformed


def rotate_z(sdf: SDF, angle: float) -> SDF:
    """Rotate SDF around Z-axis (radians)."""
    c = math.cos(angle)
    s = math.sin(angle)
    def transformed(x: float, y: float, z: float) -> float:
        return sdf(x * c - y * s, x * s + y * c, z)
    return transformed


def twist(sdf: SDF, k: float) -> SDF:
    """Twist SDF around Z-axis (k = twist factor)."""
    def transformed(x: float, y: float, z: float) -> float:
        c = math.cos(k * z)
        s = math.sin(k * z)
        return sdf(x * c - y * s, x * s + y * c, z)
    return transformed


def bend(sdf: SDF, k: float) -> SDF:
    """Bend SDF around Y-axis (k = bend factor)."""
    def transformed(x: float, y: float, z: float) -> float:
        c = math.cos(k * x)
        s = math.sin(k * x)
        return sdf(x * c + z * s, y, -x * s + z * c)
    return transformed


# ─── Modifiers ──────────────────────────────────────────────────────────────


def repeat(sdf: SDF, spacing: tuple[float, float, float]) -> SDF:
    """Infinite repetition of SDF in 3D grid."""
    sx, sy, sz = spacing
    def repeated(x: float, y: float, z: float) -> float:
        qx = x - sx * round(x / sx) if sx > 0 else x
        qy = y - sy * round(y / sy) if sy > 0 else y
        qz = z - sz * round(z / sz) if sz > 0 else z
        return sdf(qx, qy, qz)
    return repeated


def mirror(sdf: SDF, axis: str = "x") -> SDF:
    """Mirror SDF across axis."""
    if axis == "x":
        def mirrored(x: float, y: float, z: float) -> float:
            return sdf(abs(x), y, z)
    elif axis == "y":
        def mirrored(x: float, y: float, z: float) -> float:
            return sdf(x, abs(y), z)
    elif axis == "z":
        def mirrored(x: float, y: float, z: float) -> float:
            return sdf(x, y, abs(z))
    else:
        def mirrored(x: float, y: float, z: float) -> float:
            return sdf(abs(x), abs(y), abs(z))
    return mirrored


def shell(sdf: SDF, thickness: float) -> SDF:
    """Create hollow shell from SDF."""
    def shelled(x: float, y: float, z: float) -> float:
        return abs(sdf(x, y, z)) - thickness
    return shelled


def offset(sdf: SDF, distance: float) -> SDF:
    """Offset SDF surface by distance."""
    def offset_sdf(x: float, y: float, z: float) -> float:
        return sdf(x, y, z) - distance
    return offset_sdf


def onion(sdf: SDF, thickness: float) -> SDF:
    """Create thin shell (onion) from SDF."""
    def onion_sdf(x: float, y: float, z: float) -> float:
        return abs(sdf(x, y, z)) - thickness
    return onion_sdf


# ─── Domain Distortions ─────────────────────────────────────────────────────


def displace(sdf: SDF, displacement: SDF) -> SDF:
    """Displace SDF by another SDF (domain warping)."""
    def displaced(x: float, y: float, z: float) -> float:
        d = displacement(x, y, z)
        # Simple displacement - in practice would need gradient
        return sdf(x + d, y + d, z + d)
    return displaced


def noise_distort(sdf: SDF, scale: float = 1.0, strength: float = 0.1) -> SDF:
    """Add noise distortion to SDF domain."""
    def distorted(x: float, y: float, z: float) -> float:
        # Simple pseudo-random noise
        def noise(px: float, py: float, pz: float) -> float:
            n = math.sin(px * 12.9898 + py * 78.233 + pz * 37.719) * 43758.5453
            return n - math.floor(n)

        nx = noise(x * scale, y * scale, z * scale) * 2 - 1
        ny = noise(x * scale + 100, y * scale, z * scale) * 2 - 1
        nz = noise(x * scale, y * scale + 100, z * scale) * 2 - 1

        return sdf(x + nx * strength, y + ny * strength, z + nz * strength)
    return distorted


# ─── Advanced Primitives ────────────────────────────────────────────────────


def gyroid(thickness: float = 0.1) -> SDF:
    """Gyroid minimal surface SDF."""
    def sdf(x: float, y: float, z: float) -> float:
        return (math.sin(x) * math.cos(y) +
                math.sin(y) * math.cos(z) +
                math.sin(z) * math.cos(x)) - thickness
    return sdf


def schwarz_p(thickness: float = 0.1) -> SDF:
    """Schwarz P minimal surface SDF."""
    def sdf(x: float, y: float, z: float) -> float:
        return (math.cos(x) + math.cos(y) + math.cos(z)) - thickness
    return sdf


def schwarz_d(thickness: float = 0.1) -> SDF:
    """Schwarz D minimal surface SDF."""
    def sdf(x: float, y: float, z: float) -> float:
        return (math.sin(x) * math.sin(y) * math.sin(z) +
                math.sin(x) * math.cos(y) * math.cos(z) +
                math.cos(x) * math.sin(y) * math.cos(z) +
                math.cos(x) * math.cos(y) * math.sin(z)) - thickness
    return sdf


def lattice(spacing: float = 1.0, radius: float = 0.1) -> SDF:
    """Cubic lattice SDF (intersecting cylinders)."""
    def sdf(x: float, y: float, z: float) -> float:
        # Three orthogonal cylinders
        cx = math.sqrt(y * y + z * z) - radius
        cy = math.sqrt(x * x + z * z) - radius
        cz = math.sqrt(x * x + y * y) - radius
        return min(cx, min(cy, cz))
    return sdf


def diamond_lattice(spacing: float = 1.0, radius: float = 0.1) -> SDF:
    """Diamond lattice (tetrahedral) SDF."""
    def sdf(x: float, y: float, z: float) -> float:
        # Four cylinders along tetrahedral directions
        dirs = [
            (1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)
        ]
        d = float('inf')
        for dx, dy, dz in dirs:
            # Project onto direction
            t = (x * dx + y * dy + z * dz) / 3.0
            px, py, pz = t * dx, t * dy, t * dz
            dist = math.sqrt((x - px) ** 2 + (y - py) ** 2 + (z - pz) ** 2) - radius
            d = min(d, dist)
        return d
    return sdf


def screw_thread(pitch: float = 1.0, radius: float = 1.0, height: float = 5.0, threads: int = 5) -> SDF:
    """Screw thread SDF."""
    def sdf(x: float, y: float, z: float) -> float:
        # Helical thread
        r = math.sqrt(x * x + y * y)
        a = math.atan2(y, x)
        h = pitch / (2 * math.pi)

        # Thread profile (triangular)
        thread_z = (a + z / h) * pitch / (2 * math.pi)
        thread_z = thread_z - math.floor(thread_z / pitch) * pitch

        # Thread shape
        thread_r = radius + 0.1 * (1 - abs(thread_z - pitch * 0.5) / (pitch * 0.5))

        d = max(r - thread_r, abs(z) - height)
        return d
    return sdf


def spiral(turns: float = 3.0, radius: float = 1.0, tube_radius: float = 0.1) -> SDF:
    """Spiral tube SDF."""
    def sdf(x: float, y: float, z: float) -> float:
        r = math.sqrt(x * x + y * y)
        a = math.atan2(y, x)
        target_r = radius + a / (2 * math.pi) * 0.5  # Spiral outward
        d = math.sqrt((r - target_r) ** 2 + z ** 2) - tube_radius
        return d
    return sdf


# ─── Combinators ────────────────────────────────────────────────────────────


def blend(a: SDF, b: SDF, t: float) -> SDF:
    """Linear blend between two SDFs."""
    def blended(x: float, y: float, z: float) -> float:
        return a(x, y, z) * (1 - t) + b(x, y, z) * t
    return blended


def morph(a: SDF, b: SDF, t: float) -> SDF:
    """Morph between two SDFs (with smoothing)."""
    def morphed(x: float, y: float, z: float) -> float:
        da = a(x, y, z)
        db = b(x, y, z)
        return da * (1 - t) + db * t
    return morphed


# ─── Utility Functions ──────────────────────────────────────────────────────


@dataclass
class SDFInfo:
    """Metadata about an SDF."""
    name: str
    description: str
    parameters: dict[str, Any]


def get_primitives() -> dict[str, SDFInfo]:
    """Get available primitive SDFs with metadata."""
    return {
        "sphere": SDFInfo("sphere", "Sphere centered at origin", {"radius": "float"}),
        "box": SDFInfo("box", "Axis-aligned box", {"size": "(float, float, float)"}),
        "cylinder": SDFInfo("cylinder", "Capped cylinder along Z", {"radius": "float", "height": "float"}),
        "cone": SDFInfo("cone", "Cone along Z", {"radius": "float", "height": "float"}),
        "torus": SDFInfo("torus", "Torus in XY plane", {"major_radius": "float", "minor_radius": "float"}),
        "plane": SDFInfo("plane", "Infinite plane", {"normal": "(float, float, float)", "distance": "float"}),
        "hex_prism": SDFInfo("hex_prism", "Hexagonal prism along Z", {"radius": "float", "height": "float"}),
        "capsule": SDFInfo("capsule", "Capsule along Z", {"radius": "float", "height": "float"}),
        "ellipsoid": SDFInfo("ellipsoid", "Ellipsoid", {"rx": "float", "ry": "float", "rz": "float"}),
        "gyroid": SDFInfo("gyroid", "Gyroid minimal surface", {"thickness": "float"}),
        "schwarz_p": SDFInfo("schwarz_p", "Schwarz P minimal surface", {"thickness": "float"}),
        "schwarz_d": SDFInfo("schwarz_d", "Schwarz D minimal surface", {"thickness": "float"}),
        "diamond_lattice": SDFInfo(
            "diamond_lattice",
            "Diamond lattice",
            {"spacing": "float", "radius": "float"},
        ),
        "screw_thread": SDFInfo(
            "screw_thread",
            "Screw thread",
            {"pitch": "float", "radius": "float", "height": "float", "threads": "int"},
        ),
        "spiral": SDFInfo(
            "spiral",
            "Spiral tube",
            {"turns": "float", "radius": "float", "tube_radius": "float"},
        ),
    }


def get_operations() -> dict[str, SDFInfo]:
    """Get available boolean operations."""
    return {
        "union": SDFInfo("union", "Boolean union (min)", {"a": "SDF", "b": "SDF"}),
        "difference": SDFInfo("difference", "Boolean difference (a - b)", {"a": "SDF", "b": "SDF"}),
        "intersection": SDFInfo("intersection", "Boolean intersection (max)", {"a": "SDF", "b": "SDF"}),
        "smooth_union": SDFInfo("smooth_union", "Smooth union with blending", {"a": "SDF", "b": "SDF", "k": "float"}),
        "smooth_difference": SDFInfo("smooth_difference", "Smooth difference", {"a": "SDF", "b": "SDF", "k": "float"}),
        "smooth_intersection": SDFInfo(
            "smooth_intersection",
            "Smooth intersection",
            {"a": "SDF", "b": "SDF", "k": "float"},
        ),
    }


def get_transforms() -> dict[str, SDFInfo]:
    """Get available transforms."""
    return {
        "translate": SDFInfo("translate", "Translate", {"sdf": "SDF", "dx": "float", "dy": "float", "dz": "float"}),
        "scale": SDFInfo("scale", "Non-uniform scale", {"sdf": "SDF", "sx": "float", "sy": "float", "sz": "float"}),
        "uniform_scale": SDFInfo("uniform_scale", "Uniform scale", {"sdf": "SDF", "s": "float"}),
        "rotate_x": SDFInfo("rotate_x", "Rotate around X", {"sdf": "SDF", "angle": "float"}),
        "rotate_y": SDFInfo("rotate_y", "Rotate around Y", {"sdf": "SDF", "angle": "float"}),
        "rotate_z": SDFInfo("rotate_z", "Rotate around Z", {"sdf": "SDF", "angle": "float"}),
        "twist": SDFInfo("twist", "Twist around Z", {"sdf": "SDF", "k": "float"}),
        "bend": SDFInfo("bend", "Bend around Y", {"sdf": "SDF", "k": "float"}),
        "repeat": SDFInfo("repeat", "Infinite repetition", {"sdf": "SDF", "spacing": "(float, float, float)"}),
        "mirror": SDFInfo("mirror", "Mirror across axis", {"sdf": "SDF", "axis": "str"}),
        "shell": SDFInfo("shell", "Hollow shell", {"sdf": "SDF", "thickness": "float"}),
        "offset": SDFInfo("offset", "Offset surface", {"sdf": "SDF", "distance": "float"}),
        "onion": SDFInfo("onion", "Thin shell", {"sdf": "SDF", "thickness": "float"}),
    }


# ─── SDF Code Generation ────────────────────────────────────────────────────


def generate_sdf_code(name: str, **params) -> str:
    """Generate Python code for an SDF by name with parameters."""
    primitives_map = {
        "sphere": "sphere",
        "box": "box",
        "cylinder": "cylinder",
        "cone": "cone",
        "torus": "torus",
        "plane": "plane",
        "hex_prism": "hex_prism",
        "capsule": "capsule",
        "ellipsoid": "ellipsoid",
        "gyroid": "gyroid",
        "schwarz_p": "schwarz_p",
        "schwarz_d": "schwarz_d",
        "lattice": "lattice",
        "diamond_lattice": "diamond_lattice",
        "screw_thread": "screw_thread",
        "spiral": "spiral",
    }

    if name in primitives_map:
        func_name = primitives_map[name]
        param_str = ", ".join(f"{k}={repr(v)}" for k, v in params.items())
        return f"from shapeforge.sdf import {func_name}\n\nsdf = {func_name}({param_str})"

    return f"# Unknown SDF: {name}\ndef sdf(x, y, z):\n    return 0.0"


if __name__ == "__main__":
    # Demo: print available SDFs
    print("=== Primitives ===")
    for name, info in get_primitives().items():
        print(f"  {name}: {info.description} - params: {info.parameters}")

    print("\n=== Operations ===")
    for name, info in get_operations().items():
        print(f"  {name}: {info.description}")

    print("\n=== Transforms ===")
    for name, info in get_transforms().items():
        print(f"  {name}: {info.description}")