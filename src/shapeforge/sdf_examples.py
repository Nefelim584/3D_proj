"""SDF Examples for ShapeForge.

Demonstrates various SDF primitives, operations, and advanced forms
including screw threads, gyroids, lattices, and organic forms.
"""

from __future__ import annotations

import math
from shapeforge.sdf import (
    sphere, box, cylinder, ellipsoid,
    gyroid, lattice, diamond_lattice,
    screw_thread, spiral,
    union, difference, intersection, smooth_union,
    translate, rotate_x,
    repeat, mirror, shell, offset, onion,
    noise_distort, morph,
)


# ─── Example 1: Screw Thread ────────────────────────────────────────────────

def example_screw_thread() -> str:
    """Generate a screw thread SDF."""
    # M10x1.5 screw thread
    sdf = screw_thread(
        pitch=1.5,
        radius=5.0,
        height=20.0,
        threads=13
    )
    
    # Add a cylindrical core
    core = cylinder(radius=4.0, height=20.0)
    sdf = intersection(sdf, core)
    
    return """from shapeforge.sdf import screw_thread, cylinder, intersection

# M10x1.5 screw thread
sdf = screw_thread(pitch=1.5, radius=5.0, height=20.0, threads=13)

# Add cylindrical core
core = cylinder(radius=4.0, height=20.0)
sdf = intersection(sdf, core)
"""

# ─── Example 2: Gyroid ──────────────────────────────────────────────────────

def example_gyroid() -> str:
    """Generate a gyroid minimal surface."""
    sdf = gyroid(thickness=0.2)
    
    # Bound it to a box
    bounds = box((10.0, 10.0, 10.0))
    sdf = intersection(sdf, bounds)
    
    return """from shapeforge.sdf import gyroid, box, intersection

# Gyroid minimal surface
sdf = gyroid(thickness=0.2)

# Bound to 20x20x20 box
bounds = box((10.0, 10.0, 10.0))
sdf = intersection(sdf, bounds)
"""

# ─── Example 3: Cubic Lattice ───────────────────────────────────────────────

def example_lattice() -> str:
    """Generate a cubic lattice structure."""
    sdf = lattice(spacing=2.0, radius=0.3)
    
    # Bound it
    bounds = box((12.0, 12.0, 12.0))
    sdf = intersection(sdf, bounds)
    
    return """from shapeforge.sdf import lattice, box, intersection

# Cubic lattice
sdf = lattice(spacing=2.0, radius=0.3)

# Bound to 24x24x24 box
bounds = box((12.0, 12.0, 12.0))
sdf = intersection(sdf, bounds)
"""

# ─── Example 4: Diamond Lattice ─────────────────────────────────────────────

def example_diamond_lattice() -> str:
    """Generate a diamond (tetrahedral) lattice."""
    sdf = diamond_lattice(spacing=2.0, radius=0.3)
    
    bounds = box((12.0, 12.0, 12.0))
    sdf = intersection(sdf, bounds)
    
    return """from shapeforge.sdf import diamond_lattice, box, intersection

# Diamond lattice (tetrahedral)
sdf = diamond_lattice(spacing=2.0, radius=0.3)

bounds = box((12.0, 12.0, 12.0))
sdf = intersection(sdf, bounds)
"""

# ─── Example 5: Organic Forms (Blobby) ──────────────────────────────────────

def example_organic_blob() -> str:
    """Create an organic blob using smooth union of spheres."""
    # Main body
    body = sphere(3.0)
    
    # Appendages
    head = translate(sphere(1.5), 0, 0, 3.5)
    arm1 = translate(sphere(0.8), 3.0, 1.0, 0)
    arm2 = translate(sphere(0.8), -3.0, 1.0, 0)
    leg1 = translate(sphere(1.0), 1.0, -1.5, -3.5)
    leg2 = translate(sphere(1.0), -1.0, -1.5, -3.5)
    
    # Smooth union with blending
    sdf = smooth_union(body, head, 0.5)
    sdf = smooth_union(sdf, arm1, 0.4)
    sdf = smooth_union(sdf, arm2, 0.4)
    sdf = smooth_union(sdf, leg1, 0.5)
    sdf = smooth_union(sdf, leg2, 0.5)
    
    return """from shapeforge.sdf import sphere, translate, smooth_union

# Organic blob character
body = sphere(3.0)
head = translate(sphere(1.5), 0, 0, 3.5)
arm1 = translate(sphere(0.8), 3.0, 1.0, 0)
arm2 = translate(sphere(0.8), -3.0, 1.0, 0)
leg1 = translate(sphere(1.0), 1.0, -1.5, -3.5)
leg2 = translate(sphere(1.0), -1.0, -1.5, -3.5)

# Smooth union with blending
sdf = smooth_union(body, head, 0.5)
sdf = smooth_union(sdf, arm1, 0.4)
sdf = smooth_union(sdf, arm2, 0.4)
sdf = smooth_union(sdf, leg1, 0.5)
sdf = smooth_union(sdf, leg2, 0.5)
"""

# ─── Example 6: Organic Rock ────────────────────────────────────────────────

def example_rock() -> str:
    """Create a rock-like form using noise distortion."""
    base = sphere(3.0)
    distorted = noise_distort(base, scale=0.5, strength=0.5)
    
    # Add some rough detail
    sdf = offset(distorted, 0.1)
    
    return """from shapeforge.sdf import sphere, noise_distort, offset

# Organic rock form
base = sphere(3.0)

# Add noise distortion for natural shape
distorted = noise_distort(base, scale=0.5, strength=0.5)

# Add surface roughness
sdf = offset(distorted, 0.1)
"""

# ─── Example 7: Complex Mechanical Part ─────────────────────────────────────

def example_mechanical_part() -> str:
    """Create a mechanical part with boolean operations."""
    # Base block
    base = box((10.0, 8.0, 5.0))
    
    # Cylindrical hole through center
    hole = translate(cylinder(radius=1.5, height=6.0), 0, 0, -0.5)
    hole = rotate_x(hole, math.pi / 2)
    
    # Counterbore
    counterbore = translate(cylinder(radius=3.0, height=1.0), 0, 0, 2.5)
    counterbore = rotate_x(counterbore, math.pi / 2)
    
    # Threaded hole
    thread = screw_thread(pitch=1.0, radius=2.0, height=4.0, threads=4)
    thread = rotate_x(thread, math.pi / 2)
    
    # Combine
    sdf = difference(base, hole)
    sdf = difference(sdf, counterbore)
    sdf = intersection(sdf, thread)  # Just show thread region
    
    return """from shapeforge.sdf import box, cylinder, screw_thread, difference, intersection, translate, rotate_x
import math

# Mechanical part with hole, counterbore, and thread
base = box((10.0, 8.0, 5.0))

# Through hole
hole = translate(cylinder(radius=1.5, height=6.0), 0, 0, -0.5)
hole = rotate_x(hole, math.pi / 2)

# Counterbore
counterbore = translate(cylinder(radius=3.0, height=1.0), 0, 0, 2.5)
counterbore = rotate_x(counterbore, math.pi / 2)

# Threaded portion
thread = screw_thread(pitch=1.0, radius=2.0, height=4.0, threads=4)
thread = rotate_x(thread, math.pi / 2)

# Combine
sdf = difference(base, hole)
sdf = difference(sdf, counterbore)
sdf = intersection(sdf, thread)  # Show thread region
"""

# ─── Example 8: Repeating Pattern ───────────────────────────────────────────

def example_repeating_pattern() -> str:
    """Create an infinite repeating pattern."""
    # Unit cell: sphere in a box
    unit = difference(box((2.0, 2.0, 2.0)), sphere(0.8))
    
    # Repeat in 3D grid
    repeated = repeat(unit, (4.0, 4.0, 4.0))
    
    # Bound the infinite pattern
    bounds = box((20.0, 20.0, 20.0))
    sdf = intersection(repeated, bounds)
    
    return """from shapeforge.sdf import box, sphere, difference, repeat, intersection

# Repeating pattern of hollow spheres
unit = difference(box((2.0, 2.0, 2.0)), sphere(0.8))

# Repeat every 4 units in 3D grid
repeated = repeat(unit, (4.0, 4.0, 4.0))

# Bound to finite region
bounds = box((20.0, 20.0, 20.0))
sdf = intersection(repeated, bounds)
"""

# ─── Example 9: Morphing Shapes ─────────────────────────────────────────────

def example_morphing() -> str:
    """Create a morphing animation between shapes."""
    shape_a = sphere(2.0)
    shape_b = box((3.0, 3.0, 3.0))
    
    # Morph parameter t from 0 to 1
    # This would be animated by varying t
    t = 0.5  # Mid-point
    
    sdf = morph(shape_a, shape_b, t)
    
    return """from shapeforge.sdf import sphere, box, morph

# Morph between sphere and cube
shape_a = sphere(2.0)
shape_b = box((3.0, 3.0, 3.0))

# Morph parameter t (0 = sphere, 1 = cube)
t = 0.5  # Mid-point

sdf = morph(shape_a, shape_b, t)
"""

# ─── Example 10: Shell/Thin Wall ─────────────────────────────────────────────

def example_shell() -> str:
    """Create a thin-walled object."""
    # Solid sphere
    solid = sphere(3.0)
    
    # Create thin shell (2mm thick)
    sdf = shell(solid, 0.02)  # 2mm thickness
    
    return """from shapeforge.sdf import sphere, shell

# Thin-walled sphere (2mm wall thickness)
solid = sphere(3.0)
sdf = shell(solid, 0.02)  # 2mm wall thickness
"""

# ─── Example 11: Onion (Thin Surface) ──────────────────────────────────────

def example_onion() -> str:
    """Create a thin surface (like an eggshell)."""
    # Base shape
    base = ellipsoid(2.0, 1.5, 1.0)
    
    # Thin surface
    sdf = onion(base, 0.01)  # 1mm thick surface
    
    return """from shapeforge.sdf import ellipsoid, onion

# Thin ellipsoid surface (1mm thick)
base = ellipsoid(2.0, 1.5, 1.0)
sdf = onion(base, 0.01)  # 1mm thick surface
"""

# ─── Example 12: Spiral Tube ────────────────────────────────────────────────

def example_spiral() -> str:
    """Create a spiral tube."""
    sdf = spiral(turns=4.0, radius=3.0, tube_radius=0.5)
    
    return """from shapeforge.sdf import spiral

# Spiral tube (4 turns, radius 3, tube radius 0.5)
sdf = spiral(turns=4.0, radius=3.0, tube_radius=0.5)
"""


# ─── All Examples Combined ──────────────────────────────────────────────────

ALL_EXAMPLES = {
    "screw_thread": example_screw_thread,
    "gyroid": example_gyroid,
    "lattice": example_lattice,
    "diamond_lattice": example_diamond_lattice,
    "organic_blob": example_organic_blob,
    "rock": example_rock,
    "mechanical_part": example_mechanical_part,
    "repeating_pattern": example_repeating_pattern,
    "morphing": example_morphing,
    "shell": example_shell,
    "onion": example_onion,
    "spiral": example_spiral,
}


def get_example(name: str) -> str:
    """Get example code by name."""
    if name in ALL_EXAMPLES:
        return ALL_EXAMPLES[name]()
    return f"# Unknown example: {name}"


def list_examples() -> list[str]:
    """List all available examples."""
    return list(ALL_EXAMPLES.keys())


def get_all_examples() -> dict[str, str]:
    """Get all example codes as a dictionary."""
    return {name: fn() for name, fn in ALL_EXAMPLES.items()}


if __name__ == "__main__":
    print("Available examples:")
    for name in list_examples():
        print(f"  {name}")
    
    print("\n--- Example: Screw Thread ---")
    print(example_screw_thread())
    
    print("\n--- Example: Gyroid ---")
    print(example_gyroid())
    
    print("\n--- Example: Lattice ---")
    print(example_lattice())
    
    print("\n--- Example: Organic Blob ---")
    print(example_organic_blob())