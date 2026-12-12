"""Backend-independent mesh generation.

All generators return a :class:`Mesh` whose faces are wound counter-clockwise
when viewed from outside, so normals point outwards. Z is up, units are meters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]


@dataclass
class Mesh:
    vertices: list[Vec3] = field(default_factory=list)
    faces: list[tuple[int, ...]] = field(default_factory=list)

    def bounds(self) -> tuple[Vec3, Vec3]:
        xs, ys, zs = zip(*self.vertices)
        return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))

    def volume(self) -> float:
        """Signed volume; positive when the mesh is closed and faces point outwards."""
        total = 0.0
        for face in self.faces:
            a = self.vertices[face[0]]
            for i in range(1, len(face) - 1):
                b, c = self.vertices[face[i]], self.vertices[face[i + 1]]
                total += (
                    a[0] * (b[1] * c[2] - b[2] * c[1])
                    - a[1] * (b[0] * c[2] - b[2] * c[0])
                    + a[2] * (b[0] * c[1] - b[1] * c[0])
                )
        return total / 6.0


def box(width: float, depth: float, height: float) -> Mesh:
    """Box centered on X/Y with its bottom at z=0."""
    x, y = width / 2, depth / 2
    vertices = [
        (-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0),
        (-x, -y, height), (x, -y, height), (x, y, height), (-x, y, height),
    ]
    faces: list[tuple[int, ...]] = [
        (0, 3, 2, 1),  # bottom
        (4, 5, 6, 7),  # top
        (0, 1, 5, 4),  # front (-Y)
        (1, 2, 6, 5),  # right (+X)
        (2, 3, 7, 6),  # back (+Y)
        (3, 0, 4, 7),  # left (-X)
    ]
    return Mesh(vertices, faces)


def frustum(radius_bottom: float, radius_top: float, height: float, segments: int = 32) -> Mesh:
    """Cylinder / cone / truncated cone standing on z=0. A zero radius collapses to an apex."""
    if segments < 3:
        raise ValueError("segments must be >= 3")
    mesh = Mesh()

    def ring(radius: float, z: float) -> list[int]:
        if radius == 0:
            mesh.vertices.append((0.0, 0.0, z))
            return [len(mesh.vertices) - 1] * segments
        start = len(mesh.vertices)
        for i in range(segments):
            a = 2 * math.pi * i / segments
            mesh.vertices.append((radius * math.cos(a), radius * math.sin(a), z))
        return list(range(start, start + segments))

    bottom, top = ring(radius_bottom, 0.0), ring(radius_top, height)
    for i in range(segments):
        j = (i + 1) % segments
        quad = (bottom[i], bottom[j], top[j], top[i])
        mesh.faces.append(tuple(dict.fromkeys(quad)))  # drop duplicate apex indices
    if radius_bottom > 0:
        mesh.faces.append(tuple(reversed(bottom)))
    if radius_top > 0:
        mesh.faces.append(tuple(top))
    return mesh


def cylinder(radius: float, height: float, segments: int = 32) -> Mesh:
    return frustum(radius, radius, height, segments)


def uv_sphere(radius: float, segments: int = 32, rings: int = 16) -> Mesh:
    """Sphere resting on z=0 (center at z=radius)."""
    if segments < 3 or rings < 2:
        raise ValueError("sphere needs segments >= 3 and rings >= 2")
    mesh = Mesh()
    mesh.vertices.append((0.0, 0.0, 0.0))  # south pole
    for r in range(1, rings):
        phi = math.pi * r / rings - math.pi / 2
        z = radius + radius * math.sin(phi)
        rr = radius * math.cos(phi)
        for s in range(segments):
            a = 2 * math.pi * s / segments
            mesh.vertices.append((rr * math.cos(a), rr * math.sin(a), z))
    mesh.vertices.append((0.0, 0.0, 2 * radius))  # north pole
    north = len(mesh.vertices) - 1

    def idx(r: int, s: int) -> int:
        return 1 + (r - 1) * segments + s % segments

    for s in range(segments):
        mesh.faces.append((0, idx(1, s + 1), idx(1, s)))
        mesh.faces.append((idx(rings - 1, s), idx(rings - 1, s + 1), north))
    for r in range(1, rings - 1):
        for s in range(segments):
            mesh.faces.append((idx(r, s), idx(r, s + 1), idx(r + 1, s + 1), idx(r + 1, s)))
    return mesh


def polygon_area(outline: list[Vec2]) -> float:
    """Signed area (shoelace); positive for counter-clockwise outlines."""
    return 0.5 * sum(
        outline[i][0] * outline[(i + 1) % len(outline)][1]
        - outline[(i + 1) % len(outline)][0] * outline[i][1]
        for i in range(len(outline))
    )


def extrude(outline: list[Vec2], height: float) -> Mesh:
    """Extrude a simple 2D polygon (any winding, may be concave) upwards from z=0."""
    if len(outline) < 3:
        raise ValueError("outline needs at least 3 points")
    if polygon_area(outline) < 0:
        outline = list(reversed(outline))
    n = len(outline)
    vertices = [(x, y, 0.0) for x, y in outline] + [(x, y, height) for x, y in outline]
    faces: list[tuple[int, ...]] = [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, j, n + j, n + i))
    return Mesh(vertices, faces)
def torus(major_radius: float, minor_radius: float, segments: int = 32, rings: int = 16) -> Mesh:
    """Torus centered at origin, standing on z=0 (bottom at z=0).
    
    Args:
        major_radius: Distance from center to tube center
        minor_radius: Radius of the tube
        segments: Number of segments around major circle
        rings: Number of segments around minor circle (tube)
    """
    if major_radius <= minor_radius:
        raise ValueError("major_radius must be greater than minor_radius")
    if minor_radius <= 0:
        raise ValueError("minor_radius must be positive")
    
    vertices = []
    faces: list[tuple[int, ...]] = []
    
    for i in range(segments):
        theta = 2 * math.pi * i / segments
        cos_theta = math.cos(theta)
        sin_theta = math.sin(theta)
        
        for j in range(rings):
            phi = 2 * math.pi * j / rings
            cos_phi = math.cos(phi)
            sin_phi = math.sin(phi)
            
            # Torus parametric equations
            x = (major_radius + minor_radius * cos_phi) * cos_theta
            y = (major_radius + minor_radius * cos_phi) * sin_theta
            z = minor_radius * sin_phi
            
            vertices.append((x, y, z))
    
    # Shift up so bottom sits at z=0
    min_z = min(v[2] for v in vertices)
    vertices = [(x, y, z - min_z) for x, y, z in vertices]
    
    # Generate faces
    for i in range(segments):
        i_next = (i + 1) % segments
        for j in range(rings):
            j_next = (j + 1) % rings
            
            v1 = i * rings + j
            v2 = i_next * rings + j
            v3 = i_next * rings + j_next
            v4 = i * rings + j_next
            
            faces.append((v1, v2, v3, v4))
    
    return Mesh(vertices, faces)


def pipe(inner_radius: float, outer_radius: float, height: float, segments: int = 32) -> Mesh:
    """Hollow cylinder (pipe) standing on z=0.
    
    Args:
        inner_radius: Inner radius of the pipe
        outer_radius: Outer radius of the pipe
        height: Height of the pipe
        segments: Number of segments around circumference
    """
    if inner_radius >= outer_radius:
        raise ValueError("inner_radius must be less than outer_radius")
    if inner_radius < 0:
        raise ValueError("inner_radius must be non-negative")
    if outer_radius <= 0:
        raise ValueError("outer_radius must be positive")
    if height <= 0:
        raise ValueError("height must be positive")
    
    vertices = []
    faces: list[tuple[int, ...]] = []
    
    # Generate vertices for top and bottom rings (inner and outer)
    for i in range(segments):
        theta = 2 * math.pi * i / segments
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        
        # Bottom inner
        vertices.append((inner_radius * cos_t, inner_radius * sin_t, 0.0))
        # Bottom outer
        vertices.append((outer_radius * cos_t, outer_radius * sin_t, 0.0))
        # Top inner
        vertices.append((inner_radius * cos_t, inner_radius * sin_t, height))
        # Top outer
        vertices.append((outer_radius * cos_t, outer_radius * sin_t, height))
    
    # 4 vertices per segment: 0=bottom_inner, 1=bottom_outer, 2=top_inner, 3=top_outer
    
    for i in range(segments):
        i_next = (i + 1) % segments
        base = i * 4
        base_next = i_next * 4
        
        # Bottom face (inner ring) - reversed winding for bottom
        if inner_radius > 0:
            faces.append((base, base_next, base_next + 2, base + 2))
        # Top face
        faces.append((base + 2, base_next + 2, base_next + 3, base + 3))
        # Outer wall
        faces.append((base + 1, base_next + 1, base_next + 3, base + 3))
        # Inner wall (if hollow)
        if inner_radius > 0:
            faces.append((base_next, base, base + 2, base_next + 2))
    
    return Mesh(vertices, faces)


def lathe(profile: list[Vec2], segments: int = 32) -> Mesh:
    """Revolve a 2D profile around Z-axis to create a solid of revolution.

    Profile should be a list of (radius, z) points from bottom to top.
    The profile should start at z=0 and radius >= 0.

    A zero radius at either end closes that end at a single apex vertex, as a
    cone tip does. Emitting one coincident vertex per segment there would make
    the mesh non-manifold, so the apex is shared by all side triangles.
    """
    if len(profile) < 2:
        raise ValueError("profile needs at least 2 points")
    if profile[0][1] != 0:
        raise ValueError("profile must start at z=0")
    if any(r < 0 for r, _ in profile):
        raise ValueError("profile radii must be non-negative")

    count = len(profile)
    bottom_apex = profile[0][0] == 0.0
    top_apex = profile[-1][0] == 0.0
    vertices: list[Vec3] = []
    # ring[i][j] is the vertex of profile point j at segment i, or -1 at an apex.
    ring: list[list[int]] = []
    for i in range(segments):
        theta = 2 * math.pi * i / segments
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        row = []
        for j, (r, z) in enumerate(profile):
            if (j == 0 and bottom_apex) or (j == count - 1 and top_apex):
                row.append(-1)
                continue
            row.append(len(vertices))
            vertices.append((r * cos_t, r * sin_t, z))
        ring.append(row)

    apex = {}
    if bottom_apex:
        apex[0] = len(vertices)
        vertices.append((0.0, 0.0, profile[0][1]))
    if top_apex:
        apex[count - 1] = len(vertices)
        vertices.append((0.0, 0.0, profile[-1][1]))

    faces: list[tuple[int, ...]] = []
    for i in range(segments):
        i_next = (i + 1) % segments
        for j in range(count - 1):
            a0, a1 = ring[i][j], ring[i][j + 1]
            b0, b1 = ring[i_next][j], ring[i_next][j + 1]
            if a0 == -1 and a1 == -1:
                continue
            if a0 == -1:
                # The lower ring collapses into the apex.
                faces.append((apex[j], b1, a1))
            elif a1 == -1:
                faces.append((a0, b0, apex[j + 1]))
            else:
                faces.append((a0, b0, b1))
                faces.append((a0, b1, a1))

    if not bottom_apex:
        center_bottom = len(vertices)
        vertices.append((0.0, 0.0, profile[0][1]))
        for i in range(segments):
            i_next = (i + 1) % segments
            faces.append((ring[i_next][0], ring[i][0], center_bottom))

    if not top_apex:
        center_top = len(vertices)
        vertices.append((0.0, 0.0, profile[-1][1]))
        for i in range(segments):
            i_next = (i + 1) % segments
            faces.append((ring[i][-1], ring[i_next][-1], center_top))

    return Mesh(vertices, faces)


def loft(profiles: list[list[Vec2]], heights: list[float]) -> Mesh:
    """Loft multiple 2D profiles at different heights to create a blended solid.
    
    Args:
        profiles: List of profiles, each a list of (x, y) points (same vertex count)
        heights: Z-height for each profile (must match len(profiles))
    """
    if len(profiles) < 2:
        raise ValueError("need at least 2 profiles")
    if len(profiles) != len(heights):
        raise ValueError("profiles and heights must have same length")
    if any(len(p) != len(profiles[0]) for p in profiles):
        raise ValueError("all profiles must have same vertex count")
    if len(profiles[0]) < 3:
        raise ValueError("profiles need at least 3 vertices")
    
    n_verts = len(profiles[0])
    n_profiles = len(profiles)
    
    vertices = []
    for profile, h in zip(profiles, heights):
        for x, y in profile:
            vertices.append((x, y, h))
    
    faces: list[tuple[int, ...]] = []
    for i in range(n_profiles - 1):
        for j in range(n_verts):
            j_next = (j + 1) % n_verts
            v1 = i * n_verts + j
            v2 = i * n_verts + j_next
            v3 = (i + 1) * n_verts + j_next
            v4 = (i + 1) * n_verts + j
            faces.append((v1, v2, v3, v4))
    
    # Cap bottom
    if True:
        center = len(vertices)
        avg_x = sum(p[0][0] for p in profiles) / n_profiles
        avg_y = sum(p[0][1] for p in profiles) / n_profiles
        vertices.append((avg_x, avg_y, heights[0]))
        for j in range(n_verts):
            j_next = (j + 1) % n_verts
            faces.append((j_next, j, center))
    
    # Cap top
    if True:
        center = len(vertices)
        avg_x = sum(p[-1][0] for p in profiles) / n_profiles
        avg_y = sum(p[-1][1] for p in profiles) / n_profiles
        vertices.append((avg_x, avg_y, heights[-1]))
        for j in range(n_verts):
            j_next = (j + 1) % n_verts
            faces.append((j, j_next, center))
    
    return Mesh(vertices, faces)


def bezier_curve(points: list[Vec3], segments: int = 32) -> list[Vec3]:
    """Generate points along a Bezier curve defined by control points."""
    if len(points) < 2:
        raise ValueError("need at least 2 control points")
    n = len(points) - 1
    
    def binom(n, k):
        from math import comb
        return comb(n, k)
    
    result = []
    for i in range(segments + 1):
        t = i / segments
        x = y = z = 0.0
        for j, (px, py, pz) in enumerate(points):
            coeff = binom(n, j) * (t ** j) * ((1 - t) ** (n - j))
            x += px * coeff
            y += py * coeff
            z += pz * coeff
        result.append((x, y, z))
    return result


def sweep(profile: list[Vec2], path: list[Vec3]) -> Mesh:
    """Complete sweep implementation with faces.
    
    Profile is in (r, z) coordinates where z is position along path from 0 to total_length.
    Path is list of 3D points.
    """
    if len(profile) < 2:
        raise ValueError("profile needs at least 2 points")
    if len(path) < 2:
        raise ValueError("path needs at least 2 points")
    n_path = len(path)
    n_profile = len(profile)
    
    # Compute cumulative path lengths
    path_lengths = [0.0]
    for i in range(1, n_path):
        dx = path[i][0] - path[i-1][0]
        dy = path[i][1] - path[i-1][1]
        dz = path[i][2] - path[i-1][2]
        seg_len = math.sqrt(dx*dx + dy*dy + dz*dz)
        path_lengths.append(path_lengths[-1] + seg_len)
    
    # Compute Frenet frames at each path point
    tangents = []
    for i in range(n_path):
        if i == 0:
            dx = path[1][0] - path[0][0]
            dy = path[1][1] - path[0][1]
            dz = path[1][2] - path[0][2]
        elif i == n_path - 1:
            dx = path[i][0] - path[i-1][0]
            dy = path[i][1] - path[i-1][1]
            dz = path[i][2] - path[i-1][2]
        else:
            dx = path[i+1][0] - path[i-1][0]
            dy = path[i+1][1] - path[i-1][1]
            dz = path[i+1][2] - path[i-1][2]
        
        length = math.sqrt(dx*dx + dy*dy + dz*dz)
        if length > 0:
            tangents.append((dx/length, dy/length, dz/length))
        else:
            tangents.append((0, 0, 1))
    
    normals = []
    t0 = tangents[0]
    n0: Vec3
    if abs(t0[0]) > abs(t0[2]):
        n0 = (-t0[1], t0[0], 0)
    else:
        n0 = (0, -t0[2], t0[1])
    n_len = math.sqrt(n0[0]**2 + n0[1]**2 + n0[2]**2)
    normals.append((n0[0]/n_len, n0[1]/n_len, n0[2]/n_len))
    
    for i in range(1, n_path):
        t = tangents[i]
        n_prev = normals[i-1]
        dot = n_prev[0]*t[0] + n_prev[1]*t[1] + n_prev[2]*t[2]
        n = (n_prev[0] - dot*t[0], n_prev[1] - dot*t[1], n_prev[2] - dot*t[2])
        n_len = math.sqrt(n[0]**2 + n[1]**2 + n[2]**2)
        if n_len < 0.001:
            if abs(t[0]) > abs(t[2]):
                n = (-t[1], t[0], 0)
            else:
                n = (0, -t[2], t[1])
            n_len = math.sqrt(n[0]**2 + n[1]**2 + n[2]**2)
        normals.append((n[0]/n_len, n[1]/n_len, n[2]/n_len))
    
    binormals = []
    for i in range(n_path):
        t = tangents[i]
        n = normals[i]
        b = (t[1]*n[2] - t[2]*n[1], t[2]*n[0] - t[0]*n[2], t[0]*n[1] - t[1]*n[0])
        b_len = math.sqrt(b[0]**2 + b[1]**2 + b[2]**2)
        binormals.append((b[0]/b_len, b[1]/b_len, b[2]/b_len))
    
    # Generate vertices by placing a ring at each profile point along the path
    vertices = []
    for r, z_profile in profile:
        # Find segment
        seg_idx = 0
        for i in range(1, len(path_lengths)):
            if path_lengths[i] >= z_profile:
                break
        else:
            seg_idx = len(path) - 2
        
        seg_len = path_lengths[seg_idx + 1] - path_lengths[seg_idx]
        
        if seg_len > 0:
            local_t = (z_profile - path_lengths[seg_idx]) / seg_len
        else:
            local_t = 0
        
        p0 = path[seg_idx]
        px = p0[0] + local_t * (path[seg_idx + 1][0] - p0[0])
        py = p0[1] + local_t * (path[seg_idx + 1][1] - p0[1])
        pz = p0[2] + local_t * (path[seg_idx + 1][2] - p0[2])
        
        frame_idx = min(seg_idx, len(normals) - 1)
        n = normals[frame_idx]
        b = binormals[frame_idx]
        
        # Generate ring at this position
        for seg in range(32):
            angle = 2 * math.pi * seg / 32
            vx = px + r * (b[0] * math.cos(angle) + n[0] * math.sin(angle))
            vy = py + r * (b[1] * math.cos(angle) + n[1] * math.sin(angle))
            vz = pz + r * (b[2] * math.cos(angle) + n[2] * math.sin(angle))
            vertices.append((vx, vy, vz))
    
    # Generate faces
    faces: list[tuple[int, ...]] = []
    for i in range(n_profile - 1):
        for j in range(32):
            j_next = (j + 1) % 32
            v1 = i * 32 + j
            v2 = i * 32 + j_next
            v3 = (i + 1) * 32 + j_next
            v4 = (i + 1) * 32 + j
            # Reverse winding for outward-facing normals (counter-clockwise when viewed from outside)
            faces.append((v1, v4, v3, v2))
    
    # Cap ends if profile starts/ends at radius 0
    if profile[0][0] == 0:
        center_idx = len(vertices)
        vertices.append(path[0])
        for j in range(32):
            j_next = (j + 1) % 32
            faces.append((j_next, j, center_idx))
    
    if profile[-1][0] == 0:
        center_idx = len(vertices)
        vertices.append(path[-1])
        for j in range(32):
            j_next = (j + 1) % 32
            v1 = (len(profile) - 1) * 32 + j
            v2 = (len(profile) - 1) * 32 + ((j + 1) % 32)
            faces.append((v1, v2, center_idx))
    
    return Mesh(vertices, faces)
