"""Walls, rooms, stairs and roofs built from real-world measurements."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

from .. import geometry
from ..core import (
    Params,
    Part,
    Structure,
    Transform,
    angle,
    choice,
    flag,
    items,
    nested,
    structure,
)
from ..core import length as measure
from ..core import material as mat
from ..materials import PRESETS

EPS = 1e-6
SIDES = ("south", "east", "north", "west")


@nested
class Opening(Params):
    """A door or window cut into a wall."""

    kind: str = choice("door", ["door", "window"])
    width: float = measure("90cm")
    height: float | None = measure(None, optional=True, doc="Default: 2.1m for doors, 1.2m for windows")
    offset: float | None = measure(
        None, allow_zero=True, optional=True,
        doc="Distance from the start of the wall to the opening's left edge; omit or 'center' to center it",
    )
    sill: float | None = measure(None, allow_zero=True, optional=True, doc="Height above floor. Default: 0 / 90cm")
    wall: str = choice("south", SIDES, doc="Which wall of a room (ignored for a single wall)")
    glass: bool | None = flag(None, doc="Glass pane in the opening. Default: windows only")

    def __post_init__(self) -> None:
        if isinstance(self.offset, str) and self.offset.strip().lower() == "center":
            self.offset = None
        super().__post_init__()
        is_window = self.kind == "window"
        if self.height is None:
            self.height = 1.2 if is_window else 2.1
        if self.sill is None:
            self.sill = 0.9 if is_window else 0.0
        if self.glass is None:
            self.glass = is_window


@structure("wall")
class Wall(Structure):
    """A straight wall running along +X from its origin, thickness centered on the X axis."""

    category = "Architecture"

    length: float = measure("4m")
    height: float = measure("2.7m")
    thickness: float = measure("20cm")
    openings: list = items(Opening)
    material: Any = mat("plaster")

    def spans(self) -> list[tuple[float, float, float, float, Opening]]:
        """(x0, x1, z0, z1, opening) for every opening, sorted along the wall."""
        result = []
        for o in self.openings:
            x0 = (self.length - o.width) / 2 if o.offset is None else o.offset
            result.append((x0, x0 + o.width, o.sill, o.sill + o.height, o))
        return sorted(result, key=lambda s: s[0])

    def validate(self) -> None:
        previous_end = 0.0
        for x0, x1, _z0, z1, o in self.spans():
            label = f"{o.kind} at {x0:g}m"
            if x0 < -EPS or x1 > self.length + EPS:
                raise ValueError(f"{label} (width {o.width:g}m) does not fit in wall length {self.length:g}m")
            if z1 > self.height + EPS:
                raise ValueError(f"{label} reaches {z1:g}m, above wall height {self.height:g}m")
            if x0 < previous_end - EPS:
                raise ValueError(f"{label} overlaps the previous opening")
            previous_end = x1

    def compose(self):
        t, h = self.thickness / 2, self.height
        parts: list[Part] = []
        cursor = 0.0
        for i, (x0, x1, z0, z1, o) in enumerate(self.spans(), 1):
            if x0 - cursor > EPS:
                parts.append(Part.block(f"segment {len(parts) + 1}", (cursor, -t, 0), (x0, t, h), self.material))
            if z0 > EPS:
                parts.append(Part.block(f"{o.kind} {i} sill", (x0, -t, 0), (x1, t, z0), self.material))
            if h - z1 > EPS:
                parts.append(Part.block(f"{o.kind} {i} lintel", (x0, -t, z1), (x1, t, h), self.material))
            if o.glass:
                pane = min(0.01, t)
                parts.append(Part.block(
                    f"{o.kind} {i} glass", (x0, -pane / 2, z0), (x1, pane / 2, z1), PRESETS["glass"]
                ))
            cursor = x1
        if self.length - cursor > EPS:
            parts.append(Part.block(f"segment {len(parts) + 1}", (cursor, -t, 0), (self.length, t, h), self.material))
        return parts

    def info(self):
        opening_area = sum(o.width * o.height for o in self.openings)
        return {"wall_area_m2": round(self.length * self.height - opening_area, 4)}


@structure("room")
class Room(Structure):
    """Four walls around an interior of ``width`` x ``depth``; origin at the interior floor center.

    Opening offsets are measured from the interior corner where each wall starts,
    going counter-clockwise seen from above: south wall west->east, east wall
    south->north, north wall east->west, west wall north->south.
    """

    category = "Architecture"

    width: float = measure("5m", doc="Interior size along X")
    depth: float = measure("4m", doc="Interior size along Y")
    height: float = measure("2.7m", doc="Interior height")
    wall_thickness: float = measure("20cm")
    floor_thickness: float = measure("15cm", allow_zero=True, doc="0 disables the floor")
    ceiling: bool = flag(False)
    openings: list = items(Opening)
    material: Any = mat("plaster")
    floor_material: Any = mat("oak")

    def _walls(self) -> list[tuple[str, float, Transform]]:
        w, d, t = self.width, self.depth, self.wall_thickness
        return [
            ("south", w + 2 * t, Transform((-w / 2 - t, -d / 2 - t / 2, 0), (0, 0, 0))),
            ("east", d, Transform((w / 2 + t / 2, -d / 2, 0), (0, 0, 90))),
            ("north", w + 2 * t, Transform((w / 2 + t, d / 2 + t / 2, 0), (0, 0, 180))),
            ("west", d, Transform((-w / 2 - t / 2, d / 2, 0), (0, 0, 270))),
        ]

    def validate(self) -> None:
        self._build_walls()

    def _build_walls(self) -> list[Wall]:
        t = self.wall_thickness
        walls = []
        for side, wall_length, transform in self._walls():
            corner = t if side in ("south", "north") else 0.0
            openings = [
                o if o.offset is None else dataclasses.replace(o, offset=o.offset + corner)
                for o in self.openings
                if o.wall == side
            ]
            walls.append(
                Wall(
                    name=f"{side.title()} wall",
                    length=wall_length,
                    height=self.height,
                    thickness=t,
                    openings=openings,
                    material=self.material,
                    position=transform.location,
                    rotation=transform.rotation,
                )
            )
        return walls

    def compose(self):
        w, d, t, ft = self.width, self.depth, self.wall_thickness, self.floor_thickness
        children: list[Part | Structure] = list(self._build_walls())
        if ft > 0:
            children.append(Part.block(
                "floor", (-w / 2 - t, -d / 2 - t, -ft), (w / 2 + t, d / 2 + t, 0), self.floor_material
            ))
        if self.ceiling:
            children.append(
                Part.block(
                    "ceiling",
                    (-w / 2 - t, -d / 2 - t, self.height),
                    (w / 2 + t, d / 2 + t, self.height + max(ft, 0.1)),
                    self.material,
                )
            )
        return children

    def info(self):
        return {
            "floor_area_m2": round(self.width * self.depth, 4),
            "volume_m3": round(self.width * self.depth * self.height, 4),
            "outer_size": f"{self.width + 2 * self.wall_thickness:g} x {self.depth + 2 * self.wall_thickness:g} m",
        }


@structure("stairs")
class Stairs(Structure):
    """A straight solid staircase climbing along +Y; origin at the bottom front center.

    Give the total ``height`` to climb; the step count is derived from ``max_riser``.
    Set ``run`` to fit a fixed horizontal length, otherwise ``tread`` is used.
    """

    category = "Architecture"

    height: float = measure("2.7m", doc="Total height to climb")
    width: float = measure("1m")
    max_riser: float = measure("18cm", doc="Maximum height of a single step")
    tread: float = measure("28cm", doc="Depth of a single step")
    run: float | None = measure(None, optional=True, doc="Total horizontal length (overrides tread)")
    railing: str = choice("none", ["none", "left", "right", "both"])
    railing_height: float = measure("90cm")
    material: Any = mat("concrete")
    railing_material: Any = mat("steel")

    @property
    def steps(self) -> int:
        return math.ceil(self.height / self.max_riser - EPS)

    @property
    def riser(self) -> float:
        return self.height / self.steps

    @property
    def step_depth(self) -> float:
        return self.run / self.steps if self.run is not None else self.tread

    @property
    def total_run(self) -> float:
        return self.step_depth * self.steps

    def info(self):
        blondel = 2 * self.riser + self.step_depth
        return {
            "steps": self.steps,
            "riser_cm": round(self.riser * 100, 2),
            "tread_cm": round(self.step_depth * 100, 2),
            "run_m": round(self.total_run, 4),
            "pitch_deg": round(math.degrees(math.atan2(self.height, self.total_run)), 2),
            "comfort": (
                "comfortable" if 0.60 <= blondel <= 0.66
                else f"uncomfortable (2R+T = {blondel * 100:.1f}cm, aim for 60-66cm)"
            ),
        }

    def compose(self):
        hw, r, g = self.width / 2, self.riser, self.step_depth
        parts: list[Part] = [
            Part.block(f"step {i + 1}", (-hw, i * g, 0), ((hw), (i + 1) * g, (i + 1) * r), self.material)
            for i in range(self.steps)
        ]
        sides = {"none": [], "left": [-1], "right": [1], "both": [-1, 1]}[self.railing]
        for side in sides:
            parts.extend(self._railing(side * (hw - 0.05), "left" if side < 0 else "right"))
        return parts

    def _railing(self, x: float, label: str) -> list[Part]:
        run, rise, rh, bar = self.total_run, self.height, self.railing_height, 0.04
        slope = rise / run
        parts = []
        count = max(2, math.ceil(run / 1.2) + 1)
        for k in range(count):
            i = round(k * (self.steps - 1) / (count - 1))
            y = (i + 0.5) * self.step_depth
            base = (i + 1) * self.riser
            top = rh + y * slope
            mesh = geometry.cylinder(bar / 2, top - base, 16)
            parts.append(Part(
                f"{label} post {k + 1}", mesh, self.railing_material, Transform((x, y, base)), smooth=True
            ))
        rail_length = math.hypot(run, rise)
        tilt = math.degrees(math.atan2(rise, run))
        mid = Transform((x, run / 2, rh + rise / 2 - bar / 2), (tilt, 0, 0))
        parts.append(Part(f"{label} handrail", geometry.box(bar * 1.5, rail_length, bar), self.railing_material, mid))
        return parts


@structure("roof")
class Roof(Structure):
    """A gable roof over a ``width`` x ``depth`` footprint; ridge runs along Y. Origin at eave level center."""

    category = "Architecture"

    width: float = measure("6m", doc="Footprint along X (span)")
    depth: float = measure("8m", doc="Footprint along Y (ridge length)")
    pitch: float = angle(35, doc="Slope in degrees")
    overhang: float = measure("30cm", allow_zero=True)
    material: Any = mat("brick")

    def validate(self) -> None:
        if not 0 < self.pitch < 90:
            raise ValueError(f"pitch must be between 0 and 90 degrees, got {self.pitch:g}")

    @property
    def ridge_height(self) -> float:
        return (self.width / 2 + self.overhang) * math.tan(math.radians(self.pitch))

    def info(self):
        slope_length = (self.width / 2 + self.overhang) / math.cos(math.radians(self.pitch))
        return {
            "ridge_height_m": round(self.ridge_height, 4),
            "roof_area_m2": round(2 * slope_length * (self.depth + 2 * self.overhang), 4),
        }

    def compose(self):
        half = self.width / 2 + self.overhang
        length = self.depth + 2 * self.overhang
        profile = [(-half, 0.0), (half, 0.0), (0.0, self.ridge_height)]
        # Profile lies in local XY, extruded along local Z; rotating 90° about X maps it upright.
        prism = geometry.extrude(profile, length)
        return [Part("roof", prism, self.material, Transform((0, length / 2, 0), (90, 0, 0)))]


@structure("house")
class House(Structure):
    """A single-room house: a room with a ceiling and a gable roof on top."""

    category = "Architecture"

    width: float = measure("6m", doc="Interior size along X")
    depth: float = measure("8m", doc="Interior size along Y")
    height: float = measure("2.8m", doc="Interior height")
    wall_thickness: float = measure("30cm")
    roof_pitch: float = angle(35)
    overhang: float = measure("40cm", allow_zero=True)
    openings: list = items(Opening)
    material: Any = mat("plaster")
    floor_material: Any = mat("oak")
    roof_material: Any = mat("brick")

    def compose(self):
        ceiling = 0.2
        outer_w = self.width + 2 * self.wall_thickness
        outer_d = self.depth + 2 * self.wall_thickness
        room = Room(
            name="Room", width=self.width, depth=self.depth, height=self.height,
            wall_thickness=self.wall_thickness, floor_thickness=ceiling, ceiling=True,
            openings=self.openings, material=self.material, floor_material=self.floor_material,
        )
        roof = Roof(
            name="Roof", width=outer_w, depth=outer_d, pitch=self.roof_pitch,
            overhang=self.overhang, material=self.roof_material, position=(0, 0, self.height + ceiling),
        )
        return [room, roof]
