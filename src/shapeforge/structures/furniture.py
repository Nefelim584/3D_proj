"""Furniture defined by its overall measurements. Origins sit on the floor at the footprint center."""

from __future__ import annotations

from dataclasses import field
from typing import Any

from ..core import ParamSpec, Part, Structure, Transform, flag, integer, length, structure
from ..core import material as mat
from ..geometry import Mesh
from ..mesh_spec import MeshSpec
from ..profile_spec import ProfileSpec


@structure("table")
class Table(Structure):
    """A four-legged table; legs are inset from the edges of the top."""

    category = "Furniture"

    width: float = length("1.6m", doc="Size along X")
    depth: float = length("90cm", doc="Size along Y")
    height: float = length("75cm")
    top_thickness: float = length("4cm")
    leg_size: float = length("6cm", doc="Square leg cross-section")
    leg_inset: float = length("5cm", allow_zero=True, doc="Distance from table edge to legs")
    material: Any = mat("oak")
    top_material: Any = mat(doc="Tabletop material; defaults to material")
    leg_material: Any = mat(doc="Leg material; defaults to material")
    top_bevel: float = length(0, allow_zero=True, doc="Tabletop edge bevel width")

    def validate(self) -> None:
        if self.top_thickness >= self.height:
            raise ValueError("top_thickness must be smaller than height")
        if 2 * self.top_bevel >= min(self.top_thickness, self.width, self.depth):
            raise ValueError("top_bevel must be smaller than half the smallest tabletop dimension")
        if 2 * (self.leg_inset + self.leg_size) > min(self.width, self.depth):
            raise ValueError("legs do not fit under the table top; reduce leg_size or leg_inset")

    def compose(self):
        w, d, h, t = self.width / 2, self.depth / 2, self.height, self.top_thickness
        top = Part.block("top", (-w, -d, h - t), (w, d, h), self.top_material or self.material)
        top.role = "top"
        top.bevel = self.top_bevel
        parts = [top]
        lx, ly = w - self.leg_inset - self.leg_size, d - self.leg_inset - self.leg_size
        for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (1, 1), (-1, 1)], 1):
            x0, y0 = (lx if sx > 0 else -lx - self.leg_size), (ly if sy > 0 else -ly - self.leg_size)
            leg = Part.block(
                f"leg {i}", (x0, y0, 0), (x0 + self.leg_size, y0 + self.leg_size, h - t),
                self.leg_material or self.material,
            )
            leg.role = "legs"
            leg.grain_axis = 2
            parts.append(leg)
        return parts


@structure("chair")
class Chair(Structure):
    """A chair whose front faces -Y; the backrest is at +Y."""

    category = "Furniture"

    width: float = length("45cm")
    depth: float = length("45cm")
    seat_height: float = length("45cm")
    total_height: float = length("90cm", doc="Floor to top of backrest")
    seat_thickness: float = length("4cm")
    leg_size: float = length("4cm")
    back_thickness: float = length("3cm")
    material: Any = mat("oak")

    def validate(self) -> None:
        if self.total_height <= self.seat_height:
            raise ValueError("total_height must be greater than seat_height")
        if self.seat_thickness >= self.seat_height:
            raise ValueError("seat_thickness must be smaller than seat_height")
        if 2 * self.leg_size >= min(self.width, self.depth):
            raise ValueError("leg_size is too large for the seat")

    def compose(self):
        w, d, sh, st, ls = self.width / 2, self.depth / 2, self.seat_height, self.seat_thickness, self.leg_size
        parts = [Part.block("seat", (-w, -d, sh - st), (w, d, sh), self.material)]
        for i, (x0, y0) in enumerate([(-w, -d), (w - ls, -d), (w - ls, d - ls), (-w, d - ls)], 1):
            parts.append(Part.block(f"leg {i}", (x0, y0, 0), (x0 + ls, y0 + ls, sh - st), self.material))
        parts.append(Part.block(
            "backrest", (-w, d - self.back_thickness, sh), (w, d, self.total_height), self.material
        ))
        return parts


@structure("bed")
class Bed(Structure):
    """A bed with a raised frame, headboard, mattress, duvet and pillows. Headboard at +Y."""

    category = "Furniture"

    width: float = length("1.6m", doc="Overall width along X")
    depth: float = length("2.1m", doc="Overall length along Y")
    height: float = length("1m", doc="Floor to top of headboard")
    frame_height: float = length("30cm", doc="Floor to underside of mattress")
    mattress_thickness: float = length("18cm")
    material: Any = mat("oak_oiled_v1")
    headboard_material: Any = mat(doc="Headboard finish; inherits the frame material when omitted")
    mattress_material: Any = mat("white")
    duvet_material: Any = mat("fabric")
    pillow_material: Any = mat("white")
    headboard_mesh: MeshSpec | None = field(
        default=None,
        metadata={"sf": ParamSpec("mesh", "Normalized replacement headboard", MeshSpec.from_dict, optional=True)},
    )
    headboard_profile: ProfileSpec | None = field(
        default=None,
        metadata={"sf": ParamSpec("profile", "Extruded headboard profile", ProfileSpec.from_dict, optional=True)},
    )

    @property
    def headboard_pocket(self) -> float:
        return min(0.06, self.depth * 0.12)

    def validate(self) -> None:
        if self.frame_height + self.mattress_thickness >= self.height:
            raise ValueError("height must exceed frame_height plus mattress_thickness")
        if self.headboard_profile is not None:
            if self.headboard_mesh is not None:
                raise ValueError("use only one of headboard_mesh and headboard_profile")
            self.headboard_profile.validate_panel(self.width, self.height - self.frame_height, self.headboard_pocket)

    def _headboard_part(self, thickness: float) -> Part:
        w, d = self.width / 2, self.depth / 2
        finish = self.headboard_material if self.headboard_material is not None else self.material
        if self.headboard_profile is not None:
            profile = self.headboard_profile
            mesh = profile.build(self.width, self.height - self.frame_height)
            origin = Transform((0, d - profile.thickness / 2, self.frame_height))
            return Part("headboard", mesh, finish, origin)
        if self.headboard_mesh is None:
            return Part.block(
                "headboard", (-w, d - thickness, self.frame_height), (w, d, self.height), finish,
            )
        height = self.height - self.frame_height
        mesh = Mesh(
            [((x - 0.5) * self.width, (y - 0.5) * thickness, z * height)
             for x, y, z in self.headboard_mesh.vertices],
            list(self.headboard_mesh.faces),
        )
        return Part("headboard", mesh, finish, Transform((0, d - thickness / 2, self.frame_height)))

    def compose(self) -> list[Part | Structure]:
        w, d = self.width / 2, self.depth / 2
        under = self.frame_height * 0.6
        head_depth = self.headboard_pocket
        parts: list[Part | Structure] = [
            Part.block("frame", (-w, -d, under), (w, d, self.frame_height), self.material),
            self._headboard_part(head_depth),
        ]
        leg = min(0.09, self.width * 0.16, self.depth * 0.16)
        inset = leg * 0.35
        for side in (-1, 1):
            for end in (-1, 1):
                x, y = side * (w - inset - leg / 2), end * (d - inset - leg / 2)
                post = Part.block(
                    "leg", (x - leg / 2, y - leg / 2, 0), (x + leg / 2, y + leg / 2, under), self.material,
                )
                post.grain_axis = 2
                parts.append(post)

        edge = min(0.028, self.width * 0.07, self.depth * 0.07)
        x, foot, head = w - edge, -d + edge, d - head_depth
        top = self.frame_height + self.mattress_thickness
        mattress = Part.block(
            "mattress", (-x, foot, self.frame_height), (x, head, top), self.mattress_material,
        )
        mattress.bevel = min(0.05, self.mattress_thickness * 0.35, x * 0.2, (head - foot) * 0.12)
        parts.append(mattress)

        clearance = self.height - top
        cover = min(0.045, clearance * 0.4)
        usable = head - foot
        duvet = Part.block(
            "duvet", (-x, foot, top), (x, foot + usable * 0.66, top + cover), self.duvet_material,
        )
        duvet.bevel = min(cover * 0.4, x * 0.16, usable * 0.1)
        parts.append(duvet)

        count = 2 if self.width >= 1.25 else 1
        pillow_width = 1.7 * x / count
        pillow_depth = min(0.42, usable * 0.26)
        pillow_height = min(0.12, clearance * 0.8, pillow_width * 0.28, pillow_depth * 0.32)
        pillow_y = head - usable * 0.035
        for index in range(count):
            center = -x + (index + 0.5) * 2 * x / count
            pillow = Part.block(
                "pillow",
                (center - pillow_width / 2, pillow_y - pillow_depth, top),
                (center + pillow_width / 2, pillow_y, top + pillow_height),
                self.pillow_material,
            )
            pillow.bevel = pillow_height * 0.45
            parts.append(pillow)
        return parts


@structure("shelf")
class Shelf(Structure):
    """A bookcase: two sides, top and bottom boards and evenly spaced shelves. Front faces -Y."""

    category = "Furniture"

    width: float = length("80cm")
    depth: float = length("30cm")
    height: float = length("1.8m")
    shelves: int = integer(4, min=0, doc="Number of inner shelves")
    board_thickness: float = length("1.8cm")
    back_panel: bool = flag(True)
    material: Any = mat("white")

    def validate(self) -> None:
        clear = self.height - (self.shelves + 2) * self.board_thickness
        if clear <= 0 or 2 * self.board_thickness >= self.width:
            raise ValueError("boards do not fit; reduce shelves or board_thickness")

    def info(self):
        clear = (self.height - (self.shelves + 2) * self.board_thickness) / (self.shelves + 1)
        return {"clear_height_per_level_cm": round(clear * 100, 2)}

    def compose(self):
        w, d, h, b = self.width / 2, self.depth / 2, self.height, self.board_thickness
        back = b / 2 if self.back_panel else 0.0
        parts = [
            Part.block("side left", (-w, -d, 0), (-w + b, d, h), self.material),
            Part.block("side right", (w - b, -d, 0), (w, d, h), self.material),
        ]
        levels = self.shelves + 2
        pitch = (h - b) / (levels - 1)
        for k in range(levels):
            z = k * pitch
            label = "bottom" if k == 0 else "top" if k == levels - 1 else f"shelf {k}"
            parts.append(Part.block(label, (-w + b, -d, z), (w - b, d - back, z + b), self.material))
        if self.back_panel:
            parts.append(Part.block("back", (-w + b, d - back, 0), (w - b, d, h), self.material))
        return parts


@structure("dining_set")
class DiningSet(Structure):
    """A table with chairs arranged evenly along its long sides (and optionally its ends)."""

    category = "Furniture"

    table_width: float = length("1.8m")
    table_depth: float = length("90cm")
    table_height: float = length("75cm")
    chairs_per_side: int = integer(3, min=0)
    chairs_at_ends: bool = flag(False)
    chair_gap: float = length("15cm", allow_zero=True, doc="How far chairs are pushed out from the table edge")
    chair_width: float = length("45cm")
    chair_depth: float = length("45cm")
    material: Any = mat("oak")
    chair_material: Any = mat("walnut")

    def validate(self) -> None:
        if self.chairs_per_side * self.chair_width > self.table_width:
            raise ValueError(
                f"{self.chairs_per_side} chairs of {self.chair_width:g}m "
                f"do not fit along {self.table_width:g}m"
            )

    def info(self):
        return {"seats": 2 * self.chairs_per_side + (2 if self.chairs_at_ends else 0)}

    def compose(self):
        # mypy only treats a field specifier argument as a default when it is passed by
        # keyword, so it reads every `length("4cm")` field here as required.
        items: list[Part | Structure] = [
            Table(  # type: ignore[call-arg]
                name="Table", width=self.table_width, depth=self.table_depth,
                height=self.table_height, material=self.material,
            )
        ]

        def chair(label: str, x: float, y: float, yaw: float) -> Chair:
            return Chair(  # type: ignore[call-arg]
                name=label, width=self.chair_width, depth=self.chair_depth,
                material=self.chair_material, position=(x, y, 0), rotation=(0.0, 0.0, yaw),
            )

        offset = self.table_depth / 2 + self.chair_gap
        n = self.chairs_per_side
        for i in range(n):
            x = -self.table_width / 2 + self.table_width * (i + 0.5) / n
            items.append(chair(f"Chair S{i + 1}", x, -offset, 180))
            items.append(chair(f"Chair N{i + 1}", x, offset, 0))
        if self.chairs_at_ends:
            end = self.table_width / 2 + self.chair_gap
            items.append(chair("Chair E", end, 0, 270))
            items.append(chair("Chair W", -end, 0, 90))
        return items
