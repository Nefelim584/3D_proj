"""Furniture defined by its overall measurements. Origins sit on the floor at the footprint center."""

from __future__ import annotations

from typing import Any

from ..core import Part, Structure, flag, integer, length, structure
from ..core import material as mat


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

    def validate(self) -> None:
        if self.top_thickness >= self.height:
            raise ValueError("top_thickness must be smaller than height")
        if 2 * (self.leg_inset + self.leg_size) > min(self.width, self.depth):
            raise ValueError("legs do not fit under the table top; reduce leg_size or leg_inset")

    def compose(self):
        w, d, h, t = self.width / 2, self.depth / 2, self.height, self.top_thickness
        parts = [Part.block("top", (-w, -d, h - t), (w, d, h), self.material)]
        lx, ly = w - self.leg_inset - self.leg_size, d - self.leg_inset - self.leg_size
        for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (1, 1), (-1, 1)], 1):
            x0, y0 = (lx if sx > 0 else -lx - self.leg_size), (ly if sy > 0 else -ly - self.leg_size)
            parts.append(Part.block(
                f"leg {i}", (x0, y0, 0), (x0 + self.leg_size, y0 + self.leg_size, h - t), self.material
            ))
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
