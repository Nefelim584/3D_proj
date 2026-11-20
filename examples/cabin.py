"""Python API example: define a new structure and compose a scene from code.

Build with:  uv run shapeforge build examples/cabin.py --render out/cabin.png
"""

from shapeforge import (
    Box,
    House,
    Opening,
    Part,
    Scene,
    Stairs,
    Structure,
    integer,
    length,
    material,
    structure,
)


@structure("fence")
class Fence(Structure):
    """A picket fence along +X: posts every ``post_spacing`` with two rails."""

    category = "Garden"

    height: float = length("1m")
    post_spacing: float = length("1.5m")
    pickets_per_bay: int = integer(6, min=0)
    material: object = material("white")
    # A field named like a helper shadows it for the rest of the class body, so declare it last.
    length: float = length("6m")

    def compose(self):
        bays = max(1, round(self.length / self.post_spacing))
        spacing = self.length / bays
        parts = []
        for i in range(bays + 1):
            x = i * spacing
            parts.append(Part.block(f"post {i + 1}", (x - 0.04, -0.04, 0), (x + 0.04, 0.04, self.height + 0.1), self.material))
        for z, label in ((0.25, "lower rail"), (self.height - 0.15, "upper rail")):
            parts.append(Part.block(label, (0, 0.04, z), (self.length, 0.07, z + 0.08), self.material))
        for bay in range(bays):
            for k in range(self.pickets_per_bay):
                x = bay * spacing + spacing * (k + 1) / (self.pickets_per_bay + 1)
                parts.append(Part.block(f"picket {bay + 1}.{k + 1}", (x - 0.03, 0.07, 0.05), (x + 0.03, 0.09, self.height), self.material))
        return parts


porch_height = "60cm"

scene = Scene(name="Cabin", ground=True).add(
    House(
        name="Cabin",
        width="5m",
        depth="7m",
        height="2.6m",
        roof_pitch=40,
        openings=[
            Opening(kind="door", wall="south"),
            Opening(kind="window", wall="east", width="1.4m", offset="1m"),
            Opening(kind="window", wall="east", width="1.4m", offset="4.6m"),
            Opening(kind="window", wall="west", width="2m"),
        ],
        position=(0, 0, porch_height),
    ),
    Box(name="Foundation", width="5.6m", depth="7.6m", height="40cm", material="concrete"),
    Box(name="Porch", width="3m", depth="1.8m", height=porch_height, material="wood", position=(0, "-4.7m", 0)),
    Stairs(name="Porch steps", height=porch_height, width="1.2m", tread="32cm", railing="both", position=(0, "-6.88m", 0)),
    Fence(name="Fence west", length="4m", position=("-5m", "-8.5m", 0)),
    Fence(name="Fence east", length="4m", position=("1m", "-8.5m", 0)),
)
