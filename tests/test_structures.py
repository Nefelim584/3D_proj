import math

import pytest

from shapeforge import (
    REGISTRY,
    Bed,
    Chair,
    DiningSet,
    House,
    Opening,
    Roof,
    Room,
    Shelf,
    Slab,
    Stairs,
    StructureError,
    Table,
    Wall,
    create,
    default_unit,
)


def total_volume(structure):
    group = structure.build()
    return sum(part.mesh.volume() for part, _ in group.walk())


def size(structure):
    lo, hi = structure.build().world_bounds()
    return tuple(round(high - low, 6) for low, high in zip(lo, hi))


@pytest.mark.parametrize("type_name", sorted(REGISTRY))
def test_every_type_builds_with_defaults(type_name):
    kwargs = {"outline": [[0, 0], [1, 0], [0, 1]]} if type_name == "slab" else {}
    structure = create({"type": type_name, **kwargs})
    group = structure.build()
    parts = list(group.walk())
    assert parts
    assert all(part.mesh.volume() > 0 for part, _ in parts)


def test_measurements_accept_units():
    table = Table(width="160cm", depth=0.9, height="2ft 6in")
    assert (table.width, table.depth) == (1.6, 0.9)
    assert table.height == pytest.approx(0.762)
    assert size(table) == pytest.approx((1.6, 0.9, 0.762))


def test_table_rejects_bevel_that_consumes_the_top():
    with pytest.raises(StructureError, match="top_bevel"):
        Table(top_thickness="4cm", top_bevel="2cm")


@pytest.mark.parametrize(("width", "pillows"), [("90cm", 1), ("1.6m", 2)])
def test_bed_fits_requested_size_and_supports_bedding(width, pillows):
    bed = Bed(width=width, depth="2.2m", height="105cm")
    assert size(bed) == pytest.approx((bed.width, 2.2, 1.05))
    parts = [part for part, _ in bed.build().walk()]
    mattress, = [part for part in parts if part.name == "mattress"]
    assert mattress.transform.location[2] == pytest.approx(bed.frame_height)
    bedding = [part for part in parts if part.name in {"duvet", "pillow"}]
    assert [part.name for part in bedding] == ["duvet", *["pillow"] * pillows]
    assert all(part.transform.location[2] == pytest.approx(bed.frame_height + bed.mattress_thickness)
               for part in bedding)
    assert len([part for part in parts if part.name == "leg" and part.transform.location[2] == 0]) == 4


def test_bed_rejects_mattress_above_headboard():
    with pytest.raises(StructureError, match="height must exceed"):
        Bed(height="45cm", frame_height="30cm", mattress_thickness="18cm")


def test_wall_openings_remove_exact_volume():
    wall = Wall(
        length="5m", height="2.5m", thickness="0.2m",
        openings=[Opening(kind="door", offset="0.5m"), Opening(kind="window", offset="2m", width="1.5m", glass=False)],
    )
    solid = 5 * 2.5 * 0.2
    holes = (0.9 * 2.1 + 1.5 * 1.2) * 0.2
    assert total_volume(wall) == pytest.approx(solid - holes)


def test_centered_opening():
    wall = Wall(length="4m", openings=[{"kind": "window", "width": "1m", "offset": "center"}])
    ((x0, x1, *_),) = wall.spans()
    assert (x0, x1) == (1.5, 2.5)


@pytest.mark.parametrize(
    ("openings", "message"),
    [
        ([{"offset": "3.5m"}], "does not fit"),
        ([{"kind": "window", "height": "2m", "sill": "1m"}], "above wall height"),
        ([{"offset": "0.5m"}, {"offset": "1m"}], "overlaps"),
    ],
)
def test_wall_rejects_bad_openings(openings, message):
    with pytest.raises(StructureError, match=message):
        Wall(length="4m", height="2.7m", openings=openings)


def test_room_outer_size_and_openings_on_walls():
    room = Room(
        width="5m", depth="4m", height="2.5m", wall_thickness="0.25m", floor_thickness="0.1m",
        openings=[{"wall": "south", "offset": 0}, {"kind": "window", "wall": "east"}],
    )
    assert size(room) == pytest.approx((5.5, 4.5, 2.6))
    walls = {g.name: g.source for g in room.build().children if hasattr(g, "source")}
    assert len(walls["South wall"].openings) == 1
    assert walls["South wall"].spans()[0][0] == pytest.approx(0.25)  # measured from the interior corner
    assert len(walls["East wall"].openings) == 1
    assert walls["North wall"].openings == []


def test_room_error_mentions_wall():
    with pytest.raises(StructureError, match="East wall"):
        Room(width="3m", depth="2m", openings=[{"wall": "east", "width": "2.5m"}])


def test_stairs_derive_steps():
    stairs = Stairs(height="2.7m", max_riser="18cm", tread="28cm")
    assert stairs.steps == 15
    assert stairs.riser == pytest.approx(0.18)
    assert size(stairs) == pytest.approx((1.0, 15 * 0.28, 2.7))
    assert stairs.info()["comfort"] == "comfortable"


def test_stairs_fit_run():
    stairs = Stairs(height="1m", max_riser="17cm", run="2.1m")
    assert stairs.steps == 6
    assert stairs.total_run == pytest.approx(2.1)


def test_stairs_railing_reaches_both_ends():
    stairs = Stairs(height="1m", railing="both")
    names = [p.name for p, _ in stairs.build().walk()]
    assert names.count("left handrail") == names.count("right handrail") == 1


def test_roof_ridge_height():
    roof = Roof(width="6m", depth="8m", pitch=45, overhang=0)
    assert roof.ridge_height == pytest.approx(3.0)
    assert size(roof) == pytest.approx((6, 8, 3))
    assert total_volume(roof) == pytest.approx(0.5 * 6 * 3 * 8)


def test_house_puts_roof_on_top():
    house = House(width="4m", depth="5m", height="2.5m", wall_thickness="0.3m", overhang=0, roof_pitch=45)
    lo, hi = house.build().world_bounds()
    assert hi[2] == pytest.approx(2.5 + 0.2 + 2.3)


def test_dining_set_chairs_face_table():
    dining = DiningSet(chairs_per_side=2, chairs_at_ends=True)
    chairs = [g for g in dining.build().children if getattr(g, "source", None) and isinstance(g.source, Chair)]
    assert len(chairs) == 6
    for chair in chairs:
        backrest = next(p for p in chair.children if p.name == "backrest")
        lo, hi = backrest.mesh.bounds()
        center = chair.transform.apply(backrest.transform.apply(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0)))
        seat = chair.transform.location
        assert math.hypot(*center[:2]) > math.hypot(*seat[:2]), f"{chair.name} faces away from the table"


def test_dining_set_rejects_too_many_chairs():
    with pytest.raises(StructureError, match="do not fit"):
        DiningSet(table_width="1m", chairs_per_side=4)


def test_shelf_levels():
    shelf = Shelf(height="2m", shelves=3, board_thickness="2cm")
    boards = [p.name for p, _ in shelf.build().walk() if p.name.startswith(("shelf", "top", "bottom"))]
    assert boards == ["bottom", "shelf 1", "shelf 2", "shelf 3", "top"]
    assert shelf.info()["clear_height_per_level_cm"] == pytest.approx(47.5)


def test_slab_area():
    slab = Slab(outline=[[0, 0], [4, 0], [4, 3], [0, 3]], thickness="10cm")
    assert slab.info()["area_m2"] == 12
    assert total_volume(slab) == pytest.approx(1.2)


def test_create_suggests_typos():
    with pytest.raises(StructureError, match="did you mean 'table'"):
        create({"type": "tabel"})
    with pytest.raises(StructureError, match="did you mean 'width'"):
        create({"type": "table", "widht": 1})


def test_invalid_value_messages():
    with pytest.raises(StructureError, match="parameter 'width' must be > 0"):
        Table(width=0)
    with pytest.raises(StructureError, match="parameter 'railing' must be one of"):
        Stairs(railing="middle")
    with pytest.raises(StructureError, match="Unknown material"):
        Table(material="chocolate")


def test_nested_structures_are_not_rescaled_by_default_unit():
    with default_unit("cm"):
        room = Room(width=500, depth=400, openings=[{"wall": "south", "offset": 100}])
    assert room.width == 5.0
    assert size(room) == pytest.approx((5.4, 4.4, 2.85))


def test_round_trip_through_dict():
    original = Room(width="3m", openings=[{"kind": "window", "wall": "north"}], position=(1, 2, 0), rotation=30)
    copy = create(original.to_dict())
    assert copy.to_dict() == original.to_dict()
