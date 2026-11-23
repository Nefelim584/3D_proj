"""A scene is a list of placed structures plus a few presentation settings."""

from __future__ import annotations

import json
import runpy
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import structures as _structures  # noqa: F401  (registers built-in types)
from .core import Group, Structure, StructureError, create
from .units import LENGTH_UNITS, default_unit


@dataclass
class Scene:
    name: str = "ShapeForge"
    objects: list[Structure] = field(default_factory=list)
    camera: bool = True
    lights: bool = True
    ground: bool = False

    def add(self, *items: Structure | dict[str, Any]) -> Scene:
        self.objects.extend(create(i) for i in items)
        return self

    def build(self) -> list[Group]:
        return [obj.build() for obj in self.objects]

    # ------------------------------------------------------------------ io

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Scene:
        settings = dict(data.get("scene", {}))
        unit = settings.pop("units", "m")
        if unit not in LENGTH_UNITS:
            raise StructureError(f"scene: unknown units {unit!r}; use one of {', '.join(LENGTH_UNITS)}")
        known = {"name", "camera", "lights", "ground"}
        if extra := set(settings) - known:
            raise StructureError(f"scene: unknown setting(s) {', '.join(sorted(extra))}")
        raw_objects = data.get("object", data.get("objects", []))
        scene = cls(**settings)
        with default_unit(unit):
            for index, spec in enumerate(raw_objects, 1):
                try:
                    scene.objects.append(create(spec))
                except StructureError as exc:
                    raise StructureError(f"object #{index}: {exc}") from None
        return scene

    @classmethod
    def load(cls, path: str | Path) -> Scene:
        path = Path(path)
        if path.suffix == ".py":
            namespace = runpy.run_path(str(path), run_name="__shapeforge__")
            scene = namespace.get("scene")
            if not isinstance(scene, Scene):
                raise StructureError(f"{path.name} must define a variable 'scene' holding a shapeforge.Scene")
            return scene
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".toml":
            data = tomllib.loads(text)
        elif path.suffix == ".json":
            data = json.loads(text)
        else:
            raise StructureError(f"unsupported scene file {path.name}; use .toml, .json or .py")
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene": {
                "name": self.name, "units": "m", "camera": self.camera,
                "lights": self.lights, "ground": self.ground,
            },
            "objects": [obj.to_dict() for obj in self.objects],
        }

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
