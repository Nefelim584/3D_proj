"""Blender UI: an Add > ShapeForge menu and a sidebar panel, generated from the structure registry.

Every registered structure gets an operator whose properties mirror its
parameters, so entering measurements in the redo panel (or the edit dialog)
rebuilds the object. Parameters that are lists (e.g. wall openings) are kept
from the stored definition when editing but cannot be changed in the UI.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from typing import Any

import bpy

from ..core import REGISTRY, ParamSpec, Structure, StructureError, create
from ..materials import PRESETS
from ..units import parse_length
from .builder import PROP_KEY, Builder, remove_hierarchy, structure_root

UI_KINDS = {"length", "angle", "integer", "number", "flag", "choice", "material"}
NO_MATERIAL = "NONE"
_classes: list[type] = []


def _title(name: str) -> str:
    return name.replace("_", " ").title()


def _property(name: str, spec: ParamSpec, default: Any) -> Any:
    label, doc = _title(name), spec.doc
    if spec.kind == "length":
        low = 0.0 if spec.min is not None else -1e6
        auto = spec.optional and default is None
        return bpy.props.FloatProperty(
            name=label, description=doc + (" (0 = automatic)" if auto else ""),
            default=0.0 if default is None else parse_length(default),
            min=low, soft_max=100.0, unit="LENGTH", subtype="DISTANCE", precision=3, step=1,
        )
    if spec.kind == "angle":
        return bpy.props.FloatProperty(name=label, description=doc, default=math.radians(default), subtype="ANGLE")
    if spec.kind == "integer":
        return bpy.props.IntProperty(
            name=label, description=doc, default=int(default), min=int(spec.min or 0), soft_max=64
        )
    if spec.kind == "number":
        return bpy.props.FloatProperty(name=label, description=doc, default=float(default))
    if spec.kind == "flag":
        return bpy.props.BoolProperty(name=label, description=doc, default=bool(default))
    if spec.kind == "choice":
        options = [(o, _title(o), "") for o in spec.options]
        return bpy.props.EnumProperty(name=label, description=doc, items=options, default=default)
    if spec.kind == "material":
        options = [(n, _title(n), "") for n in PRESETS] + [(NO_MATERIAL, "None", "")]
        return bpy.props.EnumProperty(name=label, description=doc, items=options, default=default or NO_MATERIAL)
    raise ValueError(spec.kind)


def _to_ui(spec: ParamSpec, value: Any, default: Any) -> Any:
    """Convert a stored parameter value to what the UI property expects."""
    if spec.kind == "length":
        return 0.0 if value is None else value
    if spec.kind == "angle":
        return math.radians(value)
    if spec.kind == "material":
        if value is None:
            return NO_MATERIAL
        return value if isinstance(value, str) and value in PRESETS else (default or NO_MATERIAL)
    return value


def _from_ui(spec: ParamSpec, value: Any) -> Any:
    if spec.kind == "length" and spec.optional and value == 0:
        return None
    if spec.kind == "angle":
        return math.degrees(value)
    if spec.kind == "material":
        return None if value == NO_MATERIAL else value
    return value


def _ui_params(cls: type[Structure]) -> list[tuple[str, ParamSpec, Any]]:
    return [p for p in cls.params() if p[1].kind in UI_KINDS]


def _make_operator(type_name: str, cls: type[Structure]) -> type:
    ui_params = _ui_params(cls)
    annotations: dict[str, Any] = {name: _property(name, spec, default) for name, spec, default in ui_params}
    annotations["replace_target"] = bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    annotations["extra_params"] = bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context, event):
        if self.replace_target:
            return context.window_manager.invoke_props_dialog(self, width=360)
        return self.execute(context)

    def execute(self, context):
        spec: dict[str, Any] = json.loads(self.extra_params) if self.extra_params else {}
        spec.update({name: _from_ui(p, getattr(self, name)) for name, p, _ in ui_params})
        old = bpy.data.objects.get(self.replace_target) if self.replace_target else None
        if old is not None:
            spec["position"] = tuple(old.location)
            spec["rotation"] = [math.degrees(a) for a in old.rotation_euler]
            spec["name"] = old.name
            parent = old.parent
        else:
            spec["position"] = tuple(context.scene.cursor.location)
            parent = None
        try:
            structure = create({"type": type_name, **spec})
            group = structure.build()
        except StructureError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if old is not None:
            collection = old.users_collection[0] if old.users_collection else context.collection
            remove_hierarchy(old)
        else:
            collection = context.collection
        root = Builder(collection).add(group, parent)
        root.name = spec.get("name") or root.name
        for obj in context.selected_objects:
            obj.select_set(False)
        root.select_set(True)
        context.view_layer.objects.active = root
        return {"FINISHED"}

    return type(
        f"SHAPEFORGE_OT_add_{type_name}",
        (bpy.types.Operator,),
        {
            "bl_idname": f"shapeforge.add_{type_name}",
            "bl_label": _title(type_name),
            "bl_description": (
                cls.description() or f"Add a {_title(type_name).lower()} from measurements"
            ).splitlines()[0],
            "bl_options": {"REGISTER", "UNDO"},
            "__annotations__": annotations,
            "invoke": invoke,
            "execute": execute,
        },
    )


def _by_category() -> dict[str, list[tuple[str, type[Structure]]]]:
    groups: dict[str, list[tuple[str, type[Structure]]]] = defaultdict(list)
    for type_name, cls in sorted(REGISTRY.items()):
        groups[cls.category].append((type_name, cls))
    return dict(sorted(groups.items()))


class SHAPEFORGE_MT_add(bpy.types.Menu):
    bl_idname = "SHAPEFORGE_MT_add"
    bl_label = "ShapeForge"

    def draw(self, context):
        layout = self.layout
        layout.operator_context = "EXEC_DEFAULT"
        for index, (category, entries) in enumerate(_by_category().items()):
            if index:
                layout.separator()
            layout.label(text=category)
            for type_name, _cls in entries:
                layout.operator(f"shapeforge.add_{type_name}", text=_title(type_name))


class SHAPEFORGE_PT_panel(bpy.types.Panel):
    bl_idname = "SHAPEFORGE_PT_panel"
    bl_label = "ShapeForge"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "ShapeForge"

    def draw(self, context):
        layout = self.layout
        root = structure_root(context.active_object)
        if root is not None:
            self._draw_selected(layout, root)
            layout.separator()
        layout.label(text="Add at 3D cursor:")
        for category, entries in _by_category().items():
            box = layout.box()
            box.label(text=category)
            grid = box.grid_flow(columns=2, even_columns=True, align=True)
            for type_name, _cls in entries:
                grid.operator(f"shapeforge.add_{type_name}", text=_title(type_name))

    def _draw_selected(self, layout, root):
        data = json.loads(root[PROP_KEY])
        type_name = data.pop("type")
        cls = REGISTRY.get(type_name)
        box = layout.box()
        box.label(text=f"{root.name} ({_title(type_name)})", icon="MESH_CUBE")
        if cls is None:
            box.label(text="Unknown structure type", icon="ERROR")
            return
        try:
            info = create({"type": type_name, **data}).info()
        except StructureError:
            info = {}
        for key, value in info.items():
            box.label(text=f"{_title(key)}: {value}")
        ui_names = set()
        op = box.operator(f"shapeforge.add_{type_name}", text="Edit measurements", icon="PREFERENCES")
        op.replace_target = root.name
        for name, spec, default in _ui_params(cls):
            ui_names.add(name)
            if name in data:
                setattr(op, name, _to_ui(spec, data[name], default))
        extra = {k: v for k, v in data.items() if k not in ui_names and k not in ("position", "rotation", "name")}
        op.extra_params = json.dumps(extra)


def _menu(self, context):
    self.layout.menu(SHAPEFORGE_MT_add.bl_idname, icon="MOD_BUILD")


def register() -> None:
    if _classes:
        return
    _classes.extend(_make_operator(t, c) for t, c in sorted(REGISTRY.items()))
    _classes.extend([SHAPEFORGE_MT_add, SHAPEFORGE_PT_panel])
    for cls in _classes:
        bpy.utils.register_class(cls)
    bpy.types.VIEW3D_MT_add.append(_menu)


def unregister() -> None:
    if not _classes:
        return
    bpy.types.VIEW3D_MT_add.remove(_menu)
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
    _classes.clear()
