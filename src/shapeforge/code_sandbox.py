"""AST validation and an isolated Blender subprocess for bmesh code.

The persistent daemon must not execute arbitrary Python in-process. This module
validates the source before execution and runs it in a separate headless Blender
process with a timeout and output-size limits.
"""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class CodeValidationError(ValueError):
    """Source code violates the sandbox whitelist."""


class CodeSandboxError(RuntimeError):
    """The isolated Blender executor failed."""


class SafeCodeValidator:
    """Whitelist-based AST validator for geometry code."""

    MAX_SOURCE_CHARS = 20_000
    MAX_AST_NODES = 3_000

    FORBIDDEN_NODES = (
        ast.Import,
        ast.ImportFrom,
        ast.AsyncFunctionDef,
        ast.AsyncFor,
        ast.AsyncWith,
        ast.Await,
        ast.Yield,
        ast.YieldFrom,
        ast.ClassDef,
        ast.Lambda,
        ast.Global,
        ast.Nonlocal,
        ast.Delete,
    )

    FORBIDDEN_NAMES = {
        "__builtins__",
        "__import__",
        "open",
        "eval",
        "exec",
        "compile",
        "input",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "breakpoint",
        "help",
        "exit",
        "quit",
        "memoryview",
        "os",
        "sys",
        "subprocess",
        "importlib",
        "pathlib",
        "shutil",
        "socket",
        "ctypes",
        "pickle",
    }

    FORBIDDEN_ATTRIBUTES = {
        "__builtins__",
        "__import__",
        "__class__",
        "__code__",
        "__globals__",
        "__loader__",
        "__mro__",
        "__bases__",
        "__subclasses__",
        "__dict__",
        "__getattribute__",
    }

    @classmethod
    def validate(cls, code: str) -> ast.Module:
        if not code or not code.strip():
            raise CodeValidationError("generated code is empty")
        if len(code) > cls.MAX_SOURCE_CHARS:
            raise CodeValidationError(
                f"generated code is too large ({len(code)} > {cls.MAX_SOURCE_CHARS} chars)"
            )
        try:
            tree = ast.parse(code, filename="<generated>")
        except SyntaxError as exc:
            raise CodeValidationError(f"syntax error at line {exc.lineno}: {exc.msg}") from exc

        nodes = list(ast.walk(tree))
        if len(nodes) > cls.MAX_AST_NODES:
            raise CodeValidationError(
                f"generated code has too many AST nodes ({len(nodes)} > {cls.MAX_AST_NODES})"
            )

        for node in nodes:
            if isinstance(node, cls.FORBIDDEN_NODES):
                raise CodeValidationError(
                    f"{type(node).__name__} is not allowed at line {getattr(node, 'lineno', '?')}"
                )
            if isinstance(node, ast.Name):
                if node.id in cls.FORBIDDEN_NAMES or node.id.startswith("__"):
                    raise CodeValidationError(
                        f"name {node.id!r} is not allowed at line {node.lineno}"
                    )
            if isinstance(node, ast.Attribute):
                if (
                    node.attr in cls.FORBIDDEN_ATTRIBUTES
                    or node.attr.startswith("__")
                    or node.attr.startswith("_")
                ):
                    raise CodeValidationError(
                        f"attribute {node.attr!r} is not allowed at line {node.lineno}"
                    )
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in cls.FORBIDDEN_NAMES:
                    raise CodeValidationError(
                        f"call to {node.func.id!r} is not allowed at line {node.lineno}"
                    )
        return tree


@dataclass
class CodeSandboxResult:
    """Outcome of one isolated Blender code execution."""

    success: bool
    code: str
    attempts: int = 1
    object_id: str | None = None
    glb_path: Path | None = None
    blend_path: Path | None = None
    vertex_count: int = 0
    face_count: int = 0
    error: str | None = None
    stdout: str = ""
    stderr: str = ""
    duration_seconds: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


RUNNER_SCRIPT = r'''
import json
import math
import os
import random
import sys
from pathlib import Path

import bmesh
import bpy
import mathutils
from mathutils import Color, Euler, Matrix, Vector

# Blender ignores PYTHONPATH by default; expose only this package's trusted source root.
sys.path.insert(0, os.environ["SHAPEFORGE_SRC"])

from shapeforge.code_api import (
    array,
    bevel,
    boolean_ops,
    create_primitive,
    curve_to_mesh,
    extrude,
)


def load_job():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) < 2 or argv[0] != "--job":
        raise RuntimeError("missing --job path")
    return json.loads(Path(argv[1]).read_text(encoding="utf-8"))


def write_result(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


job = load_job()
result_path = Path(job["result_path"])
try:
    code = Path(job["code_path"]).read_text(encoding="utf-8")
    builtins_source = __builtins__ if isinstance(__builtins__, dict) else vars(__builtins__)
    safe_builtins = {
        name: builtins_source[name]
        for name in (
            "abs", "all", "any", "bool", "dict", "enumerate", "filter", "float",
            "int", "len", "list", "map", "max", "min", "pow", "print", "range",
            "reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip",
        )
        if name in builtins_source
    }
    namespace = {
        "__builtins__": safe_builtins,
        "bpy": bpy,
        "bmesh": bmesh,
        "math": math,
        "random": random,
        "mathutils": mathutils,
        "Vector": Vector,
        "Matrix": Matrix,
        "Euler": Euler,
        "Color": Color,
        "create_primitive": create_primitive,
        "extrude": extrude,
        "bevel": bevel,
        "array": array,
        "curve_to_mesh": curve_to_mesh,
        "boolean_ops": boolean_ops,
    }

    if sys.platform == "linux" and (budget_mb := job["memory_limit_mb"]) > 0:
        import resource

        # Blender's libraries and worker stacks already occupy virtual address space.
        mapped_pages = int(Path("/proc/self/statm").read_text(encoding="ascii").split(maxsplit=1)[0])
        limit = mapped_pages * os.sysconf("SC_PAGE_SIZE") + budget_mb * 1024**2
        for inherited in resource.getrlimit(resource.RLIMIT_AS):
            if inherited != resource.RLIM_INFINITY:
                limit = min(limit, inherited)
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    exec(compile(code, "<generated>", "exec"), namespace)

    mesh = namespace.get("mesh")
    bm = mesh if isinstance(mesh, bmesh.types.BMesh) else namespace.get("bm")
    if isinstance(bm, bmesh.types.BMesh):
        mesh = bpy.data.meshes.new(job.get("mesh_name", "GeneratedMesh"))
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()
    if mesh is None:
        raise RuntimeError("code must assign 'mesh' (bpy.types.Mesh) or 'bm' (bmesh.types.BMesh)")

    if isinstance(mesh, bpy.types.Object):
        mesh = mesh.data
    if not isinstance(mesh, bpy.types.Mesh):
        raise RuntimeError(f"'mesh' must be a bpy.types.Mesh, got {type(mesh).__name__}")

    vertex_limit = int(job.get("vertex_limit", 200_000))
    face_limit = int(job.get("face_limit", 400_000))
    if len(mesh.vertices) > vertex_limit:
        raise RuntimeError(f"vertex limit exceeded: {len(mesh.vertices)} > {vertex_limit}")
    if len(mesh.polygons) > face_limit:
        raise RuntimeError(f"face limit exceeded: {len(mesh.polygons)} > {face_limit}")

    name = job.get("name", "sandbox_mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)

    glb_path = Path(job["glb_path"])
    blend_path = Path(job["blend_path"])
    glb_path.parent.mkdir(parents=True, exist_ok=True)
    blend_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(glb_path), export_format="GLB", use_selection=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    write_result(result_path, {
        "success": True,
        "object_id": name,
        "glb_path": str(glb_path),
        "blend_path": str(blend_path),
        "vertex_count": len(mesh.vertices),
        "face_count": len(mesh.polygons),
    })
except Exception as exc:
    import traceback
    write_result(result_path, {
        "success": False,
        "error": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc(),
    })
    raise
'''


class CodeSandbox:
    """Run validated bmesh code in a separate headless Blender process.

    On Linux, ``memory_limit_mb`` limits address-space growth after Blender
    initializes. Set it to zero to leave only the inherited memory limits.
    """

    def __init__(
        self,
        blender_executable: str | Path | None = None,
        *,
        timeout_seconds: float = 30.0,
        vertex_limit: int = 200_000,
        face_limit: int = 400_000,
        memory_limit_mb: int = 1024,
    ) -> None:
        self.blender_executable = str(blender_executable or self._find_blender())
        self.timeout_seconds = timeout_seconds
        self.vertex_limit = vertex_limit
        self.face_limit = face_limit
        self.memory_limit_mb = memory_limit_mb

    @staticmethod
    def _find_blender() -> str:
        candidate = os.environ.get("PHOTO3D_BLENDER") or os.environ.get("SHAPEFORGE_BLENDER")
        if candidate:
            return candidate
        found = shutil.which("blender")
        if found:
            return found
        mac = "/Applications/Blender.app/Contents/MacOS/Blender"
        if Path(mac).is_file():
            return mac
        raise CodeSandboxError("Blender executable not found; set PHOTO3D_BLENDER")

    def run(
        self,
        code: str,
        output_dir: str | Path,
        *,
        name: str = "sandbox_mesh",
        timeout_seconds: float | None = None,
    ) -> CodeSandboxResult:
        SafeCodeValidator.validate(code)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        code_path = output_path / "user_code.py"
        code_path.write_text(code, encoding="utf-8")
        runner_path = output_path / "runner.py"
        runner_path.write_text(RUNNER_SCRIPT, encoding="utf-8")
        result_path = output_path / "result.json"
        glb_path = output_path / "model.glb"
        blend_path = output_path / "scene.blend"
        job_path = output_path / "job.json"
        for stale in (result_path, glb_path, blend_path):
            stale.unlink(missing_ok=True)
        job = {
            "code_path": str(code_path),
            "result_path": str(result_path),
            "glb_path": str(glb_path),
            "blend_path": str(blend_path),
            "name": name,
            "mesh_name": f"{name}_mesh",
            "vertex_limit": self.vertex_limit,
            "face_limit": self.face_limit,
            "memory_limit_mb": self.memory_limit_mb,
        }
        job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")

        command = [
            self.blender_executable,
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(runner_path),
            "--",
            "--job",
            str(job_path),
        ]
        env = {
            key: os.environ[key]
            for key in ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "USER")
            if os.environ.get(key)
        }
        env["SHAPEFORGE_SRC"] = str(Path(__file__).resolve().parents[1])
        started = time.monotonic()
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout_seconds or self.timeout_seconds,
                env=env,
            )
            exit_code = completed.returncode
            stdout, stderr = completed.stdout, completed.stderr
            timed_out = False
        except subprocess.TimeoutExpired as exc:
            exit_code = -1
            timeout_stdout = exc.stdout
            timeout_stderr = exc.stderr
            stdout = (
                timeout_stdout.decode("utf-8", errors="replace")
                if isinstance(timeout_stdout, bytes)
                else (timeout_stdout or "")
            )
            stderr = (
                timeout_stderr.decode("utf-8", errors="replace")
                if isinstance(timeout_stderr, bytes)
                else (timeout_stderr or "")
            )
            timed_out = True
        duration = round(time.monotonic() - started, 3)

        result: dict[str, Any] = {}
        if result_path.is_file():
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                result = {}
        success = bool(result.get("success")) and exit_code == 0 and not timed_out
        error = result.get("error")
        if timed_out:
            error = f"code execution timed out after {timeout_seconds or self.timeout_seconds}s"
        elif not success and not error:
            error = f"Blender exited with code {exit_code}: {stderr[-1000:]}"

        return CodeSandboxResult(
            success=success,
            code=code,
            object_id=result.get("object_id"),
            glb_path=Path(result["glb_path"]) if result.get("glb_path") else None,
            blend_path=Path(result["blend_path"]) if result.get("blend_path") else None,
            vertex_count=int(result.get("vertex_count", 0)),
            face_count=int(result.get("face_count", 0)),
            error=str(error) if error else None,
            stdout=stdout,
            stderr=stderr,
            duration_seconds=duration,
            metadata={"exit_code": exit_code, "timed_out": timed_out},
        )
