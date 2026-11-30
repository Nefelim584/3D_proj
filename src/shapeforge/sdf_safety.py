"""Capability-safe validation and compilation for SDF source code.

Generated SDF code is untrusted. The sandbox is an AST capability check plus an
empty-builtins namespace: no imports at runtime, no attribute access except a
small ``math`` facade, no loops, comprehensions, lambdas, classes, I/O, or
dunder names. Only whitelisted math and ShapeForge SDF functions are callable.

This is an in-process capability sandbox, not an OS-level process sandbox:
arithmetic cost is bounded by code/AST/pow limits rather than wall-clock limits.
"""

from __future__ import annotations

import ast
import math
import types
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import shapeforge.sdf as sdf_library
from shapeforge.sdf import get_operations, get_primitives, get_transforms

SDF = Callable[[float, float, float], float]

MAX_CODE_CHARS = 20_000
MAX_AST_NODES = 1_000
MAX_CONSTANT = 1e6
MAX_EXPONENT = 32
MAX_STRING_LENGTH = 200

MATH_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan, "atan2": math.atan2,
    "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
    "asinh": math.asinh, "acosh": math.acosh, "atanh": math.atanh,
    "sqrt": math.sqrt, "floor": math.floor, "ceil": math.ceil,
    "fmod": math.fmod, "fabs": math.fabs, "exp": math.exp,
    "log": math.log, "log10": math.log10, "log2": math.log2,
    "degrees": math.degrees, "radians": math.radians,
    "hypot": math.hypot, "dist": math.dist,
    "copysign": math.copysign, "remainder": math.remainder,
}
MATH_CONSTANTS: dict[str, float] = {
    "pi": math.pi, "e": math.e, "tau": math.tau, "inf": math.inf, "nan": math.nan,
}
SAFE_BUILTINS: dict[str, Callable[..., Any]] = {
    "min": min, "max": max, "abs": abs, "round": round, "pow": pow,
    "float": float, "int": int,
}
SDF_FUNCTION_NAMES = set(get_primitives()) | set(get_operations()) | set(get_transforms()) | {
    "lattice", "displace", "noise_distort", "blend", "morph",
}
SAFE_CALLABLES: dict[str, Callable[..., Any]] = {
    **SAFE_BUILTINS,
    **MATH_FUNCTIONS,
    **{name: getattr(sdf_library, name) for name in SDF_FUNCTION_NAMES},
}
SAFE_NAMES = set(SAFE_CALLABLES) | set(MATH_CONSTANTS)
MATH_NAMESPACE = types.SimpleNamespace(**MATH_FUNCTIONS, **MATH_CONSTANTS)

_FORBIDDEN_STATEMENTS = (
    ast.For, ast.AsyncFor, ast.While, ast.AsyncWhile if hasattr(ast, "AsyncWhile") else ast.While,
    ast.ClassDef, ast.Try, ast.Raise, ast.With, ast.AsyncWith, ast.Match,
    ast.Global, ast.Nonlocal, ast.Delete, ast.Assert, ast.Import, ast.ImportFrom,
)
_ALLOWED_BIN_OPS = (
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
)
_ALLOWED_UNARY_OPS = (ast.UAdd, ast.USub, ast.Not)
_ALLOWED_BOOL_OPS = (ast.And, ast.Or)
_ALLOWED_COMPARE_OPS = (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)


class SDFSecurityError(ValueError):
    """The source is outside the safe SDF subset."""


@dataclass
class SDFValidation:
    valid: bool
    error: str | None = None
    details: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "error": self.error,
            "details": list(self.details),
            "warnings": list(self.warnings),
        }


def validate_sdf_code(code: str) -> SDFValidation:
    """Check that ``code`` defines a callable ``sdf`` in the safe subset."""
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(code, str) or not code.strip():
        return SDFValidation(False, "Empty code", ["Empty code"], [])
    if len(code) > MAX_CODE_CHARS:
        return SDFValidation(
            False, f"Code exceeds {MAX_CODE_CHARS} characters", ["code too large"], []
        )
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return SDFValidation(False, f"Syntax error: {exc}", [f"Syntax error: {exc}"], [])

    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > MAX_AST_NODES:
        return SDFValidation(
            False, f"AST exceeds {MAX_AST_NODES} nodes", ["AST too large"], []
        )

    module_names: set[str] = set()
    has_sdf = False
    function_seen = False

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            errors.extend(_validate_import(node))
            continue
        if isinstance(node, ast.Expr):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue
            errors.append("Only docstrings are allowed as bare expressions at module level")
            continue
        if isinstance(node, ast.Assign):
            if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                errors.append("Module assignments must target one plain name")
                continue
            name = node.targets[0].id
            if name.startswith("__") or name in {"math", "shapeforge"}:
                errors.append(f"Module assignment to forbidden name {name!r}")
                continue
            module_names.add(name)
            has_sdf = has_sdf or name == "sdf"
            errors.extend(_validate_expression(node.value, module_names | {"sdf"} | SAFE_NAMES))
            continue
        if isinstance(node, ast.FunctionDef):
            if node.name != "sdf":
                errors.append("Only a function named 'sdf' may be defined")
                continue
            if function_seen:
                errors.append("Only one 'sdf' function may be defined")
                continue
            function_seen = True
            has_sdf = True
            errors.extend(_validate_function(node))
            continue
        errors.append(f"Unsupported module-level construct: {type(node).__name__}")

    if not has_sdf:
        errors.append("Code must define an 'sdf' callable")
    if errors:
        return SDFValidation(False, "; ".join(_dedupe(errors)), _dedupe(errors), warnings)
    return SDFValidation(True, None, [], warnings)


def compile_sdf_code(code: str) -> SDF:
    """Compile validated code with empty builtins and return the ``sdf`` callable."""
    validation = validate_sdf_code(code)
    if not validation.valid:
        raise SDFSecurityError(validation.error or "invalid SDF code")
    tree = ast.parse(code)
    tree.body = [
        node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    ast.fix_missing_locations(tree)
    namespace = safe_namespace()
    try:
        exec(compile(tree, "<sdf>", "exec"), namespace)  # noqa: S102 - capability sandbox
    except Exception as exc:
        raise SDFSecurityError(f"Failed to compile SDF: {type(exc).__name__}: {exc}") from exc
    sdf = namespace.get("sdf")
    if not callable(sdf):
        raise SDFSecurityError("'sdf' is not callable")
    return sdf


def safe_namespace() -> dict[str, Any]:
    namespace: dict[str, Any] = {"__builtins__": {}, "math": MATH_NAMESPACE}
    namespace.update(SAFE_CALLABLES)
    namespace.update(MATH_CONSTANTS)
    return namespace


def evaluate_sdf(sdf: SDF, points: list[tuple[float, float, float]]) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for point in points:
        key = str(point)
        try:
            results[key] = float(sdf(*point))
        except Exception as exc:
            results[key] = f"Error: {type(exc).__name__}: {exc}"
    return results


def _validate_import(node: ast.Import | ast.ImportFrom) -> list[str]:
    errors: list[str] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name != "math" or alias.asname:
                errors.append(f"Only 'import math' is allowed, got {alias.name!r}")
        return errors
    if node.level:
        errors.append("Relative imports are not allowed")
        return errors
    module = node.module or ""
    if module == "math":
        allowed = set(MATH_FUNCTIONS) | set(MATH_CONSTANTS)
    elif module == "shapeforge.sdf":
        allowed = SDF_FUNCTION_NAMES
    else:
        return [f"Import from {module!r} is not allowed"]
    for alias in node.names:
        if alias.asname:
            errors.append(f"Import aliases are not allowed: {alias.name} as {alias.asname}")
        elif alias.name not in allowed:
            errors.append(f"{module}.{alias.name} is not allowed")
    return errors


def _validate_function(node: ast.FunctionDef) -> list[str]:
    errors: list[str] = []
    args = node.args
    if args.posonlyargs or args.vararg or args.kwarg or args.kwonlyargs or args.defaults or args.kw_defaults:
        errors.append("sdf must take exactly three positional arguments (x, y, z)")
        return errors
    names = [arg.arg for arg in args.args]
    if names != ["x", "y", "z"]:
        errors.append("sdf signature must be def sdf(x, y, z)")
    allowed = set(names)
    errors.extend(_collect_locals(node.body, allowed))
    for decorator in node.decorator_list:
        errors.append(f"Decorators are not allowed: {type(decorator).__name__}")
    for statement in node.body:
        errors.extend(_validate_statement(statement, allowed))
    if not _contains_return(node.body):
        errors.append("sdf must return a distance value")
    return errors


def _collect_locals(statements: list[ast.stmt], allowed: set[str]) -> list[str]:
    errors: list[str] = []
    for statement in statements:
        if isinstance(statement, ast.Assign):
            for target in statement.targets:
                if isinstance(target, ast.Name):
                    if target.id.startswith("__"):
                        errors.append(f"Assignment to dunder name {target.id!r} is not allowed")
                    allowed.add(target.id)
                else:
                    errors.append("Assignments must target plain names")
        elif isinstance(statement, ast.AugAssign):
            if isinstance(statement.target, ast.Name):
                allowed.add(statement.target.id)
            else:
                errors.append("Assignments must target plain names")
        elif isinstance(statement, ast.If):
            errors.extend(_collect_locals(statement.body, allowed))
            errors.extend(_collect_locals(statement.orelse, allowed))
    return errors


def _validate_statement(statement: ast.stmt, allowed: set[str]) -> list[str]:
    errors: list[str] = []
    if isinstance(statement, (ast.For, ast.AsyncFor, ast.While, ast.ClassDef, ast.Try,
                              ast.Raise, ast.With, ast.AsyncWith, ast.Match, ast.Global,
                              ast.Nonlocal, ast.Delete, ast.Assert, ast.Import,
                              ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef)):
        errors.append(f"Unsupported statement: {type(statement).__name__}")
    elif isinstance(statement, ast.Assign):
        if len(statement.targets) != 1 or not isinstance(statement.targets[0], ast.Name):
            errors.append("Assignments must target one plain name")
        errors.extend(_validate_expression(statement.value, allowed))
    elif isinstance(statement, ast.AugAssign):
        if not isinstance(statement.target, ast.Name):
            errors.append("Augmented assignments must target one plain name")
        errors.extend(_validate_expression(statement.value, allowed))
    elif isinstance(statement, ast.Return):
        if statement.value is not None:
            errors.extend(_validate_expression(statement.value, allowed))
    elif isinstance(statement, ast.If):
        errors.extend(_validate_expression(statement.test, allowed))
        for child in statement.body + statement.orelse:
            errors.extend(_validate_statement(child, allowed))
    elif isinstance(statement, ast.Expr):
        errors.extend(_validate_expression(statement.value, allowed))
    elif isinstance(statement, ast.Pass):
        pass
    else:
        errors.append(f"Unsupported statement: {type(statement).__name__}")
    return errors


def _validate_expression(node: ast.AST, allowed: set[str]) -> list[str]:
    errors: list[str] = []
    if isinstance(node, ast.Name):
        if node.id.startswith("__"):
            errors.append(f"Dunder name {node.id!r} is not allowed")
        elif node.id not in allowed:
            errors.append(f"Unknown name {node.id!r}")
    elif isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, complex):
            errors.append("Complex constants are not allowed")
        elif isinstance(value, bytes):
            errors.append("Bytes constants are not allowed")
        elif isinstance(value, str) and len(value) > MAX_STRING_LENGTH:
            errors.append("String constants are too long")
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            if abs(value) > MAX_CONSTANT:
                errors.append(f"Numeric constant {value!r} exceeds the limit")
    elif isinstance(node, ast.BinOp):
        if not isinstance(node.op, _ALLOWED_BIN_OPS):
            errors.append(f"Operator {type(node.op).__name__} is not allowed")
        if isinstance(node.op, ast.Pow):
            exponent = _constant_number(node.right)
            if exponent is None or abs(exponent) > MAX_EXPONENT:
                errors.append(f"Exponent must be a constant with |value| <= {MAX_EXPONENT}")
        errors.extend(_validate_expression(node.left, allowed))
        errors.extend(_validate_expression(node.right, allowed))
    elif isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, _ALLOWED_UNARY_OPS):
            errors.append(f"Unary operator {type(node.op).__name__} is not allowed")
        errors.extend(_validate_expression(node.operand, allowed))
    elif isinstance(node, ast.BoolOp):
        if not isinstance(node.op, _ALLOWED_BOOL_OPS):
            errors.append(f"Boolean operator {type(node.op).__name__} is not allowed")
        for bool_item in node.values:
            errors.extend(_validate_expression(bool_item, allowed))
    elif isinstance(node, ast.Compare):
        for operator in node.ops:
            if not isinstance(operator, _ALLOWED_COMPARE_OPS):
                errors.append(f"Comparison {type(operator).__name__} is not allowed")
        errors.extend(_validate_expression(node.left, allowed))
        for comparator in node.comparators:
            errors.extend(_validate_expression(comparator, allowed))
    elif isinstance(node, ast.IfExp):
        errors.extend(_validate_expression(node.test, allowed))
        errors.extend(_validate_expression(node.body, allowed))
        errors.extend(_validate_expression(node.orelse, allowed))
    elif isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            if node.func.id not in SAFE_CALLABLES:
                errors.append(f"Call to non-whitelisted function {node.func.id!r}")
            if node.func.id == "pow" and len(node.args) >= 2:
                exponent = _constant_number(node.args[1])
                if exponent is None or abs(exponent) > MAX_EXPONENT:
                    errors.append(f"pow exponent must be a constant with |value| <= {MAX_EXPONENT}")
        elif isinstance(node.func, ast.Attribute):
            errors.extend(_validate_attribute(node.func))
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "math":
                if node.func.attr not in MATH_FUNCTIONS:
                    errors.append(f"math.{node.func.attr} is not callable in SDF code")
        else:
            errors.append("Only named or math.* functions may be called")
        for argument in node.args:
            if isinstance(argument, ast.Starred):
                errors.append("Starred call arguments are not allowed")
            else:
                errors.extend(_validate_expression(argument, allowed))
        for keyword in node.keywords:
            if keyword.arg is None or keyword.arg.startswith("__"):
                errors.append("**kwargs and dunder keywords are not allowed")
            else:
                errors.extend(_validate_expression(keyword.value, allowed))
    elif isinstance(node, ast.Attribute):
        errors.extend(_validate_attribute(node))
    elif isinstance(node, (ast.Tuple, ast.List)):
        for element in node.elts:
            if isinstance(element, ast.Starred):
                errors.append("Starred expressions are not allowed")
            else:
                errors.extend(_validate_expression(element, allowed))
    elif isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp,
                          ast.GeneratorExp, ast.Dict, ast.Set, ast.Subscript,
                          ast.JoinedStr, ast.FormattedValue, ast.NamedExpr,
                          ast.Await, ast.Yield, ast.YieldFrom, ast.Starred)):
        errors.append(f"Unsupported expression: {type(node).__name__}")
    else:
        errors.append(f"Unsupported expression: {type(node).__name__}")
    return errors


def _validate_attribute(node: ast.Attribute) -> list[str]:
    if not isinstance(node.value, ast.Name) or node.value.id != "math":
        return ["Attribute access is limited to the math facade"]
    if node.attr.startswith("__") or node.attr not in set(MATH_FUNCTIONS) | set(MATH_CONSTANTS):
        return [f"math.{node.attr} is not allowed"]
    return []


def _constant_number(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _constant_number(node.operand)
        return -inner if inner is not None else None
    return None


def _contains_return(statements: list[ast.stmt]) -> bool:
    for statement in statements:
        if isinstance(statement, ast.Return):
            return True
        if isinstance(statement, ast.If):
            if _contains_return(statement.body) or _contains_return(statement.orelse):
                return True
    return False


def _dedupe(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))
