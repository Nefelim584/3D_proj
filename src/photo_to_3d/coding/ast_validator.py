"""Static AST security validator for AI-generated Blender Python scripts."""

import ast
from typing import Optional

BANNED_MODULES = {
    "os",
    "sys",
    "subprocess",
    "shutil",
    "socket",
    "requests",
    "urllib",
    "http",
    "builtins",
    "importlib",
    "posix",
    "nt",
    "pty",
    "commands",
    "pickle",
    "shelve",
}

BANNED_CALLS = {
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "globals",
    "locals",
    "getattr",
    "setattr",
    "delattr",
    "breakpoint",
}

BANNED_ATTRIBUTES = {
    "__subclasses__",
    "__bases__",
    "__mro__",
    "__globals__",
    "__code__",
}


class ASTValidationError(ValueError):
    """Raised when generated code contains dangerous syntax or illegal operations."""
    pass


class CodeSecurityValidator:
    """Inspects Python Abstract Syntax Trees to ensure generated scripts are safe to run."""

    @classmethod
    def validate(cls, code_str: str) -> tuple[bool, list[str]]:
        """Parses and checks code against security whitelists.

        Args:
            code_str: Raw Python source code string.

        Returns:
            tuple[bool, list[str]]: (is_safe, list of detected violations)
        """
        violations: list[str] = []

        try:
            tree = ast.parse(code_str)
        except SyntaxError as exc:
            return False, [f"Syntax error on line {exc.lineno}: {exc.msg}"]

        for node in ast.walk(tree):
            # 1. Check direct imports: import os, import sys
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_pkg = alias.name.split(".")[0]
                    if root_pkg in BANNED_MODULES:
                        violations.append(f"Forbidden module import: '{alias.name}' (line {node.lineno})")

            # 2. Check from imports: from os import system
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root_pkg = node.module.split(".")[0]
                    if root_pkg in BANNED_MODULES:
                        violations.append(f"Forbidden from-import: '{node.module}' (line {node.lineno})")

            # 3. Check function calls: eval(), open(), exec()
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    if node.func.id in BANNED_CALLS:
                        violations.append(f"Forbidden function invocation: '{node.func.id}()' (line {node.lineno})")

            # 4. Check dangerous attribute access: __subclasses__, __globals__
            elif isinstance(node, ast.Attribute):
                if node.attr in BANNED_ATTRIBUTES:
                    violations.append(f"Forbidden attribute access: '{node.attr}' (line {node.lineno})")

        is_safe = len(violations) == 0
        return is_safe, violations
