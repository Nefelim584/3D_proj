"""Minimal JSON-Schema validation for tool-call arguments.

The function schemas are intentionally small and use a narrow subset of JSON
Schema. Keeping validation local avoids a runtime dependency while still
rejecting malformed LLM tool calls before they reach Blender.
"""

from __future__ import annotations

from typing import Any


class ToolValidationError(ValueError):
    """Tool arguments do not satisfy the declared function schema."""


def validate_arguments(schema: dict[str, Any], arguments: dict[str, Any]) -> None:
    """Validate ``arguments`` against a function's ``parameters`` schema."""
    if not isinstance(arguments, dict):
        raise ToolValidationError("tool arguments must be a JSON object")
    _validate_value(arguments, schema, path="arguments")


def _validate_value(value: Any, schema: dict[str, Any], *, path: str) -> None:
    if "oneOf" in schema:
        errors: list[str] = []
        for option in schema["oneOf"]:
            try:
                _validate_value(value, option, path=path)
                return
            except ToolValidationError as exc:
                errors.append(str(exc))
        raise ToolValidationError(f"{path}: value does not match any allowed schema ({'; '.join(errors)})")

    if "type" in schema:
        expected = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_matches_type(value, kind) for kind in expected):
            raise ToolValidationError(
                f"{path}: expected {' or '.join(expected)}, got {type(value).__name__}"
            )

    if "enum" in schema and value not in schema["enum"]:
        raise ToolValidationError(f"{path}: expected one of {schema['enum']!r}, got {value!r}")

    if _is_number(value):
        if "minimum" in schema and value < schema["minimum"]:
            raise ToolValidationError(f"{path}: must be >= {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise ToolValidationError(f"{path}: must be <= {schema['maximum']}")

    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            raise ToolValidationError(f"{path}: expected at least {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise ToolValidationError(f"{path}: expected at most {schema['maxItems']} items")
        items = schema.get("items")
        if isinstance(items, dict):
            for index, item in enumerate(value):
                _validate_value(item, items, path=f"{path}[{index}]")

    if isinstance(value, dict):
        properties = schema.get("properties", {})
        required = set(schema.get("required", []))
        for name in required:
            if name not in value:
                raise ToolValidationError(f"{path}: missing required property {name!r}")
        if schema.get("additionalProperties") is False:
            unknown = sorted(set(value) - set(properties))
            if unknown:
                raise ToolValidationError(f"{path}: unknown properties {unknown!r}")
        for key, item in value.items():
            # Tool callers commonly serialize an omitted optional argument as
            # null. Treat that as "not provided" unless the field is required.
            if item is None and key not in required:
                continue
            child_schema = properties.get(key)
            if isinstance(child_schema, dict):
                _validate_value(item, child_schema, path=f"{path}.{key}")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _matches_type(value: Any, kind: str) -> bool:
    if kind == "string":
        return isinstance(value, str)
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return _is_number(value)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "object":
        return isinstance(value, dict)
    if kind == "array":
        return isinstance(value, list)
    if kind == "null":
        return value is None
    return True
