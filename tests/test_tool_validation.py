"""Unit tests for the lightweight tool-argument validator."""

from __future__ import annotations

import pytest

from shapeforge.tool_validation import ToolValidationError, validate_arguments

SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "count": {"type": "integer", "minimum": 1, "maximum": 10},
        "scale": {"type": "number"},
        "enabled": {"type": "boolean"},
        "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "nested": {
            "type": "object",
            "properties": {"value": {"type": "string", "enum": ["a", "b"]}},
            "required": ["value"],
            "additionalProperties": False,
        },
        "material": {"oneOf": [{"type": "string"}, {"type": "object"}]},
    },
    "required": ["name"],
    "additionalProperties": False,
}


def test_valid_arguments_pass():
    validate_arguments(
        SCHEMA,
        {
            "name": "table",
            "count": 3,
            "scale": 1.5,
            "enabled": True,
            "tags": ["wood"],
            "nested": {"value": "a"},
            "material": {"preset": "oak"},
        },
    )


def test_optional_null_is_treated_as_omitted():
    validate_arguments(SCHEMA, {"name": "table", "count": None, "nested": None})


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({}, "missing required property 'name'"),
        ({"name": None}, "expected string"),
        ({"name": "table", "extra": 1}, "unknown properties"),
        ({"name": "table", "count": 0}, "must be >= 1"),
        ({"name": "table", "count": 1.5}, "expected integer"),
        ({"name": 3}, "expected string"),
        ({"name": "table", "tags": []}, "at least 1 items"),
        ({"name": "table", "tags": [1]}, r"tags\[0\]: expected string"),
        ({"name": "table", "nested": {"value": "c"}}, "expected one of"),
        ({"name": "table", "material": 3}, "does not match any allowed schema"),
    ],
)
def test_invalid_arguments_raise(arguments, message):
    with pytest.raises(ToolValidationError, match=message):
        validate_arguments(SCHEMA, arguments)


def test_non_object_arguments_raise():
    with pytest.raises(ToolValidationError, match="JSON object"):
        validate_arguments(SCHEMA, ["not", "an", "object"])  # type: ignore[arg-type]
