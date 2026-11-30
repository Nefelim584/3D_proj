"""Unit tests for the capability-safe SDF subset."""

from __future__ import annotations

import pytest

from shapeforge.sdf_examples import get_all_examples
from shapeforge.sdf_safety import (
    SDFSecurityError,
    compile_sdf_code,
    evaluate_sdf,
    validate_sdf_code,
)


def test_valid_function_and_assignment_compile() -> None:
    function_code = (
        "def sdf(x, y, z):\n"
        "    d = x * x + y * y + z * z\n"
        "    return sqrt(d) - 1.0\n"
    )
    assert validate_sdf_code(function_code).valid is True
    function = compile_sdf_code(function_code)
    assert function(0.0, 0.0, 0.0) == pytest.approx(-1.0)
    assert function(2.0, 0.0, 0.0) == pytest.approx(1.0)

    assignment_code = (
        "from shapeforge.sdf import sphere, translate, union\n"
        "sdf = union(sphere(1.0), translate(sphere(0.5), 1.2, 0, 0))\n"
    )
    assert validate_sdf_code(assignment_code).valid is True
    assignment = compile_sdf_code(assignment_code)
    assert assignment(0.0, 0.0, 0.0) < 0

    math_code = "import math\nsdf = sphere(1.0 + 0.0 * math.pi)\n"
    assert validate_sdf_code(math_code).valid is True
    assert evaluate_sdf(compile_sdf_code(math_code), [(0.0, 0.0, 0.0)])["(0.0, 0.0, 0.0)"] == -1.0


def test_all_examples_validate() -> None:
    for name, code in get_all_examples().items():
        validation = validate_sdf_code(code)
        assert validation.valid is True, f"{name}: {validation.error}"
        compile_sdf_code(code)


@pytest.mark.parametrize(
    "code",
    [
        "import os\ndef sdf(x, y, z):\n    return 0.0\n",
        "from pathlib import Path\nsdf = sphere(1.0)\n",
        "def sdf(x, y, z):\n    return (1).__class__\n",
        "def sdf(x, y, z):\n    return math.__dict__\n",
        "def sdf(x, y, z):\n    for i in range(3):\n        pass\n    return 0.0\n",
        "def sdf(x, y, z):\n    return [x for x in (1, 2)]\n",
        "sdf = lambda x, y, z: 0.0\n",
        "def sdf(x, y, z):\n    return open('/etc/passwd')\n",
        "def sdf(x, y, z):\n    return x[0]\n",
        "def sdf(x, y):\n    return 0.0\n",
        "sdf = 3\n",
        "def sdf(x, y, z):\n    return x ** 1000\n",
        "def sdf(x, y, z):\n    return pow(x, 1000)\n",
        "def sdf(x, y, z):\n    return b'bytes'\n",
        "def sdf(x, y, z):\n    return eval('1+1')\n",
    ],
)
def test_unsafe_sources_are_rejected(code: str) -> None:
    validation = validate_sdf_code(code)
    if code == "sdf = 3\n":
        assert validation.valid is True
        with pytest.raises(SDFSecurityError, match="not callable"):
            compile_sdf_code(code)
        return
    assert validation.valid is False
    assert validation.error


def test_empty_and_oversized_sources_are_rejected() -> None:
    assert validate_sdf_code("").valid is False
    assert validate_sdf_code("def sdf(x, y, z):\n    return 0.0\n" + "#" * 30_000).valid is False


def test_validation_result_serializes() -> None:
    result = validate_sdf_code("sdf = sphere(1.0)")
    payload = result.to_dict()
    assert payload == {"valid": True, "error": None, "details": [], "warnings": []}
