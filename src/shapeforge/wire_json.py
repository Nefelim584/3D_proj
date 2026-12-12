"""Bounded JSON objects at untrusted wire and file boundaries (stdlib only)."""

from __future__ import annotations

import json
import math
import os
import re
import stat
from pathlib import Path
from typing import Any

_MAX_DEPTH = 32
_TOKENS = re.compile(r'\\[\s\S]|["{}\[\]]')
_SURROGATE = re.compile(r"[\ud800-\udfff]")


def _check_depth(text: str) -> None:
    depth = 0
    quoted = False
    for token in _TOKENS.finditer(text):
        char = token[0]
        if char == '"':
            quoted = not quoted
        elif not quoted and char in ("[", "{"):
            depth += 1
            if depth > _MAX_DEPTH:
                raise ValueError(f"JSON nesting exceeds {_MAX_DEPTH} levels")
        elif not quoted and char in ("]", "}"):
            depth -= 1
            if depth < 0:
                raise ValueError("invalid JSON nesting")


def _unique_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("JSON object contains duplicate keys")
    return obj


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON numbers must be finite")
    return number


def _bounded_int(value: str) -> int:
    if len(value) - value.startswith("-") > 32:
        raise ValueError("JSON integer exceeds 32 digits")
    return int(value)


def _check_unicode(value: object) -> None:
    if isinstance(value, str):
        if _SURROGATE.search(value):
            raise ValueError("JSON contains an unpaired Unicode surrogate")
    elif isinstance(value, dict):
        for key, item in value.items():
            _check_unicode(key)
            _check_unicode(item)
    elif isinstance(value, list):
        for item in value:
            _check_unicode(item)


def decode_json_object(data: str | bytes, *, max_bytes: int) -> dict[str, Any]:
    """Check size and depth before parsing; reject ambiguous objects and non-finite numbers."""
    if len(data) > max_bytes:
        raise ValueError(f"JSON exceeds {max_bytes} bytes")
    try:
        if isinstance(data, bytes):
            text = data.decode("utf-8")
        else:
            text = data
            if not text.isascii() and len(text.encode("utf-8")) > max_bytes:
                raise ValueError(f"JSON exceeds {max_bytes} bytes")
    except UnicodeError:
        raise ValueError("JSON must be UTF-8") from None
    _check_depth(text)
    try:
        payload = json.loads(text, object_pairs_hook=_unique_object, parse_float=_finite_float,
                             parse_constant=_finite_float, parse_int=_bounded_int)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}") from None
    if not isinstance(payload, dict):
        raise ValueError("JSON must contain an object")
    if "\\u" in text:
        _check_unicode(payload)
    return payload


def read_json_object(path: Path, *, max_bytes: int) -> dict[str, Any]:
    """Read only a bounded regular file; do not wait on pipes or special files."""
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("JSON input must be a regular file")
        if info.st_size > max_bytes:
            raise ValueError(f"JSON exceeds {max_bytes} bytes")
        return decode_json_object(stream.read(max_bytes + 1), max_bytes=max_bytes)
