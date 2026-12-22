"""The stdlib stand-in for orjson (vendor/orjson-compat) covers what its users need.

orjson itself is excluded from the lock because of unpatched advisories; see
vendor/orjson-compat/orjson/__init__.py.
"""

import dataclasses
import datetime as dt
import enum
import importlib.metadata
import json
import uuid

import numpy as np
import orjson
import pytest


def test_real_orjson_is_not_installed():
    with pytest.raises(importlib.metadata.PackageNotFoundError):
        importlib.metadata.version("orjson")
    assert importlib.metadata.version("ascent-orjson-compat") == "1.0.0"


def test_langgraph_imports_with_the_stand_in():
    import langgraph.graph  # noqa: F401
    import langgraph.runtime  # noqa: F401
    import langgraph_sdk  # noqa: F401


def test_langsmith_uses_its_own_stdlib_fallback():
    from langsmith._internal import _orjson

    assert _orjson.dumps is not orjson.dumps
    assert json.loads(_orjson.dumps({"a": [1, 2]})) == {"a": [1, 2]}


def test_dumps_is_compact_utf8_bytes():
    assert orjson.dumps({"a": [1, 2.5, None, True], "é": "ü"}) == '{"a":[1,2.5,null,true],"é":"ü"}'.encode()


def test_dumps_handles_orjson_native_types():
    class Colour(enum.Enum):
        RED = "red"

    @dataclasses.dataclass
    class Point:
        x: int
        y: int

    value = {
        "when": dt.datetime(2026, 1, 2, 3, 4, 5, tzinfo=dt.timezone.utc),
        "day": dt.date(2026, 1, 2),
        "id": uuid.UUID(int=1),
        "colour": Colour.RED,
        "point": Point(1, 2),
        "tuple": (1, 2),
        "nan": float("nan"),
    }
    assert orjson.loads(orjson.dumps(value, option=orjson.OPT_UTC_Z)) == {
        "when": "2026-01-02T03:04:05Z",
        "day": "2026-01-02",
        "id": "00000000-0000-0000-0000-000000000001",
        "colour": "red",
        "point": {"x": 1, "y": 2},
        "tuple": [1, 2],
        "nan": None,
    }


def test_options_used_by_langgraph_sdk():
    option = orjson.OPT_NON_STR_KEYS | orjson.OPT_SERIALIZE_NUMPY
    assert orjson.loads(orjson.dumps({1: np.arange(3)}, option=option)) == {"1": [0, 1, 2]}
    with pytest.raises(orjson.JSONEncodeError):
        orjson.dumps({1: "x"})
    with pytest.raises(TypeError):
        orjson.dumps(object())


def test_default_hook():
    assert orjson.dumps({1, 2} - {2}, default=list) == b"[1]"


def test_loads_accepts_bytes_like_and_rejects_invalid_json():
    for raw in (b'{"a":1}', bytearray(b'{"a":1}'), memoryview(b'{"a":1}'), '{"a":1}'):
        assert orjson.loads(raw) == {"a": 1}
    for bad in (b"{", b"NaN", b"\xff"):
        with pytest.raises(orjson.JSONDecodeError):
            orjson.loads(bad)
    assert issubclass(orjson.JSONDecodeError, ValueError)
