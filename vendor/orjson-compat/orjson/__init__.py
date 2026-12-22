"""Pure-Python stand-in for ``orjson``, built on the standard library ``json``.

Why this exists: every orjson release up to and including 3.13.0 carries open
advisories (GHSA-x24x-6cph-g679, GHSA-gxwc-9pfr-x84p, GHSA-8w9h-qcf8-jg86,
GHSA-xx49-6mph-j9xm) with no patched release, and the repository may not carry
open security alerts. Nothing in ``src/`` uses orjson; it arrives only through
langgraph-sdk (imported unconditionally by ``langgraph.runtime``) and langsmith.
``pyproject.toml`` overrides the real orjson out of the lock and installs this
module under the same import name instead.

Only the API those libraries use is provided: ``dumps``, ``loads``,
``JSONDecodeError``, ``JSONEncodeError`` and the ``OPT_*`` flags. ``Fragment``
is deliberately absent, so langsmith's ``from orjson import (..., Fragment)``
fails and langsmith takes its own built-in stdlib fallback, which it ships for
PyPy.

Remove this package, and the override in ``pyproject.toml``, once orjson
publishes a release that fixes the advisories above.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import enum
import json
import math
import uuid
from json import JSONDecodeError
from typing import Any, Callable, Optional

__version__ = "1.0.0"

__all__ = [
    "JSONDecodeError",
    "JSONEncodeError",
    "dumps",
    "loads",
    "OPT_APPEND_NEWLINE",
    "OPT_INDENT_2",
    "OPT_NAIVE_UTC",
    "OPT_NON_STR_KEYS",
    "OPT_OMIT_MICROSECONDS",
    "OPT_PASSTHROUGH_DATACLASS",
    "OPT_PASSTHROUGH_DATETIME",
    "OPT_PASSTHROUGH_SUBCLASS",
    "OPT_SERIALIZE_DATACLASS",
    "OPT_SERIALIZE_NUMPY",
    "OPT_SERIALIZE_UUID",
    "OPT_SORT_KEYS",
    "OPT_STRICT_INTEGER",
    "OPT_UTC_Z",
]

# Same values as orjson, so options built by callers mean the same thing.
OPT_INDENT_2 = 1
OPT_NAIVE_UTC = 1 << 1
OPT_NON_STR_KEYS = 1 << 2
OPT_OMIT_MICROSECONDS = 1 << 3
OPT_SERIALIZE_NUMPY = 1 << 4
OPT_SORT_KEYS = 1 << 5
OPT_STRICT_INTEGER = 1 << 6
OPT_UTC_Z = 1 << 7
OPT_PASSTHROUGH_SUBCLASS = 1 << 8
OPT_PASSTHROUGH_DATETIME = 1 << 9
OPT_APPEND_NEWLINE = 1 << 10
OPT_PASSTHROUGH_DATACLASS = 1 << 11
# Default behaviour in orjson 3; kept as no-op flags for compatibility.
OPT_SERIALIZE_DATACLASS = 0
OPT_SERIALIZE_UUID = 0

_MAX_DEFAULT_DEPTH = 254
_STRICT_INT_MAX = 2**53 - 1


class JSONEncodeError(TypeError):
    """Raised when an object cannot be serialized (a ``TypeError``, as in orjson)."""


def _format_datetime(value: _dt.datetime, opt: int) -> str:
    if opt & OPT_OMIT_MICROSECONDS:
        value = value.replace(microsecond=0)
    if value.tzinfo is None and opt & OPT_NAIVE_UTC:
        value = value.replace(tzinfo=_dt.timezone.utc)
    text = value.isoformat()
    if opt & OPT_UTC_Z and text.endswith("+00:00"):
        text = text[:-6] + "Z"
    return text


def _format_time(value: _dt.time, opt: int) -> str:
    if value.tzinfo is not None:
        raise JSONEncodeError("datetime.time must not have tzinfo set")
    if opt & OPT_OMIT_MICROSECONDS:
        value = value.replace(microsecond=0)
    return value.isoformat()


def _is_numpy(value: Any) -> bool:
    return type(value).__module__ == "numpy" and hasattr(value, "tolist")


def _key(key: Any, opt: int) -> str:
    if type(key) is str:
        return key
    if not opt & OPT_NON_STR_KEYS:
        if isinstance(key, str) and not opt & OPT_PASSTHROUGH_SUBCLASS:
            return str(key)
        raise JSONEncodeError("Dict key must be str")
    if isinstance(key, enum.Enum):
        return _key(key.value, opt)
    if key is None:
        return "null"
    if isinstance(key, bool):
        return "true" if key else "false"
    if isinstance(key, str):
        return str(key)
    if isinstance(key, int):
        return str(int(key))
    if isinstance(key, float):
        return repr(float(key))
    if isinstance(key, _dt.datetime):
        return _format_datetime(key, opt)
    if isinstance(key, _dt.date):
        return key.isoformat()
    if isinstance(key, _dt.time):
        return _format_time(key, opt)
    if isinstance(key, uuid.UUID):
        return str(key)
    raise JSONEncodeError(f"Dict key must be a type serializable with OPT_NON_STR_KEYS, not {type(key).__name__}")


def _walk(value: Any, opt: int, default: Optional[Callable[[Any], Any]], depth: int) -> Any:
    kind = type(value)
    if value is None or kind is bool or kind is str:
        return value
    if kind is int:
        if opt & OPT_STRICT_INTEGER and abs(value) > _STRICT_INT_MAX:
            raise JSONEncodeError("Integer exceeds 53-bit range")
        if not -(2**63) <= value < 2**64:
            raise JSONEncodeError("Integer exceeds 64-bit range")
        return value
    if kind is float:
        return value if math.isfinite(value) else None
    if kind is dict:
        return {_key(k, opt): _walk(v, opt, default, depth) for k, v in value.items()}
    if kind is list or kind is tuple:
        return [_walk(v, opt, default, depth) for v in value]
    if isinstance(value, enum.Enum):
        return _walk(value.value, opt, default, depth)

    passthrough_subclass = opt & OPT_PASSTHROUGH_SUBCLASS
    if not passthrough_subclass:
        if isinstance(value, str):
            return str(value)
        if isinstance(value, bool):
            return bool(value)
        if isinstance(value, int):
            return _walk(int(value), opt, default, depth)
        if isinstance(value, float):
            return _walk(float(value), opt, default, depth)
        if isinstance(value, dict):
            return _walk(dict(value), opt, default, depth)
        if isinstance(value, (list, tuple)):
            return _walk(list(value), opt, default, depth)

    if not opt & OPT_PASSTHROUGH_DATETIME:
        if isinstance(value, _dt.datetime):
            return _format_datetime(value, opt)
        if isinstance(value, _dt.date):
            return value.isoformat()
        if isinstance(value, _dt.time):
            return _format_time(value, opt)
    if isinstance(value, uuid.UUID):
        return str(value)
    if not opt & OPT_PASSTHROUGH_DATACLASS and dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
        return _walk(fields, opt, default, depth)
    if opt & OPT_SERIALIZE_NUMPY and _is_numpy(value):
        return _walk(value.tolist(), opt, default, depth)

    if default is not None:
        if depth >= _MAX_DEFAULT_DEPTH:
            raise JSONEncodeError("default serializer exceeds recursion limit")
        try:
            replacement = default(value)
        except Exception as exc:
            raise JSONEncodeError(f"Type is not JSON serializable: {kind.__name__}") from exc
        return _walk(replacement, opt, default, depth + 1)
    raise JSONEncodeError(f"Type is not JSON serializable: {kind.__name__}")


def dumps(
    obj: Any,
    /,
    default: Optional[Callable[[Any], Any]] = None,
    option: Optional[int] = None,
) -> bytes:
    """Serialize ``obj`` to UTF-8 JSON ``bytes``, as ``orjson.dumps`` does."""
    opt = option or 0
    try:
        prepared = _walk(obj, opt, default, 0)
    except RecursionError as exc:
        raise JSONEncodeError("Recursion limit reached") from exc
    text = json.dumps(
        prepared,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=bool(opt & OPT_SORT_KEYS),
        indent=2 if opt & OPT_INDENT_2 else None,
        separators=(",", ": ") if opt & OPT_INDENT_2 else (",", ":"),
    )
    if opt & OPT_APPEND_NEWLINE:
        text += "\n"
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise JSONEncodeError("str is not valid UTF-8: surrogates not allowed") from exc


def _reject_constant(name: str) -> Any:
    raise JSONDecodeError(f"{name} is not valid JSON", name, 0)


def loads(obj: bytes | bytearray | memoryview | str, /) -> Any:
    """Deserialize JSON from ``bytes``, ``bytearray``, ``memoryview`` or ``str``."""
    if isinstance(obj, memoryview):
        obj = obj.tobytes()
    if isinstance(obj, (bytes, bytearray)):
        try:
            obj = bytes(obj).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JSONDecodeError(f"str is not valid UTF-8: {exc}", "", 0) from exc
    elif not isinstance(obj, str):
        raise JSONDecodeError(f"Input must be bytes, bytearray, memoryview, or str, not {type(obj).__name__}", "", 0)
    return json.loads(obj, parse_constant=_reject_constant)
