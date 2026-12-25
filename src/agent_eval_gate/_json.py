"""Shared strict JSON boundaries and stable content identities."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

Data = dict[str, Any]


def canonical(value: object) -> str:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )


def fingerprint(value: object) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def _object(pairs: list[tuple[str, Any]]) -> Data:
    result: Data = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _finite(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("expected a finite JSON number")
    return value


def parse_json(text: str) -> Any:
    value = json.loads(
        text, object_pairs_hook=_object, parse_constant=_finite, parse_float=_finite
    )
    # Reject unpaired surrogates before they reach stdout or the ledger.
    canonical(value).encode("utf-8")
    return value


def read_json(path: str | Path) -> Any:
    try:
        return parse_json(Path(path).read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def mapping(value: object, at: str) -> Data:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{at} must be an object with string keys")
    return value


def fields(obj: Data, at: str, required: set[str], optional: set[str] | None = None) -> None:
    missing = required - obj.keys()
    extra = obj.keys() - required - (optional or set())
    if missing:
        raise ValueError(f"{at} missing {', '.join(sorted(missing))}")
    if extra:
        raise ValueError(f"{at} unknown field(s): {', '.join(sorted(extra))}")


def array(value: object, at: str, *, nonempty: bool = False) -> list[Any]:
    if not isinstance(value, list) or (nonempty and not value):
        raise ValueError(f"{at} must be {'a non-empty' if nonempty else 'an'} array")
    return value


def label(value: object, at: str) -> str:
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ValueError(f"{at} must be a non-empty printable string")
    return value


def identifier(value: object, at: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}", value
    ):
        raise ValueError(f"{at} must match [A-Za-z0-9][A-Za-z0-9._:/-]{{0,127}}")
    return value


def number(value: object, at: str, *, nonnegative: bool = False) -> int | float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or (isinstance(value, float) and not math.isfinite(value))
        or (nonnegative and value < 0)
    ):
        raise ValueError(
            f"{at} must be a finite {'non-negative ' if nonnegative else ''}number"
        )
    return value


def integer(value: object, at: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{at} must be an integer >= {minimum}")
    return value
