"""Suite validation, including check definitions and hard guardrails."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from ._json import (
    Data,
    array,
    canonical,
    fields,
    identifier,
    label,
    mapping,
    number,
    read_json,
)
from ._schema import validate_schema

_CHECKS = {
    "exact": ({"expected"}, {"path"}),
    "regex": ({"pattern"}, {"path", "negate"}),
    "numeric": ({"expected", "tolerance"}, {"path"}),
    "schema": ({"schema"}, {"path"}),
    "forbidden_tools": ({"tools"}, set()),
}


def validate_check(value: object, at: str = "check", *, guardrail: bool = False) -> Data:
    check = mapping(value, at)
    kind = check.get("kind")
    if not isinstance(kind, str) or kind not in _CHECKS:
        raise ValueError(f"{at}.kind must be one of {', '.join(_CHECKS)}")
    required, optional = _CHECKS[kind]
    fields(check, at, required | ({"kind", "name"} if guardrail else {"kind"}), optional)
    if guardrail:
        label(check["name"], f"{at}.name")
    path = check.get("path", "")
    if (
        not isinstance(path, str)
        or (path and not path.startswith("/"))
        or re.search(r"~(?![01])", path)
    ):
        raise ValueError(f"{at}.path must be a JSON Pointer")
    if kind == "regex":
        pattern = check["pattern"]
        if not isinstance(pattern, str):
            raise ValueError(f"{at}.pattern must be a string")
        try:
            re.compile(pattern)
        except (re.error, OverflowError) as exc:
            raise ValueError(f"{at}.pattern is invalid: {exc}") from exc
        if not isinstance(check.get("negate", False), bool):
            raise ValueError(f"{at}.negate must be a boolean")
    elif kind == "numeric":
        number(check["expected"], f"{at}.expected")
        number(check["tolerance"], f"{at}.tolerance", nonnegative=True)
    elif kind == "schema":
        validate_schema(check["schema"], f"{at}.schema")
    elif kind == "forbidden_tools":
        for tool in array(check["tools"], f"{at}.tools", nonempty=True):
            label(tool, f"{at}.tools")
    return check


def _guardrails(obj: Data, at: str, inherited: set[str]) -> set[str]:
    names = inherited.copy()
    for i, rule in enumerate(array(obj.get("guardrails", []), f"{at}.guardrails")):
        check = validate_check(rule, f"{at}.guardrails[{i}]", guardrail=True)
        name = check["name"]
        if name in names:
            raise ValueError(f"{at} duplicate guardrail {name!r}")
        names.add(name)
    return names


def _validate(data: Data) -> None:
    fields(data, "suite", {"name", "axes", "cases"}, {"guardrails"})
    label(data["name"], "suite.name")
    axes = mapping(data["axes"], "suite.axes")
    if not axes:
        raise ValueError("suite.axes cannot be empty")
    for axis, weight in axes.items():
        label(axis, "axis")
        if number(weight, f"weight of {axis}") <= 0:
            raise ValueError(f"weight of {axis} must be positive")
    global_names = _guardrails(data, "suite", set())
    seen: set[str] = set()
    for i, raw in enumerate(array(data["cases"], "suite.cases", nonempty=True)):
        at = f"cases[{i}]"
        case = mapping(raw, at)
        fields(case, at, {"id", "category", "checks"}, {"input", "guardrails"})
        case_id = identifier(case["id"], f"{at}.id")
        if case_id in seen:
            raise ValueError(f"duplicate case ID {case_id!r}")
        seen.add(case_id)
        at = f"case {case_id}"
        label(case["category"], f"{at}.category")
        _guardrails(case, at, global_names)
        checks = mapping(case["checks"], f"{at}.checks")
        fields(checks, f"{at}.checks", set(axes))
        for axis, rules in checks.items():
            for j, rule in enumerate(array(rules, f"{at}.{axis}", nonempty=True)):
                validate_check(rule, f"{at}.{axis}[{j}]")


@dataclass(frozen=True, init=False)
class Suite:
    """An immutable, validated snapshot of a suite's JSON content."""

    _content: str

    def __init__(self, data: object) -> None:
        _validate(mapping(data, "suite"))
        object.__setattr__(self, "_content", canonical(data))

    @classmethod
    def load(cls, path: str | Path) -> Suite:
        return cls(read_json(path))

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self._content.encode("utf-8")).hexdigest()

    def to_dict(self) -> Data:
        return mapping(json.loads(self._content), "suite")
