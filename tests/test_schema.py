from __future__ import annotations

import pytest

from agent_eval_gate._json import Data
from agent_eval_gate.grader import check


def matches(schema: Data, value: object) -> bool:
    return check({"kind": "schema", "schema": schema}, value)


@pytest.mark.parametrize(
    ("name", "positive", "negative"),
    [
        ("boolean", True, 1),
        ("integer", 1, True),
        ("integer", 3.0, 3.1),
        ("number", 1.25, False),
        ("number", -1, "1"),
        ("null", None, ""),
        ("string", "", []),
        ("object", {}, []),
        ("array", [], {}),
    ],
)
def test_schema_types(name: str, positive: object, negative: object) -> None:
    assert matches({"type": name}, positive)
    assert not matches({"type": name}, negative)


@pytest.mark.parametrize(
    ("schema", "positive", "negative"),
    [
        ({"required": ["key"]}, {"key": None}, {"other": 1}),
        ({"properties": {"x": {"type": "number"}}}, {}, {"x": None}),
        ({"properties": {"x": {}}, "additionalProperties": False}, {"x": False}, {"y": 1}),
        ({"additionalProperties": {"type": "integer"}}, {"y": 1}, {"x": "1"}),
        ({"enum": [True, None]}, None, 1),
        ({"enum": [{"items": [True]}]}, {"items": [True]}, {"items": [1]}),
        ({"minimum": -2}, -2, -2.1),
        ({"maximum": 10}, 10, 10.001),
        ({"minLength": 2}, "ok", "x"),
        ({"maxLength": 1}, "é", "aa"),
        ({"items": {"type": "string"}}, [], ["ok", 2]),
        ({"type": "array", "items": {"enum": ["a", "b"]}}, ["b", "a"], ["c"]),
    ],
)
def test_keywords(schema: Data, positive: object, negative: object) -> None:
    assert matches(schema, positive)
    assert not matches(schema, negative)


def test_nested_schema() -> None:
    schema = {
        "type": "object",
        "required": ["choices"],
        "properties": {
            "choices": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["name", "score"],
                    "properties": {
                        "name": {"type": "string", "minLength": 1},
                        "score": {"type": "number", "minimum": 0, "maximum": 1},
                    },
                    "additionalProperties": False,
                },
            }
        },
    }
    assert matches(schema, {"choices": [{"name": "a", "score": 0.5}], "other": "ok"})
    assert not matches(schema, {"choices": [{"name": "a", "score": 0.5}, {"score": 0.2}]})
    assert not matches(schema, {"choices": [{"name": "b", "score": 0.5, "extra": True}]})


def test_keywords_only_apply_to_their_instance_type() -> None:
    assert matches({"maxLength": 0, "minimum": 42, "items": {"type": "string"}}, False)
    assert matches({"required": ["x"], "additionalProperties": False}, None)
    assert matches({}, {"free": 3})


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "int"},
        {"type": ["string", "null"]},
        {"pattern": ".*"},
        {"properties": {"unused": {"unsupported": 1}}},
        {"properties": []},
        {"items": [{}]},
        {"items": {"type": "object", "required": "missing"}},
        {"additionalProperties": "false"},
        {"enum": []},
        {"enum": "x"},
        {"minimum": True},
        {"maximum": "10"},
        {"minimum": 1, "maximum": 0},
        {"minLength": -1},
        {"maxLength": 1.1},
        {"minLength": 3, "maxLength": 1},
        {"required": ["ok", False]},
        {"required": ["a", "a"]},
    ],
)
def test_malformed_schema_fails_before_matching(schema: Data) -> None:
    with pytest.raises(ValueError):
        matches(schema, {})
