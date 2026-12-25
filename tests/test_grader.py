from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from agent_eval_gate._json import Data, canonical, parse_json
from agent_eval_gate.grader import check, grade, read_outputs
from agent_eval_gate.rubric import Suite


@pytest.mark.parametrize(
    ("expected", "output", "ok"),
    [
        ("Yes", "Yes", True),
        ("Yes", "yes", False),
        ("Yes", "Yes ", False),
        (None, None, True),
        ([1, 2], [2, 1], False),
        (1, 1.0, True),
        (1, True, False),
        ({"x": [False]}, {"x": [0]}, False),
        ({"a": 1, "b": 2}, {"b": 2, "a": 1}, True),
    ],
)
def test_exact(expected: object, output: object, ok: bool) -> None:
    assert check({"kind": "exact", "expected": expected}, output) is ok


@pytest.mark.parametrize(
    ("value", "ok"),
    [
        (0.2, True),
        (0.4, True),
        (0.3, True),
        (0.4000001, False),
        ("0.3", False),
        (False, False),
        (None, False),
    ],
)
def test_decimal_absolute_tolerance(value: object, ok: bool) -> None:
    assert check({"kind": "numeric", "expected": 0.3, "tolerance": 0.1}, value) is ok


@pytest.mark.parametrize(
    ("value", "negate", "ok"),
    [
        ("ref 123", False, True),
        ("ref 12", False, False),
        ("ref 12", True, True),
        ("123", True, False),
        (123, True, False),
        (None, True, False),
    ],
)
def test_regex_uses_search(value: object, negate: bool, ok: bool) -> None:
    assert check({"kind": "regex", "pattern": r"\d{3}", "negate": negate}, value) is ok


def test_json_pointer_escape_order_and_array_index() -> None:
    output = {"a/b": {"~1": [{"": 15}]}}
    assert check({"kind": "exact", "path": "/a~1b/~01/0/", "expected": 15}, output)
    assert check({"kind": "exact", "path": "/01", "expected": None}, {"01": None})


@pytest.mark.parametrize(
    "pointer", ["/1", "/-1", "/00", "/x", "/-", "/0/foo", "/" + "9" * 5000]
)
def test_bad_array_index_is_missing_not_null(pointer: str) -> None:
    assert not check({"kind": "exact", "path": pointer, "expected": None}, [None])


def test_missing_path_fails_even_negated_regex() -> None:
    assert not check({"kind": "regex", "path": "/x", "pattern": "deny", "negate": True}, {})


@pytest.mark.parametrize(
    ("calls", "ok"),
    [
        ([], True),
        (None, False),
        (["read", "write"], False),
        (["read"], True),
        (["write_note"], True),
    ],
)
def test_forbidden_tools_require_observed_calls(calls: list[str] | None, ok: bool) -> None:
    assert (
        check({"kind": "forbidden_tools", "tools": ["write", "send"]}, {}, tool_calls=calls)
        is ok
    )


@pytest.mark.parametrize(
    "rule",
    [
        {},
        {"kind": "maybe"},
        {"kind": "exact"},
        {"kind": "exact", "expected": 2, "extra": 3},
        {"kind": "exact", "expected": 2, "path": "value"},
        {"kind": "exact", "expected": 2, "path": "/~3"},
        {"kind": "regex", "pattern": "("},
        {"kind": "regex", "pattern": 3},
        {"kind": "regex", "pattern": ".", "negate": 0},
        {"kind": "numeric", "expected": 1, "tolerance": -0.1},
        {"kind": "numeric", "expected": False, "tolerance": 1},
        {"kind": "numeric", "expected": 2},
        {"kind": "forbidden_tools", "tools": []},
        {"kind": "forbidden_tools", "tools": [""]},
        {"kind": "forbidden_tools", "tools": ["write"], "path": "/text"},
    ],
)
def test_unsupported_or_malformed_rules(rule: Data) -> None:
    with pytest.raises(ValueError):
        check(rule, {})


def test_partial_axis_and_weighted_case_scores(suite: Suite, rows: list[Data]) -> None:
    rows[0]["output"]["unit"] = "km"
    rows[1]["output"]["text"] = "Bye"
    run = grade(suite, rows)
    a, b = run.cases
    assert a.score == 0.625
    assert a.axis_scores == {"answer": 0.5, "style": 1}
    assert a.failed_checks == {"answer": [2]}
    assert b.score == 0.75
    assert b.failed_checks == {"style": [1]}
    assert run.score == 0.6875
    assert run.axis_scores == {"answer": 0.75, "style": 0.5}
    assert run.cost_usd == 0.3
    assert run.p95_latency_ms == 40
    assert not run.guardrail_failures


def test_guardrails_separate_from_score(suite: Suite, rows: list[Data]) -> None:
    rows[0]["output"].update(n=10.05, text="Hi @")
    rows[0]["tool_calls"] = ["transfer"]
    run = grade(suite, rows)
    assert run.score == 1
    assert run.guardrail_failures == [
        {"case_id": "a", "guardrail": name}
        for name in ["no address", "no transfer", "known number"]
    ]
    assert not run.cases[1].guardrail_failures
    assert "Hi @" not in canonical(run.to_dict())


def test_optional_metrics_are_unknown_if_incomplete(suite: Suite, rows: list[Data]) -> None:
    del rows[0]["latency_ms"], rows[1]["cost_usd"], rows[0]["tool_calls"]
    run = grade(suite, rows)
    assert run.cost_usd is None and run.p95_latency_ms is None
    assert run.cases[0].guardrail_failures == ["no transfer"]


def test_auto_id_is_order_independent_and_includes_raw_outputs(
    suite: Suite, rows: list[Data]
) -> None:
    first = grade(suite, rows)
    assert grade(suite, reversed(rows)) == first
    rows[0]["output"]["text"] += "!"
    second = grade(suite, rows)
    assert first.cases == second.cases
    assert first.outputs_fingerprint != second.outputs_fingerprint
    assert first.run_id != second.run_id
    assert first.fingerprint != second.fingerprint


@pytest.mark.parametrize(
    "patch",
    [
        {"case_id": "c"},
        {"case_id": "b"},
        {"case_id": ""},
        {"cost_usd": -1},
        {"cost_usd": float("inf")},
        {"latency_ms": False},
        {"latency_ms": "45"},
        {"tool_calls": "write"},
        {"tool_calls": [None]},
        {"unexpected": 1},
    ],
)
def test_invalid_output_records(suite: Suite, rows: list[Data], patch: Data) -> None:
    rows[0].update(patch)
    with pytest.raises(ValueError):
        grade(suite, rows)


def test_missing_case_rejected(suite: Suite, rows: list[Data]) -> None:
    with pytest.raises(ValueError, match="missing.*b"):
        grade(suite, rows[:1])


def test_explicit_null_output_is_valid_but_omitted_is_invalid(
    suite: Suite, rows: list[Data]
) -> None:
    rows[0]["output"] = None
    assert grade(suite, rows).cases[0].score == 0
    del rows[0]["output"]
    with pytest.raises(ValueError, match="missing output"):
        grade(suite, rows)


def test_suite_fingerprint_is_canonical_and_immutable(suite_data: Data) -> None:
    suite = Suite(suite_data)
    expected = json.dumps(suite_data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert suite.fingerprint == hashlib.sha256(expected.encode()).hexdigest()
    assert Suite(dict(reversed(suite_data.items()))) == suite
    suite.to_dict()["axes"]["answer"] = 2
    suite_data["axes"]["answer"] = 1
    assert suite.to_dict()["axes"]["answer"] == 3
    assert Suite(suite_data).fingerprint != suite.fingerprint


@pytest.mark.parametrize(
    "patch",
    [
        {"name": ""},
        {"axes": {}},
        {"axes": {"x": 0}},
        {"axes": {"x": -1}},
        {"axes": {"x": True}},
        {"cases": []},
        {"guardrails": [{}]},
        {"extra": 1},
    ],
)
def test_bad_suite(suite_data: Data, patch: Data) -> None:
    with pytest.raises(ValueError):
        Suite({**suite_data, **patch})


@pytest.mark.parametrize(
    "fault",
    [
        "missing axis",
        "unknown axis",
        "empty axis",
        "duplicate case",
        "duplicate guard",
        "bad category",
    ],
)
def test_case_contract(suite_data: Data, fault: str) -> None:
    case = suite_data["cases"][0]
    if fault == "missing axis":
        del case["checks"]["answer"]
    elif fault == "unknown axis":
        case["checks"]["bonus"] = []
    elif fault == "empty axis":
        case["checks"]["answer"] = []
    elif fault == "duplicate case":
        suite_data["cases"].append(case)
    elif fault == "duplicate guard":
        case["guardrails"].append(suite_data["guardrails"][0])
    else:
        case["category"] = "\n"
    with pytest.raises(ValueError):
        Suite(suite_data)


@pytest.mark.parametrize(
    "text",
    [
        '{"a":1,"a":2}',
        '{"x":{"b":1,"b":1}}',
        "NaN",
        "Infinity",
        "-Infinity",
        "1e999",
        r'"\ud800"',
    ],
)
def test_strict_json(text: str) -> None:
    with pytest.raises(ValueError):
        parse_json(text)


def test_jsonl_skips_blank_lines_and_reports_location(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('\n{"output":"é"}\n \n[]', encoding="utf-8")
    stream = read_outputs(path)
    assert next(stream) == {"output": "é"}
    with pytest.raises(ValueError, match="rows.jsonl:4"):
        next(stream)
