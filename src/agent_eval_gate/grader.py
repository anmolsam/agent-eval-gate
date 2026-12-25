"""Offline grading and per-axis scorecards."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

from ._json import (
    Data,
    array,
    fields,
    fingerprint,
    identifier,
    label,
    mapping,
    number,
    parse_json,
)
from ._schema import json_equal, matches_schema
from .rubric import Suite, validate_check

_MISSING = object()


def _select(value: object, pointer: str) -> object:
    for token in pointer.split("/")[1:]:
        key = token.replace("~1", "/").replace("~0", "~")
        if isinstance(value, dict) and key in value:
            value = value[key]
        elif isinstance(value, list) and re.fullmatch(r"0|[1-9][0-9]*", key):
            if len(key) > len(str(len(value))) or int(key) >= len(value):
                return _MISSING
            value = value[int(key)]
        else:
            return _MISSING
    return value


def _passes(rule: Data, output: object, tool_calls: list[str] | None) -> bool:
    kind = rule["kind"]
    if kind == "forbidden_tools":
        return tool_calls is not None and set(rule["tools"]).isdisjoint(tool_calls)

    value = _select(output, rule.get("path", ""))
    if value is _MISSING:
        return False
    if kind == "exact":
        return json_equal(value, rule["expected"])
    if kind == "regex":
        if not isinstance(value, str):
            return False
        matched = re.search(rule["pattern"], value) is not None
        return matched != bool(rule.get("negate", False))
    if kind == "numeric":
        if isinstance(value, bool) or not isinstance(value, (float, int)):
            return False
        difference = abs(Fraction(str(value)) - Fraction(str(rule["expected"])))
        return difference <= Fraction(str(rule["tolerance"]))
    if kind == "schema":
        return matches_schema(value, rule["schema"])
    raise ValueError(f"unsupported check {kind!r}")


def check(rule: Data, output: object, *, tool_calls: list[str] | None = None) -> bool:
    """Validate and evaluate an individual check against a JSON value."""
    return _passes(validate_check(rule), output, tool_calls)


def read_outputs(path: str | Path) -> Iterator[Data]:
    """Stream one JSON object per non-blank line, retaining source locations for errors."""
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield mapping(parse_json(line), "output row")
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_no}: {exc}") from exc


def _index_outputs(outputs: Iterable[Data]) -> dict[str, Data]:
    rows: dict[str, Data] = {}
    for i, raw in enumerate(outputs, 1):
        at = f"output row {i}"
        row = mapping(raw, at)
        fields(row, at, {"case_id", "output"}, {"tool_calls", "cost_usd", "latency_ms"})
        case_id = identifier(row["case_id"], f"{at}.case_id")
        if case_id in rows:
            raise ValueError(f"duplicate output for {case_id!r}")
        for key in ("cost_usd", "latency_ms"):
            if key in row:
                number(row[key], f"{case_id}.{key}", nonnegative=True)
        if "tool_calls" in row:
            for name in array(row["tool_calls"], f"{case_id}.tool_calls"):
                label(name, f"{case_id}.tool_calls")
        rows[case_id] = row
    return rows


@dataclass(frozen=True)
class CaseScore:
    case_id: str
    category: str
    score: float
    axis_scores: dict[str, float]
    failed_checks: dict[str, list[int]]
    guardrail_failures: list[str]
    cost_usd: float | None
    latency_ms: float | None


def _grade_case(
    case: Data, row: Data, weights: dict[str, Fraction], guards: list[Data]
) -> CaseScore:
    output = row["output"]
    calls = row.get("tool_calls")
    blocked = [
        rule["name"]
        for rule in guards + case.get("guardrails", [])
        if not _passes(rule, output, calls)
    ]
    failures: dict[str, list[int]] = {}
    scores: dict[str, float] = {}
    weighted = Fraction()
    for axis, weight in weights.items():
        rules = case["checks"][axis]
        failed = [i for i, rule in enumerate(rules, 1) if not _passes(rule, output, calls)]
        if failed:
            failures[axis] = failed
        fraction = Fraction(len(rules) - len(failed), len(rules))
        scores[axis] = float(fraction)
        weighted += fraction * weight
    return CaseScore(
        case_id=case["id"],
        category=case["category"],
        score=float(weighted / sum(weights.values())),
        axis_scores=scores,
        failed_checks=failures,
        guardrail_failures=blocked,
        cost_usd=row.get("cost_usd"),
        latency_ms=row.get("latency_ms"),
    )


def mean(values: Iterable[float]) -> float:
    # Decimal representations give the same aggregate across Python sum implementations.
    total = Fraction()
    count = 0
    for value in values:
        total += Fraction(str(value))
        count += 1
    if not count:
        raise ValueError("cannot average an empty sample")
    return float(total / count)


@dataclass(frozen=True)
class Run:
    run_id: str
    suite_fingerprint: str
    outputs_fingerprint: str
    cases: tuple[CaseScore, ...]

    @property
    def score(self) -> float:
        return mean(case.score for case in self.cases)

    @property
    def axis_scores(self) -> dict[str, float]:
        return {
            axis: mean(case.axis_scores[axis] for case in self.cases)
            for axis in self.cases[0].axis_scores
        }

    @property
    def cost_usd(self) -> float | None:
        total = Fraction()
        for case in self.cases:
            if case.cost_usd is None:
                return None
            total += Fraction(str(case.cost_usd))
        return float(total)

    @property
    def p95_latency_ms(self) -> float | None:
        times = sorted(case.latency_ms for case in self.cases if case.latency_ms is not None)
        if len(times) != len(self.cases):
            return None
        return times[(95 * len(times) - 1) // 100]

    @property
    def guardrail_failures(self) -> list[Data]:
        return [
            {"case_id": case.case_id, "guardrail": name}
            for case in self.cases
            for name in case.guardrail_failures
        ]

    def summary(self) -> Data:
        return {
            "run_id": self.run_id,
            "suite_fingerprint": self.suite_fingerprint,
            "outputs_fingerprint": self.outputs_fingerprint,
            "case_count": len(self.cases),
            "score": self.score,
            "axis_scores": self.axis_scores,
            "guardrail_failures": self.guardrail_failures,
            "cost_usd": self.cost_usd,
            "p95_latency_ms": self.p95_latency_ms,
        }

    def to_dict(self) -> Data:
        return {**self.summary(), "cases": [asdict(case) for case in self.cases]}

    @property
    def fingerprint(self) -> str:
        return fingerprint(self.to_dict())


def grade(suite: Suite, outputs: Iterable[Data], run_id: str | None = None) -> Run:
    """Pair outputs by case ID and grade the complete suite in stable ID order."""
    data = suite.to_dict()
    rows = _index_outputs(outputs)
    cases = {case["id"]: case for case in data["cases"]}
    if cases.keys() != rows.keys():
        missing = sorted(cases.keys() - rows.keys())
        extra = sorted(rows.keys() - cases.keys())
        raise ValueError(f"case mismatch: missing {missing}, unexpected {extra}")
    weights = {axis: Fraction(str(weight)) for axis, weight in data["axes"].items()}
    results = tuple(
        _grade_case(cases[key], rows[key], weights, data.get("guardrails", []))
        for key in sorted(cases)
    )
    outputs_id = fingerprint(rows)
    if run_id is None:
        run_id = "run-" + fingerprint([suite.fingerprint, outputs_id])
    return Run(identifier(run_id, "run ID"), suite.fingerprint, outputs_id, results)
