"""Paired comparisons, confidence bounds, and promotion policy."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from dataclasses import fields as dataclass_fields
from fractions import Fraction

from ._json import Data, fields, fingerprint, integer, label, mapping, number
from .grader import Run, mean

_DEFAULT_SAMPLES = 2000
_DEFAULT_SEED = 42
_DEFAULT_CONFIDENCE = 0.95


def _validate_sampling(samples: int, seed: int, confidence: float) -> None:
    integer(samples, "samples", minimum=1)
    integer(seed, "seed")
    if not 0 < number(confidence, "confidence") < 1:
        raise ValueError("confidence must lie strictly between 0 and 1")


def _validate_minimum(value: object, at: str) -> None:
    if not 0 <= number(value, at) <= 1:
        raise ValueError(f"{at} must be between 0 and 1")


@dataclass(frozen=True)
class GateConfig:
    min_lift: float = 0.0
    min_ci_lower: float = 0.0
    max_regressions: dict[str, int] = field(default_factory=dict)
    max_cost_usd: float | None = None
    max_p95_latency_ms: float | None = None
    samples: int = _DEFAULT_SAMPLES
    seed: int = _DEFAULT_SEED
    confidence: float = _DEFAULT_CONFIDENCE
    min_score: float | None = None
    min_axis_scores: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_sampling(self.samples, self.seed, self.confidence)
        for key in ("min_lift", "min_ci_lower"):
            if not -1 <= number(getattr(self, key), key) <= 1:
                raise ValueError(f"{key} must be between -1 and 1")
        for key in ("max_cost_usd", "max_p95_latency_ms"):
            value = getattr(self, key)
            if value is not None:
                number(value, key, nonnegative=True)
        for category, cap in mapping(self.max_regressions, "max_regressions").items():
            label(category, "category")
            integer(cap, f"max_regressions.{category}")
        if self.min_score is not None:
            _validate_minimum(self.min_score, "min_score")
        for axis, minimum in mapping(self.min_axis_scores, "min_axis_scores").items():
            label(axis, "axis")
            _validate_minimum(minimum, f"min_axis_scores.{axis}")

    @classmethod
    def from_dict(cls, raw: object) -> GateConfig:
        data = mapping(raw, "config")
        fields(data, "config", set(), {f.name for f in dataclass_fields(cls)})
        return cls(**data)

    def to_dict(self) -> Data:
        # Preserve the IDs and stored content of decisions made before score minimums.
        data = asdict(self)
        if self.min_score is None:
            del data["min_score"]
        if not self.min_axis_scores:
            del data["min_axis_scores"]
        return data


@dataclass(frozen=True)
class Interval:
    lift: float
    lower: float
    upper: float


def _difference(after: float, before: float) -> Fraction:
    return Fraction(str(after)) - Fraction(str(before))


def paired_bootstrap(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    samples: int = _DEFAULT_SAMPLES,
    seed: int = _DEFAULT_SEED,
    confidence: float = _DEFAULT_CONFIDENCE,
) -> Interval:
    """Percentile interval for a mean of paired score differences, sampled with replacement."""
    _validate_sampling(samples, seed, confidence)
    n = len(baseline)
    if not n or n != len(candidate):
        raise ValueError("paired samples must be non-empty and equal in size")
    deltas = [
        _difference(number(after, "candidate score"), number(before, "baseline score"))
        for before, after in zip(baseline, candidate, strict=True)
    ]
    # Keep bootstrap sums in integer units, even on Python versions with different
    # floating-point summation algorithms. Random.random() has a stable seeded stream.
    scale = math.lcm(*(delta.denominator for delta in deltas))
    units = [int(delta * scale) for delta in deltas]
    divisor = scale * n
    lift = sum(units) / divisor
    if min(units) == max(units):
        return Interval(lift, lift, lift)
    draw = random.Random(seed).random
    distribution = sorted(sum(units[int(draw() * n)] for _ in range(n)) for _ in range(samples))
    tail = int(samples * (1 - Fraction(str(confidence))) / 2)
    return Interval(lift, distribution[tail] / divisor, distribution[-1 - tail] / divisor)


@dataclass(frozen=True)
class Decision:
    candidate: Data
    comparisons: list[Data]
    config: GateConfig
    reasons: list[str]

    @property
    def decision_id(self) -> str:
        return fingerprint(
            {
                "candidate": self.candidate["run_id"],
                "baselines": [diff["baseline"]["run_id"] for diff in self.comparisons],
                "config": self.config.to_dict(),
            }
        )

    @property
    def verdict(self) -> str:
        return "BLOCK" if self.reasons else "PROMOTE"

    @property
    def exit_code(self) -> int:
        return 2 if self.reasons else 0

    def to_dict(self) -> Data:
        return {
            "decision_id": self.decision_id,
            "verdict": self.verdict,
            "candidate": self.candidate,
            "comparisons": self.comparisons,
            "config": self.config.to_dict(),
            "reasons": self.reasons,
        }


def _candidate_failures(summary: Data, config: GateConfig) -> list[str]:
    reasons = [
        f"Guardrail {failure['guardrail']} failed on {failure['case_id']}"
        for failure in summary["guardrail_failures"]
    ]
    if config.min_score is not None and summary["score"] < config.min_score:
        reasons.append(f"Candidate score {summary['score']} below {config.min_score}")
    for axis, minimum in sorted(config.min_axis_scores.items()):
        score = summary["axis_scores"][axis]
        if score < minimum:
            reasons.append(f"Axis {axis} score {score} below {minimum}")
    for metric, limit in (
        ("cost_usd", config.max_cost_usd),
        ("p95_latency_ms", config.max_p95_latency_ms),
    ):
        if limit is None:
            continue
        actual = summary[metric]
        if actual is None:
            reasons.append(f"Missing measurements for {metric} (limit {limit})")
        elif actual > limit:
            reasons.append(f"{metric} {actual} exceeds {limit}")
    return reasons


def _compare(candidate: Run, baseline: Run, config: GateConfig) -> tuple[Data, list[str]]:
    if candidate.suite_fingerprint != baseline.suite_fingerprint:
        raise ValueError(f"baseline {baseline.run_id} uses a different suite")
    before = {case.case_id: case for case in baseline.cases}
    after = {case.case_id: case for case in candidate.cases}
    if (
        before.keys() != after.keys()
        or len(before) != len(baseline.cases)
        or len(after) != len(candidate.cases)
    ):
        raise ValueError("paired runs must contain the same unique case IDs")
    keys = sorted(before)
    interval = paired_bootstrap(
        [before[key].score for key in keys],
        [after[key].score for key in keys],
        samples=config.samples,
        seed=config.seed,
        confidence=config.confidence,
    )
    reasons: list[str] = []
    prefix = f"vs {baseline.run_id},"
    if interval.lift < config.min_lift:
        reasons.append(f"{prefix} lift {interval.lift} below {config.min_lift}")
    if interval.lower < config.min_ci_lower:
        reasons.append(f"{prefix} CI lower bound {interval.lower} below {config.min_ci_lower}")

    groups: dict[str, list[float]] = {}
    changes: list[Data] = []
    for key in keys:
        old, new = before[key], after[key]
        if old.category != new.category:
            raise ValueError(f"category mismatch for {key}")
        delta = float(_difference(new.score, old.score))
        groups.setdefault(new.category, []).append(delta)
        if delta:
            changes.append(
                {
                    "case_id": key,
                    "category": new.category,
                    "baseline": old.score,
                    "candidate": new.score,
                    "delta": delta,
                }
            )

    categories: Data = {}
    for category, deltas in sorted(groups.items()):
        count = sum(delta < 0 for delta in deltas)
        cap = config.max_regressions.get(category)
        if cap is not None and count > cap:
            unit = "case" if count == 1 else "cases"
            reasons.append(f"{prefix} {category} regressed on {count} {unit}, limit {cap}")
        categories[category] = {
            "case_count": len(deltas),
            "lift": mean(deltas),
            "regressions": count,
        }

    old_axes = baseline.axis_scores
    return {
        "baseline": baseline.summary(),
        "lift": interval.lift,
        "ci_lower": interval.lower,
        "ci_upper": interval.upper,
        "axis_deltas": {
            axis: float(_difference(value, old_axes[axis]))
            for axis, value in candidate.axis_scores.items()
        },
        "categories": categories,
        "changes": changes,
    }, reasons


def evaluate(
    candidate: Run, baselines: Sequence[Run], config: GateConfig | None = None
) -> Decision:
    """Require the candidate to clear every baseline independently."""
    if not baselines:
        raise ValueError("at least one baseline is required")
    if len({run.run_id for run in baselines}) != len(baselines):
        raise ValueError("duplicate baseline run ID")
    policy = config or GateConfig()
    unknown = policy.max_regressions.keys() - {case.category for case in candidate.cases}
    if unknown:
        raise ValueError(f"unknown regression categories: {sorted(unknown)}")
    summary = candidate.summary()
    unknown_axes = policy.min_axis_scores.keys() - summary["axis_scores"].keys()
    if unknown_axes:
        raise ValueError(f"unknown axes in min_axis_scores: {sorted(unknown_axes)}")
    reasons = _candidate_failures(summary, policy)
    comparisons = []
    for baseline in sorted(baselines, key=lambda run: run.run_id):
        diff, failures = _compare(candidate, baseline, policy)
        comparisons.append(diff)
        reasons.extend(failures)
    return Decision(summary, comparisons, policy, reasons)
