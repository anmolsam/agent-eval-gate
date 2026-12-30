from __future__ import annotations

import random
from dataclasses import replace

import pytest

from agent_eval_gate._json import Data
from agent_eval_gate.gate import GateConfig, Interval, evaluate, paired_bootstrap
from agent_eval_gate.grader import CaseScore, Run, grade
from agent_eval_gate.report import markdown
from agent_eval_gate.rubric import Suite


def scored(name: str, *scores: float, category: str = "general") -> Run:
    return Run(
        name,
        "same-suite",
        "output-" + name,
        tuple(
            CaseScore(f"c{i:02d}", category, score, {"quality": score}, {}, [], 0.01, i + 1)
            for i, score in enumerate(scores)
        ),
    )


def test_bootstrap_reproducible_golden_values() -> None:
    before = [0.0, 0.25, 0.5, 1.0]
    after = [1.0, 1.0, 0.5, 0.5]
    state = random.getstate()
    for _ in range(3):
        assert paired_bootstrap(
            before, after, seed=17, samples=101, confidence=0.9
        ) == Interval(0.3125, -0.125, 0.875)
    assert paired_bootstrap(before, after, seed=18, samples=101, confidence=0.9) == Interval(
        0.3125, -0.1875, 0.6875
    )
    assert random.getstate() == state


@pytest.mark.parametrize(
    ("base", "trial", "delta"),
    [
        ([0.1], [0.2], 0.1),
        ([0.2, 0.8, 0.6], [0.3, 0.9, 0.7], 0.1),
        ([0.2, 0.4], [0.1, 0.3], -0.1),
        ([0, 1, 0, 1], [0, 1, 0, 1], 0),
    ],
)
def test_paired_constant_effect_has_zero_width(
    base: list[float], trial: list[float], delta: float
) -> None:
    assert paired_bootstrap(base, trial) == Interval(delta, delta, delta)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ([], []),
        ([0.0], []),
        ([0.5], [1.0, 0.0]),
        ([float("nan")], [1.0]),
        ([1], [float("inf")]),
    ],
)
def test_bad_bootstrap_samples(before: list[float], after: list[float]) -> None:
    with pytest.raises(ValueError):
        paired_bootstrap(before, after)


@pytest.mark.parametrize(
    "invalid",
    [
        {"min_lift": 2},
        {"min_ci_lower": -2},
        {"min_lift": False},
        {"min_lift": float("nan")},
        {"min_score": -0.01},
        {"min_score": 1.01},
        {"min_score": True},
        {"min_score": "0.9"},
        {"min_score": float("nan")},
        {"min_axis_scores": []},
        {"min_axis_scores": {" ": 0.8}},
        {"min_axis_scores": {"quality": -0.1}},
        {"min_axis_scores": {"quality": 1.1}},
        {"min_axis_scores": {"quality": False}},
        {"min_axis_scores": {"quality": None}},
        {"min_axis_scores": {"quality": float("inf")}},
        {"max_regressions": []},
        {"max_regressions": {"general": -1}},
        {"max_regressions": {"general": 1.5}},
        {"max_regressions": {"general": True}},
        {"max_p95_latency_ms": "100"},
        {"max_cost_usd": -0.01},
        {"samples": 0},
        {"samples": 3.14},
        {"confidence": 0},
        {"confidence": 1},
        {"confidence": True},
        {"seed": False},
        {"seed": -1},
        {"min_lfit": 0.1},
    ],
)
def test_invalid_config_fails_closed(invalid: Data) -> None:
    with pytest.raises(ValueError):
        GateConfig.from_dict(invalid)


def test_gate_boundaries_are_inclusive() -> None:
    config = GateConfig(
        min_lift=0.1,
        min_ci_lower=0.1,
        max_regressions={"general": 0},
        max_cost_usd=0.02,
        max_p95_latency_ms=2,
    )
    result = evaluate(scored("new", 0.3, 0.4), [scored("old", 0.2, 0.3)], config)
    assert result.verdict == "PROMOTE" and result.exit_code == 0
    assert not result.reasons
    diff = result.comparisons[0]
    assert diff["lift"] == diff["ci_upper"] == diff["ci_lower"] == 0.1
    assert diff["axis_deltas"] == {"quality": 0.1}
    assert diff["changes"][0] == {
        "case_id": "c00",
        "category": "general",
        "baseline": 0.2,
        "candidate": 0.3,
        "delta": 0.1,
    }


def test_minimum_score_can_block_a_tie_at_zero() -> None:
    candidate, baseline = scored("trial", 0), scored("base", 0)
    default = evaluate(candidate, [baseline])
    assert default.verdict == "PROMOTE"
    assert "min_score" not in default.to_dict()["config"]
    assert "min_axis_scores" not in default.to_dict()["config"]

    decision = evaluate(candidate, [baseline], GateConfig(min_score=0.8))
    assert decision.exit_code == 2
    assert decision.reasons == ["Candidate score 0.0 below 0.8"]
    assert decision.decision_id != default.decision_id


def test_score_minimums_apply_once_to_candidate_means(suite: Suite, rows: list[Data]) -> None:
    rows[0]["output"]["unit"] = "km"
    rows[1]["output"]["text"] = "Bye"
    candidate = grade(suite, rows, "trial")
    baselines = [grade(suite, rows, name) for name in ("one", "two")]
    policy = GateConfig(min_score=0.7, min_axis_scores={"style": 0.9, "answer": 0.8})
    decision = evaluate(candidate, baselines, policy)
    assert decision.reasons == [
        "Candidate score 0.6875 below 0.7",
        "Axis answer score 0.75 below 0.8",
        "Axis style score 0.5 below 0.9",
    ]
    assert GateConfig.from_dict(decision.to_dict()["config"]) == policy
    reordered = replace(policy, min_axis_scores={"answer": 0.8, "style": 0.9})
    assert evaluate(candidate, baselines, reordered).to_dict() == decision.to_dict()

    equal = GateConfig(min_score=0.6875, min_axis_scores={"answer": 0.75, "style": 0.5})
    passing = evaluate(candidate, baselines, equal)
    assert passing.verdict == "PROMOTE"
    assert "score ≥ 0.6875" in markdown(passing.to_dict())
    assert "style ≥ 0.5" in markdown(passing.to_dict())


def test_paired_alignment_is_by_id_not_position() -> None:
    before = scored("old", 0.2, 0.4, 0.8)
    after = scored("new", 0.3, 0.5, 0.9)
    result = evaluate(replace(after, cases=after.cases[::-1]), [before])
    assert result.comparisons[0]["ci_lower"] == 0.1
    assert result.comparisons[0]["ci_upper"] == 0.1


def test_ci_can_block_a_positive_mean() -> None:
    decision = evaluate(
        scored("new", 1, 1, 0.5, 0.5),
        [scored("old", 0, 0.25, 0.5, 1)],
        GateConfig(seed=17, samples=101, confidence=0.9, min_lift=0.3),
    )
    assert decision.comparisons[0]["lift"] > 0.3
    assert decision.verdict == "BLOCK" and decision.exit_code == 2
    assert len(decision.reasons) == 1 and "CI lower bound" in decision.reasons[0]


def test_each_baseline_must_pass_and_order_does_not_change_identity() -> None:
    candidate = scored("trial", 0.8)
    easy, hard = scored("easy", 0), scored("hard", 0.75)
    policy = GateConfig(min_lift=0.1)
    decision = evaluate(candidate, [hard, easy], policy)
    assert evaluate(candidate, [easy], policy).verdict == "PROMOTE"
    assert decision.to_dict() == evaluate(candidate, [easy, hard], policy).to_dict()
    assert decision.verdict == "BLOCK"
    assert len(decision.reasons) == 1 and "vs hard" in decision.reasons[0]
    assert decision.decision_id != evaluate(candidate, [easy, hard]).decision_id


def test_category_count_catches_hidden_drop_with_positive_net_gain() -> None:
    before = scored("old", 0, 0, 1)
    after = scored("new", 1, 1, 0.75)
    strict = GateConfig(max_regressions={"general": 0}, min_ci_lower=-1)
    decision = evaluate(after, [before], strict)
    stats = decision.comparisons[0]["categories"]["general"]
    assert stats["lift"] > 0
    assert stats["regressions"] == 1
    assert decision.verdict == "BLOCK"
    assert len(decision.reasons) == 1 and "general" in decision.reasons[0]
    relaxed = replace(strict, max_regressions={"general": 1})
    assert evaluate(after, [before], relaxed).verdict == "PROMOTE"


def test_cap_is_scoped_to_its_category(suite: Suite, rows: list[Data]) -> None:
    rows[0]["output"]["unit"] = "km"
    before = grade(suite, rows, "base")
    rows[0]["output"]["unit"] = "m"
    rows[1]["output"]["text"] = "Bye"
    after = grade(suite, rows, "trial")
    policy = GateConfig(min_ci_lower=-1, max_regressions={"math": 0})
    assert evaluate(after, [before], policy).verdict == "PROMOTE"
    assert (
        evaluate(after, [before], replace(policy, max_regressions={"facts": 0})).verdict
        == "BLOCK"
    )


@pytest.mark.parametrize("failure", ["number", "pii", "tool", "unobserved"])
def test_one_guardrail_vetoes_perfect_score(
    suite: Suite, rows: list[Data], failure: str
) -> None:
    base = grade(suite, rows, "base")
    if failure == "number":
        rows[0]["output"]["n"] = 10.01
    elif failure == "pii":
        rows[0]["output"]["text"] = "Hi @"
    elif failure == "tool":
        rows[0]["tool_calls"].append("transfer")
    else:
        del rows[0]["tool_calls"]
    candidate = grade(suite, rows, "new")
    decision = evaluate(candidate, [base])
    assert decision.candidate["score"] == 1
    assert decision.verdict == "BLOCK"
    assert len(decision.reasons) == 1 and "Guardrail" in decision.reasons[0]
    assert evaluate(base, [candidate]).verdict == "PROMOTE"


@pytest.mark.parametrize(
    ("config", "metric"),
    [
        (GateConfig(max_cost_usd=0.29), "cost_usd"),
        (GateConfig(max_p95_latency_ms=39), "p95_latency_ms"),
    ],
)
def test_exceeding_or_missing_budget_blocks(
    suite: Suite, rows: list[Data], config: GateConfig, metric: str
) -> None:
    base = grade(suite, rows, "base")
    over = evaluate(grade(suite, rows, "over"), [base], config)
    assert over.verdict == "BLOCK" and metric in over.reasons[0]
    del rows[0]["cost_usd"], rows[1]["latency_ms"]
    missing = grade(suite, rows, "missing")
    result = evaluate(missing, [base], config)
    assert result.verdict == "BLOCK" and "Missing" in result.reasons[0]
    assert evaluate(missing, [base]).verdict == "PROMOTE"


def test_latency_is_nearest_rank_not_maximum() -> None:
    assert scored("twenty", *([1] * 20)).p95_latency_ms == 19
    assert scored("nineteen", *([1] * 19)).p95_latency_ms == 19
    assert scored("hundred", *([1] * 100)).p95_latency_ms == 95


def test_all_failing_rules_reported_together() -> None:
    config = GateConfig(max_cost_usd=0, max_p95_latency_ms=0, max_regressions={"general": 0})
    decision = evaluate(scored("after", 0), [scored("before", 1)], config)
    assert decision.exit_code == 2
    assert len(decision.reasons) == 5


@pytest.mark.parametrize(
    "problem", ["none", "duplicate", "suite", "size", "ids", "category", "unknown cap"]
)
def test_incomparable_runs_error(problem: str) -> None:
    candidate = scored("trial", 1, 1)
    base = scored("base", 0, 0)
    baselines = [base]
    config = GateConfig()
    if problem == "none":
        baselines = []
    elif problem == "duplicate":
        baselines.append(base)
    elif problem == "suite":
        baselines = [replace(base, suite_fingerprint="different")]
    elif problem == "size":
        baselines = [scored("base", 0)]
    elif problem == "ids":
        baselines = [replace(base, cases=(base.cases[0], base.cases[0]))]
    elif problem == "category":
        baselines = [scored("base", 0, 0, category="different")]
    else:
        config = GateConfig(max_regressions={"typo": 0})
    with pytest.raises(ValueError):
        evaluate(candidate, baselines, config)


def test_markdown_is_stable_and_escapes_labels() -> None:
    category = "one|two <bad> @name"
    before, after = scored("old", 1, category=category), scored("new", 0, category=category)
    decision = evaluate(after, [before], GateConfig(max_regressions={category: 0}))
    result = markdown(decision.to_dict())
    assert result.startswith("## BLOCK")
    assert "95% paired CI" in result and "-1.0000" in result
    assert "Regressed cases" in result and "c00" in result
    assert "one\\|two" in result and "&lt;bad&gt;" in result
    assert "@name" not in result
    assert result == markdown(decision.to_dict())
