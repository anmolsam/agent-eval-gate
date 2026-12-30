"""PR-friendly Markdown projection of a full JSON decision."""

from __future__ import annotations

import html
import re

from ._json import Data


def _escape(text: str) -> str:
    return re.sub(r"([\\|\x60*_\[\]#!~])", r"\\\1", html.escape(text, quote=False)).replace(
        "@", "&#64;"
    )


def _metric(value: float | None) -> str:
    return "missing" if value is None else f"{value:.8g}"


def _delta(value: float) -> str:
    return f"{value:+.4f}" if not 0 < abs(value) < 0.0001 else f"{value:+.3g}"


def markdown(decision: Data) -> str:
    candidate = decision["candidate"]
    policy = decision["config"]
    confidence = f"{policy['confidence']:.4%}".rstrip("%").rstrip("0").rstrip(".")
    lines = [
        f"## {decision['verdict']} | {_escape(candidate['run_id'])}",
        "",
        f"**{candidate['score']:.4f}** across {candidate['case_count']} cases"
        f" · {len(candidate['guardrail_failures'])} guardrail failures",
        "",
    ]
    if decision["reasons"]:
        lines.extend(["### Blockers", ""])
        for reason in decision["reasons"][:12]:
            lines.append(f"- {_escape(reason)}")
        if len(decision["reasons"]) > 12:
            lines.append(f"- {len(decision['reasons']) - 12} more in the JSON report")
        lines.append("")

    lines.extend(
        [
            f"| Run | Score | Lift | {confidence}% paired CI | Total USD | p95 ms |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
            f"| **{_escape(candidate['run_id'])}** | {candidate['score']:.4f} | | |"
            f" {_metric(candidate['cost_usd'])} | {_metric(candidate['p95_latency_ms'])} |",
        ]
    )
    for diff in decision["comparisons"]:
        old = diff["baseline"]
        lines.append(
            f"| {_escape(old['run_id'])} | {old['score']:.4f} | {_delta(diff['lift'])} |"
            f" {_delta(diff['ci_lower'])} to {_delta(diff['ci_upper'])} |"
            f" {_metric(old['cost_usd'])} | {_metric(old['p95_latency_ms'])} |"
        )
    limits = [f"lift ≥ {policy['min_lift']}", f"CI lower bound ≥ {policy['min_ci_lower']}"]
    if policy.get("min_score") is not None:
        limits.append(f"score ≥ {policy['min_score']}")
    for axis, minimum in sorted(policy.get("min_axis_scores", {}).items()):
        limits.append(f"axis {_escape(axis)} ≥ {minimum}")
    if policy["max_cost_usd"] is not None:
        limits.append(f"total USD ≤ {policy['max_cost_usd']}")
    if policy["max_p95_latency_ms"] is not None:
        limits.append(f"p95 ms ≤ {policy['max_p95_latency_ms']}")
    lines.extend(["", " · ".join(limits)])
    for diff in decision["comparisons"]:
        old = diff["baseline"]
        lines.extend(
            [
                "",
                f"### Against {_escape(old['run_id'])}",
                "",
                "| Axis | Baseline | Candidate | Change |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for axis, delta in sorted(diff["axis_deltas"].items()):
            lines.append(
                f"| {_escape(axis)} | {old['axis_scores'][axis]:.4f} |"
                f" {candidate['axis_scores'][axis]:.4f} | {_delta(delta)} |"
            )
        lines.extend(
            [
                "",
                "| Category | Cases | Lift | Regressions | Cap |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for category, stats in sorted(diff["categories"].items()):
            cap = policy["max_regressions"].get(category, "none")
            lines.append(
                f"| {_escape(category)} | {stats['case_count']} | {_delta(stats['lift'])} |"
                f" {stats['regressions']} | {cap} |"
            )
        drops = sorted(
            (case for case in diff["changes"] if case["delta"] < 0),
            key=lambda case: case["delta"],
        )
        if drops:
            examples = ", ".join(
                f"{_escape(case['case_id'])} ({_delta(case['delta'])})" for case in drops[:8]
            )
            suffix = f" and {len(drops) - 8} more" if len(drops) > 8 else ""
            lines.extend(["", f"**Regressed cases** {examples}{suffix}"])
    lines.extend(
        [
            "",
            f"{policy['samples']} resamples · seed {policy['seed']} · suite {candidate['suite_fingerprint'][:12]}",
            "",
            f"Decision {decision['decision_id']}",
        ]
    )
    return "\n".join(lines)
