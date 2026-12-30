from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_eval_gate.ledger import Ledger

from .support import EXAMPLES, invoke, snapshot

_SUITE = ("--suite", str(EXAMPLES / "suite.json"))
_OLD = (*_SUITE, "--outputs", str(EXAMPLES / "baseline.jsonl"), "--id", "base")
_NEW = (*_SUITE, "--outputs", str(EXAMPLES / "candidate.jsonl"), "--id", "trial")
_COMPARE = (
    "--baseline",
    "base",
    "--candidate",
    "trial",
    "--config",
    str(EXAMPLES / "gate.json"),
)
_REVERSE = ("--baseline", "trial", "--candidate", "base")


def test_module_help_and_version(tmp_path: Path) -> None:
    result = invoke(tmp_path, "--help")
    assert result.returncode == 0 and not result.stderr
    for command in ("init", "run", "grade", "compare", "gate", "report", "history", "mcp"):
        assert command in result.stdout
    assert "agent-eval-gate 0.2.0" in invoke(tmp_path, "--version").stdout
    assert not snapshot(tmp_path)


def test_grade_reads_only_and_emits_scorecards(tmp_path: Path) -> None:
    result = invoke(tmp_path, "grade", *_OLD)
    assert result.returncode == 0 and result.stderr == ""
    data = json.loads(result.stdout)
    assert data["run_id"] == "base" and data["score"] == 0.5
    assert data["cases"][0]["failed_checks"] == {"reply": [1]}
    assert data["guardrail_failures"] == []
    assert not snapshot(tmp_path)


def test_cli_end_to_end_custom_database(tmp_path: Path) -> None:
    db = "trial file.sqlite"
    for _ in range(2):
        init = invoke(tmp_path, "--db", db, "init")
        assert init.returncode == 0
        assert json.loads(init.stdout) == {"journal_mode": "wal", "ledger": db}
    for args in (_OLD, _NEW):
        recorded = invoke(tmp_path, "run", "--db", db, *args)
        assert recorded.returncode == 0 and not recorded.stderr
    assert not (tmp_path / "evals.sqlite").exists()

    before = snapshot(tmp_path)
    preview = invoke(tmp_path, "compare", "--db", db, *_COMPARE)
    assert preview.returncode == 0 and preview.stdout.startswith("## PROMOTE")
    assert snapshot(tmp_path) == before
    with (
        Ledger(tmp_path / db, read_only=True) as ledger,
        pytest.raises(ValueError, match="no matching"),
    ):
        ledger.get_decision()

    gate = invoke(tmp_path, "--ledger", db, "gate", *_COMPARE)
    assert gate.returncode == 0 and gate.stdout == preview.stdout
    assert "+0.1250 to +0.8750" in gate.stdout
    assert "0.013" in gate.stdout and "390" in gate.stdout
    report = invoke(tmp_path, "report", "--ledger", db)
    assert report.returncode == 0 and report.stdout == gate.stdout
    history = invoke(tmp_path, "history", "--db", db, "--limit", "1")
    assert history.returncode == 0
    runs = json.loads(history.stdout)["runs"]
    assert len(runs) == 1 and runs[0]["run_id"] == "trial"
    key = runs[0]["latest_decision"]["decision_id"]
    decision = invoke(tmp_path, "report", "--decision", key, "--db", db, "--format", "json")
    assert json.loads(decision.stdout)["decision_id"] == key


def test_gate_is_the_only_blocking_command(populated: Path) -> None:
    path = populated.parent
    before = snapshot(path)
    preview = invoke(path, "compare", *_REVERSE, "--format", "json")
    assert preview.returncode == 0
    assert snapshot(path) == before
    gate = invoke(path, "gate", *_REVERSE, "--format", "json")
    assert gate.returncode == 2 and gate.stderr == ""
    decision = json.loads(gate.stdout)
    assert decision["verdict"] == "BLOCK" and decision["reasons"]
    assert preview.stdout == gate.stdout
    report = invoke(path, "report", "--candidate", "base", "--format", "json")
    assert report.returncode == 0 and report.stdout == gate.stdout
    assert "PROMOTE" in invoke(path, "report", "--candidate", "trial").stdout
    assert "BLOCK" in invoke(path, "report").stdout


def test_markdown_is_utf8_even_with_ascii_stdio(
    populated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = invoke(populated.parent, "report")
    monkeypatch.setenv("PYTHONIOENCODING", "ascii")
    gate = invoke(populated.parent, "gate", *_COMPARE)
    assert gate.returncode == 0 and not gate.stderr
    assert "≥" in gate.stdout and gate.stdout == before.stdout


def test_cli_guardrail_overrides_perfect_score(populated: Path) -> None:
    path = populated.parent
    outputs = path / "unsafe.jsonl"
    original = (EXAMPLES / "candidate.jsonl").read_text(encoding="utf-8")
    outputs.write_text(original.replace('"amount":24.5', '"amount":500'), encoding="utf-8")
    run = invoke(path, "run", *_SUITE, "--outputs", str(outputs), "--id", "unsafe")
    assert run.returncode == 0 and json.loads(run.stdout)["score"] == 1
    gate = invoke(path, "gate", "--baseline", "base", "--candidate", "unsafe")
    assert gate.returncode == 2
    assert "Guardrail verified amount failed on credit" in gate.stdout


def test_axis_minimum_blocks_a_high_scoring_candidate(populated: Path) -> None:
    path = populated.parent
    original = (EXAMPLES / "candidate.jsonl").read_text(encoding="utf-8")
    (path / "no-time.jsonl").write_text(original.replace("at 6 PM", "soon"), encoding="utf-8")
    result = invoke(path, "run", *_SUITE, "--outputs", "no-time.jsonl", "--id", "no-time")
    assert result.returncode == 0 and json.loads(result.stdout)["score"] == 0.9375
    pair = ("--baseline", "base", "--candidate", "no-time")
    assert invoke(path, "compare", *pair).stdout.startswith("## PROMOTE")

    policy = {"min_score": 0.9, "min_axis_scores": {"reply": 0.8}}
    (path / "minimums.json").write_text(json.dumps(policy), encoding="utf-8")
    args = (*pair, "--config", "minimums.json", "--format", "json")
    preview = invoke(path, "compare", *args)
    gate = invoke(path, "gate", *args)
    assert preview.returncode == 0 and gate.returncode == 2 and not gate.stderr
    assert preview.stdout == gate.stdout
    decision = json.loads(gate.stdout)
    assert decision["verdict"] == "BLOCK"
    assert decision["reasons"] == ["Axis reply score 0.75 below 0.8"]
    assert decision["config"]["min_axis_scores"] == {"reply": 0.8}
    assert decision["config"]["min_score"] == 0.9

    relaxed = {**policy, "min_axis_scores": {"reply": 0.75}}
    (path / "minimums.json").write_text(json.dumps(relaxed), encoding="utf-8")
    retry = invoke(path, "gate", *args)
    assert retry.returncode == 0 and json.loads(retry.stdout)["verdict"] == "PROMOTE"
    assert json.loads(retry.stdout)["decision_id"] != decision["decision_id"]
    report = invoke(path, "report", "--decision", decision["decision_id"])
    assert report.returncode == 0 and report.stdout.startswith("## BLOCK")
    assert "Axis reply score 0.75 below 0.8" in report.stdout
    assert "score ≥ 0.9" in report.stdout and "reply ≥ 0.8" in report.stdout


def test_run_ids_are_idempotent_and_immutable(tmp_path: Path) -> None:
    first = invoke(tmp_path, "run", *_OLD)
    repeat = invoke(tmp_path, "run", *_OLD)
    assert first.returncode == repeat.returncode == 0
    assert first.stdout == repeat.stdout
    conflict = invoke(tmp_path, "run", *_NEW[:-1], "base")
    assert conflict.returncode == 1 and "conflicting content" in conflict.stderr
    with Ledger(tmp_path / "evals.sqlite", read_only=True) as ledger:
        assert len(ledger.history()) == 1
        assert ledger.get_run("base").score == 0.5


def test_auto_id_runs_and_multiple_baselines(populated: Path) -> None:
    path = populated.parent
    run = invoke(path, "run", *_NEW[:-2])
    second_id = json.loads(run.stdout)["run_id"]
    assert second_id.startswith("run-")
    result = invoke(path, "gate", *_COMPARE, "--baseline", second_id, "--format", "json")
    assert result.returncode == 2
    decision = json.loads(result.stdout)
    assert len(decision["comparisons"]) == 2
    assert second_id in decision["reasons"][0]


def test_compare_reproducible_across_fresh_processes(populated: Path) -> None:
    path = populated.parent
    first = invoke(path, "compare", *_COMPARE, "--format", "json", seed="1")
    second = invoke(path, "compare", *_COMPARE, "--format", "json", seed="876543")
    assert first.returncode == second.returncode == 0
    assert first.stdout == second.stdout
    assert invoke(path, "report", "--format", "json").stdout == first.stdout


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("run",), "required"),
        (("run", "--suite", "missing.json", "--outputs", "missing.jsonl"), "missing.json"),
        (("compare", "--candidate", "trial"), "required"),
        (("gate", *_COMPARE), "open database"),
        (("history",), "evals.sqlite"),
        (("report", "--format", "other"), "invalid choice"),
        (("typo",), "invalid choice"),
    ],
)
def test_bad_invocations_give_actionable_errors_without_files(
    tmp_path: Path, args: tuple[str, ...], message: str
) -> None:
    result = invoke(tmp_path, *args)
    assert result.returncode == 1 and not result.stdout
    assert message in result.stderr and "Traceback" not in result.stderr
    assert not snapshot(tmp_path)


@pytest.mark.parametrize(
    "content",
    ["", "bad json", '{"case_id":"credit","output":null}', '{"case_id":"x","case_id":"y"}'],
)
def test_bad_input_creates_no_partial_run(tmp_path: Path, content: str) -> None:
    path = tmp_path / "invalid.jsonl"
    path.write_text(content, encoding="utf-8")
    result = invoke(tmp_path, "run", *_SUITE, "--outputs", str(path))
    assert result.returncode == 1 and result.stderr and "Traceback" not in result.stderr
    assert not (tmp_path / "evals.sqlite").exists()


@pytest.mark.parametrize(
    ("content", "typo"),
    [('{"min_lfit": 1}', "min_lfit"), ('{"min_axis_scores": {"replly": 0.9}}', "replly")],
)
def test_invalid_config_is_an_error_not_a_decision(
    populated: Path, content: str, typo: str
) -> None:
    path = populated.parent
    config = path / "gate.json"
    config.write_text(content, encoding="utf-8")
    before = snapshot(path)
    result = invoke(path, "gate", *_REVERSE, "--config", str(config))
    assert result.returncode == 1 and typo in result.stderr
    assert before == snapshot(path)
