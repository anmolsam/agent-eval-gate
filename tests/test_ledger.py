from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from threading import Barrier

import pytest

from agent_eval_gate._json import Data, fingerprint
from agent_eval_gate.gate import GateConfig, evaluate
from agent_eval_gate.grader import grade
from agent_eval_gate.ledger import Ledger
from agent_eval_gate.rubric import Suite

from .support import snapshot


def test_ledger_is_wal_after_reopen(tmp_path: Path) -> None:
    db = tmp_path / "runs.db"
    with Ledger(db) as ledger:
        assert ledger.history() == []
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    with Ledger(db) as ledger:
        assert ledger.history() == []


def test_concurrent_first_writers_share_one_suite(
    tmp_path: Path, suite: Suite, rows: list[Data]
) -> None:
    db = tmp_path / "concurrent.sqlite"
    start = Barrier(6)

    def record(index: int) -> str:
        run = grade(suite, rows, f"run-{index % 3}")
        start.wait(timeout=10)
        with Ledger(db) as ledger:
            return ledger.record_run(suite, run)

    with ThreadPoolExecutor(max_workers=6) as pool:
        ids = set(pool.map(record, range(6)))
    with Ledger(db, read_only=True) as ledger:
        assert {item["run_id"] for item in ledger.history()} == ids
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT count(*) FROM suites").fetchone() == (1,)
        assert conn.execute("SELECT count(*) FROM case_scores").fetchone() == (6,)


@pytest.mark.parametrize("table", ["runs", "suites", "case_scores", "decisions"])
def test_sql_replace_blocked_without_recursive_triggers(populated: Path, table: str) -> None:
    with closing(sqlite3.connect(populated)) as conn:
        conn.execute("PRAGMA recursive_triggers=OFF")
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            conn.execute(f"INSERT OR REPLACE INTO {table} SELECT * FROM {table} LIMIT 1")


def test_idempotent_suite_and_run(tmp_path: Path, suite: Suite, rows: list[Data]) -> None:
    db = tmp_path / "runs.sqlite"
    run = grade(suite, rows, "experiment")
    with Ledger(db) as ledger:
        for _ in range(2):
            assert ledger.record_suite(suite) == suite.fingerprint
            assert ledger.record_run(suite, run) == "experiment"
        assert ledger.get_suite(suite.fingerprint) == suite
        assert ledger.get_run("experiment") == run
        assert len(ledger.history()) == 1
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM suites").fetchone() == (1,)
        assert conn.execute("SELECT COUNT(*) FROM case_scores").fetchone() == (2,)
        row = conn.execute("SELECT fingerprint FROM runs").fetchone()
        assert row == (run.fingerprint,)
        for content, digest in conn.execute("SELECT content, fingerprint FROM case_scores"):
            assert fingerprint(json.loads(content)) == digest


def test_suite_fingerprint_collision_is_rejected(
    tmp_path: Path, suite: Suite, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = Suite({**suite.to_dict(), "name": "new name"})
    with Ledger(tmp_path / "runs.sqlite") as ledger:
        key = ledger.record_suite(suite)
        monkeypatch.setattr(Suite, "fingerprint", property(lambda self: key))
        with pytest.raises(ValueError, match="conflicting suite"):
            ledger.record_suite(other)
        assert ledger.get_suite(key) == suite


def test_run_id_conflict_even_for_identical_scores(
    tmp_path: Path, suite: Suite, rows: list[Data]
) -> None:
    first = grade(suite, rows, "fixed")
    with Ledger(tmp_path / "runs.sqlite") as ledger:
        ledger.record_run(suite, first)
        rows[0]["output"]["text"] = "Hi again"
        changed = grade(suite, rows, first.run_id)
        assert first.cases == changed.cases
        with pytest.raises(ValueError, match="conflicting content for run"):
            ledger.record_run(suite, changed)
        assert ledger.get_run("fixed") == first


def test_conflicting_run_rolls_back_new_suite(
    tmp_path: Path, suite: Suite, rows: list[Data]
) -> None:
    other = Suite({**suite.to_dict(), "name": "another version"})
    with Ledger(tmp_path / "runs.sqlite") as ledger:
        ledger.record_run(suite, grade(suite, rows, "one"))
        changed = grade(other, rows, "one")
        with pytest.raises(ValueError, match="conflicting"):
            ledger.record_run(other, changed)
        with pytest.raises(ValueError, match="unknown suite"):
            ledger.get_suite(other.fingerprint)
        with pytest.raises(ValueError, match="does not match"):
            ledger.record_run(suite, changed)


def test_failed_case_insert_rolls_back_entire_run(
    tmp_path: Path, suite: Suite, rows: list[Data]
) -> None:
    db = tmp_path / "runs.sqlite"
    with Ledger(db) as ledger:
        with closing(sqlite3.connect(db)) as conn:
            conn.execute(
                """CREATE TRIGGER fail_second BEFORE INSERT ON case_scores
                WHEN NEW.case_id = 'b' BEGIN SELECT RAISE(ABORT, 'second case'); END"""
            )
        with pytest.raises(sqlite3.IntegrityError, match="second case"):
            ledger.record_run(suite, grade(suite, rows, "aborted"))
        assert not ledger.history()
        with pytest.raises(ValueError, match="unknown suite"):
            ledger.get_suite(suite.fingerprint)
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM case_scores").fetchone() == (0,)


def test_no_raw_outputs_persisted(tmp_path: Path, suite: Suite, rows: list[Data]) -> None:
    db = tmp_path / "runs.sqlite"
    rows[0]["output"]["text"] = "Hi unique-content-984321"
    with Ledger(db) as ledger:
        ledger.record_run(suite, grade(suite, rows))
    assert b"unique-content-984321" not in db.read_bytes()


def test_decisions_are_immutable_and_addressable(populated: Path) -> None:
    with Ledger(populated) as ledger:
        first = ledger.get_decision(candidate="trial")
        assert first["verdict"] == "PROMOTE"
        assert ledger.get_decision(first["decision_id"]) == first
        trial, base = ledger.get_run("trial"), ledger.get_run("base")
        decision = evaluate(trial, [base], GateConfig(min_lift=1))
        key = ledger.record_decision(decision)
        assert ledger.record_decision(decision) == key != first["decision_id"]
        assert ledger.get_decision() == decision.to_dict()
        assert ledger.get_decision()["verdict"] == "BLOCK"
        with pytest.raises(ValueError, match="conflicting content for decision"):
            ledger.record_decision(replace(decision, reasons=[]))
        assert ledger.get_decision(key) == decision.to_dict()
        assert ledger.get_decision(first["decision_id"]) == first
    with closing(sqlite3.connect(populated)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM decisions").fetchone() == (2,)
        for content, digest in conn.execute("SELECT content, fingerprint FROM decisions"):
            assert fingerprint(json.loads(content)) == digest


def test_decision_requires_stored_consistent_runs(populated: Path) -> None:
    with Ledger(populated) as ledger:
        base, trial = ledger.get_run("base"), ledger.get_run("trial")
        with pytest.raises(ValueError, match="unknown run"):
            ledger.record_decision(evaluate(trial, [replace(base, run_id="absent")]))
        with pytest.raises(ValueError, match="conflicting content for run"):
            ledger.record_decision(
                evaluate(replace(trial, outputs_fingerprint="different"), [base])
            )
        assert ledger.get_decision()["verdict"] == "PROMOTE"


def test_history_newest_first_latest_decision_and_limit(populated: Path) -> None:
    with Ledger(populated, read_only=True) as ledger:
        assert [run["run_id"] for run in ledger.history()] == ["trial", "base"]
        assert len(ledger.history(1)) == 1
        latest = ledger.history(1)[0]
        assert latest["latest_decision"]["verdict"] == "PROMOTE"
        assert latest["recorded_at"].endswith("+00:00")
        assert ledger.history()[1]["latest_decision"] is None
        with pytest.raises(ValueError):
            ledger.history(0)
        with pytest.raises(ValueError):
            ledger.get_decision(candidate="base")
        with pytest.raises(ValueError):
            ledger.get_run("unknown")


@pytest.mark.parametrize(
    ("table", "column"),
    [
        ("runs", "run_id"),
        ("suites", "content"),
        ("case_scores", "case_id"),
        ("decisions", "content"),
    ],
)
@pytest.mark.parametrize("action", ["update", "delete"])
def test_storage_triggers_prevent_mutation(
    populated: Path, table: str, column: str, action: str
) -> None:
    sql = (
        f"DELETE FROM {table}"
        if action == "delete"
        else f"UPDATE {table} SET {column}={column}"
    )
    with (
        closing(sqlite3.connect(populated)) as conn,
        pytest.raises(sqlite3.IntegrityError, match="immutable"),
    ):
        conn.execute(sql)


def test_digest_detects_corrupt_case(populated: Path) -> None:
    with closing(sqlite3.connect(populated)) as conn, conn:
        conn.execute("DROP TRIGGER immutable_case_scores_UPDATE")
        conn.execute("UPDATE case_scores SET content='{}' WHERE run_id='base'")
    with (
        Ledger(populated, read_only=True) as ledger,
        pytest.raises(ValueError, match="fingerprint mismatch"),
    ):
        ledger.get_run("base")


def test_summary_fingerprint_protects_history(populated: Path) -> None:
    with closing(sqlite3.connect(populated)) as conn, conn:
        conn.execute("DROP TRIGGER immutable_runs_UPDATE")
        conn.execute("UPDATE runs SET summary='{}' WHERE run_id='trial'")
    with Ledger(populated, read_only=True) as ledger:
        with pytest.raises(ValueError, match="fingerprint mismatch"):
            ledger.history()
        with pytest.raises(ValueError, match="fingerprint mismatch"):
            ledger.get_run("trial")


def test_invalid_case_set_cannot_be_recorded(
    tmp_path: Path, suite: Suite, rows: list[Data]
) -> None:
    run = grade(suite, rows)
    first, second = run.cases
    with Ledger(tmp_path / "scores.db") as ledger:
        for cases in (
            (first,),
            (first, first),
            (first, replace(second, category="unknown")),
            (first, replace(second, axis_scores={"other": 1})),
        ):
            with pytest.raises(ValueError, match="case scores"):
                ledger.record_run(suite, replace(run, cases=cases))
        assert not ledger.history()


def test_read_only_snapshot_writes_nothing(populated: Path, suite: Suite) -> None:
    before = snapshot(populated.parent)
    with Ledger(populated, read_only=True) as ledger:
        assert ledger.get_run("trial").score == 1
        assert ledger.history()
        with pytest.raises(ValueError, match="read-only"):
            ledger.record_suite(suite)
    assert before == snapshot(populated.parent)


def test_idle_wal_writer_and_read_only_snapshot_coexist(
    tmp_path: Path, suite: Suite, rows: list[Data]
) -> None:
    db = tmp_path / "ledger #1?.sqlite"
    with Ledger(db) as writer:
        writer.record_run(suite, grade(suite, rows, "trial"))
        before = snapshot(tmp_path)
        with Ledger(db, read_only=True) as reader:
            assert reader.get_run("trial").score == 1
        assert snapshot(tmp_path) == before


@pytest.mark.parametrize("suffix", ["-wal", "-journal"])
def test_hot_journal_fails_closed(populated: Path, suffix: str) -> None:
    Path(str(populated) + suffix).write_bytes(b"pending")
    before = snapshot(populated.parent)
    with pytest.raises(ValueError, match="pending journal"):
        Ledger(populated, read_only=True)
    assert snapshot(populated.parent) == before


def test_snapshot_rejects_concurrent_change(populated: Path) -> None:
    with (
        pytest.raises(ValueError, match="changed during read"),
        Ledger(populated, read_only=True) as snapshot_reader,
    ):
        assert snapshot_reader.get_run("trial").score == 1
        with Ledger(populated) as writer:
            writer.record_decision(evaluate(writer.get_run("base"), [writer.get_run("trial")]))


def test_read_only_never_creates_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Ledger(tmp_path / "missing.db", read_only=True)
    assert not list(tmp_path.iterdir())


def test_refuses_unrelated_database(tmp_path: Path) -> None:
    db = tmp_path / "other.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE unrelated(i)")
    before = snapshot(tmp_path)
    with pytest.raises(ValueError, match="not a supported"):
        Ledger(db)
    assert snapshot(tmp_path) == before
