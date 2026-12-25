"""Append-only SQLite run ledger with side-effect-free snapshot reads."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from types import TracebackType

from ._json import Data, canonical, fingerprint, integer, mapping, parse_json
from .gate import Decision
from .grader import CaseScore, Run
from .rubric import Suite

_APP_ID = 0x41454731
_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS suites (
    fingerprint TEXT PRIMARY KEY NOT NULL,
    content TEXT NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS runs (
    seq INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL UNIQUE,
    suite_fingerprint TEXT NOT NULL REFERENCES suites(fingerprint),
    summary TEXT NOT NULL,
    summary_fingerprint TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS case_scores (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    case_id TEXT NOT NULL,
    content TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    PRIMARY KEY (run_id, case_id)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS decisions (
    seq INTEGER PRIMARY KEY,
    decision_id TEXT NOT NULL UNIQUE,
    candidate_id TEXT NOT NULL REFERENCES runs(run_id),
    verdict TEXT NOT NULL CHECK (verdict IN ('PROMOTE', 'BLOCK')),
    content TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS decisions_by_candidate ON decisions(candidate_id, seq);
"""
for _table, _identity in {
    "suites": "fingerprint=NEW.fingerprint",
    "runs": "run_id=NEW.run_id OR seq=NEW.seq",
    "case_scores": "run_id=NEW.run_id AND case_id=NEW.case_id",
    "decisions": "decision_id=NEW.decision_id OR seq=NEW.seq",
}.items():
    # REPLACE skips delete triggers on connections with recursive_triggers off.
    _SCHEMA += f"""
        CREATE TRIGGER IF NOT EXISTS immutable_{_table}_insert
        BEFORE INSERT ON {_table} WHEN EXISTS (SELECT 1 FROM {_table} WHERE {_identity})
        BEGIN SELECT RAISE(ABORT, 'immutable ledger record'); END;
        """
    for _action in ("UPDATE", "DELETE"):
        _SCHEMA += f"""
        CREATE TRIGGER IF NOT EXISTS immutable_{_table}_{_action}
        BEFORE {_action} ON {_table}
        BEGIN SELECT RAISE(ABORT, 'immutable ledger record'); END;
        """


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _enable_wal(db: sqlite3.Connection) -> None:
    # A simultaneous journal-mode change can return BUSY without honoring SQLite's
    # busy timeout. Retry only this lock upgrade, never a partially executed write.
    for attempt in range(8):
        try:
            mode = db.execute("PRAGMA journal_mode=WAL").fetchone()[0]
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc) or attempt == 7:
                raise
            time.sleep(0.002 * 2**attempt)
        else:
            if mode.lower() != "wal":
                raise ValueError("ledger requires SQLite WAL support")
            return


def _snapshot(path: Path) -> tuple[int, int, int, int]:
    # SQLite immutable reads skip WAL replay. Refuse potentially stale snapshots.
    for suffix in ("-wal", "-journal"):
        try:
            if Path(str(path) + suffix).stat().st_size:
                raise ValueError("ledger has a pending journal, retry after the writer closes")
        except FileNotFoundError:
            pass
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _verified(content: str, digest: str) -> Data:
    data = mapping(parse_json(content), "ledger record")
    if fingerprint(data) != digest:
        raise ValueError("ledger fingerprint mismatch")
    return data


def _summary(row: sqlite3.Row) -> Data:
    data = _verified(row["summary"], row["summary_fingerprint"])
    if data["run_id"] != row["run_id"] or data["suite_fingerprint"] != row["suite_fingerprint"]:
        raise ValueError("ledger summary identity mismatch")
    return data


class Ledger:
    """Use as a context manager. Only writers create or checkpoint a database."""

    def __init__(self, path: str | Path, *, read_only: bool = False, create: bool = True):
        self.path = Path(path).resolve()
        self._stamp = _snapshot(self.path) if read_only else None
        mode = "ro&immutable=1" if read_only else ("rwc" if create else "rw")
        self._db = sqlite3.connect(f"{self.path.as_uri()}?mode={mode}", uri=True)
        self._db.row_factory = sqlite3.Row
        try:
            self._db.execute("PRAGMA temp_store=MEMORY")
            self._db.execute("PRAGMA trusted_schema=OFF")
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.execute("PRAGMA recursive_triggers=ON")
            if read_only:
                self._db.execute("PRAGMA query_only=ON")
            self._initialize(create and not read_only)
        except BaseException:
            self.close()
            raise

    def _initialize(self, create: bool) -> None:
        db = self._db
        # Inspect metadata in one snapshot, even when another process is initializing.
        with db:
            db.execute("BEGIN")
            app_id = db.execute("PRAGMA application_id").fetchone()[0]
            version = db.execute("PRAGMA user_version").fetchone()[0]
            fresh = (
                app_id == 0
                and version == 0
                and not db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
            )
        if not (create and fresh) and (app_id != _APP_ID or version != _VERSION):
            raise ValueError("not a supported agent-eval-gate ledger")
        if self._stamp is None:
            _enable_wal(db)
            if fresh:
                db.executescript(
                    f"BEGIN IMMEDIATE;\n{_SCHEMA}\nPRAGMA application_id={_APP_ID};"
                    f"PRAGMA user_version={_VERSION}; COMMIT;"
                )
                self._checkpoint()

    def _checkpoint(self) -> None:
        # A completed write is immediately visible to immutable readers when idle.
        self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        if self._stamp is not None:
            raise ValueError("read-only ledger")
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            yield
        self._checkpoint()

    def __enter__(self) -> Ledger:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
        if exc is None and self._stamp is not None and _snapshot(self.path) != self._stamp:
            raise ValueError("ledger changed during read, retry")

    def close(self) -> None:
        self._db.close()

    def _store_suite(self, suite: Suite) -> None:
        key = suite.fingerprint
        content = canonical(suite.to_dict())
        existing = self._db.execute(
            "SELECT content FROM suites WHERE fingerprint=?", (key,)
        ).fetchone()
        if existing is None:
            self._db.execute("INSERT INTO suites VALUES (?, ?)", (key, content))
        elif existing["content"] != content:
            raise ValueError(f"conflicting suite content for {key}")

    def record_suite(self, suite: Suite) -> str:
        with self._transaction():
            self._store_suite(suite)
        return suite.fingerprint

    def get_suite(self, suite_fingerprint: str) -> Suite:
        row = self._db.execute(
            "SELECT content FROM suites WHERE fingerprint=?", (suite_fingerprint,)
        ).fetchone()
        if row is None:
            raise ValueError(f"unknown suite {suite_fingerprint!r}")
        return Suite(_verified(row["content"], suite_fingerprint))

    def record_run(self, suite: Suite, run: Run) -> str:
        if run.suite_fingerprint != suite.fingerprint:
            raise ValueError("run does not match suite fingerprint")
        source = suite.to_dict()
        expected = sorted((case["id"], case["category"]) for case in source["cases"])
        if [(case.case_id, case.category) for case in run.cases] != expected:
            raise ValueError("case scores must match the suite in case ID order")
        if any(case.axis_scores.keys() != source["axes"].keys() for case in run.cases):
            raise ValueError("case scores must match the suite axes")
        digest = run.fingerprint
        with self._transaction():
            self._store_suite(suite)
            row = self._db.execute(
                "SELECT fingerprint FROM runs WHERE run_id=?", (run.run_id,)
            ).fetchone()
            if row is not None:
                if (
                    row["fingerprint"] != digest
                    or self.get_run(run.run_id).fingerprint != digest
                ):
                    raise ValueError(f"conflicting content for run {run.run_id!r}")
            else:
                summary = run.summary()
                self._db.execute(
                    """INSERT INTO runs
                    (run_id, suite_fingerprint, summary, summary_fingerprint, fingerprint, recorded_at)
                    VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        run.run_id,
                        suite.fingerprint,
                        canonical(summary),
                        fingerprint(summary),
                        digest,
                        _timestamp(),
                    ),
                )
                for case in run.cases:
                    data = asdict(case)
                    self._db.execute(
                        "INSERT INTO case_scores VALUES (?, ?, ?, ?)",
                        (run.run_id, case.case_id, canonical(data), fingerprint(data)),
                    )
        return run.run_id

    def _run_row(self, run_id: str) -> sqlite3.Row:
        row = self._db.execute(
            """SELECT run_id, suite_fingerprint, summary, summary_fingerprint, fingerprint
               FROM runs WHERE run_id=?""",
            (run_id,),
        ).fetchone()
        if not isinstance(row, sqlite3.Row):
            raise ValueError(f"unknown run {run_id!r}")
        return row

    def get_run(self, run_id: str) -> Run:
        row = self._run_row(run_id)
        summary = _summary(row)
        scores = self._db.execute(
            "SELECT case_id, content, fingerprint FROM case_scores WHERE run_id=? ORDER BY case_id",
            (run_id,),
        )
        cases = []
        for score in scores:
            data = _verified(score["content"], score["fingerprint"])
            if data["case_id"] != score["case_id"]:
                raise ValueError("ledger case ID mismatch")
            cases.append(CaseScore(**data))
        run = Run(
            run_id, row["suite_fingerprint"], summary["outputs_fingerprint"], tuple(cases)
        )
        if not cases or run.fingerprint != row["fingerprint"] or run.summary() != summary:
            raise ValueError(f"ledger fingerprint mismatch for run {run_id}")
        return run

    def record_decision(self, decision: Decision) -> str:
        data = decision.to_dict()
        key = decision.decision_id
        content = canonical(data)
        with self._transaction():
            existing = self._db.execute(
                "SELECT content, fingerprint FROM decisions WHERE decision_id=?", (key,)
            ).fetchone()
            if existing is not None:
                if existing["content"] != content or existing["fingerprint"] != fingerprint(
                    data
                ):
                    raise ValueError(f"conflicting content for decision {key}")
            else:
                summaries = [decision.candidate, *(d["baseline"] for d in decision.comparisons)]
                for summary in summaries:
                    if _summary(self._run_row(summary["run_id"])) != summary:
                        raise ValueError(f"conflicting content for run {summary['run_id']}")
                self._db.execute(
                    """INSERT INTO decisions
                    (decision_id, candidate_id, verdict, content, fingerprint, recorded_at)
                    VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        key,
                        decision.candidate["run_id"],
                        decision.verdict,
                        content,
                        fingerprint(data),
                        _timestamp(),
                    ),
                )
        return key

    def get_decision(
        self, decision_id: str | None = None, *, candidate: str | None = None
    ) -> Data:
        sql = "SELECT decision_id, candidate_id, verdict, content, fingerprint FROM decisions"
        filters = {"decision_id": decision_id, "candidate_id": candidate}
        selected = {key: value for key, value in filters.items() if value is not None}
        if selected:
            sql += " WHERE " + " AND ".join(f"{key}=?" for key in selected)
        row = self._db.execute(
            sql + " ORDER BY seq DESC LIMIT 1", tuple(selected.values())
        ).fetchone()
        if row is None:
            raise ValueError("no matching gate decision")
        data = _verified(row["content"], row["fingerprint"])
        if (
            data["decision_id"] != row["decision_id"]
            or data["candidate"]["run_id"] != row["candidate_id"]
            or data["verdict"] != row["verdict"]
        ):
            raise ValueError("ledger decision identity mismatch")
        return data

    def history(self, limit: int = 20) -> list[Data]:
        integer(limit, "limit", minimum=1)
        rows = self._db.execute(
            """SELECT r.run_id, r.suite_fingerprint, r.summary, r.summary_fingerprint,
                      r.recorded_at, d.decision_id, d.verdict
               FROM runs r LEFT JOIN decisions d ON d.seq = (
                   SELECT seq FROM decisions WHERE candidate_id=r.run_id
                   ORDER BY seq DESC LIMIT 1
               ) ORDER BY r.seq DESC LIMIT ?""",
            (limit,),
        )
        results = []
        for row in rows:
            summary = _summary(row)
            summary["recorded_at"] = row["recorded_at"]
            summary["latest_decision"] = None
            if row["decision_id"]:
                summary["latest_decision"] = {
                    "decision_id": row["decision_id"],
                    "verdict": row["verdict"],
                }
            results.append(summary)
        return results
