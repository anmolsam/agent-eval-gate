"""Command-line interface shared by the console script and python -m."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from . import __version__
from ._json import Data, read_json
from .gate import GateConfig, evaluate
from .grader import grade, read_outputs
from .ledger import Ledger
from .mcp import serve
from .report import markdown
from .rubric import Suite


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def _database(parser: argparse.ArgumentParser, *, root: bool = False) -> None:
    parser.add_argument(
        "--db",
        "--ledger",
        type=Path,
        metavar="FILE",
        default=Path("evals.sqlite") if root else argparse.SUPPRESS,
        help="SQLite run ledger (default: evals.sqlite)",
    )


def _parser() -> argparse.ArgumentParser:
    root = _Parser(
        prog="agent-eval-gate",
        description="Grade offline agent outputs and gate promotions.",
        allow_abbrev=False,
    )
    root.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    _database(root, root=True)
    commands = root.add_subparsers(dest="command", required=True)
    descriptions = {
        "init": "Create or verify a WAL ledger.",
        "run": "Grade an outputs file and record the run.",
        "grade": "Grade an outputs file without opening a ledger.",
        "compare": "Preview a gate decision without recording it.",
        "gate": "Record a decision and exit 2 on BLOCK.",
        "history": "List recent runs, newest first.",
        "report": "Render a stored decision (latest by default).",
        "mcp": "Serve four read-only tools over MCP stdio.",
    }
    for name, text in descriptions.items():
        parser = commands.add_parser(name, help=text, description=text, allow_abbrev=False)
        if name != "grade":
            _database(parser)
        if name in ("run", "grade"):
            parser.add_argument(
                "--suite", required=True, type=Path, help="JSON evaluation suite"
            )
            parser.add_argument(
                "--outputs", required=True, type=Path, help="JSONL outputs by case_id"
            )
            parser.add_argument(
                "--id",
                "--run-id",
                dest="run_id",
                help="immutable run ID (default: content hash)",
            )
        if name in ("compare", "gate"):
            parser.add_argument("--candidate", required=True, help="candidate run ID")
            parser.add_argument(
                "--baseline",
                action="append",
                required=True,
                help="baseline run ID, repeat for multiple",
            )
            parser.add_argument("--config", type=Path, help="JSON gate policy")
        if name in ("compare", "gate", "report"):
            parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
        if name == "history":
            parser.add_argument(
                "--limit", type=int, default=20, help="number of runs (default: 20)"
            )
        if name == "report":
            pick = parser.add_mutually_exclusive_group()
            pick.add_argument("--decision", help="decision ID")
            pick.add_argument("--candidate", help="latest decision for this run")
    return root


def _print(data: Data, style: str = "json") -> None:
    if style == "markdown":
        text = markdown(data)
    else:
        text = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    if hasattr(sys.stdout, "buffer"):
        sys.stdout.buffer.write((text + "\n").encode("utf-8"))
    else:
        print(text)


def _execute(args: argparse.Namespace) -> int:
    command = args.command
    if command == "mcp":
        serve(args.db, sys.stdin.buffer, sys.stdout.buffer)
    elif command == "init":
        with Ledger(args.db):
            pass
        _print({"ledger": str(args.db), "journal_mode": "wal"})
    elif command in ("run", "grade"):
        suite = Suite.load(args.suite)
        run = grade(suite, read_outputs(args.outputs), args.run_id)
        if command == "run":
            with Ledger(args.db) as ledger:
                ledger.record_run(suite, run)
        _print(run.to_dict())
    elif command == "history":
        with Ledger(args.db, read_only=True) as ledger:
            runs = ledger.history(args.limit)
        _print({"runs": runs})
    elif command == "report":
        with Ledger(args.db, read_only=True) as ledger:
            data = ledger.get_decision(args.decision, candidate=args.candidate)
        _print(data, args.format)
    elif command in ("compare", "gate"):
        policy = GateConfig.from_dict(read_json(args.config)) if args.config else GateConfig()
        with Ledger(args.db, read_only=command == "compare", create=False) as ledger:
            candidate = ledger.get_run(args.candidate)
            baselines = [ledger.get_run(key) for key in args.baseline]
            decision = evaluate(candidate, baselines, policy)
            if command == "gate":
                ledger.record_decision(decision)
        _print(decision.to_dict(), args.format)
        if command == "gate":
            return decision.exit_code
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _execute(args)
    except (OSError, ValueError, sqlite3.Error, OverflowError, RecursionError) as exc:
        print(f"agent-eval-gate: {exc}", file=sys.stderr)
        return 1
