from pathlib import Path

import pytest

from agent_eval_gate._json import Data, read_json
from agent_eval_gate.gate import GateConfig, evaluate
from agent_eval_gate.grader import grade, read_outputs
from agent_eval_gate.ledger import Ledger
from agent_eval_gate.rubric import Suite

from .support import EXAMPLES


@pytest.fixture
def suite_data() -> Data:
    return {
        "name": "Tiny suite",
        "axes": {"answer": 3, "style": 1},
        "guardrails": [
            {
                "kind": "regex",
                "name": "no address",
                "path": "/text",
                "pattern": "@",
                "negate": True,
            },
            {"kind": "forbidden_tools", "name": "no transfer", "tools": ["transfer"]},
        ],
        "cases": [
            {
                "id": "a",
                "category": "math",
                "checks": {
                    "answer": [
                        {"kind": "numeric", "path": "/n", "expected": 10, "tolerance": 0.1},
                        {"kind": "exact", "path": "/unit", "expected": "m"},
                    ],
                    "style": [{"kind": "regex", "path": "/text", "pattern": "^Hi"}],
                },
                "guardrails": [
                    {"kind": "exact", "name": "known number", "path": "/n", "expected": 10}
                ],
            },
            {
                "id": "b",
                "category": "facts",
                "checks": {
                    "answer": [{"kind": "exact", "path": "/n", "expected": 0}],
                    "style": [{"kind": "regex", "path": "/text", "pattern": "^Hi"}],
                },
            },
        ],
    }


@pytest.fixture
def suite(suite_data: Data) -> Suite:
    return Suite(suite_data)


@pytest.fixture
def rows() -> list[Data]:
    return [
        {
            "case_id": "a",
            "output": {"n": 10, "unit": "m", "text": "Hi"},
            "tool_calls": [],
            "cost_usd": 0.1,
            "latency_ms": 20,
        },
        {
            "case_id": "b",
            "output": {"n": 0, "text": "Hi"},
            "tool_calls": ["read"],
            "cost_usd": 0.2,
            "latency_ms": 40,
        },
    ]


@pytest.fixture
def populated(tmp_path: Path) -> Path:
    db = tmp_path / "evals.sqlite"
    suite = Suite.load(EXAMPLES / "suite.json")
    base = grade(suite, read_outputs(EXAMPLES / "baseline.jsonl"), "base")
    trial = grade(suite, read_outputs(EXAMPLES / "candidate.jsonl"), "trial")
    config = GateConfig.from_dict(read_json(EXAMPLES / "gate.json"))
    with Ledger(db) as ledger:
        ledger.record_run(suite, base)
        ledger.record_run(suite, trial)
        ledger.record_decision(evaluate(trial, [base], config))
    return db
