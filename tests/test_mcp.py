from __future__ import annotations

import io
import json
import os
import select
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from agent_eval_gate._json import Data
from agent_eval_gate.ledger import Ledger
from agent_eval_gate.mcp import handle, serve

from .support import ROOT, invoke, snapshot


def request(method: str, request_id: int | str = 1, **params: object) -> Data:
    return {"jsonrpc": "2.0", "method": method, "params": params, "id": request_id}


def call(name: str, request_id: int = 1, **arguments: object) -> Data:
    return request("tools/call", request_id, name=name, arguments=arguments)


def exchange(cwd: Path, messages: Sequence[Data | str], *options: str) -> list[Data]:
    lines = [
        message if isinstance(message, str) else json.dumps(message) for message in messages
    ]
    proc = invoke(cwd, "mcp", *options, stdin="\n".join(lines) + "\n")
    assert proc.returncode == 0 and proc.stderr == ""
    assert proc.stdout.endswith("\n")
    return [json.loads(line) for line in proc.stdout.splitlines()]


def test_initialize_ping_and_exact_read_only_tool_set(tmp_path: Path) -> None:
    messages = [
        request(
            "initialize",
            "a",
            protocolVersion="2025-06-18",
            capabilities={},
            clientInfo={"name": "test", "version": "1"},
        ),
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        request("ping", 0),
        request("tools/list", 2),
    ]
    init, pong, tools = exchange(tmp_path, messages)
    assert init["jsonrpc"] == "2.0" and init["id"] == "a"
    assert init["result"]["protocolVersion"] == "2025-06-18"
    assert init["result"]["serverInfo"]["name"] == "agent-eval-gate"
    assert init["result"]["capabilities"] == {"tools": {"listChanged": False}}
    assert pong == {"jsonrpc": "2.0", "id": 0, "result": {}}
    definitions = tools["result"]["tools"]
    assert sorted(item["name"] for item in definitions) == [
        "eval_compare",
        "eval_gate_explain",
        "eval_history",
        "eval_summary",
    ]
    for tool in definitions:
        assert tool["annotations"]["readOnlyHint"] is True
        assert tool["inputSchema"]["type"] == "object"
        assert tool["inputSchema"]["additionalProperties"] is False
    assert not snapshot(tmp_path)


def test_all_tools_round_trip_without_file_changes(populated: Path) -> None:
    path = populated.parent
    before = snapshot(path)
    with Ledger(populated, read_only=True) as ledger:
        stored = ledger.get_decision()
    results = exchange(
        path,
        [
            call("eval_summary", 10, run_id="trial"),
            call("eval_compare", 11, candidate="base", baselines=["trial"]),
            call("eval_gate_explain", 12, decision_id=stored["decision_id"]),
            call("eval_history", 13, limit=1),
        ],
        "--db",
        populated.name,
    )
    assert [item["id"] for item in results] == [10, 11, 12, 13]
    for item in results:
        result = item["result"]
        assert result["isError"] is False
        assert result["content"][0]["type"] == "text"
        assert result["structuredContent"] == json.loads(result["content"][0]["text"])
    summary, diff, explanation, history = [
        item["result"]["structuredContent"] for item in results
    ]
    assert summary["score"] == 1 and len(summary["cases"]) == 4
    assert diff["verdict"] == "BLOCK" and diff["comparisons"][0]["lift"] == -0.5
    assert explanation == stored
    assert len(history["runs"]) == 1 and history["runs"][0]["run_id"] == "trial"
    assert snapshot(path) == before


def test_session_flushes_before_eof_and_sees_later_writes(tmp_path: Path) -> None:
    db = tmp_path / "later.sqlite"
    with subprocess.Popen(
        [sys.executable, "-B", "-m", "agent_eval_gate", "mcp", "--db", db.name],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as proc:
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        try:
            for i in range(2):
                proc.stdin.write(json.dumps(call("eval_history", i)) + "\n")
                proc.stdin.flush()
                assert select.select([proc.stdout], [], [], 5)[0], "MCP did not flush response"
                response = json.loads(proc.stdout.readline())["result"]
                if i == 0:
                    assert response["isError"] and not db.exists()
                    with Ledger(db):
                        pass
                else:
                    assert response["structuredContent"] == {"runs": []}
            proc.stdin.close()
            assert proc.wait(timeout=5) == 0 and not proc.stderr.read()
        finally:
            if proc.poll() is None:
                proc.kill()


def test_missing_ledger_never_created(tmp_path: Path) -> None:
    messages = [
        call("eval_summary", run_id="trial"),
        call("eval_gate_explain", decision_id="any"),
        call("eval_compare", candidate="a", baselines=["b"]),
        call("eval_history"),
    ]
    results = exchange(tmp_path, messages)
    assert len(results) == 4
    assert all(message["result"]["isError"] for message in results)
    assert not list(tmp_path.iterdir())


def test_rpc_errors_do_not_break_later_requests(tmp_path: Path) -> None:
    messages: list[Data | str] = [
        "{broken",
        '{"jsonrpc":"2.0","id":1,"id":2,"method":"ping"}',
        {"method": "ping", "id": 1},
        '{"jsonrpc":"2.0","method":1,"id":true}',
        request("no_such_method", 3),
        request("tools/call", 4, name="eval_delete"),
        {"jsonrpc": "2.0", "method": "unknown_notification"},
        request("ping", 5),
    ]
    results = exchange(tmp_path, messages)
    assert [item["error"]["code"] for item in results[:-1]] == [
        -32700,
        -32700,
        -32600,
        -32600,
        -32601,
        -32602,
    ]
    assert results[0]["id"] is None
    assert results[-1] == {"jsonrpc": "2.0", "id": 5, "result": {}}
    assert not snapshot(tmp_path)


@pytest.mark.parametrize(
    "message",
    [
        request("tools/call"),
        request("tools/call", name="eval_history", arguments=[]),
        call("eval_history", limit=0),
        call("eval_history", limit=True),
        call("eval_history", limit=101),
        call("eval_summary"),
        call("eval_summary", run_id=42),
        call("eval_summary", run_id="base", db="elsewhere.db"),
        call("eval_compare", candidate="trial", baselines="base"),
        call("eval_compare", candidate="trial", baselines=[]),
        call("eval_compare", candidate="trial", baselines=["base"], write=True),
        call("eval_gate_explain", decision_id="../other"),
        call("eval_gate"),
        call("eval_run"),
    ],
)
def test_invalid_params_never_open_ledger(tmp_path: Path, message: Data) -> None:
    response = handle(message, tmp_path / "missing.db")
    assert response is not None and response["error"]["code"] == -32602
    assert not list(tmp_path.iterdir())


def test_unknown_ids_return_tool_errors(populated: Path) -> None:
    results = exchange(
        populated.parent,
        [
            call("eval_summary", run_id="absent"),
            call("eval_gate_explain", decision_id="missing"),
            call("eval_compare", candidate="trial", baselines=["other"]),
        ],
    )
    assert all(item["result"]["isError"] for item in results)


def test_pending_wal_never_replayed_or_modified(populated: Path) -> None:
    Path(str(populated) + "-wal").write_bytes(b"pending")
    before = snapshot(populated.parent)
    result = exchange(populated.parent, [call("eval_history")])[0]["result"]
    assert result["isError"] and "pending" in result["content"][0]["text"]
    assert snapshot(populated.parent) == before


def test_invalid_utf8_isolated_to_one_frame(tmp_path: Path) -> None:
    stream = io.BytesIO(b"\xff\n" + json.dumps(request("ping")).encode() + b"\n")
    output = io.BytesIO()
    serve(tmp_path / "missing.db", stream, output)
    bad, good = [json.loads(line) for line in output.getvalue().splitlines()]
    assert bad["error"]["code"] == -32700
    assert good["result"] == {}


def test_notifications_produce_no_frames(tmp_path: Path) -> None:
    notification = call("eval_history")
    del notification["id"]
    proc = invoke(tmp_path, "mcp", stdin=json.dumps(notification) + "\n")
    assert proc.returncode == 0 and proc.stdout == proc.stderr == ""
    assert not snapshot(tmp_path)
