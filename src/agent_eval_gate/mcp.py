"""Read-only, newline-delimited MCP over standard input and output."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import BinaryIO

from . import __version__
from ._json import Data, array, canonical, fields, identifier, integer, mapping, parse_json
from .gate import evaluate
from .ledger import Ledger

_PROTOCOLS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
_STRING = {"type": "string", "minLength": 1}


def _tool(name: str, description: str, parameters: Data, required: list[str]) -> Data:
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": parameters,
            "required": required,
            "additionalProperties": False,
        },
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    }


_TOOLS = [
    _tool(
        "eval_summary", "Read one run and its case scorecards.", {"run_id": _STRING}, ["run_id"]
    ),
    _tool(
        "eval_compare",
        "Preview a comparison under the default gate policy without recording a decision.",
        {"candidate": _STRING, "baselines": {"type": "array", "items": _STRING, "minItems": 1}},
        ["candidate", "baselines"],
    ),
    _tool(
        "eval_gate_explain",
        "Read a stored decision, its thresholds and blockers by decision ID.",
        {"decision_id": _STRING},
        ["decision_id"],
    ),
    _tool(
        "eval_history",
        "List recent runs, newest first.",
        {"limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20}},
        [],
    ),
]


def _arguments(params: Data) -> tuple[str, Data]:
    fields(params, "tools/call", {"name"}, {"arguments", "_meta"})
    name = params["name"]
    tool = next((item for item in _TOOLS if item["name"] == name), None)
    if tool is None:
        raise ValueError("unknown tool")
    args = mapping(params.get("arguments", {}), "arguments")
    schema = tool["inputSchema"]
    fields(args, "arguments", set(schema["required"]), set(schema["properties"]))
    for key, value in args.items():
        if key == "limit":
            if integer(value, key, minimum=1) > 100:
                raise ValueError("limit must be at most 100")
        elif key == "baselines":
            for run_id in array(value, key, nonempty=True):
                identifier(run_id, "baseline")
        else:
            identifier(value, key)
    return name, args


def _call(path: Path, name: str, args: Data) -> Data:
    with Ledger(path, read_only=True) as ledger:
        if name == "eval_summary":
            return ledger.get_run(args["run_id"]).to_dict()
        if name == "eval_compare":
            candidate = ledger.get_run(args["candidate"])
            baselines = [ledger.get_run(key) for key in args["baselines"]]
            return evaluate(candidate, baselines).to_dict()
        if name == "eval_gate_explain":
            return ledger.get_decision(args["decision_id"])
        if name == "eval_history":
            return {"runs": ledger.history(args.get("limit", 20))}
        raise ValueError("unknown tool")


def _error(request_id: object, code: int, message: str) -> Data:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def handle(request: object, path: Path) -> Data | None:
    """Dispatch one JSON-RPC request. Notifications never produce output."""
    if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
        return _error(None, -32600, "Invalid Request")
    method = request.get("method")
    request_id = request.get("id")
    if (
        not isinstance(method, str)
        or isinstance(request_id, bool)
        or not isinstance(request_id, (str, int, type(None)))
    ):
        return _error(None, -32600, "Invalid Request")
    if "id" not in request:
        return None
    try:
        params = mapping(request.get("params", {}), "params")
        if method == "initialize":
            version = params.get("protocolVersion")
            result: Data = {
                "protocolVersion": version if version in _PROTOCOLS else _PROTOCOLS[0],
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "agent-eval-gate", "version": __version__},
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": _TOOLS}
        elif method == "tools/call":
            name, args = _arguments(params)
            try:
                data = _call(path, name, args)
                result = {
                    "content": [{"type": "text", "text": canonical(data)}],
                    "structuredContent": data,
                    "isError": False,
                }
            except (OSError, sqlite3.Error, ValueError, OverflowError) as exc:
                result = {"isError": True, "content": [{"type": "text", "text": str(exc)}]}
        else:
            return _error(request_id, -32601, "Method not found")
    except ValueError as exc:
        return _error(request_id, -32602, str(exc))
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def serve(path: Path, stdin: BinaryIO, stdout: BinaryIO) -> None:
    for line in stdin:
        response: Data | None
        try:
            request = parse_json(line.decode("utf-8"))
        except (ValueError, RecursionError, OverflowError):
            response = _error(None, -32700, "Parse error")
        else:
            try:
                response = handle(request, path)
            except Exception:
                # One bad ledger record or request must not end a long-lived session.
                response = _error(
                    request.get("id") if isinstance(request, dict) else None,
                    -32603,
                    "Internal error",
                )
        if response is not None:
            stdout.write(canonical(response).encode("utf-8") + b"\n")
            stdout.flush()
