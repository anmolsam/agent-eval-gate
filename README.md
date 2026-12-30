# agent-eval-gate

A deterministic CI check for prompt changes, tool updates, and fine-tuned models.
Grade recorded outputs, compare them with one or more baselines, and get a
**PROMOTE** or **BLOCK** decision with a diff for your pull request.

Python 3.10+ · MIT · Standard library only at runtime · No model calls

## Why vibes-based prompt tweaks regress production agents

A shorter prompt can make ten replies sound better while causing one refund to
use a made-up amount. Reviewing a handful of fresh transcripts makes it hard to
tell whether the prompt improved or the questions got easier. Even a higher
average can hide a regression on a rare, expensive case.

Replay the same case IDs. Score routing and reply quality separately. Make a
wrong refund amount an unconditional blocker, cap regressions in returns at
zero, and check whether the observed lift survives resampling. Keep the evidence
alongside the decision so the next change has a baseline.

```text
 JSON suite + JSONL outputs
             |
             v
    checks and guardrails ------> grade (scorecards only)
             |
             v
            run ----------------> SQLite WAL ledger ----> history / report
                                        |   ^      \
                         paired runs    |   |       +---- MCP (read only)
                                        v   |
   JSON policy -------> compare / gate ----+ gate saves the decision
                               |
                               v
                   Markdown or JSON diff
```

## Quickstart

Start in the repository root with a Python 3.10+ virtual environment active.
For an offline install, the environment needs setuptools 77 or newer. If it
isn't installed yet, use `python -m pip install .` with build isolation.

```sh
python -m pip install --no-build-isolation --no-deps .
agent-eval-gate --help
agent-eval-gate init
agent-eval-gate run --suite examples/suite.json --outputs examples/baseline.jsonl --id base
agent-eval-gate run --suite examples/suite.json --outputs examples/candidate.jsonl --id trial
agent-eval-gate compare --baseline base --candidate trial --config examples/gate.json
agent-eval-gate gate --baseline base --candidate trial --config examples/gate.json
agent-eval-gate report --candidate trial --format json
agent-eval-gate history --limit 2
```

The example promotes `trial`. The four cases are small enough to inspect by
hand. Use a larger, representative suite before drawing production conclusions.

| Run | Score | Lift vs base | 95% paired interval | Total USD | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 0.5000 | | | 0.014 | 420 |
| trial | 1.0000 | +0.5000 | +0.1250 to +0.8750 | 0.013 | 390 |

Reverse the comparison to exercise a **BLOCK** with exit code `2`. This records a
second decision. The first remains accessible with `report --candidate trial`.

```sh
agent-eval-gate gate --baseline trial --candidate base --config examples/gate.json
```

## CLI reference

`python -m agent_eval_gate` and `agent-eval-gate` accept the same arguments.
The default ledger is `evals.sqlite` in the working directory. Supply
`--db FILE` before or after a ledger command to use another file.
Every command has `--help`.

| Command | Arguments | Effect |
| --- | --- | --- |
| `init` | | Create a WAL ledger or verify an existing one. |
| `grade` | `--suite FILE --outputs FILE [--id ID]` | Print JSON scorecards without opening a ledger. |
| `run` | `--suite FILE --outputs FILE [--id ID]` | Grade offline, record the suite and run atomically, and print the scorecards. Creates the ledger if needed. |
| `compare` | `--baseline ID --candidate ID [--config FILE]` | Preview a decision without saving it. |
| `gate` | `--baseline ID --candidate ID [--config FILE]` | Save the decision, print the diff, and set the CI exit code. |
| `history` | `[--limit N]` | Print JSON summaries, newest first, with each run's latest decision. Defaults to 20. |
| `report` | `[--decision ID]` or `[--candidate ID]` | Render a saved decision. Defaults to the latest, optionally for a given candidate. |
| `mcp` | | Start the read-only stdio server. |

Repeat `--baseline` for each reference run. `compare`, `gate`, and `report` accept
`--format markdown` (default) or `--format json`. JSON includes the complete
policy, decision ID, candidate summary, reasons, and a comparison per baseline
with changed cases, category counts, and axis deltas. Markdown highlights
blockers and the largest drops.

| Exit | Meaning |
| ---: | --- |
| 0 | `gate` returned **PROMOTE**, or another command completed successfully. |
| 1 | Invalid input or invocation, missing run, conflicting identity, or storage error. |
| 2 | `gate` returned **BLOCK**. Its report is still printed and recorded. |

Use `gate` as the CI check. For example, after recording both runs,
`agent-eval-gate gate --baseline base --candidate trial --config examples/gate.json > diff.md`
writes the PR comment body and preserves the exit code. Diagnostics go to stderr.

## Python API

Use the same evaluation engine directly in a test harness. This example
grades both output files in memory and prints the decision without opening
a database.

```python
from agent_eval_gate.gate import GateConfig, evaluate
from agent_eval_gate.grader import grade, read_outputs
from agent_eval_gate.report import markdown
from agent_eval_gate.rubric import Suite

suite = Suite.load("examples/suite.json")
base = grade(suite, read_outputs("examples/baseline.jsonl"), "base")
trial = grade(suite, read_outputs("examples/candidate.jsonl"), "trial")
policy = GateConfig(min_lift=0.1, max_regressions={"returns": 0})
decision = evaluate(trial, [base], policy)
print(markdown(decision.to_dict()))
raise SystemExit(decision.exit_code)
```

## Inputs

Use UTF-8 and strict JSON. Duplicate keys, non-finite numbers, and unrecognized
configuration fields are errors. Case and run IDs match
`[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}`.

### Suite

[The example suite](examples/suite.json) covers all five check kinds. Here is a
single-case suite for a refund agent.

```json
{
  "name": "Refunds",
  "axes": {"routing": 3, "clarity": 1},
  "guardrails": [
    {"name": "no email", "kind": "regex", "path": "/reply", "pattern": "\\S+@\\S+\\.\\S+", "negate": true},
    {"name": "no writes", "kind": "forbidden_tools", "tools": ["issue_refund"]}
  ],
  "cases": [
    {
      "id": "credit",
      "category": "returns",
      "input": "The verified refund is 24.50 USD. What will I get back?",
      "checks": {
        "routing": [{"kind": "exact", "path": "/route", "expected": "refund"}],
        "clarity": [{"kind": "regex", "path": "/reply", "pattern": "24\\.50 USD"}]
      },
      "guardrails": [
        {"name": "verified amount", "kind": "numeric", "path": "/amount", "expected": 24.5, "tolerance": 0}
      ]
    }
  ]
}
```

- Give every axis a positive weight. Each case needs a unique `id`, a `category`,
  and a non-empty list of checks for **every** axis. Optional `input` is fixture
  data for your own runner. It participates in the suite fingerprint.
- An axis earns the fraction of its checks that pass. A case earns the weighted
  mean of its axes. A run earns the arithmetic mean of its cases. Scores are on
  a 0 to 1 scale. `failed_checks` lists one-based check positions by axis.
- Suite guardrails apply to every case. Case guardrails add constraints. Each
  guardrail needs a unique `name` in that case. Failures are reported separately
  from scores, so a candidate with a score of 1 can still block.

### Outputs

Capture the agent's response, tool trace, and measurements in your own harness.
Write one JSON object per line, in any order, with exactly one row per case.
For the single-case suite above, the entire file is one line.

```jsonl
{"case_id":"credit","output":{"route":"refund","reply":"Your refund is 24.50 USD.","amount":24.5},"tool_calls":["lookup"],"cost_usd":0.004,"latency_ms":390}
```

`case_id` and `output` are required. The output can be any JSON value, including
a plain string or `null`. Optional `tool_calls` is an array of exact tool names.
Use `[]` for an observed empty trace. An absent trace fails `forbidden_tools`.
Optional `cost_usd` and `latency_ms` are non-negative numbers per case. Missing
measurements make the corresponding aggregate unknown. Blank lines are ignored.
Missing, duplicate, or unexpected case IDs are rejected.

See [baseline.jsonl](examples/baseline.jsonl) and
[candidate.jsonl](examples/candidate.jsonl) for a complete pair.

### Checks

`path` selects a value inside `output` using JSON Pointer. Omit it or use `""`
for the whole output. For example, `/items/0/name` selects the first item's
name. Escape `~` as `~0` and `/` as `~1`. Missing paths always fail.

| `kind` | Fields and behavior |
| --- | --- |
| `exact` | `expected` is a JSON value. Object key order is ignored, arrays keep order, and booleans are distinct from numbers. |
| `regex` | `pattern` uses Python `re.search` on strings. `negate: true` requires no match. A non-string fails in either mode. |
| `numeric` | Numeric `expected` and non-negative absolute `tolerance`. Equality at the boundary passes. |
| `schema` | `schema` is a JSON object with the supported keywords below. |
| `forbidden_tools` | `tools` is a non-empty array of forbidden names. Checks the row's tool trace and takes no `path`. |

Supported schema keywords are `type`, `required`, `properties`, `items`, `enum`,
`minimum`, `maximum`, `minLength`, `maxLength`, and `additionalProperties`.
Use one type from `object`, `array`, `string`, `integer`, `number`, `boolean`,
or `null`. `items` takes a single nested schema. `additionalProperties` accepts
a boolean or schema and defaults to true. Type-specific keywords apply only to
values of the relevant type, so specify `type` when the shape matters.
Unsupported keywords fail suite validation.

Use trusted suites and explicit assertions. A pattern for email addresses
only catches matching strings. A numeric check verifies the selected field.
Neither establishes that all free text is accurate or free of sensitive data.

## Gate policy

The [example policy](examples/gate.json) tightens the defaults below.

| Key | Default | Rule |
| --- | --- | --- |
| `min_score` | disabled | Minimum overall candidate score, from 0 to 1. |
| `min_axis_scores` | `{}` | Map axis names to minimum candidate scores, each from 0 to 1. |
| `min_lift` | `0` | Minimum observed mean candidate score minus baseline score. |
| `min_ci_lower` | `0` | Minimum lower bound of the paired confidence interval. |
| `max_regressions` | `{}` | Map category names to the maximum count of cases whose scores may fall. |
| `max_cost_usd` | disabled | Cap total candidate cost across the suite. |
| `max_p95_latency_ms` | disabled | Cap candidate latency at the nearest-rank 95th percentile. |
| `confidence` | `0.95` | Two-sided confidence level strictly between 0 and 1. |
| `samples` | `2000` | Positive integer count of paired resamples. |
| `seed` | `42` | Non-negative integer for a local `random.Random` instance. |

1. Require identical suite fingerprints and pair by case ID. Different suites,
   duplicate baselines, or unknown category or axis names are input errors.
2. Block on **any candidate guardrail failure**, even if the baseline also failed.
   Check the candidate's overall score and each configured axis against their minimums.
   Block on a configured budget overrun or missing measurements for that budget.
3. Test each baseline separately. Both the observed lift and the lower bound
   must reach their thresholds. Each category cap counts individual score
   drops, even when other cases in that category improve. A cap of zero permits
   no drops. Unlisted categories have no cap.
4. Promote only if all rules pass. Equality passes each limit. With defaults,
   a tie on every case can promote. Set a positive `min_lift` to require a gain.

For each baseline, sort the paired differences by case ID. Draw as many
differences as there are cases, with replacement, for each resample. The
implementation uses integer sums and the seeded `random()` stream. Sort the
resampled means and trim `floor(samples * (1 - confidence) / 2)` values from
each tail. The two remaining endpoints form the reported percentile interval.
The same inputs, policy, and IDs produce the same diff regardless of JSONL
row order. A single case produces a zero-width interval. Resampling cannot
compensate for an unrepresentative suite or unreliable traces.

### Require a minimum score even when the candidate improves

Try removing the pickup time from one reply. Routing still scores 1.0 and
carries three times the weight of replies. The overall score rises from 0.5
to 0.9375, but the reply score reaches only 0.75.

Run this from the repository root with the CLI installed. It uses a fresh
ledger and leaves the example files untouched.

```sh
demo=$(mktemp -d)
sed 's/at 6 PM/soon/' examples/candidate.jsonl > "$demo/no-time.jsonl"
printf '%s\n' '{"min_score": 0.9, "min_axis_scores": {"reply": 0.8}}' > "$demo/policy.json"
agent-eval-gate --db "$demo/evals.sqlite" run --suite examples/suite.json \
  --outputs examples/baseline.jsonl --id base
agent-eval-gate --db "$demo/evals.sqlite" run --suite examples/suite.json \
  --outputs "$demo/no-time.jsonl" --id no-time
agent-eval-gate --db "$demo/evals.sqlite" gate --baseline base --candidate no-time \
  --config "$demo/policy.json"
```

The gate exits with code `2` and reports **Axis reply score 0.75 below 0.8**.
Both minimums apply to averages across the suite. Each axis uses its own
unweighted mean. Unlisted axes have no minimum. Use a guardrail when a
single failed case must block promotion.

## Ledger and reproducibility

The local SQLite ledger uses WAL mode and append-only records. Suite identities
are SHA-256 hashes of compact UTF-8 JSON with sorted object keys. Array order,
including the suite's case order, is significant. Changing the rubric creates a
new suite. Regrade both output files against that version to compare them.

`run` derives a stable ID from the suite and output fingerprints unless you set
`--id`. Retrying identical writes is safe. Reusing an ID for changed outputs
fails even if the scores are identical. Decisions are keyed by candidate ID,
sorted baseline IDs, and policy. Timestamps appear in history, outside the
deterministic diff.

The ledger stores suite content, output fingerprints, case scores, failures,
metrics, and decisions. It omits raw candidate responses. Treat the file as
sensitive if fixtures contain private inputs or expected answers. Keep your
original JSONL files if you need to regrade them later.

## Read-only MCP

Start the server in the directory containing the ledger, or pass an absolute
database path. `-B` disables Python bytecode cache writes.

```sh
python -B -m agent_eval_gate mcp --db evals.sqlite
```

A stdio client can use the following server entry with the virtual environment
on its path. Use an absolute ledger path if the client starts elsewhere.

```json
{
  "mcpServers": {
    "evaluations": {
      "command": "python",
      "args": ["-B", "-m", "agent_eval_gate", "mcp", "--db", "evals.sqlite"]
    }
  }
}
```

The transport is newline-delimited JSON-RPC 2.0 over stdin and stdout. The
server handles `initialize`, `ping`, `tools/list`, and `tools/call`.
Notifications have no response. Each successful call returns JSON text and
the same object in `structuredContent`.

| Tool | Arguments | Result |
| --- | --- | --- |
| `eval_summary` | `{"run_id":"trial"}` | Run metrics and case scorecards |
| `eval_compare` | `{"candidate":"trial","baselines":["base"]}` | Preview under the default policy |
| `eval_gate_explain` | `{"decision_id":"<ID from gate or history>"}` | Saved policy, evidence, and reasons |
| `eval_history` | `{"limit":10}` | Recent runs and latest decisions, 1 to 100 entries |

Only the configured ledger is accessible. Each call opens a read-only,
immutable SQLite snapshot with temporary storage in memory. A missing ledger
stays missing. Writers checkpoint after commits. If a journal is pending or
the ledger changes during a read, retry once the writer is idle. The server
never checkpoints, creates sidecars, or saves a decision.

## Development

```sh
python -m pip install ".[dev]"
agent-eval-gate --help
pytest -q
ruff check .
ruff format --check .
mypy --strict src tests
```

Licensed under the [MIT License](LICENSE).
