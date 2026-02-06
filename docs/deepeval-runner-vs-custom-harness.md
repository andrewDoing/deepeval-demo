# Why Use DeepEval Runner Instead Of A Custom Harness

This demo uses `deepeval.evaluate(...)` as the orchestration layer and keeps domain-specific checks as custom metrics.

## Why this is better than a custom loop for this repo

- Single execution model across all suites:
  - multi-turn
  - tool use
  - retrieval
  - TraceSpec
- Standardized metric lifecycle:
  - thresholds
  - success computation
  - reasons/errors
  - per-test metric rows
- Built-in runner controls:
  - async execution config
  - error handling policy
  - cache/display options
- Easier extension:
  - add built-in DeepEval metrics without changing orchestration
  - add custom deterministic metrics without inventing a second framework
- Better ecosystem compatibility:
  - aligns with DeepEval-native reporting and integration paths

## Why we still keep custom evaluation logic

TraceSpec requires strict deterministic checks DeepEval does not provide out-of-the-box:

- required/forbidden tool calls
- argument predicate checks (JSONPath-ish, regex, numeric constraints)
- ordering constraints
- evidence linkage checks
- exact outcome assertions

Those checks are implemented as custom `BaseMetric` classes and are still executed by the DeepEval runner.

## Practical outcome in this demo

- The runner is now DeepEval-native (`evals/deepeval_runner.py`).
- `evals/run_all.py` only orchestrates report generation and summary.
- Deterministic checks remain authoritative for TraceSpec pass/fail.
- LLM-judge metrics are enabled when `OPENAI_API_KEY` is available.
