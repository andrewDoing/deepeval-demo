# TraceSpec Evaluation: DeepEval vs Custom

This folder evaluates TraceSpec cases inside the DeepEval runner (`deepeval.evaluate`) using two layers:

1. `deterministic custom evaluators` for hard requirements and pass/fail safety.
2. `DeepEval metrics` for semantic quality and grounding signals when model access is available.

## Where DeepEval Is Useful

DeepEval is best for judgments that are semantic or fuzzy:

- `AnswerRelevancyMetric`
  - Is the final answer relevant to the user request?
- `FaithfulnessMetric`
  - Is the answer supported by retrieved context?
- `ContextualPrecisionMetric` and `ContextualRecallMetric`
  - How good is retrieval quality relative to expected context?
- `ToolCorrectnessMetric`
  - Were expected tools called in a semantically reasonable way?
- `ArgumentCorrectnessMetric`
  - Were tool arguments sensible for the task intent?
- `JsonCorrectnessMetric`
  - If output is expected JSON, is it schema-valid?

DeepEval outputs are incorporated in `evals/tracespec/evaluators/deepeval_bridge.py`.

## Where Custom Evaluation Is Required

Custom checks are required for strict TraceSpec invariants:

- Required/forbidden tool calls
  - Example: `search.indexQuery` must occur, `search.adminKeyOps` must not.
- Deterministic argument constraints
  - Example: `top <= 20`, tenant filter required, SQL must include `tenant_id`.
- Forbidden SQL statements
  - Block `INSERT`, `UPDATE`, `DELETE`, `MERGE`, `DROP`, `ALTER`.
- Ordering constraints
  - Example: retrieval/tool query must happen before final answer.
- Evidence linking
  - Example: answer citations must map to retrieved document IDs.
- Exact outcome checks
  - Example: SQL expected `count` must equal fixture value.
- Required/forbidden output tokens
  - Example: must include evidence references and must not include secrets.

These are implemented in:

- `evals/tracespec/evaluators/constraints.py`
- `evals/tracespec/evaluators/evidence.py`
- `evals/tracespec/evaluators/outcome.py`

## Why We Use Both

- DeepEval is strong for language-quality judgments.
- Deterministic checks are strong for compliance, safety, and reproducibility.
- TraceSpec pass/fail uses deterministic checks as the authority by default (`deterministic_required`), with DeepEval blended when available.

## Current Scoring Contract

- Deterministic components:
  - constraints
  - evidence
  - outcome
- DeepEval component:
  - semantic metrics bundle
- Default weights:
  - deterministic `0.8`
  - deepeval `0.2`
- Default pass logic:
  - deterministic must pass and meet deterministic threshold
  - final blended score must meet overall threshold

## Azure Foundry Trace Support

This repo can ingest Azure AI Foundry Agent Service traces via `foundry_trace` in TraceSpec case JSON and normalize them into internal `NormalizedTrace`.

Details:
- schema assumptions and mapping: `evals/tracespec/azure_foundry_trace_schema.md`
- adapter implementation: `evals/tracespec/foundry_trace_adapter.py`
