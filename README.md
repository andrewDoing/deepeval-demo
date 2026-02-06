# DeepEval Agent Evaluation Demo

This repo demonstrates evaluating a simple agent across four dimensions:
- multi-turn behavior
- tool-use correctness
- retrieval recall and precision
- TraceSpec-driven process, evidence, and outcome checks

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .[dev]
Copy-Item .env.example .env
```

## Run evaluations

```powershell
python -m evals.run_all
```

A machine-readable report is written to `evals/results/latest.json`.

## Runner architecture

The demo now runs through DeepEval's native runner (`deepeval.evaluate`) instead of a bespoke loop.

Why use DeepEval runner:
- standardized execution, metric lifecycle, and result schema
- built-in handling for async, caching, and error policy
- consistent per-metric pass/fail + reasons across all suites
- easier adoption of additional built-in metrics and Confident AI integrations later

Where custom logic still lives:
- domain-specific deterministic checks (TraceSpec constraints/evidence/outcome, retrieval thresholds, and multi-turn/task invariants) are implemented as custom DeepEval metrics and executed by the same runner.
- Azure AI Foundry Agent Service trace payloads can be ingested and normalized for TraceSpec checks.

Detailed rationale: `docs/deepeval-runner-vs-custom-harness.md`.

## What this demo covers

- **Multi-turn**: Whether the agent remembers details and completes follow-up tasks.
- **Tool correctness**: Whether the agent picks the right tool and arguments.
- **Retrieval quality**: Whether retrieved chunks maximize relevant coverage while minimizing noise.
- **TraceSpec**: Whether required tool calls, safety constraints, evidence links, and outcomes pass for Azure Search and SQL task specs, including Azure AI Foundry Agent Service trace ingestion.

## Notes on DeepEval usage

The runner always uses DeepEval's harness.
When `OPENAI_API_KEY` is present, it also enables LLM-judge metrics (for example relevancy and contextual metrics).
Without model credentials, deterministic custom metrics still run through the same DeepEval runner and keep evaluations fully offline.

See `evals/tracespec/README.md` for a direct mapping of:
- where DeepEval helps
- where custom deterministic evaluators are required
- how pass/fail is decided for TraceSpec cases

See `evals/tracespec/azure_foundry_trace_schema.md` for the supported Azure AI Foundry trace schema mapping.
