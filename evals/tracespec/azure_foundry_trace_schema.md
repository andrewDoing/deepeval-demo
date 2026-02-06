# Azure Foundry Agent Service Trace Schema Support

This demo now supports ingesting Azure AI Foundry Agent Service traces and normalizing them for TraceSpec evaluation.

## Official schema conventions used

Based on Microsoft Learn's tracing guidance for Azure AI Foundry Agent Service, we map these span names:

- `execute_task`
- `invoke_agent`
- `execute_tool`
- `agent_to_agent_interaction`
- `agent.state.management`
- `agent_planning`
- `agent orchestration`

Key attributes/events used by the adapter:

- `tool_definitions`
- `llm_spans`
- `tool.call.arguments`
- `tool.call.results`
- event name: `Evaluation` (with attributes like `name`, `error.type`, `label`)

## Supported input payload shapes

The adapter accepts either:

1. Direct span list:
- `{"spans": [...]}`

2. OTLP-like JSON:
- `{"resourceSpans":[{"scopeSpans":[{"spans":[...]}]}]}`
- snake_case variants are also accepted.

## How it maps to this repo's normalized schema

`execute_tool` spans (or spans with `tool.call.arguments/results`) become:

- `TraceEvent(kind="tool_call", name=<tool_name>, args=<parsed arguments>)`
- `TraceEvent(kind="tool_result", name=<tool_name>, result=<parsed result>)`

Foundry span names become:

- `TraceEvent(kind="system_marker", name=<span_name>, metadata=<span_attributes>)`

Foundry `Evaluation` events become:

- `TraceEvent(kind="system_marker", name="event:Evaluation", metadata=<event_attributes>)`
- plus copied into `NormalizedTrace.artifacts["evaluation_events"]`

Final output resolution priority:

1. top-level trace `final_output` / `output` / `result`
2. last `assistant_message`
3. last `tool_result`

## Implementation

- Adapter: `evals/tracespec/foundry_trace_adapter.py`
- Execution hook: `evals/tracespec/executor.py`
- Case field: `foundry_trace` in `evals/tracespec/schema.py`
- Example fixture: `evals/tracespec/cases/aisearch_foundry_trace_001.json`

## Source

- Microsoft Learn: Trace your agent and threads in Azure AI Foundry Agent Service  
  https://learn.microsoft.com/en-us/azure/ai-foundry/agents/how-to/trace
