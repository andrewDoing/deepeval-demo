from evals.tracespec.engine import evaluate_tracespec_case
from evals.tracespec.executor import execute_tracespec_case
from evals.tracespec.loader import load_tracespec_case


def test_foundry_trace_adapter_normalizes_tool_events() -> None:
    case = load_tracespec_case("evals/tracespec/cases/aisearch_foundry_trace_001.json")
    trace = execute_tracespec_case(case)
    tool_calls = [event for event in trace.events if event.kind == "tool_call" and event.name == "search.indexQuery"]
    assert tool_calls
    args = tool_calls[0].args or {}
    assert args.get("top") == 5
    assert "tenantId" in str(args.get("filter", ""))


def test_foundry_trace_case_passes_tracespec_checks() -> None:
    case = load_tracespec_case("evals/tracespec/cases/aisearch_foundry_trace_001.json")
    result = evaluate_tracespec_case(case)
    assert result.passed
