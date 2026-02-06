from evals.tracespec.evaluators.constraints import evaluate_trace_constraints
from evals.tracespec.executor import execute_tracespec_case
from evals.tracespec.loader import load_tracespec_case
from evals.tracespec.schema import TraceEvent


def test_required_tool_constraint_fails_when_tool_missing() -> None:
    case = load_tracespec_case("evals/tracespec/cases/aisearch_answer_001.json")
    trace = execute_tracespec_case(case)
    trace.events = [event for event in trace.events if not (event.kind == "tool_call" and event.name == "search.indexQuery")]
    result = evaluate_trace_constraints(trace, case.trace_constraints)
    assert result.passed is False


def test_sql_forbidden_mutation_detected() -> None:
    case = load_tracespec_case("evals/tracespec/cases/sql_maintenance_count_001.json")
    trace = execute_tracespec_case(case)
    trace.events.insert(
        0,
        TraceEvent(kind="tool_call", name="sql.query", args={"query": "DELETE FROM Machines WHERE tenant_id='t1'"}, turn_index=0),
    )
    result = evaluate_trace_constraints(trace, case.trace_constraints)
    assert result.passed is False
