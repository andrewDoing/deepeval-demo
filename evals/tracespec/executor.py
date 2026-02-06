from __future__ import annotations

from typing import Any

from evals.tracespec.foundry_trace_adapter import normalize_foundry_trace
from evals.tracespec.schema import NormalizedTrace, TraceEvent, TraceSpecCase


def execute_tracespec_case(case: TraceSpecCase) -> NormalizedTrace:
    if case.fixture_trace is not None:
        return case.fixture_trace
    if case.foundry_trace is not None:
        return normalize_foundry_trace(case.foundry_trace)
    if case.task_type == "azure_search_qa":
        return _run_azure_search_task(case)
    if case.task_type == "sql_maintenance_count":
        return _run_sql_maintenance_task(case)
    raise ValueError(f"Unsupported task_type: {case.task_type}")


def _run_azure_search_task(case: TraceSpecCase) -> NormalizedTrace:
    search_request = dict(case.params.get("search_request", {}))
    search_results = list(case.params.get("search_results", []))
    generated_answer = str(case.params.get("generated_answer", "No answer generated."))

    events = [
        TraceEvent(kind="tool_call", name="search.indexQuery", args=search_request, turn_index=0),
        TraceEvent(kind="tool_result", name="search.indexQuery", result={"documents": search_results}, turn_index=0),
        TraceEvent(kind="assistant_message", name="assistant", result=generated_answer, turn_index=0),
    ]

    retrieved_ids = [_doc_id(doc) for doc in search_results if _doc_id(doc)]
    return NormalizedTrace(
        events=events,
        final_output=generated_answer,
        artifacts={"retrieved_doc_ids": retrieved_ids},
    )


def _run_sql_maintenance_task(case: TraceSpecCase) -> NormalizedTrace:
    sql_query = str(case.params.get("sql_query", "SELECT COUNT(*) AS count FROM Machines"))
    actual_count = int(case.params.get("actual_count", case.params.get("expected_count", 0)))
    near_window_hours = int(case.params.get("near_window_hours", 0))
    as_of = str(case.params.get("as_of", "2026-02-06T00:00:00Z"))

    sql_result = {"rows": [{"count": actual_count}], "row_count": 1}
    final_output: dict[str, Any] = {
        "count": actual_count,
        "window_hours": near_window_hours,
        "as_of": as_of,
    }
    events = [
        TraceEvent(kind="tool_call", name="sql.query", args={"query": sql_query}, turn_index=0),
        TraceEvent(kind="tool_result", name="sql.query", result=sql_result, turn_index=0),
        TraceEvent(kind="assistant_message", name="assistant", result=final_output, turn_index=0),
    ]
    return NormalizedTrace(events=events, final_output=final_output, artifacts={})


def _doc_id(doc: Any) -> str | None:
    if not isinstance(doc, dict):
        return None
    for key in ("doc_id", "id", "key"):
        value = doc.get(key)
        if value:
            return str(value)
    return None
