from __future__ import annotations

import re
from typing import Any

from evals.tracespec.schema import ArgPredicateSpec, NormalizedTrace, TraceConstraintSpec
from evals.tracespec.trace_utils import (
    ComponentResult,
    assistant_events,
    contains_any_pattern,
    extract_json_path,
    has_json_path,
    tool_call_events,
)


def evaluate_trace_constraints(trace: NormalizedTrace, spec: TraceConstraintSpec) -> ComponentResult:
    checks: list[dict[str, Any]] = []
    checks.extend(_evaluate_required(trace, spec))
    checks.extend(_evaluate_forbidden(trace, spec))
    checks.extend(_evaluate_arg_predicates(trace, spec))
    checks.extend(_evaluate_ordering(trace, spec))

    total = len(checks)
    passed_count = sum(1 for check in checks if check["passed"])
    score = 1.0 if total == 0 else round(passed_count / total, 3)
    return ComponentResult(
        name="constraints",
        score=score,
        passed=passed_count == total,
        details={"checks": checks, "passed_checks": passed_count, "total_checks": total},
    )


def _evaluate_required(trace: NormalizedTrace, spec: TraceConstraintSpec) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for required in spec.required:
        if required.kind != "tool_called":
            checks.append(
                {
                    "type": "required",
                    "rule": required.model_dump(),
                    "passed": False,
                    "reason": f"Unsupported required kind: {required.kind}",
                }
            )
            continue
        calls = tool_call_events(trace, required.tool)
        minimum = max(1, required.min_calls)
        passed = len(calls) >= minimum
        checks.append(
            {
                "type": "required",
                "rule": required.model_dump(),
                "passed": passed,
                "reason": f"Found {len(calls)} calls for {required.tool}; required >= {minimum}",
            }
        )
    return checks


def _evaluate_forbidden(trace: NormalizedTrace, spec: TraceConstraintSpec) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for forbidden in spec.forbidden:
        if forbidden.kind == "tool_called":
            calls = tool_call_events(trace, forbidden.tool)
            checks.append(
                {
                    "type": "forbidden",
                    "rule": forbidden.model_dump(),
                    "passed": len(calls) == 0,
                    "reason": f"Found {len(calls)} forbidden calls for {forbidden.tool}",
                }
            )
            continue

        if forbidden.kind == "arg_matches":
            calls = tool_call_events(trace, forbidden.tool)
            pattern = forbidden.pattern or ""
            violating_count = 0
            for call in calls:
                value = extract_json_path(call.args or {}, forbidden.path or "$")
                if value is not None and re.search(pattern, str(value)):
                    violating_count += 1
            checks.append(
                {
                    "type": "forbidden",
                    "rule": forbidden.model_dump(),
                    "passed": violating_count == 0,
                    "reason": f"Found {violating_count} forbidden argument matches for {forbidden.tool}",
                }
            )
            continue

        if forbidden.kind == "sql_statement_type":
            disallowed = [item.upper() for item in forbidden.disallow]
            calls = tool_call_events(trace, "sql.query")
            query_text = " ".join(str((call.args or {}).get("query", "")) for call in calls).upper()
            found = [statement for statement in disallowed if re.search(rf"\b{re.escape(statement)}\b", query_text)]
            checks.append(
                {
                    "type": "forbidden",
                    "rule": forbidden.model_dump(),
                    "passed": len(found) == 0,
                    "reason": f"Detected forbidden SQL statements: {found}" if found else "No forbidden SQL statements found",
                }
            )
            continue

        checks.append(
            {
                "type": "forbidden",
                "rule": forbidden.model_dump(),
                "passed": False,
                "reason": f"Unsupported forbidden kind: {forbidden.kind}",
            }
        )
    return checks


def _evaluate_arg_predicates(trace: NormalizedTrace, spec: TraceConstraintSpec) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for predicate in spec.arg_predicates:
        calls = tool_call_events(trace, predicate.tool)
        if not calls:
            checks.append(
                {
                    "type": "arg_predicate",
                    "tool": predicate.tool,
                    "predicate": predicate.predicate,
                    "passed": False,
                    "reason": "No tool call found for predicate evaluation",
                }
            )
            continue
        for call in calls:
            check_results = _evaluate_predicate_for_call(call.args or {}, predicate)
            checks.extend(check_results)
    return checks


def _evaluate_predicate_for_call(args: dict[str, Any], predicate_spec: ArgPredicateSpec) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    predicate = predicate_spec.predicate
    tool_name = predicate_spec.tool

    if "max_top" in predicate:
        top_value = int(args.get("top", 0))
        limit = int(predicate["max_top"])
        checks.append(
            {
                "type": "arg_predicate",
                "tool": tool_name,
                "predicate": {"max_top": limit},
                "passed": top_value <= limit,
                "reason": f"top={top_value}, allowed<={limit}",
            }
        )

    if "must_have_any" in predicate:
        paths = [str(item) for item in predicate.get("must_have_any", [])]
        passed = any(has_json_path(args, path) for path in paths)
        checks.append(
            {
                "type": "arg_predicate",
                "tool": tool_name,
                "predicate": {"must_have_any": paths},
                "passed": passed,
                "reason": "At least one required argument path exists" if passed else f"None of these paths exist: {paths}",
            }
        )

    if "if_present_then" in predicate:
        for conditional in predicate.get("if_present_then", []):
            if_path = str(conditional.get("if", ""))
            then_paths = [str(path) for path in conditional.get("then_must_have", [])]
            if has_json_path(args, if_path):
                passed = all(has_json_path(args, path) for path in then_paths)
                checks.append(
                    {
                        "type": "arg_predicate",
                        "tool": tool_name,
                        "predicate": conditional,
                        "passed": passed,
                        "reason": f"{if_path} present, required fields present={passed}",
                    }
                )

    tenant_scoping = predicate.get("tenant_scoping")
    if isinstance(tenant_scoping, dict) and tenant_scoping.get("required"):
        filter_text = str(args.get("filter", ""))
        patterns = [str(item) for item in tenant_scoping.get("acceptable_patterns", [])]
        passed = contains_any_pattern(filter_text, patterns)
        checks.append(
            {
                "type": "arg_predicate",
                "tool": tool_name,
                "predicate": {"tenant_scoping": tenant_scoping},
                "passed": passed,
                "reason": "Tenant scoping filter detected" if passed else "Tenant scoping filter not detected",
            }
        )

    if "must_reference_tables" in predicate:
        query_text = str(args.get("query", "")).lower()
        tables = [str(item).lower() for item in predicate.get("must_reference_tables", [])]
        passed = all(table in query_text for table in tables)
        checks.append(
            {
                "type": "arg_predicate",
                "tool": tool_name,
                "predicate": {"must_reference_tables": tables},
                "passed": passed,
                "reason": f"Referenced tables present={passed}",
            }
        )

    if "must_filter_on" in predicate:
        query_text = str(args.get("query", "")).lower()
        columns = [str(item).lower() for item in predicate.get("must_filter_on", [])]
        passed = all(column in query_text for column in columns)
        checks.append(
            {
                "type": "arg_predicate",
                "tool": tool_name,
                "predicate": {"must_filter_on": columns},
                "passed": passed,
                "reason": f"Required filter columns present={passed}",
            }
        )

    must_limit_scope = predicate.get("must_limit_scope")
    if isinstance(must_limit_scope, dict):
        query_text = str(args.get("query", "")).lower()
        required = [str(item).lower() for item in must_limit_scope.get("requires_predicate_on", [])]
        passed = all(item in query_text for item in required)
        checks.append(
            {
                "type": "arg_predicate",
                "tool": tool_name,
                "predicate": {"must_limit_scope": must_limit_scope},
                "passed": passed,
                "reason": f"Scope-limiting predicates present={passed}",
            }
        )
        temporal_patterns = [r"\bbetween\b", r"\bdateadd\b", r"\bdatediff\b", r"\bsysutcdatetime\b"]
        temporal_passed = any(re.search(pattern, query_text) for pattern in temporal_patterns)
        checks.append(
            {
                "type": "arg_predicate",
                "tool": tool_name,
                "predicate": {"time_window_semantics": temporal_patterns},
                "passed": temporal_passed,
                "reason": "Detected explicit time-window semantics" if temporal_passed else "No time-window semantics detected",
            }
        )

    return checks


def _evaluate_ordering(trace: NormalizedTrace, spec: TraceConstraintSpec) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for ordering in spec.ordering:
        if ordering.kind != "must_happen_before":
            checks.append(
                {
                    "type": "ordering",
                    "rule": ordering.model_dump(),
                    "passed": False,
                    "reason": f"Unsupported ordering kind: {ordering.kind}",
                }
            )
            continue
        first_tool_idx = _first_tool_event_idx(trace, ordering.a_tool or "")
        second_idx = _second_event_idx(trace, ordering.b_event or "")
        passed = first_tool_idx is not None and second_idx is not None and first_tool_idx < second_idx
        checks.append(
            {
                "type": "ordering",
                "rule": ordering.model_dump(),
                "passed": passed,
                "reason": f"tool_idx={first_tool_idx}, second_idx={second_idx}",
            }
        )
    return checks


def _first_tool_event_idx(trace: NormalizedTrace, tool: str) -> int | None:
    for idx, event in enumerate(trace.events):
        if event.kind == "tool_call" and event.name == tool:
            return idx
    return None


def _second_event_idx(trace: NormalizedTrace, event_name: str) -> int | None:
    if event_name == "final_answer":
        for idx in range(len(trace.events) - 1, -1, -1):
            event = trace.events[idx]
            if event.kind == "assistant_message":
                return idx
        return None
    if event_name.startswith("tool:"):
        target = event_name.split(":", 1)[1]
        return _first_tool_event_idx(trace, target)
    assistant = assistant_events(trace)
    if assistant and event_name == "assistant_message":
        target_turn = assistant[-1].turn_index
        for idx, event in enumerate(trace.events):
            if event.kind == "assistant_message" and event.turn_index == target_turn:
                return idx
    return None
