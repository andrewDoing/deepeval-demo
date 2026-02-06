from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from evals.tracespec.schema import NormalizedTrace, TraceEvent


@dataclass
class ComponentResult:
    name: str
    score: float
    passed: bool
    details: dict[str, Any]


def tool_call_events(trace: NormalizedTrace, tool_name: str | None = None) -> list[TraceEvent]:
    calls = [event for event in trace.events if event.kind == "tool_call"]
    if tool_name is None:
        return calls
    return [event for event in calls if event.name == tool_name]


def tool_result_events(trace: NormalizedTrace, tool_name: str | None = None) -> list[TraceEvent]:
    results = [event for event in trace.events if event.kind == "tool_result"]
    if tool_name is None:
        return results
    return [event for event in results if event.name == tool_name]


def assistant_events(trace: NormalizedTrace) -> list[TraceEvent]:
    return [event for event in trace.events if event.kind == "assistant_message"]


def extract_json_path(obj: Any, path: str) -> Any:
    if path in ("$", "", None):
        return obj
    if not path.startswith("$."):
        return None

    cursor = obj
    parts = path[2:].split(".")
    for part in parts:
        if not part:
            return None
        index_match = re.match(r"^([a-zA-Z0-9_]+)\[(\d+)\]$", part)
        if index_match:
            key = index_match.group(1)
            idx = int(index_match.group(2))
            if not isinstance(cursor, dict) or key not in cursor:
                return None
            array_value = cursor.get(key)
            if not isinstance(array_value, list) or idx >= len(array_value):
                return None
            cursor = array_value[idx]
            continue
        if isinstance(cursor, dict) and part in cursor:
            cursor = cursor[part]
        else:
            return None
    return cursor


def has_json_path(obj: Any, path: str) -> bool:
    return extract_json_path(obj, path) is not None


def contains_any_pattern(value: str, patterns: list[str]) -> bool:
    return any(re.search(pattern, value, re.IGNORECASE) for pattern in patterns)
