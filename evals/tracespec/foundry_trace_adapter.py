from __future__ import annotations

import json
from typing import Any

from evals.tracespec.schema import NormalizedTrace, TraceEvent

# Azure AI Foundry Agent Service tracing span/event conventions.
_FOUNDRY_SPAN_NAMES = {
    "execute_task",
    "invoke_agent",
    "execute_tool",
    "agent_to_agent_interaction",
    "agent.state.management",
    "agent_planning",
    "agent orchestration",
    "agent_orchestration",
}


def normalize_foundry_trace(payload: dict[str, Any]) -> NormalizedTrace:
    spans = _collect_spans(payload)
    events: list[TraceEvent] = []
    artifacts: dict[str, Any] = {
        "source_schema": "azure_foundry_agent_service_tracing",
        "schema_span_names": sorted(_FOUNDRY_SPAN_NAMES),
        "evaluation_events": [],
    }
    trace_id = payload.get("traceId") or payload.get("trace_id")
    if trace_id:
        artifacts["trace_id"] = str(trace_id)

    for idx, span in enumerate(spans):
        span_name = str(span.get("name", "")).strip()
        attributes = _coerce_attributes(span.get("attributes"))
        span_events = _coerce_events(span.get("events"))

        if _is_tool_span(span_name, attributes):
            tool_name = _tool_name(span_name, attributes)
            tool_args = _tool_args(attributes)
            tool_result = _tool_result(attributes)
            events.append(
                TraceEvent(
                    kind="tool_call",
                    name=tool_name,
                    args=tool_args,
                    turn_index=idx,
                    metadata={"source_span": span_name},
                )
            )
            events.append(
                TraceEvent(
                    kind="tool_result",
                    name=tool_name,
                    result=tool_result,
                    turn_index=idx,
                    metadata={"source_span": span_name},
                )
            )

        if span_name in _FOUNDRY_SPAN_NAMES:
            events.append(
                TraceEvent(
                    kind="system_marker",
                    name=span_name,
                    result=None,
                    turn_index=idx,
                    metadata=attributes,
                )
            )

        assistant_output = _assistant_output(attributes)
        if assistant_output is not None:
            events.append(
                TraceEvent(
                    kind="assistant_message",
                    name="assistant",
                    result=assistant_output,
                    turn_index=idx,
                    metadata={"source_span": span_name},
                )
            )

        for span_event in span_events:
            event_name = str(span_event.get("name", ""))
            event_attrs = _coerce_attributes(span_event.get("attributes"))
            events.append(
                TraceEvent(
                    kind="system_marker",
                    name=f"event:{event_name}",
                    result=None,
                    turn_index=idx,
                    metadata=event_attrs,
                )
            )
            if event_name.lower() == "evaluation":
                artifacts["evaluation_events"].append(event_attrs)

    final_output = _final_output(payload, events)
    return NormalizedTrace(events=events, final_output=final_output, artifacts=artifacts)


def _collect_spans(payload: dict[str, Any]) -> list[dict[str, Any]]:
    direct_spans = payload.get("spans")
    if isinstance(direct_spans, list):
        return [span for span in direct_spans if isinstance(span, dict)]

    spans: list[dict[str, Any]] = []
    resource_spans = payload.get("resourceSpans") or payload.get("resource_spans") or []
    if not isinstance(resource_spans, list):
        return spans
    for resource in resource_spans:
        if not isinstance(resource, dict):
            continue
        scope_spans = resource.get("scopeSpans") or resource.get("scope_spans") or []
        if not isinstance(scope_spans, list):
            continue
        for scope in scope_spans:
            if not isinstance(scope, dict):
                continue
            scope_span_items = scope.get("spans") or []
            if not isinstance(scope_span_items, list):
                continue
            for span in scope_span_items:
                if isinstance(span, dict):
                    spans.append(span)
    return spans


def _coerce_attributes(attributes: Any) -> dict[str, Any]:
    if isinstance(attributes, dict):
        return {str(key): _decode_otel_value(value) for key, value in attributes.items()}
    if not isinstance(attributes, list):
        return {}

    decoded: dict[str, Any] = {}
    for item in attributes:
        if not isinstance(item, dict):
            continue
        key = item.get("key")
        if key is None:
            continue
        value = item.get("value")
        decoded[str(key)] = _decode_otel_value(value)
    return decoded


def _coerce_events(events: Any) -> list[dict[str, Any]]:
    if not isinstance(events, list):
        return []
    coerced: list[dict[str, Any]] = []
    for event in events:
        if isinstance(event, dict):
            coerced.append(event)
    return coerced


def _decode_otel_value(value: Any) -> Any:
    if not isinstance(value, dict):
        return _try_parse_json_string(value)

    if "stringValue" in value:
        return _try_parse_json_string(value.get("stringValue"))
    if "boolValue" in value:
        return bool(value.get("boolValue"))
    if "intValue" in value:
        try:
            return int(value.get("intValue"))
        except Exception:
            return value.get("intValue")
    if "doubleValue" in value:
        try:
            return float(value.get("doubleValue"))
        except Exception:
            return value.get("doubleValue")
    if "arrayValue" in value:
        items = value.get("arrayValue", {}).get("values", [])
        if not isinstance(items, list):
            return []
        return [_decode_otel_value(item) for item in items]
    if "kvlistValue" in value:
        kv_items = value.get("kvlistValue", {}).get("values", [])
        if not isinstance(kv_items, list):
            return {}
        obj: dict[str, Any] = {}
        for item in kv_items:
            if not isinstance(item, dict) or "key" not in item:
                continue
            obj[str(item["key"])] = _decode_otel_value(item.get("value"))
        return obj

    # Fallback for nested value wrappers.
    return {str(key): _decode_otel_value(val) for key, val in value.items()}


def _try_parse_json_string(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return text
    if not (text.startswith("{") or text.startswith("[") or text.startswith('"')):
        return text
    try:
        return json.loads(text)
    except Exception:
        return value


def _is_tool_span(span_name: str, attributes: dict[str, Any]) -> bool:
    if span_name == "execute_tool":
        return True
    return "tool.call.arguments" in attributes or "tool.call.results" in attributes


def _tool_name(span_name: str, attributes: dict[str, Any]) -> str:
    for key in (
        "tool.name",
        "gen_ai.tool.name",
        "tool",
        "azure.ai.agent.tool.name",
        "name",
    ):
        value = attributes.get(key)
        if value:
            return str(value)
    return span_name if span_name and span_name != "execute_tool" else "unknown_tool"


def _tool_args(attributes: dict[str, Any]) -> dict[str, Any]:
    args = attributes.get("tool.call.arguments")
    if isinstance(args, dict):
        return args
    if args is None:
        return {}
    return {"raw": args}


def _tool_result(attributes: dict[str, Any]) -> Any:
    result = attributes.get("tool.call.results")
    return result


def _assistant_output(attributes: dict[str, Any]) -> Any:
    for key in (
        "final_output",
        "output",
        "agent.response",
        "assistant.response",
        "response_text",
    ):
        if key in attributes and attributes[key] is not None:
            return attributes[key]

    llm_spans = attributes.get("llm_spans")
    if isinstance(llm_spans, list) and llm_spans:
        last = llm_spans[-1]
        if isinstance(last, dict):
            for key in ("output", "response", "content", "text"):
                if key in last:
                    return last[key]
    return None


def _final_output(payload: dict[str, Any], events: list[TraceEvent]) -> Any:
    for key in ("final_output", "output", "result"):
        if key in payload and payload[key] is not None:
            return payload[key]

    assistant_messages = [event for event in events if event.kind == "assistant_message"]
    if assistant_messages:
        return assistant_messages[-1].result

    tool_results = [event for event in events if event.kind == "tool_result"]
    if tool_results:
        return tool_results[-1].result
    return ""
