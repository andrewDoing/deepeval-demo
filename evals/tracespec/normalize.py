from __future__ import annotations

from typing import Any

from deepeval_demo.models import AgentRunResult
from evals.tracespec.schema import NormalizedTrace, TraceEvent


def normalize_agent_run(run: AgentRunResult) -> NormalizedTrace:
    events: list[TraceEvent] = []
    for turn_index, turn in enumerate(run.turns):
        for tool_call in turn.tool_calls:
            events.append(
                TraceEvent(
                    kind="tool_call",
                    name=tool_call.name,
                    args=tool_call.arguments,
                    turn_index=turn_index,
                )
            )
            events.append(
                TraceEvent(
                    kind="tool_result",
                    name=tool_call.name,
                    result=tool_call.result,
                    turn_index=turn_index,
                )
            )
        events.append(
            TraceEvent(
                kind="assistant_message",
                name="assistant",
                result=turn.assistant_message,
                turn_index=turn_index,
            )
        )
    return NormalizedTrace(events=events, final_output=run.final_response, artifacts={})


def normalize_fixture_trace(payload: dict[str, Any]) -> NormalizedTrace:
    return NormalizedTrace.model_validate(payload)
