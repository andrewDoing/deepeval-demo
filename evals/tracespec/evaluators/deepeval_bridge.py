from __future__ import annotations

import json
import os
from typing import Any

from pydantic import BaseModel, create_model

from evals.tracespec.schema import NormalizedTrace, TraceSpecCase
from evals.tracespec.trace_utils import ComponentResult, tool_call_events, tool_result_events


def evaluate_deepeval_metrics(case: TraceSpecCase, trace: NormalizedTrace) -> ComponentResult:
    available, reason = _deepeval_available()
    if not available:
        return ComponentResult(
            name="deepeval",
            score=0.0,
            passed=False,
            details={"available": False, "reason": reason, "metrics": {}},
        )

    from deepeval.metrics import (
        AnswerRelevancyMetric,
        ArgumentCorrectnessMetric,
        ContextualPrecisionMetric,
        ContextualRecallMetric,
        FaithfulnessMetric,
        JsonCorrectnessMetric,
        ToolCorrectnessMetric,
    )
    from deepeval.test_case import LLMTestCase, ToolCall, ToolCallParams

    metrics: dict[str, dict[str, Any]] = {}
    model = os.getenv("DEEPEVAL_MODEL", "gpt-4.1-mini")
    retrieval_context = _retrieval_context(trace)
    actual_tools = [
        ToolCall(name=call.name or "", input_parameters=call.args or {})
        for call in tool_call_events(trace)
    ]
    expected_tools = _expected_tools(case)
    base_test_case = LLMTestCase(
        input=case.input,
        actual_output=_final_output_text(trace.final_output),
        expected_output=str(case.params.get("expected_output", "")) or None,
        retrieval_context=retrieval_context or None,
        tools_called=actual_tools or None,
        expected_tools=expected_tools or None,
    )

    _run_metric(
        metrics,
        "answer_relevancy",
        AnswerRelevancyMetric(threshold=0.5, model=model, include_reason=True, async_mode=False),
        base_test_case,
    )

    if retrieval_context:
        _run_metric(
            metrics,
            "faithfulness",
            FaithfulnessMetric(threshold=0.5, model=model, include_reason=True, async_mode=False),
            base_test_case,
        )
        _run_metric(
            metrics,
            "contextual_precision",
            ContextualPrecisionMetric(threshold=0.5, model=model, include_reason=True, async_mode=False),
            base_test_case,
        )
        _run_metric(
            metrics,
            "contextual_recall",
            ContextualRecallMetric(threshold=0.5, model=model, include_reason=True, async_mode=False),
            base_test_case,
        )

    if actual_tools and expected_tools:
        _run_metric(
            metrics,
            "tool_correctness",
            ToolCorrectnessMetric(
                threshold=0.5,
                model=model,
                include_reason=True,
                async_mode=False,
                evaluation_params=[ToolCallParams.INPUT_PARAMETERS],
            ),
            base_test_case,
        )

    if actual_tools:
        _run_metric(
            metrics,
            "argument_correctness",
            ArgumentCorrectnessMetric(threshold=0.5, model=model, include_reason=True, async_mode=False),
            LLMTestCase(
                input=case.input,
                actual_output=_final_output_text(trace.final_output),
                tools_called=actual_tools,
            ),
        )

    if (
        case.acceptance.final_output
        and case.acceptance.final_output.type == "schema"
        and case.acceptance.final_output.output_schema
    ):
        schema_model = _schema_model_from_spec(case.acceptance.final_output.output_schema)
        _run_metric(
            metrics,
            "json_correctness",
            JsonCorrectnessMetric(
                expected_schema=schema_model,
                threshold=1.0,
                strict_mode=True,
                model=model,
                include_reason=True,
                async_mode=False,
            ),
            LLMTestCase(
                input=case.input,
                actual_output=_final_output_json(trace.final_output),
            ),
        )

    numeric_scores = [float(item["score"]) for item in metrics.values() if item.get("score") is not None]
    if not numeric_scores:
        return ComponentResult(
            name="deepeval",
            score=0.0,
            passed=False,
            details={"available": True, "reason": "No DeepEval metrics produced a score", "metrics": metrics},
        )
    score = round(sum(numeric_scores) / len(numeric_scores), 3)
    return ComponentResult(
        name="deepeval",
        score=score,
        passed=score >= 0.5,
        details={"available": True, "reason": "", "metrics": metrics},
    )


def _deepeval_available() -> tuple[bool, str]:
    try:
        import deepeval  # noqa: F401
    except Exception as exc:
        return False, f"deepeval unavailable: {exc}"
    if not os.getenv("OPENAI_API_KEY"):
        return False, "OPENAI_API_KEY is not set"
    return True, ""


def _run_metric(metrics: dict[str, dict[str, Any]], name: str, metric: Any, test_case: Any) -> None:
    try:
        metric.measure(test_case)
        metrics[name] = {
            "score": getattr(metric, "score", None),
            "reason": getattr(metric, "reason", ""),
        }
    except Exception as exc:
        metrics[name] = {"score": None, "reason": f"{name} failed: {exc}"}


def _expected_tools(case: TraceSpecCase) -> list[Any]:
    from deepeval.test_case import ToolCall

    expected = []
    for rule in case.trace_constraints.required:
        if rule.kind == "tool_called" and rule.tool:
            expected.append(ToolCall(name=rule.tool, input_parameters={}))
    return expected


def _retrieval_context(trace: NormalizedTrace) -> list[str]:
    contexts: list[str] = []
    for event in tool_result_events(trace, "search.indexQuery"):
        docs = (event.result or {}).get("documents", []) if isinstance(event.result, dict) else []
        for doc in docs:
            if isinstance(doc, dict):
                text = doc.get("content") or doc.get("text")
                if text:
                    contexts.append(str(text))
    return contexts


def _final_output_text(final_output: Any) -> str:
    if isinstance(final_output, str):
        return final_output
    return json.dumps(final_output, sort_keys=True)


def _final_output_json(final_output: Any) -> str:
    if isinstance(final_output, str):
        return final_output
    return json.dumps(final_output)


def _schema_model_from_spec(spec: dict[str, str]) -> type[BaseModel]:
    field_defs: dict[str, tuple[type[Any], Any]] = {}
    for key, field_type in spec.items():
        lowered = field_type.lower()
        if lowered == "integer":
            field_defs[key] = (int, ...)
        elif lowered == "string":
            field_defs[key] = (str, ...)
        elif lowered == "datetime":
            field_defs[key] = (str, ...)
        else:
            field_defs[key] = (Any, ...)
    return create_model("TraceSpecOutputSchema", **field_defs)
