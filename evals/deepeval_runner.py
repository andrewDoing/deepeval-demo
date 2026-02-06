from __future__ import annotations

import json
import os
from typing import Any

from deepeval import evaluate as deepeval_evaluate
from deepeval.evaluate import AsyncConfig, DisplayConfig, ErrorConfig
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ArgumentCorrectnessMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ToolCorrectnessMetric,
)
from deepeval.test_case import LLMTestCase, ToolCall, ToolCallParams

from deepeval_demo.agent import DemoAgent
from deepeval_demo.retriever import LexicalRetriever
from evals.deepeval_custom_metrics import (
    DeterministicToolArgsMetric,
    DeterministicToolSelectionMetric,
    MultiTurnDeterministicMetric,
    RetrievalPrecisionMetric,
    RetrievalRecallMetric,
    TraceSpecConstraintsMetric,
    TraceSpecEvidenceMetric,
    TraceSpecOutcomeMetric,
)
from evals.multiturn_cases import MULTITURN_CASES
from evals.retrieval_cases import RETRIEVAL_CASES
from evals.tool_cases import TOOL_USE_CASES
from evals.tracespec.engine import load_default_tracespec_cases
from evals.tracespec.executor import execute_tracespec_case
from evals.tracespec.schema import TraceSpecCase
from evals.tracespec.trace_utils import tool_call_events, tool_result_events


def run_all_with_deepeval_runner() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    llm_enabled = bool(os.getenv("OPENAI_API_KEY"))
    model_name = os.getenv("DEEPEVAL_MODEL", "gpt-4.1-mini")

    multiturn_cases = _build_multiturn_cases()
    multiturn_metrics = _build_multiturn_metrics(llm_enabled=llm_enabled, model_name=model_name)
    results.extend(_run_suite("multiturn", multiturn_cases, multiturn_metrics))

    tool_cases = _build_tool_cases()
    tool_metrics = _build_tool_metrics(llm_enabled=llm_enabled, model_name=model_name)
    results.extend(_run_suite("tool_use", tool_cases, tool_metrics))

    retrieval_cases = _build_retrieval_cases()
    retrieval_metrics = _build_retrieval_metrics(llm_enabled=llm_enabled, model_name=model_name)
    results.extend(_run_suite("retrieval", retrieval_cases, retrieval_metrics))

    tracespec_cases = _build_tracespec_cases()
    tracespec_metrics = _build_tracespec_metrics(llm_enabled=llm_enabled, model_name=model_name)
    results.extend(_run_suite("tracespec", tracespec_cases, tracespec_metrics))

    return results


def _run_suite(category: str, test_cases: list[LLMTestCase], metrics: list[Any]) -> list[dict[str, Any]]:
    if not test_cases or not metrics:
        return []
    # Avoid CLI-style rich wrap-up output that can fail in cp1252 consoles.
    os.environ["DEEPEVAL"] = "1"
    eval_result = deepeval_evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=AsyncConfig(run_async=False),
        display_config=DisplayConfig(show_indicator=False, print_results=False),
        error_config=ErrorConfig(ignore_errors=True, skip_on_missing_params=True),
    )
    return [_format_test_result(case_result, category=category) for case_result in eval_result.test_results]


def _format_test_result(test_result: Any, category: str) -> dict[str, Any]:
    metrics_data = test_result.metrics_data or []
    metric_rows: list[dict[str, Any]] = []
    scores: list[float] = []
    for metric_data in metrics_data:
        metric_rows.append(
            {
                "name": metric_data.name,
                "score": metric_data.score,
                "threshold": metric_data.threshold,
                "passed": metric_data.success,
                "reason": metric_data.reason,
                "error": metric_data.error,
            }
        )
        if metric_data.score is not None:
            scores.append(float(metric_data.score))

    score = round(sum(scores) / len(scores), 3) if scores else (1.0 if test_result.success else 0.0)
    metadata = test_result.additional_metadata or {}
    details: dict[str, Any] = {
        "metrics": metric_rows,
        "input": test_result.input,
        "actual_output": test_result.actual_output,
    }
    if isinstance(metadata, dict):
        if metadata.get("description"):
            details["description"] = metadata["description"]
        if metadata.get("task_type"):
            details["task_type"] = metadata["task_type"]
        if metadata.get("expected_tool_sequence") is not None:
            details["expected_tool_sequence"] = metadata.get("expected_tool_sequence")
            details["actual_tool_sequence"] = metadata.get("actual_tool_sequence", [])
        if metadata.get("golden_chunk_ids") is not None:
            details["golden_chunk_ids"] = metadata.get("golden_chunk_ids", [])
            details["retrieved_chunk_ids"] = metadata.get("retrieved_chunk_ids", [])

    return {
        "case_id": test_result.name or "unnamed_case",
        "category": category,
        "score": score,
        "passed": bool(test_result.success),
        "details": details,
    }


def _build_multiturn_cases() -> list[LLMTestCase]:
    cases: list[LLMTestCase] = []
    for case in MULTITURN_CASES:
        agent = DemoAgent()
        user_turns = [turn.content for turn in case.turns if turn.role == "user"]
        run = agent.run_multiturn(user_turns)
        called_tools = [
            ToolCall(
                name=tool_call.name,
                input_parameters=tool_call.arguments,
                output=tool_call.result,
            )
            for turn in run.turns
            for tool_call in turn.tool_calls
        ]
        actual_tool_sequence = [tool.name for tool in called_tools]
        metadata = case.additional_metadata or {}
        cases.append(
            LLMTestCase(
                name=case.name,
                input="\n".join(user_turns),
                actual_output=run.final_response,
                tools_called=called_tools,
                additional_metadata={
                    "description": case.scenario,
                    "expected_phrases": metadata.get("expected_phrases", []),
                    "expected_tool_sequence": metadata.get("expected_tool_sequence", []),
                    "actual_tool_sequence": actual_tool_sequence,
                },
            )
        )
    return cases


def _build_tool_cases() -> list[LLMTestCase]:
    cases: list[LLMTestCase] = []
    for case in TOOL_USE_CASES:
        agent = DemoAgent()
        turn = agent.run_turn(case.input)
        called_tools = [
            ToolCall(name=call.name, input_parameters=call.arguments, output=call.result) for call in turn.tool_calls
        ]
        metadata = case.additional_metadata or {}
        cases.append(
            LLMTestCase(
                name=case.name,
                input=case.input,
                actual_output=turn.assistant_message,
                tools_called=called_tools,
                expected_tools=case.expected_tools or [],
                additional_metadata={
                    "description": metadata.get("description"),
                    "expected_args": metadata.get("expected_args", {}),
                },
            )
        )
    return cases


def _build_retrieval_cases() -> list[LLMTestCase]:
    retriever = LexicalRetriever()
    cases: list[LLMTestCase] = []
    for case in RETRIEVAL_CASES:
        metadata = case.additional_metadata or {}
        golden_chunk_ids = [str(item) for item in metadata.get("golden_chunk_ids", [])]
        retrieved_chunks = retriever.retrieve(case.input, k=2)
        retrieved_ids = [chunk.chunk_id for chunk in retrieved_chunks]
        retrieved_texts = [chunk.text for chunk in retrieved_chunks]
        expected_output = case.expected_output or " ".join(chunk.text for chunk in retriever.lookup(golden_chunk_ids))
        cases.append(
            LLMTestCase(
                name=case.name,
                input=case.input,
                actual_output=" ".join(retrieved_texts),
                expected_output=expected_output,
                retrieval_context=retrieved_texts,
                additional_metadata={
                    "description": metadata.get("description"),
                    "golden_chunk_ids": golden_chunk_ids,
                    "retrieved_chunk_ids": retrieved_ids,
                },
            )
        )
    return cases


def _build_tracespec_cases() -> list[LLMTestCase]:
    cases: list[LLMTestCase] = []
    for tracespec_case in load_default_tracespec_cases():
        trace = execute_tracespec_case(tracespec_case)
        expected_tools = _expected_tools_from_tracespec(tracespec_case)
        tool_calls = _tool_calls_from_trace(trace)
        retrieval_context = _trace_retrieval_context(trace)
        actual_output = _normalize_output(trace.final_output)
        expected_output = tracespec_case.params.get("expected_output")
        if not expected_output and tracespec_case.acceptance.outcome:
            expected_output = _normalize_output(tracespec_case.acceptance.outcome.expected)
        cases.append(
            LLMTestCase(
                name=tracespec_case.task_id,
                input=tracespec_case.input,
                actual_output=actual_output,
                expected_output=str(expected_output) if expected_output is not None else None,
                retrieval_context=retrieval_context or None,
                tools_called=tool_calls,
                expected_tools=expected_tools or [],
                additional_metadata={
                    "task_type": tracespec_case.task_type,
                    "trace": trace.model_dump(),
                    "trace_constraints": tracespec_case.trace_constraints.model_dump(),
                    "evidence_spec": tracespec_case.evidence.model_dump(),
                    "acceptance_spec": tracespec_case.acceptance.model_dump(by_alias=True),
                },
            )
        )
    return cases


def _expected_tools_from_tracespec(case: TraceSpecCase) -> list[ToolCall]:
    tools: list[ToolCall] = []
    for rule in case.trace_constraints.required:
        if rule.kind == "tool_called" and rule.tool:
            tools.append(ToolCall(name=rule.tool, input_parameters={}))
    return tools


def _tool_calls_from_trace(trace: Any) -> list[ToolCall]:
    output_by_name: dict[str, Any] = {}
    for event in tool_result_events(trace):
        if event.name is not None and event.name not in output_by_name:
            output_by_name[event.name] = event.result
    return [
        ToolCall(
            name=event.name or "",
            input_parameters=event.args or {},
            output=output_by_name.get(event.name or "", None),
        )
        for event in tool_call_events(trace)
    ]


def _trace_retrieval_context(trace: Any) -> list[str]:
    contexts: list[str] = []
    for event in tool_result_events(trace, "search.indexQuery"):
        if not isinstance(event.result, dict):
            continue
        documents = event.result.get("documents", [])
        if not isinstance(documents, list):
            continue
        for doc in documents:
            if isinstance(doc, dict):
                content = doc.get("content") or doc.get("text")
                if content:
                    contexts.append(str(content))
    return contexts


def _normalize_output(output: Any) -> str:
    if isinstance(output, str):
        return output
    return json.dumps(output, sort_keys=True)


def _build_multiturn_metrics(llm_enabled: bool, model_name: str) -> list[Any]:
    metrics: list[Any] = [MultiTurnDeterministicMetric(threshold=1.0)]
    if llm_enabled:
        metrics.append(AnswerRelevancyMetric(threshold=0.5, model=model_name, include_reason=True, async_mode=False))
    return metrics


def _build_tool_metrics(llm_enabled: bool, model_name: str) -> list[Any]:
    metrics: list[Any] = [
        DeterministicToolSelectionMetric(threshold=1.0),
        DeterministicToolArgsMetric(threshold=0.9),
    ]
    if llm_enabled:
        metrics.append(
            ToolCorrectnessMetric(
                threshold=1.0,
                model=model_name,
                include_reason=True,
                async_mode=False,
                evaluation_params=[ToolCallParams.INPUT_PARAMETERS],
                should_exact_match=True,
            )
        )
        metrics.append(ArgumentCorrectnessMetric(threshold=0.5, model=model_name, include_reason=True, async_mode=False))
    return metrics


def _build_retrieval_metrics(llm_enabled: bool, model_name: str) -> list[Any]:
    metrics: list[Any] = [RetrievalRecallMetric(threshold=0.8), RetrievalPrecisionMetric(threshold=0.4)]
    if llm_enabled:
        metrics.append(ContextualPrecisionMetric(threshold=0.5, model=model_name, include_reason=True, async_mode=False))
        metrics.append(ContextualRecallMetric(threshold=0.5, model=model_name, include_reason=True, async_mode=False))
    return metrics


def _build_tracespec_metrics(llm_enabled: bool, model_name: str) -> list[Any]:
    metrics: list[Any] = [
        TraceSpecConstraintsMetric(threshold=1.0),
        TraceSpecEvidenceMetric(threshold=1.0),
        TraceSpecOutcomeMetric(threshold=1.0),
    ]
    if llm_enabled:
        metrics.append(
            ToolCorrectnessMetric(
                threshold=0.5,
                model=model_name,
                include_reason=True,
                async_mode=False,
                evaluation_params=[ToolCallParams.INPUT_PARAMETERS],
            )
        )
        metrics.append(AnswerRelevancyMetric(threshold=0.5, model=model_name, include_reason=True, async_mode=False))
    return metrics
