from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any

from deepeval.test_case import (
    ConversationalTestCase,
    LLMTestCase,
    ToolCall,
    ToolCallParams,
    Turn,
)

from deepeval_demo.agent import DemoAgent
from deepeval_demo.retriever import LexicalRetriever


@dataclass
class CaseResult:
    case_id: str
    category: str
    score: float
    passed: bool
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _deepeval_available() -> tuple[bool, str]:
    try:
        import deepeval  # noqa: F401
    except Exception as exc:
        return False, f"deepeval unavailable: {exc}"
    if not os.getenv("OPENAI_API_KEY"):
        return False, "OPENAI_API_KEY is not set"
    return True, ""


def _deepeval_model() -> str:
    return os.getenv("DEEPEVAL_MODEL", "gpt-4.1-mini")


def _try_tool_correctness(
    prompt: str,
    actual_output: str,
    actual_tools: list[ToolCall],
    expected_tools: list[ToolCall],
) -> dict[str, Any]:
    available, reason = _deepeval_available()
    if not available:
        return {"score": None, "reason": reason}

    try:
        from deepeval.metrics import ToolCorrectnessMetric

        metric = ToolCorrectnessMetric(
            threshold=0.5,
            model=_deepeval_model(),
            include_reason=True,
            async_mode=False,
            evaluation_params=[ToolCallParams.INPUT_PARAMETERS],
        )
        test_case = LLMTestCase(
            input=prompt,
            actual_output=actual_output,
            tools_called=actual_tools,
            expected_tools=expected_tools,
        )
        metric.measure(test_case)
        return {"score": getattr(metric, "score", None), "reason": getattr(metric, "reason", "")}
    except Exception as exc:
        return {"score": None, "reason": f"ToolCorrectnessMetric failed: {exc}"}


def _try_contextual_metrics(query: str, retrieved_context: list[str], expected_output: str) -> dict[str, Any]:
    available, reason = _deepeval_available()
    if not available:
        return {"precision": None, "recall": None, "reason": reason}

    try:
        from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric

        test_case = LLMTestCase(
            input=query,
            actual_output=" ".join(retrieved_context),
            expected_output=expected_output,
            retrieval_context=retrieved_context,
        )

        precision_metric = ContextualPrecisionMetric(
            threshold=0.5,
            model=_deepeval_model(),
            include_reason=True,
            async_mode=False,
        )
        recall_metric = ContextualRecallMetric(
            threshold=0.5,
            model=_deepeval_model(),
            include_reason=True,
            async_mode=False,
        )
        precision_metric.measure(test_case)
        recall_metric.measure(test_case)
        return {
            "precision": getattr(precision_metric, "score", None),
            "recall": getattr(recall_metric, "score", None),
            "reason": "",
        }
    except Exception as exc:
        return {"precision": None, "recall": None, "reason": f"Contextual metrics failed: {exc}"}


def _try_goal_accuracy(conversation: ConversationalTestCase) -> dict[str, Any]:
    available, reason = _deepeval_available()
    if not available:
        return {"score": None, "reason": reason}

    try:
        from deepeval.metrics import GoalAccuracyMetric

        metric = GoalAccuracyMetric(
            threshold=0.5,
            model=_deepeval_model(),
            include_reason=True,
            async_mode=False,
        )
        metric.measure(conversation)
        return {"score": getattr(metric, "score", None), "reason": getattr(metric, "reason", "")}
    except Exception as exc:
        return {"score": None, "reason": f"GoalAccuracyMetric failed: {exc}"}


def evaluate_multiturn_case(case: ConversationalTestCase) -> CaseResult:
    agent = DemoAgent()
    metadata = case.additional_metadata or {}
    expected_phrases = [str(item) for item in metadata.get("expected_phrases", [])]
    expected_tool_sequence = [str(item) for item in metadata.get("expected_tool_sequence", [])]

    user_turns = [turn.content for turn in case.turns if turn.role == "user"]
    run = agent.run_multiturn(user_turns)
    final_response = run.final_response.lower()

    phrase_hits = sum(1 for phrase in expected_phrases if phrase.lower() in final_response)
    phrase_score = phrase_hits / max(1, len(expected_phrases))

    actual_tool_sequence = [tool.name for turn in run.turns for tool in turn.tool_calls]
    tool_sequence_ok = actual_tool_sequence == expected_tool_sequence
    tool_score = 1.0 if tool_sequence_ok else 0.0

    offline_score = round((phrase_score * 0.7) + (tool_score * 0.3), 3)

    transcript_turns: list[Turn] = []
    for turn in run.turns:
        transcript_turns.append(Turn(role="user", content=turn.user_message))
        transcript_turns.append(
            Turn(
                role="assistant",
                content=turn.assistant_message,
                tools_called=[
                    ToolCall(
                        name=tool_call.name,
                        input_parameters=tool_call.arguments,
                        output=tool_call.result,
                    )
                    for tool_call in turn.tool_calls
                ],
            )
        )

    deepeval = _try_goal_accuracy(
        ConversationalTestCase(
            turns=transcript_turns,
            scenario=case.scenario,
            expected_outcome=case.expected_outcome,
        )
    )
    deepeval_score = deepeval.get("score")
    final_score = offline_score if deepeval_score is None else round((offline_score + float(deepeval_score)) / 2, 3)
    passed = phrase_score == 1.0 and (tool_sequence_ok or not expected_tool_sequence)
    if deepeval_score is not None:
        passed = passed and float(deepeval_score) >= 0.5

    return CaseResult(
        case_id=case.name or "multiturn_case",
        category="multiturn",
        score=final_score,
        passed=passed,
        details={
            "description": case.scenario,
            "final_response": run.final_response,
            "actual_tool_sequence": actual_tool_sequence,
            "expected_tool_sequence": expected_tool_sequence,
            "phrase_score": phrase_score,
            "offline_score": offline_score,
            "deepeval": deepeval,
        },
    )


def evaluate_tool_case(case: LLMTestCase) -> CaseResult:
    agent = DemoAgent()
    turn = agent.run_turn(case.input)
    metadata = case.additional_metadata or {}

    actual_tools = [
        ToolCall(
            name=call.name,
            input_parameters=call.arguments,
            output=call.result,
        )
        for call in turn.tool_calls
    ]
    actual_tool_names = [call.name for call in actual_tools]
    expected_tools = case.expected_tools or []
    expected_tool_names = [tool.name for tool in expected_tools]
    expected_args = metadata.get("expected_args", {})
    if not isinstance(expected_args, dict):
        expected_args = {}

    if not expected_tools:
        tool_score = 1.0 if not actual_tool_names else 0.0
        args_score = 1.0
    else:
        tool_score = 1.0 if actual_tool_names == expected_tool_names else 0.0
        args_score = 0.0
        if actual_tools and expected_tools and actual_tool_names[0] == expected_tool_names[0]:
            actual_args = actual_tools[0].input_parameters or {}
            matched = sum(
                1 for key, value in expected_args.items() if str(actual_args.get(key, "")).lower() == str(value).lower()
            )
            args_score = matched / max(1, len(expected_args))

    offline_score = round((tool_score * 0.6) + (args_score * 0.4), 3)
    deepeval = _try_tool_correctness(
        prompt=case.input,
        actual_output=turn.assistant_message,
        actual_tools=actual_tools,
        expected_tools=expected_tools,
    )

    deepeval_score = deepeval.get("score")
    final_score = offline_score if deepeval_score is None else round((offline_score + float(deepeval_score)) / 2, 3)
    passed = tool_score == 1.0 and args_score >= 0.9 and (deepeval_score is None or float(deepeval_score) >= 0.5)

    return CaseResult(
        case_id=case.name or "tool_case",
        category="tool_use",
        score=final_score,
        passed=passed,
        details={
            "description": metadata.get("description"),
            "prompt": case.input,
            "actual_tools": actual_tool_names,
            "expected_tools": expected_tool_names,
            "actual_args": actual_tools[0].input_parameters if actual_tools else {},
            "expected_args": expected_args,
            "offline_score": offline_score,
            "deepeval": deepeval,
            "assistant_message": turn.assistant_message,
        },
    )


def evaluate_retrieval_case(case: LLMTestCase, retriever: LexicalRetriever | None = None) -> CaseResult:
    retriever = retriever or LexicalRetriever()
    metadata = case.additional_metadata or {}
    golden_chunk_ids = [str(item) for item in metadata.get("golden_chunk_ids", [])]

    retrieved = retriever.retrieve(case.input, k=2)

    actual_ids = [chunk.chunk_id for chunk in retrieved]
    hit_count = len(set(actual_ids).intersection(golden_chunk_ids))

    recall = hit_count / max(1, len(golden_chunk_ids))
    precision = hit_count / max(1, len(actual_ids)) if actual_ids else 0.0
    offline_score = round((recall + precision) / 2, 3)

    golden_chunks = retriever.lookup(golden_chunk_ids)
    expected_output = case.expected_output or " ".join(chunk.text for chunk in golden_chunks)
    deepeval = _try_contextual_metrics(
        query=case.input,
        retrieved_context=[chunk.text for chunk in retrieved],
        expected_output=expected_output,
    )

    deep_prec = deepeval.get("precision")
    deep_rec = deepeval.get("recall")

    deep_components = [value for value in [deep_prec, deep_rec] if value is not None]
    deep_score = sum(float(v) for v in deep_components) / len(deep_components) if deep_components else None
    final_score = offline_score if deep_score is None else round((offline_score + deep_score) / 2, 3)

    passed = recall >= 0.8 and precision >= 0.4

    return CaseResult(
        case_id=case.name or "retrieval_case",
        category="retrieval",
        score=final_score,
        passed=passed,
        details={
            "description": metadata.get("description"),
            "query": case.input,
            "actual_ids": actual_ids,
            "golden_ids": golden_chunk_ids,
            "offline_recall": round(recall, 3),
            "offline_precision": round(precision, 3),
            "offline_score": offline_score,
            "deepeval": deepeval,
        },
    )
