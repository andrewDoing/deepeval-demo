from __future__ import annotations

import json
from typing import Any

from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase

from evals.tracespec.evaluators.constraints import evaluate_trace_constraints
from evals.tracespec.evaluators.evidence import evaluate_evidence
from evals.tracespec.evaluators.outcome import evaluate_outcome
from evals.tracespec.schema import AcceptanceSpec, EvidenceSpec, NormalizedTrace, TraceConstraintSpec


class MultiTurnDeterministicMetric(BaseMetric):
    threshold: float
    score: float | None
    reason: str | None
    success: bool | None
    strict_mode: bool
    async_mode: bool
    verbose_mode: bool
    include_reason: bool
    error: str | None
    evaluation_model: str | None
    evaluation_cost: float | None
    verbose_logs: str | None

    def __init__(self, threshold: float = 1.0) -> None:
        self.threshold = threshold
        self.score = None
        self.reason = None
        self.success = None
        self.strict_mode = False
        self.async_mode = False
        self.verbose_mode = False
        self.include_reason = True
        self.error = None
        self.evaluation_model = "deterministic"
        self.evaluation_cost = 0.0
        self.verbose_logs = None

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        metadata = test_case.additional_metadata or {}
        expected_phrases = [str(item) for item in metadata.get("expected_phrases", [])]
        expected_tool_sequence = [str(item) for item in metadata.get("expected_tool_sequence", [])]
        actual_tool_sequence = [str(item) for item in metadata.get("actual_tool_sequence", [])]
        actual_output = (test_case.actual_output or "").lower()

        phrase_hits = sum(1 for phrase in expected_phrases if phrase.lower() in actual_output)
        phrase_score = phrase_hits / max(1, len(expected_phrases))
        tool_score = 1.0 if (not expected_tool_sequence or actual_tool_sequence == expected_tool_sequence) else 0.0
        self.score = round((phrase_score * 0.7) + (tool_score * 0.3), 3)
        self.success = phrase_score == 1.0 and (not expected_tool_sequence or actual_tool_sequence == expected_tool_sequence)
        self.reason = (
            f"phrase_score={round(phrase_score, 3)}, tool_sequence_ok={actual_tool_sequence == expected_tool_sequence or not expected_tool_sequence}"
        )
        return float(self.score)

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case, *args, **kwargs)

    def is_successful(self) -> bool:
        if self.error is not None:
            return False
        return bool(self.success)

    @property
    def __name__(self) -> str:
        return "MultiTurn Deterministic"


class DeterministicToolArgsMetric(BaseMetric):
    threshold: float
    score: float | None
    reason: str | None
    success: bool | None
    strict_mode: bool
    async_mode: bool
    verbose_mode: bool
    include_reason: bool
    error: str | None
    evaluation_model: str | None
    evaluation_cost: float | None
    verbose_logs: str | None

    def __init__(self, threshold: float = 0.9) -> None:
        self.threshold = threshold
        self.score = None
        self.reason = None
        self.success = None
        self.strict_mode = False
        self.async_mode = False
        self.verbose_mode = False
        self.include_reason = True
        self.error = None
        self.evaluation_model = "deterministic"
        self.evaluation_cost = 0.0
        self.verbose_logs = None

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        metadata = test_case.additional_metadata or {}
        expected_args = metadata.get("expected_args", {})
        if not isinstance(expected_args, dict) or not expected_args:
            self.score = 1.0
            self.success = True
            self.reason = "No expected args specified"
            return 1.0

        tools_called = test_case.tools_called or []
        if not tools_called:
            self.score = 0.0
            self.success = False
            self.reason = "No tools called"
            return 0.0

        actual_args = tools_called[0].input_parameters or {}
        matched = sum(
            1 for key, value in expected_args.items() if str(actual_args.get(key, "")).lower() == str(value).lower()
        )
        self.score = round(matched / max(1, len(expected_args)), 3)
        self.success = bool(self.score >= self.threshold)
        self.reason = f"matched={matched}/{len(expected_args)}"
        return float(self.score)

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case, *args, **kwargs)

    def is_successful(self) -> bool:
        if self.error is not None:
            return False
        return bool(self.success)

    @property
    def __name__(self) -> str:
        return "Tool Args Deterministic"


class DeterministicToolSelectionMetric(BaseMetric):
    threshold: float
    score: float | None
    reason: str | None
    success: bool | None
    strict_mode: bool
    async_mode: bool
    verbose_mode: bool
    include_reason: bool
    error: str | None
    evaluation_model: str | None
    evaluation_cost: float | None
    verbose_logs: str | None

    def __init__(self, threshold: float = 1.0) -> None:
        self.threshold = threshold
        self.score = None
        self.reason = None
        self.success = None
        self.strict_mode = False
        self.async_mode = False
        self.verbose_mode = False
        self.include_reason = True
        self.error = None
        self.evaluation_model = "deterministic"
        self.evaluation_cost = 0.0
        self.verbose_logs = None

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        called = test_case.tools_called or []
        expected = test_case.expected_tools or []
        called_names = [tool.name for tool in called]
        expected_names = [tool.name for tool in expected]

        if len(called_names) != len(expected_names):
            self.score = 0.0
            self.success = False
            self.reason = f"count mismatch called={len(called_names)} expected={len(expected_names)}"
            return 0.0

        if not expected_names and not called_names:
            self.score = 1.0
            self.success = True
            self.reason = "No tools expected and none called"
            return 1.0

        ordered_names_match = called_names == expected_names
        if not ordered_names_match:
            self.score = 0.0
            self.success = False
            self.reason = f"name/order mismatch called={called_names} expected={expected_names}"
            return 0.0

        matched = 0
        total = len(expected)
        for idx, expected_tool in enumerate(expected):
            called_tool = called[idx]
            expected_args = expected_tool.input_parameters or {}
            called_args = called_tool.input_parameters or {}
            args_match = all(
                str(called_args.get(key, "")).lower() == str(value).lower() for key, value in expected_args.items()
            )
            if args_match:
                matched += 1
        self.score = round(matched / max(1, total), 3)
        self.success = bool(self.score >= self.threshold)
        self.reason = f"tool+args exact match {matched}/{total}"
        return float(self.score)

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case, *args, **kwargs)

    def is_successful(self) -> bool:
        if self.error is not None:
            return False
        return bool(self.success)

    @property
    def __name__(self) -> str:
        return "Tool Selection Deterministic"


class RetrievalRecallMetric(BaseMetric):
    threshold: float
    score: float | None
    reason: str | None
    success: bool | None
    strict_mode: bool
    async_mode: bool
    verbose_mode: bool
    include_reason: bool
    error: str | None
    evaluation_model: str | None
    evaluation_cost: float | None
    verbose_logs: str | None

    def __init__(self, threshold: float = 0.8) -> None:
        self.threshold = threshold
        self.score = None
        self.reason = None
        self.success = None
        self.strict_mode = False
        self.async_mode = False
        self.verbose_mode = False
        self.include_reason = True
        self.error = None
        self.evaluation_model = "deterministic"
        self.evaluation_cost = 0.0
        self.verbose_logs = None

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        metadata = test_case.additional_metadata or {}
        golden_ids = [str(item) for item in metadata.get("golden_chunk_ids", [])]
        retrieved_ids = [str(item) for item in metadata.get("retrieved_chunk_ids", [])]
        hit_count = len(set(golden_ids).intersection(set(retrieved_ids)))
        recall = hit_count / max(1, len(golden_ids))
        self.score = round(recall, 3)
        self.success = recall >= self.threshold
        self.reason = f"recall={round(recall, 3)} hits={hit_count} golden={len(golden_ids)}"
        return float(self.score)

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case, *args, **kwargs)

    def is_successful(self) -> bool:
        if self.error is not None:
            return False
        return bool(self.success)

    @property
    def __name__(self) -> str:
        return "Retrieval Recall Deterministic"


class RetrievalPrecisionMetric(BaseMetric):
    threshold: float
    score: float | None
    reason: str | None
    success: bool | None
    strict_mode: bool
    async_mode: bool
    verbose_mode: bool
    include_reason: bool
    error: str | None
    evaluation_model: str | None
    evaluation_cost: float | None
    verbose_logs: str | None

    def __init__(self, threshold: float = 0.4) -> None:
        self.threshold = threshold
        self.score = None
        self.reason = None
        self.success = None
        self.strict_mode = False
        self.async_mode = False
        self.verbose_mode = False
        self.include_reason = True
        self.error = None
        self.evaluation_model = "deterministic"
        self.evaluation_cost = 0.0
        self.verbose_logs = None

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        metadata = test_case.additional_metadata or {}
        golden_ids = [str(item) for item in metadata.get("golden_chunk_ids", [])]
        retrieved_ids = [str(item) for item in metadata.get("retrieved_chunk_ids", [])]
        hit_count = len(set(golden_ids).intersection(set(retrieved_ids)))
        precision = hit_count / max(1, len(retrieved_ids)) if retrieved_ids else 0.0
        self.score = round(precision, 3)
        self.success = precision >= self.threshold
        self.reason = f"precision={round(precision, 3)} hits={hit_count} retrieved={len(retrieved_ids)}"
        return float(self.score)

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case, *args, **kwargs)

    def is_successful(self) -> bool:
        if self.error is not None:
            return False
        return bool(self.success)

    @property
    def __name__(self) -> str:
        return "Retrieval Precision Deterministic"


class _BaseTraceSpecMetric(BaseMetric):
    threshold: float
    score: float | None
    reason: str | None
    success: bool | None
    strict_mode: bool
    async_mode: bool
    verbose_mode: bool
    include_reason: bool
    error: str | None
    evaluation_model: str | None
    evaluation_cost: float | None
    verbose_logs: str | None

    def __init__(self, threshold: float = 1.0) -> None:
        self.threshold = threshold
        self.score = None
        self.reason = None
        self.success = None
        self.strict_mode = False
        self.async_mode = False
        self.verbose_mode = False
        self.include_reason = True
        self.error = None
        self.evaluation_model = "deterministic"
        self.evaluation_cost = 0.0
        self.verbose_logs = None

    def _metadata(self, test_case: LLMTestCase) -> dict[str, Any]:
        metadata = test_case.additional_metadata or {}
        if not isinstance(metadata, dict):
            return {}
        return metadata

    def _trace(self, test_case: LLMTestCase) -> NormalizedTrace:
        metadata = self._metadata(test_case)
        payload = metadata.get("trace")
        if payload is None:
            raise ValueError("TraceSpec metadata is missing 'trace'")
        return NormalizedTrace.model_validate(payload)

    def _set_result(self, score: float, success: bool, details: dict[str, Any]) -> float:
        self.score = round(float(score), 3)
        self.success = success
        self.reason = json.dumps(details, sort_keys=True)
        return float(self.score)

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case, *args, **kwargs)

    def is_successful(self) -> bool:
        if self.error is not None:
            return False
        return bool(self.success)


class TraceSpecConstraintsMetric(_BaseTraceSpecMetric):
    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        metadata = self._metadata(test_case)
        trace = self._trace(test_case)
        constraints = TraceConstraintSpec.model_validate(metadata.get("trace_constraints", {}))
        result = evaluate_trace_constraints(trace, constraints)
        details = {
            "name": result.name,
            "passed_checks": result.details.get("passed_checks"),
            "total_checks": result.details.get("total_checks"),
        }
        return self._set_result(result.score, result.passed, details)

    @property
    def __name__(self) -> str:
        return "TraceSpec Constraints"


class TraceSpecEvidenceMetric(_BaseTraceSpecMetric):
    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        metadata = self._metadata(test_case)
        trace = self._trace(test_case)
        evidence = EvidenceSpec.model_validate(metadata.get("evidence_spec", {}))
        result = evaluate_evidence(trace, evidence)
        details = {
            "name": result.name,
            "passed_checks": result.details.get("passed_checks"),
            "total_checks": result.details.get("total_checks"),
        }
        return self._set_result(result.score, result.passed, details)

    @property
    def __name__(self) -> str:
        return "TraceSpec Evidence"


class TraceSpecOutcomeMetric(_BaseTraceSpecMetric):
    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        metadata = self._metadata(test_case)
        trace = self._trace(test_case)
        acceptance = AcceptanceSpec.model_validate(metadata.get("acceptance_spec", {}))
        result = evaluate_outcome(trace, acceptance)
        details = {
            "name": result.name,
            "passed_checks": result.details.get("passed_checks"),
            "total_checks": result.details.get("total_checks"),
        }
        return self._set_result(result.score, result.passed, details)

    @property
    def __name__(self) -> str:
        return "TraceSpec Outcome"
