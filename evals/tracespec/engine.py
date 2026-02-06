from __future__ import annotations

from pathlib import Path

from evals.metrics import CaseResult
from evals.tracespec.evaluators import (
    evaluate_deepeval_metrics,
    evaluate_evidence,
    evaluate_outcome,
    evaluate_trace_constraints,
)
from evals.tracespec.executor import execute_tracespec_case
from evals.tracespec.loader import load_tracespec_cases
from evals.tracespec.schema import TraceSpecCase


def load_default_tracespec_cases() -> list[TraceSpecCase]:
    cases_dir = Path(__file__).resolve().parent / "cases"
    return load_tracespec_cases(cases_dir)


def evaluate_tracespec_case(case: TraceSpecCase) -> CaseResult:
    trace = execute_tracespec_case(case)

    constraints = evaluate_trace_constraints(trace, case.trace_constraints)
    evidence = evaluate_evidence(trace, case.evidence)
    outcome = evaluate_outcome(trace, case.acceptance)
    deterministic_components = [constraints, evidence, outcome]

    deterministic_score = round(sum(result.score for result in deterministic_components) / len(deterministic_components), 3)
    deterministic_pass = all(result.passed for result in deterministic_components)

    deepeval = evaluate_deepeval_metrics(case, trace)

    weights = case.scoring.weights
    deterministic_weight = float(weights.get("deterministic", 0.8))
    deepeval_weight = float(weights.get("deepeval", 0.2))
    if not deepeval.details.get("available", False):
        final_score = deterministic_score
    else:
        denominator = deterministic_weight + deepeval_weight or 1.0
        weighted = (deterministic_score * deterministic_weight) + (deepeval.score * deepeval_weight)
        final_score = round(weighted / denominator, 3)

    pass_threshold = float(case.scoring.thresholds.get("pass", 0.7))
    deterministic_threshold = float(case.scoring.thresholds.get("deterministic_pass", 0.8))
    if case.scoring.pass_logic == "deterministic_required":
        passed = deterministic_pass and deterministic_score >= deterministic_threshold and final_score >= pass_threshold
    else:
        passed = final_score >= pass_threshold

    return CaseResult(
        case_id=case.task_id,
        category="tracespec",
        score=final_score,
        passed=passed,
        details={
            "task_type": case.task_type,
            "input": case.input,
            "deterministic": {
                "score": deterministic_score,
                "passed": deterministic_pass,
                "components": {
                    "constraints": _component_details(constraints),
                    "evidence": _component_details(evidence),
                    "outcome": _component_details(outcome),
                },
            },
            "deepeval": _component_details(deepeval),
            "final_output": trace.final_output,
        },
    )


def _component_details(component) -> dict:
    return {
        "score": component.score,
        "passed": component.passed,
        "details": component.details,
    }
