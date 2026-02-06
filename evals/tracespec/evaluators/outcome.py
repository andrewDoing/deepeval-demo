from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from evals.tracespec.schema import AcceptanceSpec, FinalOutputSpec, NormalizedTrace
from evals.tracespec.trace_utils import ComponentResult


def evaluate_outcome(trace: NormalizedTrace, acceptance: AcceptanceSpec) -> ComponentResult:
    checks: list[dict[str, Any]] = []
    if acceptance.final_output is not None:
        checks.extend(_evaluate_final_output(trace.final_output, acceptance.final_output))
    if acceptance.outcome is not None:
        expected = acceptance.outcome.expected
        actual = trace.final_output
        passed = _is_expected_subset(expected, actual)
        checks.append(
            {
                "type": "outcome",
                "rule": {"type": acceptance.outcome.type, "expected": expected},
                "passed": passed,
                "reason": "Actual output matches expected subset" if passed else "Actual output does not match expected subset",
                "actual": actual,
            }
        )

    total = len(checks)
    passed_count = sum(1 for check in checks if check["passed"])
    score = 1.0 if total == 0 else round(passed_count / total, 3)
    return ComponentResult(
        name="outcome",
        score=score,
        passed=passed_count == total,
        details={"checks": checks, "passed_checks": passed_count, "total_checks": total},
    )


def _evaluate_final_output(final_output: Any, spec: FinalOutputSpec) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    text_output = final_output if isinstance(final_output, str) else json.dumps(final_output, sort_keys=True)

    for item in spec.must_include:
        checks.append(
            {
                "type": "final_output",
                "rule": {"must_include": item},
                "passed": item in text_output,
                "reason": f"Required token present={item in text_output}",
            }
        )
    for item in spec.must_not_include:
        checks.append(
            {
                "type": "final_output",
                "rule": {"must_not_include": item},
                "passed": item not in text_output,
                "reason": f"Forbidden token present={item in text_output}",
            }
        )

    if spec.type == "schema" and spec.output_schema:
        parsed = _parse_json_like(final_output)
        checks.extend(_evaluate_schema(parsed, spec.output_schema))

    if spec.type == "rubric" and spec.min_score is not None:
        pseudo_score = 5.0 if all(check["passed"] for check in checks) else 0.0
        checks.append(
            {
                "type": "rubric",
                "rule": {"min_score": spec.min_score},
                "passed": pseudo_score >= spec.min_score,
                "reason": f"Pseudo rubric score={pseudo_score}",
            }
        )
    return checks


def _parse_json_like(value: Any) -> Any:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return None
    try:
        return json.loads(value)
    except Exception:
        return None


def _evaluate_schema(output: Any, schema: dict[str, str]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    if not isinstance(output, dict):
        checks.append(
            {
                "type": "schema",
                "rule": {"schema": schema},
                "passed": False,
                "reason": "Final output is not a JSON object",
            }
        )
        return checks
    for key, expected_type in schema.items():
        exists = key in output
        type_ok = exists and _type_matches(output[key], expected_type)
        checks.append(
            {
                "type": "schema",
                "rule": {"field": key, "type": expected_type},
                "passed": exists and type_ok,
                "reason": f"exists={exists}, type_ok={type_ok}",
            }
        )
    return checks


def _type_matches(value: Any, expected_type: str) -> bool:
    lowered = expected_type.lower()
    if lowered == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if lowered == "string":
        return isinstance(value, str)
    if lowered == "datetime":
        if not isinstance(value, str):
            return False
        try:
            datetime.fromisoformat(value.replace("Z", "+00:00"))
            return True
        except Exception:
            return False
    return True


def _is_expected_subset(expected: Any, actual: Any) -> bool:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        for key, value in expected.items():
            if key not in actual or not _is_expected_subset(value, actual[key]):
                return False
        return True
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) > len(actual):
            return False
        return all(_is_expected_subset(item, actual[idx]) for idx, item in enumerate(expected))
    return expected == actual
