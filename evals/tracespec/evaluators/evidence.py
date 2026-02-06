from __future__ import annotations

import re
from typing import Any

from evals.tracespec.schema import EvidenceSpec, NormalizedTrace
from evals.tracespec.trace_utils import ComponentResult, extract_json_path, tool_result_events


def evaluate_evidence(trace: NormalizedTrace, spec: EvidenceSpec) -> ComponentResult:
    checks: list[dict[str, Any]] = []
    for artifact in spec.required_artifacts:
        if artifact.kind == "answer_cites_retrieval":
            checks.append(_evaluate_answer_cites_retrieval(trace, artifact.min_citations or 0))
            continue
        if artifact.kind == "tool_output_contains":
            checks.append(_evaluate_tool_output_contains(trace, artifact.tool, artifact.path))
            continue
        checks.append(
            {
                "type": "evidence",
                "artifact": artifact.model_dump(),
                "passed": False,
                "reason": f"Unsupported evidence kind: {artifact.kind}",
            }
        )

    total = len(checks)
    passed_count = sum(1 for check in checks if check["passed"])
    score = 1.0 if total == 0 else round(passed_count / total, 3)
    return ComponentResult(
        name="evidence",
        score=score,
        passed=passed_count == total,
        details={"checks": checks, "passed_checks": passed_count, "total_checks": total},
    )


def _evaluate_answer_cites_retrieval(trace: NormalizedTrace, min_citations: int) -> dict[str, Any]:
    retrieved_ids: set[str] = set()
    for event in tool_result_events(trace, "search.indexQuery"):
        documents = []
        if isinstance(event.result, dict):
            documents = event.result.get("documents", [])
        for doc in documents:
            if isinstance(doc, dict):
                for key in ("doc_id", "id", "key"):
                    if doc.get(key):
                        retrieved_ids.add(str(doc[key]))

    answer = str(trace.final_output)
    bracket_citations = set(re.findall(r"\[([A-Za-z0-9_\-]+)\]", answer))
    mention_citations = {doc_id for doc_id in retrieved_ids if doc_id in answer}
    cited_ids = sorted(bracket_citations.union(mention_citations))
    valid_citations = [citation for citation in cited_ids if citation in retrieved_ids]

    passed = len(valid_citations) >= min_citations
    return {
        "type": "evidence",
        "artifact": "answer_cites_retrieval",
        "passed": passed,
        "reason": f"Found {len(valid_citations)} valid citations; required >= {min_citations}",
        "cited_ids": cited_ids,
        "retrieved_ids": sorted(retrieved_ids),
    }


def _evaluate_tool_output_contains(
    trace: NormalizedTrace, tool_name: str | None, path: str | None
) -> dict[str, Any]:
    if not tool_name or not path:
        return {
            "type": "evidence",
            "artifact": "tool_output_contains",
            "passed": False,
            "reason": "tool_output_contains requires both tool and path",
        }
    matches = 0
    for event in tool_result_events(trace, tool_name):
        value = extract_json_path(event.result, path)
        if value is not None:
            matches += 1
    return {
        "type": "evidence",
        "artifact": "tool_output_contains",
        "tool": tool_name,
        "path": path,
        "passed": matches > 0,
        "reason": f"Found {matches} matching tool outputs",
    }
