from __future__ import annotations

import json
from pathlib import Path

from evals.tracespec.schema import TraceSpecCase


def load_tracespec_case(path: str | Path) -> TraceSpecCase:
    case_path = Path(path)
    payload = json.loads(case_path.read_text(encoding="utf-8"))
    return TraceSpecCase.model_validate(payload)


def load_tracespec_cases(directory: str | Path) -> list[TraceSpecCase]:
    cases_dir = Path(directory)
    if not cases_dir.exists():
        return []
    cases: list[TraceSpecCase] = []
    for case_path in sorted(cases_dir.glob("*.json")):
        cases.append(load_tracespec_case(case_path))
    return cases
