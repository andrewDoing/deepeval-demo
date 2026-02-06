from pathlib import Path

from evals.tracespec.loader import load_tracespec_cases


def test_load_default_tracespec_cases() -> None:
    cases_dir = Path("evals") / "tracespec" / "cases"
    cases = load_tracespec_cases(cases_dir)
    assert len(cases) >= 2
    assert {case.task_id for case in cases} >= {"aisearch_answer_001", "sql_maintenance_count_001"}
