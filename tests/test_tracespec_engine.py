from evals.tracespec.engine import evaluate_tracespec_case, load_default_tracespec_cases


def test_tracespec_engine_scores_between_zero_and_one() -> None:
    cases = load_default_tracespec_cases()
    result = evaluate_tracespec_case(cases[0])
    assert 0 <= result.score <= 1


def test_tracespec_engine_case_passes_deterministic_checks() -> None:
    cases = load_default_tracespec_cases()
    target = next(case for case in cases if case.task_id == "sql_maintenance_count_001")
    result = evaluate_tracespec_case(target)
    assert result.passed
    assert result.details["deterministic"]["passed"] is True
