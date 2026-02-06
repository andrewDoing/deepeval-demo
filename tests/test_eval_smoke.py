from evals.metrics import evaluate_retrieval_case, evaluate_tool_case
from evals.retrieval_cases import RETRIEVAL_CASES
from evals.tool_cases import TOOL_USE_CASES


def test_tool_eval_scores_between_zero_and_one() -> None:
    result = evaluate_tool_case(TOOL_USE_CASES[0])
    assert 0 <= result.score <= 1


def test_retrieval_eval_scores_between_zero_and_one() -> None:
    result = evaluate_retrieval_case(RETRIEVAL_CASES[0])
    assert 0 <= result.score <= 1