from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evals.deepeval_runner import run_all_with_deepeval_runner


def _summarize(results: list[dict]) -> dict[str, object]:
    by_category: dict[str, list[float]] = {}
    pass_count = 0

    for result in results:
        category = result["category"]
        by_category.setdefault(category, []).append(result["score"])
        if result["passed"]:
            pass_count += 1

    category_scores = {
        category: round(sum(scores) / len(scores), 3)
        for category, scores in by_category.items()
    }
    overall_score = round(sum(result["score"] for result in results) / max(1, len(results)), 3)

    return {
        "overall_score": overall_score,
        "pass_rate": round(pass_count / max(1, len(results)), 3),
        "category_scores": category_scores,
        "total_cases": len(results),
        "passed_cases": pass_count,
    }


def main() -> None:
    results = run_all_with_deepeval_runner()

    summary = _summarize(results)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "results": results,
    }

    output_dir = Path("evals") / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "latest.json"
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("DeepEval Agent Demo Results")
    print(f"Overall score: {summary['overall_score']}")
    print(f"Pass rate: {summary['pass_rate']}")
    print("Category scores:")
    for category, score in summary["category_scores"].items():
        print(f"  - {category}: {score}")
    print(f"Saved report to: {output_path}")


if __name__ == "__main__":
    main()
