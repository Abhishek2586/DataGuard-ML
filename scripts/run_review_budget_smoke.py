"""Evaluate review yield on frozen saved evidence without changing it."""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataguard.evaluation.review_budget import random_matched_queue, review_budget_metrics
from dataguard.review.queue import build_review_queue


def main():
    run = ROOT / "artifacts/midsem/demo_run"
    target = ROOT / "artifacts/endsem/review_budget/midsem_saved_smoke"
    if target.exists():
        raise FileExistsError("Smoke report already exists")
    samples = pd.read_parquet(run / "manifests/samples.parquet")
    scores = pd.read_parquet(run / "scores/scores.parquet")
    groups = pd.read_parquet(run / "evidence/duplicate_groups.parquet")
    candidates = samples[["sample_id", "observed_label"]].merge(
        scores[["sample_id", "priority_score"]], on="sample_id", validate="one_to_one").merge(
        groups[["sample_id", "duplicate_group_id"]], on="sample_id", validate="one_to_one")
    truth = pd.read_parquet(ROOT / "data/evaluator_only/midsem_v1_truth.parquet")
    flags = truth[["sample_id"]].copy()
    flags["is_issue"] = truth.issue_types.map(lambda issues: len(issues) > 0)
    budgets = [25, 50, 100, 250, 500]
    rows = []
    for budget in budgets:
        selected, skipped = build_review_queue(candidates, budget)
        baseline = random_matched_queue(candidates, selected, 2026 + budget)
        for name, queue in (("DataGuard queue", selected), ("Class-matched random", baseline)):
            record = review_budget_metrics(candidates, queue, flags, "is_issue", [budget]).iloc[0].to_dict()
            record.update({"condition": name,
                           "reviewed_class_counts": {str(k): int(v) for k, v in queue.observed_label.value_counts().items()}})
            rows.append(record)
    target.mkdir(parents=True)
    report = {"status": "saved_midsem_smoke_only", "source_run": "midsem_v1",
              "issue_definition": "Any injected issue in evaluator-only truth",
              "random_policy": "Same budget and observed-class counts; seed 2026 + budget",
              "budgets": rows, "downstream_model_result": None}
    (target / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(target / 'report.json'), "budgets": budgets,
                      "conditions": 2}, indent=2))


if __name__ == "__main__":
    main()
