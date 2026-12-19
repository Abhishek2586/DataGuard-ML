"""Evaluator-only component and class-guard smoke study on saved evidence."""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataguard.evaluation.ablations import ablation_rankings, evaluator_topk_selection
from dataguard.evaluation.review_budget import review_budget_metrics


def main():
    run = ROOT / "artifacts/midsem/demo_run"
    output = ROOT / "artifacts/endsem/ablations/midsem_saved_smoke"
    if output.exists():
        raise FileExistsError("Ablation smoke output already exists")
    samples = pd.read_parquet(run / "manifests/samples.parquet")
    scores = pd.read_parquet(run / "scores/scores.parquet")
    truth = pd.read_parquet(ROOT / "data/evaluator_only/midsem_v1_truth.parquet")
    flags = truth[["sample_id"]].copy()
    flags["is_issue"] = truth.issue_types.map(lambda issues: len(issues) > 0)
    weights = {"L": .45, "A": .25, "D": .15, "Q": .15}
    rankings = ablation_rankings(scores, weights)
    candidates = samples[["sample_id", "observed_label"]]
    results = []
    for name, ranking in rankings.items():
        selected = ranking.head(100)[["sample_id"]].copy()
        selected["review_rank"] = range(1, len(selected) + 1)
        measured = review_budget_metrics(candidates, selected, flags, "is_issue", [100]).iloc[0].to_dict()
        measured["condition"] = name
        results.append(measured)
    full = rankings["full"]
    guard = evaluator_topk_selection(samples, full, 100, max_exclusion_fraction=.1)
    unguarded = evaluator_topk_selection(samples, full, 100, max_exclusion_fraction=None)
    output.mkdir(parents=True)
    report = {"status": "saved_midsem_smoke_only", "component_study": results,
              "product_policy_changed": False,
              "class_guard_study": {
                  "with_guard": {str(k): int(v) for k, v in samples.loc[~guard.selected, "observed_label"].value_counts().items()},
                  "without_guard": {str(k): int(v) for k, v in samples.loc[~unguarded.selected, "observed_label"].value_counts().items()}},
              "downstream_training_run": None}
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output / 'report.json'), "components": list(rankings)}, indent=2))


if __name__ == "__main__":
    main()
