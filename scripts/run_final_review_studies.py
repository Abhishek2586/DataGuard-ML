"""Measure final review budgets and component ablations using isolated evaluator truth."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataguard.evaluation.ablations import ablation_rankings, evaluator_topk_selection
from dataguard.evaluation.review_budget import random_matched_queue, review_budget_metrics
from dataguard.review.queue import build_review_queue
from dataguard.versioning.store import load_effective_state


def _exclusion_effect(samples: pd.DataFrame, truth: pd.DataFrame, ids) -> dict:
    chosen = samples[samples.sample_id.isin(ids)]
    truth_flags = truth.set_index("sample_id").loc[chosen.sample_id, "is_issue"].astype(bool)
    before = samples.observed_label.value_counts().sort_index()
    after = samples.loc[~samples.sample_id.isin(ids), "observed_label"].value_counts().reindex(before.index, fill_value=0)
    return {"hypothetical_exclusions": len(chosen), "known_valid_excluded": int((~truth_flags).sum()),
            "class_retained": {str(k): int(v) for k, v in after.items()},
            "minimum_class_retention_fraction": float((after / before).min())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="mixed_issues_v1")
    args = parser.parse_args()
    run = ROOT / "artifacts/endsem/final" / args.run_name
    budget_out = ROOT / "artifacts/endsem/review_budget/final" / args.run_name
    ablation_out = ROOT / "artifacts/endsem/ablations/final" / args.run_name
    if budget_out.exists() or ablation_out.exists():
        raise FileExistsError("Final study output already exists")
    samples = pd.read_parquet(run / "manifests/samples.parquet")
    scores = pd.read_parquet(run / "scores/scores.parquet")
    groups = pd.read_parquet(run / "evidence/duplicate_groups.parquet")
    truth = pd.read_parquet(ROOT / "data/evaluator_only/endsem" / f"{args.run_name}_truth.parquet")
    if any(frame.sample_id.duplicated().any() or set(frame.sample_id) != set(samples.sample_id)
           for frame in (samples, scores, groups, truth)):
        raise ValueError("Study membership mismatch")
    flags = truth[["sample_id"]].copy()
    flags["is_issue"] = truth.issue_types.map(lambda issues: len(issues) > 0)
    candidates = samples[["sample_id", "observed_label"]].merge(
        scores[["sample_id", "priority_score"]], on="sample_id", validate="one_to_one").merge(
        groups[["sample_id", "duplicate_group_id"]], on="sample_id", validate="one_to_one")
    budget_rows = []
    for budget in (25, 50, 100, 250, 500):
        queue, _ = build_review_queue(candidates, budget)
        random = random_matched_queue(candidates, queue, 2026 + budget)
        for name, selected in (("DataGuard queue", queue), ("Class-matched random", random)):
            record = review_budget_metrics(candidates, selected, flags, "is_issue", [budget]).iloc[0].to_dict()
            record.update(_exclusion_effect(samples, flags, set(selected.sample_id)))
            record.update(condition=name, exclusion_interpretation="counterfactual_top_k_not_product_policy")
            budget_rows.append(record)
    weights = {"L": .45, "A": .25, "D": .15, "Q": .15}
    ranking_rows = []
    rankings = ablation_rankings(scores, weights)
    for name, ranking in rankings.items():
        selected = ranking.head(100)[["sample_id"]].copy()
        selected["review_rank"] = range(1, len(selected) + 1)
        record = review_budget_metrics(candidates, selected, flags, "is_issue", [100]).iloc[0].to_dict()
        record.update(_exclusion_effect(samples, flags, set(selected.sample_id)))
        record["condition"] = name
        ranking_rows.append(record)
    guard = evaluator_topk_selection(samples, rankings["full"], 500, max_exclusion_fraction=.1)
    unguarded = evaluator_topk_selection(samples, rankings["full"], 500, max_exclusion_fraction=None)
    automatic = load_effective_state(samples, run, "midsem_v1")
    reviewed = json.loads((run / "oracle_assisted_review_protocol.json").read_text())
    if reviewed["mode"] != "oracle_assisted_evaluator_simulation_not_human_review":
        raise ValueError("Reviewed provenance is not explicit")
    reviewed_state = load_effective_state(samples, run, reviewed["version_id"])
    versions = {}
    for name, state in (("automatic", automatic), ("oracle_assisted_simulation", reviewed_state)):
        ids = set(state.loc[~state.selected, "sample_id"])
        versions[name] = _exclusion_effect(samples, flags, ids)
        versions[name]["label_changes"] = int((state.effective_label.to_numpy() != samples.observed_label.to_numpy()).sum())
    budget_out.mkdir(parents=True)
    ablation_out.mkdir(parents=True)
    budget_report = {"status": "full_synthetic_evaluator_measurement", "source_run": args.run_name,
                     "issue_definition": "Any injected issue in evaluator-only truth",
                     "exclusion_warning": "Queue review does not automatically exclude samples; exclusion impact is hypothetical",
                     "downstream_per_budget": None, "budgets": budget_rows}
    ablation_report = {"status": "full_synthetic_evaluator_measurement", "source_run": args.run_name,
                       "weights": weights, "product_policy_changed": False,
                       "component_study": ranking_rows,
                       "class_guard_500": {"with_guard": _exclusion_effect(samples, flags, set(guard.loc[~guard.selected, "sample_id"])),
                                           "without_guard": _exclusion_effect(samples, flags, set(unguarded.loc[~unguarded.selected, "sample_id"]))},
                       "automatic_vs_oracle_assisted": versions,
                       "downstream_per_component": None}
    (budget_out / "report.json").write_text(json.dumps(budget_report, indent=2), encoding="utf-8")
    pd.DataFrame(budget_rows).to_csv(budget_out / "review_efficiency.csv", index=False)
    (ablation_out / "report.json").write_text(json.dumps(ablation_report, indent=2), encoding="utf-8")
    pd.DataFrame(ranking_rows).to_csv(ablation_out / "component_comparison.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, part in pd.DataFrame(budget_rows).groupby("condition"):
        ax.plot(part.budget, part.found_issues, marker="o", label=name)
    ax.set(xlabel="Images reviewed", ylabel="Known issues found", title="Review efficiency on synthetic issues")
    ax.legend()
    fig.tight_layout()
    fig.savefig(budget_out / "review_efficiency.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    frame = pd.DataFrame(ranking_rows)
    ax.bar(frame.condition, frame.found_issues)
    ax.set(ylabel="Known issues in top 100", title="Evidence component ablations")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(ablation_out / "component_comparison.png", dpi=180)
    plt.close(fig)
    print(json.dumps({"review_budget": str(budget_out), "ablations": str(ablation_out),
                      "reviewed_provenance": reviewed["mode"]}, indent=2))


if __name__ == "__main__":
    main()
