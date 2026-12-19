"""Evaluator-only CIFAR-10N metrics from completed observable detector outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

from dataguard.evaluation.review_budget import review_budget_metrics
from dataguard.review.queue import build_review_queue


def evaluate_cifar10n_run(run: Path, truth_path: Path, budgets=(25, 50, 100, 250, 500)) -> dict:
    run, truth_path = Path(run), Path(truth_path)
    samples = pd.read_parquet(run / "samples.parquet")
    evidence = pd.read_parquet(run / "evidence/evidence.parquet")
    scores = pd.read_parquet(run / "scores/scores.parquet")
    groups = pd.read_parquet(run / "evidence/duplicate_groups.parquet")
    truth = pd.read_parquet(truth_path)
    if not set(samples.sample_id) == set(evidence.sample_id) == set(scores.sample_id) == set(truth.sample_id):
        raise ValueError("CIFAR-10N evaluator membership mismatch")
    joined = truth[["sample_id", "is_label_issue"]].merge(
        evidence[["sample_id", "label_issue_flag", "label_inconsistency"]], on="sample_id", validate="one_to_one")
    actual = joined.is_label_issue.astype(bool).to_numpy()
    predicted = joined.label_issue_flag.astype(bool).to_numpy()
    precision, recall, f1, _ = precision_recall_fscore_support(actual, predicted,
                        average="binary", zero_division=0)
    metrics = {"known_label_issues": int(actual.sum()), "flagged": int(predicted.sum()),
               "precision": float(precision), "recall": float(recall), "f1": float(f1),
               "average_precision": float(average_precision_score(actual, joined.label_inconsistency))
                                    if actual.any() else None}
    candidates = samples[["sample_id", "observed_label"]].merge(
        scores[["sample_id", "priority_score"]], on="sample_id", validate="one_to_one").merge(
        groups[["sample_id", "duplicate_group_id"]], on="sample_id", validate="one_to_one")
    usable = [int(b) for b in budgets if b <= len(candidates)]
    queue, _ = build_review_queue(candidates, max(usable)) if usable else (None, None)
    yield_metrics = review_budget_metrics(candidates, queue, truth.rename(columns={"is_label_issue": "is_issue"}),
                                          "is_issue", usable).to_dict("records") if usable else []
    return {"status": "measured_run", "source": "CIFAR-10N human annotations",
            "detector_label_metrics": metrics, "review_budgets": yield_metrics,
            "audit_count": len(samples), "truth_path": str(truth_path)}
