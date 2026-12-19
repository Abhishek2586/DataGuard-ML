"""Evaluator-only final synthetic metrics, separate from observable detection."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

from dataguard.evaluation.review_budget import random_matched_queue, review_budget_metrics
from dataguard.review.queue import build_review_queue


def evaluate_final_synthetic(run: Path, truth_path: Path,
                             budgets=(25, 50, 100, 250, 500)) -> dict:
    run, truth_path = Path(run), Path(truth_path)
    samples = pd.read_parquet(run / "manifests/samples.parquet")
    evidence = pd.read_parquet(run / "evidence/evidence.parquet")
    scores = pd.read_parquet(run / "scores/scores.parquet")
    groups = pd.read_parquet(run / "evidence/duplicate_groups.parquet")
    truth = pd.read_parquet(truth_path)
    ids = set(samples.sample_id)
    if any(frame.sample_id.duplicated().any() or set(frame.sample_id) != ids
           for frame in (samples, evidence, scores, groups, truth)):
        raise ValueError("Final evaluator IDs disagree")
    joined = truth[["sample_id", "issue_types"]].merge(evidence, on="sample_id", validate="one_to_one")
    labels = {}
    for family, prediction, strength in (("label_flip", "label_issue_flag", "label_inconsistency"),
                                         ("exact_duplicate", "duplicate_evidence", "duplicate_evidence"),
                                         ("degradation", "quality_severity", "quality_severity")):
        actual = joined.issue_types.map(lambda issues: family in issues).astype(bool)
        flagged = joined[prediction].astype(float) >= (.8 if family == "degradation" else .5)
        precision, recall, f1, _ = precision_recall_fscore_support(actual, flagged,
                                  average="binary", zero_division=0)
        labels[family] = {"known_occurrences": int(actual.sum()), "flagged": int(flagged.sum()),
                          "precision": float(precision), "recall": float(recall),
                          "f1": float(f1),
                          "average_precision": float(average_precision_score(actual, joined[strength]))
                                               if actual.any() else None}
    candidates = samples[["sample_id", "observed_label"]].merge(
        scores[["sample_id", "priority_score"]], on="sample_id", validate="one_to_one").merge(
        groups[["sample_id", "duplicate_group_id"]], on="sample_id", validate="one_to_one")
    flags = truth[["sample_id"]].copy()
    flags["is_issue"] = truth.issue_types.map(lambda issues: len(issues) > 0)
    budgets = [int(b) for b in budgets if b <= len(samples)]
    rows = []
    for budget in budgets:
        queue, _ = build_review_queue(candidates, budget)
        random = random_matched_queue(candidates, queue, 2026 + budget)
        for name, selected in (("DataGuard queue", queue), ("Class-matched random", random)):
            item = review_budget_metrics(candidates, selected, flags, "is_issue", [budget]).iloc[0].to_dict()
            item["condition"] = name
            rows.append(item)
    return {"status": "measured_run", "source": "controlled_synthetic_mixed_issues",
            "audit_count": len(samples), "detector_metrics": labels,
            "review_budgets": rows,
            "duplicate_precision_caveat": "Injected truth marks added copies; duplicate detector also flags their originals"}
