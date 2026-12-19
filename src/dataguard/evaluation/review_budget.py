"""Evaluator-only review-budget comparison; never called by product-mode UI."""

from __future__ import annotations

import numpy as np
import pandas as pd


def random_matched_queue(candidates: pd.DataFrame, reference_queue: pd.DataFrame,
                         seed: int) -> pd.DataFrame:
    """Draw a reproducible same-size, same-observed-class random baseline."""
    required = {"sample_id", "observed_label"}
    if required - set(candidates) or required - set(reference_queue):
        raise ValueError("Both queues need IDs and observed classes")
    if candidates.sample_id.duplicated().any() or reference_queue.sample_id.duplicated().any():
        raise ValueError("Queue IDs must be unique")
    if not set(reference_queue.sample_id).issubset(set(candidates.sample_id)):
        raise ValueError("Reference queue must come from candidates")
    aligned = candidates.set_index("sample_id").loc[reference_queue.sample_id, "observed_label"].to_numpy()
    if not np.array_equal(aligned, reference_queue.observed_label.to_numpy()):
        raise ValueError("Reference queue class labels disagree with candidates")
    rng = np.random.default_rng(seed)
    chosen = []
    for cls, count in reference_queue.observed_label.value_counts().sort_index().items():
        pool = candidates.loc[candidates.observed_label == cls, "sample_id"].to_numpy()
        if len(pool) < count:
            raise ValueError("Insufficient candidates in a class")
        chosen.extend(rng.choice(pool, int(count), replace=False).tolist())
    rng.shuffle(chosen)
    result = candidates.set_index("sample_id").loc[chosen].reset_index()
    result["review_rank"] = np.arange(1, len(result) + 1)
    return result


def review_budget_metrics(candidates: pd.DataFrame, selected: pd.DataFrame,
                          evaluator_truth: pd.DataFrame, issue_column: str,
                          budgets: list[int]) -> pd.DataFrame:
    """Compute measured queue yield with ID-based evaluator-only truth joins.

    The caller must supply true issue flags. Custom datasets lacking reference
    annotations must not call this function or display these metrics.
    """
    if issue_column not in evaluator_truth or "sample_id" not in evaluator_truth:
        raise ValueError("Evaluator truth needs IDs and the requested issue flag")
    for frame in (candidates, selected, evaluator_truth):
        if "sample_id" not in frame or frame.sample_id.isna().any() or frame.sample_id.duplicated().any():
            raise ValueError("Every input needs unique, non-null IDs")
    if "review_rank" not in selected or selected.review_rank.duplicated().any():
        raise ValueError("Selected queue needs unique review ranks")
    if set(candidates.sample_id) != set(evaluator_truth.sample_id):
        raise ValueError("Evaluator truth membership differs from candidates")
    if not set(selected.sample_id).issubset(set(candidates.sample_id)):
        raise ValueError("Selected IDs must be candidates")
    truth = evaluator_truth.set_index("sample_id")[issue_column]
    if truth.isna().any() or not truth.isin([True, False, 0, 1]).all():
        raise ValueError("Issue flags must be known Boolean values")
    ordered = selected.sort_values("review_rank")
    positives = int(truth.astype(bool).sum())
    results = []
    for budget in budgets:
        if not isinstance(budget, int) or isinstance(budget, bool) or budget < 0 or budget > len(ordered):
            raise ValueError("Budget must fit the ranked review queue")
        ids = ordered.sample_id.iloc[:budget]
        found = int(truth.loc[ids].astype(bool).sum())
        results.append({"budget": budget, "found_issues": found,
                        "precision_at_budget": found / budget if budget else 0.0,
                        "recall_at_budget": found / positives if positives else 0.0,
                        "useful_corrections_per_review": found / budget if budget else 0.0,
                        "total_known_issues": positives})
    return pd.DataFrame(results)
