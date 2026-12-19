"""Select a small, diverse review queue without using benchmark answers."""

from __future__ import annotations

import math
import pandas as pd


def build_review_queue(candidates: pd.DataFrame, budget: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return selected rows and an ID-keyed log of every skipped candidate.

    The first pass reserves one candidate per observed class where budget permits.
    The second pass fills by priority. Only one occurrence per exact-content family
    is inspected; skipped siblings remain in the audit table, not deleted.
    """
    required = {"sample_id", "observed_label", "priority_score", "duplicate_group_id"}
    if required - set(candidates):
        raise ValueError(f"Queue requires {sorted(required)}")
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 0:
        raise ValueError("Review budget must be a nonnegative integer")
    if candidates.sample_id.isna().any() or candidates.sample_id.duplicated().any():
        raise ValueError("Review candidates need unique, non-null sample IDs")
    if not pd.to_numeric(candidates.priority_score, errors="coerce").map(math.isfinite).all():
        raise ValueError("Review candidates need finite priorities")
    if candidates.observed_label.isna().any():
        raise ValueError("Review candidates need observed labels")
    visible = candidates.sort_values(["priority_score", "sample_id"], ascending=[False, True], kind="stable").copy()
    groups = {row.sample_id: str(row.duplicate_group_id) if pd.notna(row.duplicate_group_id) else str(row.sample_id)
              for row in visible.itertuples()}
    chosen: list[str] = []
    used_groups: set[str] = set()
    seen_classes: set[object] = set()

    def add(row) -> bool:
        group = groups[row.sample_id]
        if group in used_groups or len(chosen) >= budget:
            return False
        chosen.append(row.sample_id)
        used_groups.add(group)
        seen_classes.add(row.observed_label)
        return True

    # Class leaders compete by score when the budget is smaller than class count.
    for row in visible.itertuples():
        if row.observed_label not in seen_classes:
            add(row)
    for row in visible.itertuples():
        add(row)

    order = {sid: i + 1 for i, sid in enumerate(chosen)}
    selected = visible.loc[visible.sample_id.isin(chosen)].copy()
    selected["review_rank"] = selected.sample_id.map(order)
    selected["selection_reason"] = "class_coverage_or_priority"
    selected = selected.sort_values("review_rank").reset_index(drop=True)
    skipped = visible.loc[~visible.sample_id.isin(chosen), ["sample_id", "observed_label", "priority_score", "duplicate_group_id"]].copy()
    skipped["skip_reason"] = skipped.sample_id.map(lambda sid: "duplicate_sibling" if groups[sid] in used_groups else "budget_exhausted")
    return selected, skipped.reset_index(drop=True)
