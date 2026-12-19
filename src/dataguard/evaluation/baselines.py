"""Matched End-Sem training selections built from observable evidence only.

Reference labels are accepted by a separate evaluator-only helper. They must
never be passed to detector preparation, the product UI, or Cleanlab ranking.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from cleanlab.rank import get_label_quality_scores

from dataguard.contracts.validators import validate_probabilities, validate_visible


def _state(samples: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"sample_id": samples.sample_id.to_numpy(),
                         "effective_label": samples.observed_label.to_numpy(),
                         "selected": True})


def matched_baselines(samples: pd.DataFrame, oof: pd.DataFrame,
                      automatic_state: pd.DataFrame, *, seed: int,
                      reviewed_state: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Create observed, random, Cleanlab, automatic and optional reviewed states.

    Random and Cleanlab exclude exactly as many occurrences per observed class
    as the DataGuard automatic state. Cleanlab ranks by self-confidence using
    out-of-fold probabilities, with sample ID as deterministic tie-breaker.
    """
    validate_visible(samples)
    validate_visible(oof)
    if not set(samples.sample_id) == set(oof.sample_id) == set(automatic_state.sample_id):
        raise ValueError("Baseline sample membership mismatch")
    if any(frame.sample_id.duplicated().any() for frame in (samples, oof, automatic_state)):
        raise ValueError("Baseline IDs must be unique")
    if reviewed_state is not None and (reviewed_state.sample_id.duplicated().any() or
                                       set(reviewed_state.sample_id) != set(samples.sample_id)):
        raise ValueError("Reviewed version membership mismatch")
    columns = [f"p_class_{i}" for i in range(10)]
    aligned = oof.set_index("sample_id").loc[samples.sample_id]
    if not np.array_equal(aligned.observed_label.to_numpy(), samples.observed_label.to_numpy()):
        raise ValueError("OOF labels do not match observed labels")
    probs = aligned[columns].to_numpy()
    validate_probabilities(probs)
    auto = automatic_state.set_index("sample_id").loc[samples.sample_id].reset_index()
    if auto.selected.isna().any() or not auto.selected.isin([True, False]).all():
        raise ValueError("Automatic selection must be Boolean")
    if "effective_label" not in auto:
        raise ValueError("Automatic state needs effective labels")
    base = _state(samples)
    random_state = base.copy()
    cleanlab_state = base.copy()
    quality = get_label_quality_scores(labels=samples.observed_label.to_numpy(),
                                       pred_probs=probs, method="self_confidence")
    rng = np.random.default_rng(seed)
    source = samples.reset_index(drop=True)
    for cls in sorted(source.observed_label.unique()):
        positions = np.flatnonzero(source.observed_label.to_numpy() == cls)
        removed = int((~auto.loc[positions, "selected"].astype(bool)).sum())
        if removed > len(positions):
            raise ValueError("Invalid automatic selection")
        if removed:
            random_state.loc[rng.choice(positions, removed, replace=False), "selected"] = False
            rank = sorted(positions, key=lambda i: (float(quality[i]), str(source.iloc[i].sample_id)))
            cleanlab_state.loc[rank[:removed], "selected"] = False
    result = {"observed": base, "random_matched": random_state,
              "cleanlab_only": cleanlab_state, "dataguard_automatic": auto[base.columns]}
    if reviewed_state is not None:
        result["dataguard_reviewed"] = reviewed_state.set_index("sample_id").loc[samples.sample_id].reset_index()[base.columns]
    return result


def evaluator_reference_condition(samples: pd.DataFrame, evaluator_truth: pd.DataFrame) -> pd.DataFrame:
    """Create the clean/reference condition only inside evaluator experiments."""
    if not {"sample_id", "reference_label"}.issubset(evaluator_truth) or evaluator_truth.sample_id.duplicated().any():
        raise ValueError("Evaluator reference table needs unique IDs and labels")
    if set(samples.sample_id) != set(evaluator_truth.sample_id):
        raise ValueError("Reference membership mismatch")
    labels = evaluator_truth.set_index("sample_id").loc[samples.sample_id, "reference_label"]
    if labels.isna().any() or not labels.isin(range(10)).all():
        raise ValueError("Invalid reference labels")
    state = _state(samples)
    state["effective_label"] = labels.to_numpy(dtype=int)
    return state
