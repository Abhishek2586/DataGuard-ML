"""Evaluator-only component rankings; product scoring remains unchanged."""

from __future__ import annotations

import numpy as np
import pandas as pd

COMPONENTS = {"label_only": "L", "duplicate_only": "D",
              "anomaly_only": "A", "quality_only": "Q",
              "full": "LADQ"}


def ablation_rankings(scores: pd.DataFrame, weights: dict[str, float]) -> dict[str, pd.DataFrame]:
    if {"sample_id", "L", "A", "D", "Q"} - set(scores) or scores.sample_id.duplicated().any():
        raise ValueError("Ablations need unique IDs and L/A/D/Q components")
    if set(weights) != set("LADQ") or any(value < 0 for value in weights.values()) or not np.isclose(sum(weights.values()), 1):
        raise ValueError("Weights must be nonnegative and sum to one")
    output = {}
    for name, active in COMPONENTS.items():
        values = scores[list(active)].to_numpy(dtype=float)
        valid = np.isfinite(values)
        weight = np.asarray([weights[key] for key in active])
        denominator = valid @ weight
        score = np.divide(100 * (np.where(valid, values, 0) @ weight), denominator,
                          out=np.full(len(scores), np.nan), where=denominator > 0)
        table = pd.DataFrame({"sample_id": scores.sample_id, "priority_score": score})
        output[name] = table.sort_values(["priority_score", "sample_id"], ascending=[False, True],
                                         na_position="last", kind="stable").reset_index(drop=True)
    return output


def evaluator_topk_selection(samples: pd.DataFrame, ranking: pd.DataFrame, k: int,
                             *, max_exclusion_fraction: float | None = .1) -> pd.DataFrame:
    """Select top-k exclusions for *evaluator-only* safeguard ablations."""
    if k < 0 or k > len(samples) or set(samples.sample_id) != set(ranking.sample_id):
        raise ValueError("Invalid top-k request or sample membership")
    if max_exclusion_fraction is not None and not 0 <= max_exclusion_fraction <= 1:
        raise ValueError("Invalid class cap")
    if k == 0:
        return pd.DataFrame({"sample_id": samples.sample_id,
                             "effective_label": samples.observed_label, "selected": True})
    source = samples.set_index("sample_id")
    counts = source.observed_label.value_counts().to_dict()
    removed = {cls: 0 for cls in counts}
    chosen = []
    for sid in ranking.sample_id:
        cls = source.loc[sid, "observed_label"]
        if max_exclusion_fraction is not None and removed[cls] + 1 > int(np.floor(counts[cls] * max_exclusion_fraction)):
            continue
        chosen.append(sid)
        removed[cls] += 1
        if len(chosen) == k:
            break
    if len(chosen) != k:
        raise ValueError("Class cap cannot satisfy requested exclusion count")
    state = pd.DataFrame({"sample_id": samples.sample_id,
                          "effective_label": samples.observed_label,
                          "selected": ~samples.sample_id.isin(chosen)})
    return state
