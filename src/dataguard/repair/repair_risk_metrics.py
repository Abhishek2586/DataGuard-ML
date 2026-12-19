"""Uncertainty estimation and per-action predicted risk/benefit metrics.

Combines detector evidence, out-of-fold probability entropy/margin, missing-signal
availability, and rare-pattern preservation scores to quantify uncertainty and
estimate risk and benefit for KEEP, REMOVE, RELABEL, and QUARANTINE.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dataguard.contracts.validators import validate_visible

REPAIR_ACTIONS = ("KEEP", "REMOVE", "RELABEL", "QUARANTINE")


def _default_risk_config(config: dict | None = None) -> dict:
    base = {
        "missing_signal_uncertainty_penalty": 0.30,
        "max_class_loss_fraction": 0.10,
    }
    if config:
        for section_name in ("uncertainty", "safeguards"):
            section = config.get(section_name, {})
            for key in base:
                if key in section:
                    base[key] = section[key]
        for key in base:
            if key in config:
                base[key] = config[key]
    return base


def _normalized_entropy(probs: np.ndarray) -> np.ndarray:
    k = probs.shape[1]
    if k <= 1:
        return np.zeros(len(probs), dtype=float)
    clipped = np.clip(probs, 1e-12, 1.0)
    entropy = -np.sum(clipped * np.log(clipped), axis=1)
    return np.clip(entropy / np.log(k), 0.0, 1.0)


def compute_repair_risk_metrics(
    samples: pd.DataFrame,
    evidence: pd.DataFrame,
    scores: pd.DataFrame,
    rare_patterns: pd.DataFrame,
    *,
    oof: pd.DataFrame | None = None,
    config: dict | None = None,
) -> pd.DataFrame:
    """Compute uncertainty, confidence, and action-level risk/benefit estimates by sample_id."""
    validate_visible(samples)
    validate_visible(evidence)
    validate_visible(scores)
    validate_visible(rare_patterns)

    ids = set(samples.sample_id)
    for name, frame in (("evidence", evidence), ("scores", scores), ("rare_patterns", rare_patterns)):
        if frame.sample_id.duplicated().any() or set(frame.sample_id) != ids:
            raise ValueError(f"{name} sample_id membership mismatch")

    cfg = _default_risk_config(config)
    ordered = samples.reset_index(drop=True)
    ev = evidence.set_index("sample_id").loc[ordered.sample_id].reset_index()
    sc = scores.set_index("sample_id").loc[ordered.sample_id].reset_index()
    rp = rare_patterns.set_index("sample_id").loc[ordered.sample_id].reset_index()

    n = len(ordered)
    if n == 0:
        return pd.DataFrame(
            columns=[
                "sample_id",
                "confidence_score",
                "uncertainty_score",
                "oof_entropy",
                "oof_top_prob",
                "oof_margin",
                "oof_observed_prob",
                "neighbor_observed_agreement",
                "neighbor_suggested_agreement",
                "keep_benefit",
                "keep_risk",
                "remove_benefit",
                "remove_risk",
                "relabel_benefit",
                "relabel_risk",
                "quarantine_benefit",
                "quarantine_risk",
            ]
        )
    sample_ids = ordered.sample_id.astype(str).tolist()
    labels = ordered.observed_label.to_numpy()
    label_by_id = dict(zip(sample_ids, labels.tolist()))

    # Extract OOF probability stats when available
    top_prob = np.full(n, np.nan, dtype=float)
    second_prob = np.full(n, np.nan, dtype=float)
    obs_prob = np.full(n, np.nan, dtype=float)
    prob_entropy = np.full(n, np.nan, dtype=float)
    if oof is not None and "sample_id" in oof:
        validate_visible(oof)
        prob_cols = [col for col in oof.columns if col.startswith("p_class_")]
        if prob_cols:
            oof_idx = oof.set_index("sample_id")
            present_mask = ordered.sample_id.isin(oof_idx.index).to_numpy()
            if present_mask.any():
                sub_sids = ordered.loc[present_mask, "sample_id"].tolist()
                mat = oof_idx.loc[sub_sids, prob_cols].to_numpy(dtype=float)
                sorted_probs = np.sort(mat, axis=1)
                top_prob[present_mask] = sorted_probs[:, -1]
                second_prob[present_mask] = sorted_probs[:, -2] if mat.shape[1] >= 2 else 0.0
                prob_entropy[present_mask] = _normalized_entropy(mat)
                col_map = {col: idx_c for idx_c, col in enumerate(prob_cols)}
                for row_pos, mat_pos in enumerate(np.flatnonzero(present_mask)):
                    c_idx = col_map.get(f"p_class_{int(labels[mat_pos])}")
                    if c_idx is not None:
                        obs_prob[mat_pos] = float(mat[row_pos, c_idx])

    # Precompute neighbor agreement with observed and suggested labels
    top_probable = ev["top_probable_label"].to_numpy(dtype=float) if "top_probable_label" in ev else np.full(n, np.nan)
    nn_obs_agree = np.full(n, np.nan, dtype=float)
    nn_sug_agree = np.full(n, np.nan, dtype=float)
    if "nearest_neighbor_ids" in ev:
        nn_ids_col = ev["nearest_neighbor_ids"].tolist()
        for i in range(n):
            nns = nn_ids_col[i]
            if nns is None or isinstance(nns, float) or not len(nns):
                continue
            valid_nn = [label_by_id[str(nid)] for nid in nns if str(nid) in label_by_id]
            if not valid_nn:
                continue
            nn_obs_agree[i] = sum(lbl == int(labels[i]) for lbl in valid_nn) / len(valid_nn)
            if np.isfinite(top_probable[i]):
                sug = int(top_probable[i])
                nn_sug_agree[i] = sum(lbl == sug for lbl in valid_nn) / len(valid_nn)

    L = ev["label_inconsistency"].to_numpy(dtype=float) if "label_inconsistency" in ev else np.full(n, np.nan)
    A = ev["anomaly_severity"].to_numpy(dtype=float) if "anomaly_severity" in ev else np.full(n, np.nan)
    D = ev["duplicate_evidence"].to_numpy(dtype=float) if "duplicate_evidence" in ev else np.zeros(n, dtype=float)
    Q = ev["quality_severity"].to_numpy(dtype=float) if "quality_severity" in ev else np.zeros(n, dtype=float)
    group_size = ev["group_size"].fillna(1).to_numpy(dtype=int) if "group_size" in ev else np.ones(n, dtype=int)
    dup_conflict = ev["duplicate_conflict"].fillna(False).to_numpy(dtype=bool) if "duplicate_conflict" in ev else np.zeros(n, dtype=bool)
    decode_fail = ev["decode_failure"].fillna(False).to_numpy(dtype=bool) if "decode_failure" in ev else np.zeros(n, dtype=bool)
    label_flag = ev["label_issue_flag"].fillna(False).to_numpy(dtype=bool) if "label_issue_flag" in ev else np.zeros(n, dtype=bool)
    rare_score = rp["rare_pattern_score"].to_numpy(dtype=float)
    rare_prot = rp["rare_pattern_protected"].to_numpy(dtype=bool)
    unique_rep = rp["is_unique_representative"].to_numpy(dtype=bool)

    class_counts = pd.Series(labels).value_counts().to_dict()
    max_loss_frac = float(cfg["max_class_loss_fraction"])

    rows = []
    penalty_missing = float(cfg["missing_signal_uncertainty_penalty"])

    for i in range(n):
        l_val = float(L[i]) if np.isfinite(L[i]) else np.nan
        a_val = float(A[i]) if np.isfinite(A[i]) else np.nan
        d_val = float(D[i]) if np.isfinite(D[i]) else 0.0
        q_val = float(Q[i]) if np.isfinite(Q[i]) else 0.0

        # Missing signal fraction drives epistemic uncertainty
        missing_count = int(not np.isfinite(l_val)) + int(not np.isfinite(a_val))
        missing_penalty = (missing_count / 2.0) * penalty_missing

        # Predictive uncertainty from OOF probabilities or fallback label inconsistency
        if np.isfinite(prob_entropy[i]):
            entropy = float(prob_entropy[i])
            margin = float(np.clip(top_prob[i] - second_prob[i], 0.0, 1.0))
        else:
            entropy = 0.65 if np.isnan(l_val) else float(np.clip(1.0 - abs(2.0 * l_val - 1.0), 0.1, 0.85))
            margin = float(np.clip(1.0 - entropy, 0.0, 1.0))

        # Signal disagreement (e.g., high anomaly without label disagreement, or duplicate conflict)
        conflict_penalty = 0.35 if dup_conflict[i] else 0.0
        if np.isfinite(l_val) and np.isfinite(nn_obs_agree[i]):
            # When model flags a label issue but neighbors still agree with observed label, uncertainty rises
            if label_flag[i] and nn_obs_agree[i] >= 0.45:
                conflict_penalty += 0.25

        # Clear deterministic cases (non-conflicting exact duplicate copy or decode failure) have low decision uncertainty
        if decode_fail[i] or (group_size[i] > 1 and not unique_rep[i] and not dup_conflict[i]):
            uncertainty = 0.05
        else:
            uncertainty = float(np.clip(0.50 * entropy + 0.20 * (1.0 - margin) + missing_penalty + conflict_penalty, 0.02, 0.99))
        confidence = float(1.0 - uncertainty)

        # Class scarcity penalty if sample is removed/quarantined
        cls_total = max(1, int(class_counts.get(int(labels[i]), 1)))
        single_removal_frac = 1.0 / cls_total
        scarcity_risk = float(np.clip(single_removal_frac / max(max_loss_frac, 1e-4), 0.0, 1.0)) * 0.25

        l_safe = l_val if np.isfinite(l_val) else 0.0
        a_safe = a_val if np.isfinite(a_val) else 0.0
        sug_agree = float(nn_sug_agree[i]) if np.isfinite(nn_sug_agree[i]) else 0.5
        has_suggested_label = bool(np.isfinite(top_probable[i]) and int(top_probable[i]) != int(labels[i]))

        # 1. KEEP: safe baseline preservation; risky only if clearly corrupted/duplicated/mislabeled
        keep_benefit = float(np.clip(0.55 + 0.35 * rare_score[i] + 0.10 * (1.0 - l_safe), 0.0, 1.0))
        is_redundant_copy = bool(group_size[i] > 1 and not unique_rep[i] and not dup_conflict[i])
        keep_risk = float(np.clip(
            max(
                0.90 if decode_fail[i] else 0.0,
                0.70 if is_redundant_copy else 0.0,
                0.75 * l_safe * (1.0 - 0.5 * uncertainty),
                0.55 * q_val,
            ),
            0.0,
            1.0,
        ))

        # 2. REMOVE: beneficial for redundant copies or decode failures; very risky for unique/rare/uncertain samples
        if is_redundant_copy:
            remove_benefit = 0.88
            remove_risk = float(np.clip(0.06 + scarcity_risk * 0.2, 0.0, 1.0))
        elif decode_fail[i]:
            remove_benefit = 0.92
            remove_risk = 0.05
        else:
            remove_benefit = float(np.clip(0.45 * q_val + 0.35 * l_safe + 0.20 * a_safe, 0.0, 1.0))
            remove_risk = float(np.clip(
                0.35
                + 0.45 * rare_score[i]
                + 0.30 * uncertainty
                + (0.25 if rare_prot[i] else 0.0)
                + (0.20 if dup_conflict[i] else 0.0)
                + scarcity_risk,
                0.0,
                1.0,
            ))

        # 3. RELABEL: high benefit only if label mismatch is clear & model+neighbors agree on suggested class
        if not has_suggested_label or decode_fail[i]:
            relabel_benefit = 0.0
            relabel_risk = 0.98
        else:
            t_prob = float(top_prob[i]) if np.isfinite(top_prob[i]) else (1.0 - l_safe * 0.1)
            relabel_benefit = float(np.clip(0.50 * l_safe + 0.30 * t_prob + 0.20 * sug_agree, 0.0, 1.0))
            relabel_risk = float(np.clip(
                0.45 * uncertainty
                + 0.25 * (1.0 - t_prob)
                + 0.20 * (1.0 - sug_agree)
                + (0.30 if dup_conflict[i] else 0.0)
                + (0.15 if rare_prot[i] else 0.0),
                0.0,
                1.0,
            ))

        # 4. QUARANTINE: isolate for human verification; moderate benefit on suspicious/conflicting samples
        suspicious_strength = max(l_safe, a_safe, q_val, 0.7 if dup_conflict[i] else 0.0, 0.95 if decode_fail[i] else 0.0)
        quarantine_benefit = float(np.clip(0.35 + 0.55 * suspicious_strength, 0.0, 1.0))
        quarantine_risk = float(np.clip(
            0.12 + 0.30 * rare_score[i] + scarcity_risk + (0.15 if suspicious_strength < 0.3 else 0.0),
            0.0,
            1.0,
        ))

        rows.append(
            {
                "sample_id": sample_ids[i],
                "confidence_score": confidence,
                "uncertainty_score": uncertainty,
                "oof_entropy": prob_entropy[i],
                "oof_top_prob": top_prob[i],
                "oof_margin": (top_prob[i] - second_prob[i]) if (np.isfinite(top_prob[i]) and np.isfinite(second_prob[i])) else np.nan,
                "oof_observed_prob": obs_prob[i],
                "neighbor_observed_agreement": nn_obs_agree[i],
                "neighbor_suggested_agreement": nn_sug_agree[i],
                "keep_benefit": keep_benefit,
                "keep_risk": keep_risk,
                "remove_benefit": remove_benefit,
                "remove_risk": remove_risk,
                "relabel_benefit": relabel_benefit,
                "relabel_risk": relabel_risk,
                "quarantine_benefit": quarantine_benefit,
                "quarantine_risk": quarantine_risk,
            }
        )
    return pd.DataFrame(rows)
