"""Rare visual pattern preservation analyzer.

Identifies potentially rare but valid visual sub-patterns within each observed class
using cached frozen embeddings, sub-cluster scarcity, intra-class neighborhood density,
and duplicate-group uniqueness so outliers are not blindly assumed to be errors.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dataguard.contracts.validators import validate_visible


def _default_rare_config(config: dict | None = None) -> dict:
    base = {
        "k_neighbors_intra_class": 8,
        "min_class_samples_for_density": 3,
        "subcluster_minority_fraction": 0.15,
        "rare_protection_threshold": 0.62,
        "high_rare_risk_threshold": 0.72,
        "cross_class_contradiction_suppress": 0.75,
    }
    if config:
        section = config.get("rare_pattern", config)
        for key in base:
            if key in section:
                base[key] = section[key]
    return base


def _align_embeddings(samples: pd.DataFrame, embeddings: np.ndarray | None,
                      embedding_index: pd.DataFrame | None = None) -> np.ndarray | None:
    """Align embedding rows strictly by sample_id when an index table is supplied."""
    if embeddings is None:
        return None
    if embedding_index is not None:
        if "sample_id" not in embedding_index or "embedding_row" not in embedding_index:
            raise ValueError("embedding_index requires sample_id and embedding_row")
        row_map = dict(zip(embedding_index.sample_id.astype(str), embedding_index.embedding_row.astype(int)))
        rows = [row_map.get(str(sid)) for sid in samples.sample_id]
        if any(row is None or row < 0 or row >= len(embeddings) for row in rows):
            raise ValueError("Embedding index cannot resolve every sample_id")
        return np.asarray(embeddings, dtype=np.float32)[rows]
    if len(embeddings) != len(samples):
        raise ValueError("Embeddings length must match samples when embedding_index is omitted")
    return np.asarray(embeddings, dtype=np.float32)


def analyze_rare_patterns(
    samples: pd.DataFrame,
    evidence: pd.DataFrame,
    embeddings: np.ndarray | None = None,
    *,
    embedding_index: pd.DataFrame | None = None,
    oof: pd.DataFrame | None = None,
    config: dict | None = None,
) -> pd.DataFrame:
    """Compute per-sample rare visual pattern preservation scores joined by sample_id.

    Higher ``rare_pattern_score`` means removing the sample risks eliminating a distinct,
    under-represented visual pattern within its class.
    """
    validate_visible(samples)
    validate_visible(evidence)
    if set(samples.sample_id) != set(evidence.sample_id):
        raise ValueError("Samples and evidence sample_id membership mismatch")

    cfg = _default_rare_config(config)
    ordered_samples = samples.reset_index(drop=True)
    n = len(ordered_samples)
    if n == 0:
        return pd.DataFrame(
            columns=[
                "sample_id",
                "rare_pattern_score",
                "intra_class_density",
                "centroid_distance",
                "subcluster_size",
                "subcluster_fraction",
                "is_unique_representative",
                "rare_pattern_protected",
                "rare_pattern_reason",
            ]
        )
    ev = evidence.set_index("sample_id").loc[ordered_samples.sample_id].reset_index()

    aligned = _align_embeddings(ordered_samples, embeddings, embedding_index)
    labels = ordered_samples.observed_label.to_numpy()

    intra_density = np.full(n, np.nan, dtype=float)
    centroid_distance = np.full(n, np.nan, dtype=float)
    subcluster_size = np.ones(n, dtype=int)
    subcluster_fraction = np.ones(n, dtype=float)

    # Cluster scarcity within each observed class using existing cluster_id when present.
    if "cluster_id" in ev.columns and ev["cluster_id"].notna().any():
        cluster_ids = ev["cluster_id"].fillna(-1).astype(int).to_numpy()
        class_counts = pd.Series(labels).value_counts().to_dict()
        pair_counts = pd.Series(list(zip(labels.tolist(), cluster_ids.tolist()))).value_counts().to_dict()
        for idx in range(n):
            c_total = max(1, int(class_counts.get(labels[idx], 1)))
            pair_n = int(pair_counts.get((labels[idx], int(cluster_ids[idx])), 1))
            subcluster_size[idx] = pair_n
            subcluster_fraction[idx] = pair_n / c_total

    # Intra-class cosine density & distance to class centroid from embeddings.
    if aligned is not None and n >= 2:
        aligned = np.nan_to_num(aligned, nan=0.0, posinf=0.0, neginf=0.0)
        norms = np.linalg.norm(aligned, axis=1, keepdims=True)
        unit = np.where(norms > 1e-12, aligned / np.maximum(norms, 1e-12), 0.0)
        k_req = int(cfg["k_neighbors_intra_class"])
        min_cls = int(cfg["min_class_samples_for_density"])
        for cls in np.unique(labels):
            pos = np.flatnonzero(labels == cls)
            if len(pos) < min_cls:
                continue
            cls_vecs = unit[pos]
            centroid = cls_vecs.mean(axis=0)
            c_norm = float(np.linalg.norm(centroid))
            if c_norm > 1e-12:
                centroid = centroid / c_norm
                centroid_distance[pos] = np.clip(1.0 - (cls_vecs @ centroid), 0.0, 2.0) / 2.0
            k_eff = min(k_req, len(pos) - 1)
            if k_eff >= 1:
                sim_mat = cls_vecs @ cls_vecs.T
                np.fill_diagonal(sim_mat, -np.inf)
                top_k = np.partition(sim_mat, -k_eff, axis=1)[:, -k_eff:]
                intra_density[pos] = np.clip(top_k.mean(axis=1), -1.0, 1.0)

    # Cross-class contradiction: only suppress rare-pattern protection when BOTH OOF model
    # and global neighbors strongly disagree with the observed label.
    oof_top_prob = np.full(n, np.nan, dtype=float)
    oof_obs_prob = np.full(n, np.nan, dtype=float)
    if oof is not None and "sample_id" in oof:
        validate_visible(oof)
        prob_cols = [col for col in oof.columns if col.startswith("p_class_")]
        if prob_cols:
            oof_idx = oof.set_index("sample_id")
            present_mask = ordered_samples.sample_id.isin(oof_idx.index).to_numpy()
            if present_mask.any():
                sub_sids = ordered_samples.loc[present_mask, "sample_id"].tolist()
                prob_mat = oof_idx.loc[sub_sids, prob_cols].to_numpy(dtype=float)
                oof_top_prob[present_mask] = np.max(prob_mat, axis=1)
                col_map = {col: idx_c for idx_c, col in enumerate(prob_cols)}
                for row_pos, mat_pos in enumerate(np.flatnonzero(present_mask)):
                    c_idx = col_map.get(f"p_class_{int(labels[mat_pos])}")
                    if c_idx is not None:
                        oof_obs_prob[mat_pos] = prob_mat[row_pos, c_idx]

    sample_ids = ordered_samples.sample_id.astype(str).tolist()
    label_by_id = dict(zip(sample_ids, labels.tolist()))
    nn_ids_col = ev["nearest_neighbor_ids"].tolist() if "nearest_neighbor_ids" in ev else [None] * n

    # Identify duplicate-group uniqueness: if another identical-content same-label copy
    # exists and has lower/earlier ID, removing an extra duplicate loses 0 visual patterns.
    content_hashes = ordered_samples.content_hash.astype(str).to_numpy()
    pair_group_counts = pd.Series(list(zip(content_hashes.tolist(), labels.tolist()))).value_counts().to_dict()
    rep_ids = ev["representative_id"].astype(str).to_numpy() if "representative_id" in ev else ordered_samples.sample_id.astype(str).to_numpy()
    dup_conflict = ev["duplicate_conflict"].fillna(False).astype(bool).to_numpy() if "duplicate_conflict" in ev else np.zeros(n, dtype=bool)
    decode_fail = ev["decode_failure"].fillna(False).astype(bool).to_numpy() if "decode_failure" in ev else np.zeros(n, dtype=bool)
    anomaly_sev = ev["anomaly_severity"].to_numpy(dtype=float) if "anomaly_severity" in ev else np.full(n, np.nan)
    label_inc = ev["label_inconsistency"].to_numpy(dtype=float) if "label_inconsistency" in ev else np.full(n, np.nan)

    # Compute percentile rank of isolation within each class for balanced scoring.
    isolation_signal = np.zeros(n, dtype=float)
    for idx in range(n):
        if np.isfinite(intra_density[idx]):
            isolation_signal[idx] = float(np.clip(1.0 - max(0.0, intra_density[idx]), 0.0, 1.0))
        elif np.isfinite(anomaly_sev[idx]):
            isolation_signal[idx] = float(np.clip(anomaly_sev[idx], 0.0, 1.0))

    # Rescale isolation within class relative to class quantiles when embeddings are available.
    if np.isfinite(intra_density).any():
        for cls in np.unique(labels):
            pos = np.flatnonzero((labels == cls) & np.isfinite(intra_density))
            if len(pos) >= 4:
                vals = isolation_signal[pos]
                span = float(np.max(vals) - np.min(vals))
                if span > 1e-8:
                    isolation_signal[pos] = np.clip((vals - np.min(vals)) / span, 0.0, 1.0)

    scores = np.zeros(n, dtype=float)
    protected = np.zeros(n, dtype=bool)
    unique_rep = np.ones(n, dtype=bool)
    reasons: list[str] = []

    protect_thresh = float(cfg["rare_protection_threshold"])
    contradict_suppress = float(cfg["cross_class_contradiction_suppress"])
    minority_thresh = float(cfg["subcluster_minority_fraction"])

    for idx in range(n):
        sid = sample_ids[idx]
        obs_lbl = int(labels[idx])
        same_label_copies = int(pair_group_counts.get((content_hashes[idx], obs_lbl), 1))
        is_redundant_copy = same_label_copies > 1 and sid != str(rep_ids[idx]) and not dup_conflict[idx]
        unique_rep[idx] = not is_redundant_copy

        if decode_fail[idx]:
            scores[idx] = 0.0
            protected[idx] = False
            reasons.append("Decode failure; not a valid preservable visual pattern")
            continue

        if is_redundant_copy:
            scores[idx] = 0.05
            protected[idx] = False
            reasons.append("Redundant exact copy; identical visual pattern remains in retained copy")
            continue

        # Neighbor same-label agreement
        nn_ids = nn_ids_col[idx]
        nn_ids = list(nn_ids) if nn_ids is not None and not isinstance(nn_ids, float) else []
        same_nn_frac = 0.5
        has_valid_nn = False
        if nn_ids:
            valid_nn = [nid for nid in nn_ids if str(nid) in label_by_id]
            if valid_nn:
                has_valid_nn = True
                same_nn_frac = sum(label_by_id[str(nid)] == obs_lbl for nid in valid_nn) / len(valid_nn)

        # Cross-class contradiction check
        cross_contradiction = 0.0
        if np.isfinite(oof_top_prob[idx]) and np.isfinite(oof_obs_prob[idx]):
            top_prob = float(oof_top_prob[idx])
            obs_prob = float(oof_obs_prob[idx])
            if top_prob > obs_prob:
                cross_contradiction = float(np.clip((top_prob - obs_prob) * (1.0 - same_nn_frac + 0.35), 0.0, 1.0))
        elif np.isfinite(label_inc[idx]):
            cross_contradiction = float(np.clip(label_inc[idx] * (1.0 - same_nn_frac + 0.25), 0.0, 1.0))

        scarcity = float(np.clip(1.0 - (subcluster_fraction[idx] / max(minority_thresh * 2.0, 1e-6)), 0.0, 1.0))
        anom_part = float(np.clip(anomaly_sev[idx], 0.0, 1.0)) if np.isfinite(anomaly_sev[idx]) else isolation_signal[idx]
        centroid_part = float(np.clip(centroid_distance[idx], 0.0, 1.0)) if np.isfinite(centroid_distance[idx]) else isolation_signal[idx]

        # Rare-pattern base score combines intra-class isolation, sub-cluster scarcity,
        # and feature unusualness, modulated by plausibility (not strongly contradicted).
        raw_rare = (
            0.35 * isolation_signal[idx]
            + 0.30 * scarcity
            + 0.20 * anom_part
            + 0.15 * centroid_part
        )
        # Neighbor-support bonus when image sits in a small coherent sub-mode (same-label neighbors exist)
        if has_valid_nn and same_nn_frac >= 0.20 and subcluster_fraction[idx] <= minority_thresh:
            raw_rare = min(1.0, raw_rare + 0.12)

        suppression = 1.0 - 0.65 * max(0.0, (cross_contradiction - (1.0 - contradict_suppress)) / max(contradict_suppress, 1e-6))
        final_score = float(np.clip(raw_rare * np.clip(suppression, 0.25, 1.0), 0.0, 1.0))
        scores[idx] = final_score

        is_prot = bool(final_score >= protect_thresh and unique_rep[idx] and cross_contradiction < contradict_suppress)
        protected[idx] = is_prot
        if is_prot:
            reasons.append(
                f"Rare intra-class visual pattern (score {final_score:.2f}; subcluster share {subcluster_fraction[idx]:.1%}); removal risks losing minority visual mode"
            )
        elif cross_contradiction >= contradict_suppress:
            reasons.append("Outlier with strong cross-class consensus disagreement; likely label/content issue rather than valid rare mode")
        else:
            reasons.append("Typical within-class visual density")

    return pd.DataFrame(
        {
            "sample_id": ordered_samples.sample_id.astype(str),
            "rare_pattern_score": scores,
            "intra_class_density": intra_density,
            "centroid_distance": centroid_distance,
            "subcluster_size": subcluster_size,
            "subcluster_fraction": subcluster_fraction,
            "is_unique_representative": unique_rep,
            "rare_pattern_protected": protected,
            "rare_pattern_reason": reasons,
        }
    )
