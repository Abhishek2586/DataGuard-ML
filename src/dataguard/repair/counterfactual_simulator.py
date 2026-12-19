"""Counterfactual repair simulator for pre-modification impact estimation.

Simulates KEEP, REMOVE, RELABEL, and QUARANTINE decisions at both sample and
dataset-scenario levels before any dataset version is committed. All performance
estimates are explicitly marked as simulated/predicted estimates, never as
measured classifier results.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dataguard.contracts.validators import validate_visible
from dataguard.repair.repair_risk_metrics import REPAIR_ACTIONS


def _default_sim_config(config: dict | None = None) -> dict:
    base = {
        "max_class_loss_fraction": 0.10,
        "min_retained_per_class": 2,
        "noise_reduction_weight": 0.45,
        "diversity_weight": 0.30,
        "balance_weight": 0.25,
        "max_estimated_accuracy_gain_scale": 0.04,
        "max_estimated_f1_gain_scale": 0.045,
    }
    if config:
        for section_name in ("safeguards", "simulator"):
            section = config.get(section_name, {})
            for key in base:
                if key in section:
                    base[key] = section[key]
        for key in base:
            if key in config:
                base[key] = config[key]
    return base


def _class_balance_entropy(counts: np.ndarray) -> float:
    positive = counts[counts > 0].astype(float)
    if len(positive) <= 1:
        return 0.0 if len(positive) == 0 else 1.0
    probs = positive / positive.sum()
    entropy = -np.sum(probs * np.log(probs))
    return float(np.clip(entropy / np.log(len(positive)), 0.0, 1.0))


def _evaluate_scenario_metrics(
    scenario_name: str,
    actions: np.ndarray,
    proposed_labels: np.ndarray,
    samples: pd.DataFrame,
    evidence: pd.DataFrame,
    rare_patterns: pd.DataFrame,
    risk_metrics: pd.DataFrame,
    embeddings: np.ndarray | None,
    cfg: dict,
) -> dict:
    """Compute structural, diversity, and surrogate predicted impact for one scenario."""
    n = len(samples)
    orig_labels = samples.observed_label.to_numpy(dtype=int)
    selected = np.isin(actions, ["KEEP", "RELABEL"])
    retained_count = int(selected.sum())
    excluded_count = int(n - retained_count)
    relabeled_count = int(np.sum((actions == "RELABEL") & selected))
    quarantined_count = int(np.sum(actions == "QUARANTINE"))
    removed_count = int(np.sum(actions == "REMOVE"))

    all_classes = np.sort(np.unique(orig_labels))
    orig_counts = np.array([int(np.sum(orig_labels == c)) for c in all_classes], dtype=int)
    sim_counts = np.array([int(np.sum((proposed_labels == c) & selected)) for c in all_classes], dtype=int)
    orig_selected_per_class = np.array([int(np.sum((orig_labels == c) & selected)) for c in all_classes], dtype=int)

    loss_fracs = (orig_counts - orig_selected_per_class) / np.maximum(orig_counts, 1)
    max_loss = float(cfg["max_class_loss_fraction"])
    min_ret = int(cfg["min_retained_per_class"])
    safeguard_violations = int(np.sum((loss_fracs > max_loss) | (sim_counts < min_ret)))

    orig_entropy = _class_balance_entropy(orig_counts)
    sim_entropy = _class_balance_entropy(sim_counts)

    # Diversity: cluster coverage and embedding dispersion within retained samples
    cluster_coverage = 1.0
    if "cluster_id" in evidence.columns and evidence["cluster_id"].notna().any():
        orig_pairs = set(zip(orig_labels.tolist(), evidence["cluster_id"].fillna(-1).astype(int).tolist()))
        sim_pairs = set(
            zip(
                proposed_labels[selected].tolist(),
                evidence.loc[selected, "cluster_id"].fillna(-1).astype(int).tolist(),
            )
        )
        cluster_coverage = len(sim_pairs) / max(1, len(orig_pairs))

    dispersion_ratio = 1.0
    if embeddings is not None and len(embeddings) == n and retained_count >= 2:
        clean_emb = np.nan_to_num(np.asarray(embeddings, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        orig_var = float(np.mean(np.var(clean_emb, axis=0)))
        sim_var = float(np.mean(np.var(clean_emb[selected], axis=0)))
        dispersion_ratio = float(np.clip(sim_var / max(orig_var, 1e-12), 0.0, 1.5))
    diversity_score = float(np.clip(0.65 * cluster_coverage + 0.35 * min(1.0, dispersion_ratio), 0.0, 1.0))

    # Rare-pattern retention
    rare_mask = rare_patterns["rare_pattern_protected"].to_numpy(dtype=bool)
    if rare_mask.any():
        rare_retention = float(np.mean(selected[rare_mask]))
    else:
        rare_retention = 1.0

    # Estimated residual noise & quality profile (observable proxy only)
    l_inc = evidence["label_inconsistency"].fillna(0.0).to_numpy(dtype=float) if "label_inconsistency" in evidence else np.zeros(n)
    q_sev = evidence["quality_severity"].fillna(0.0).to_numpy(dtype=float) if "quality_severity" in evidence else np.zeros(n)
    relabel_conf = risk_metrics["confidence_score"].to_numpy(dtype=float)
    relabel_risk = risk_metrics["relabel_risk"].to_numpy(dtype=float)

    orig_mean_noise = float(np.mean(0.7 * l_inc + 0.3 * q_sev)) if n > 0 else 0.0
    if retained_count > 0:
        residual_l = l_inc.copy()
        rel_mask = (actions == "RELABEL") & selected
        # If relabeled, residual inconsistency is replaced by estimated relabel risk
        residual_l[rel_mask] = relabel_risk[rel_mask]
        sim_mean_noise = float(np.mean(0.7 * residual_l[selected] + 0.3 * q_sev[selected]))
    else:
        sim_mean_noise = 0.0 if n == 0 else 1.0

    # Duplicate redundancy fraction
    dup_mask = (evidence["group_size"].to_numpy(dtype=int) > 1) if "group_size" in evidence else np.zeros(n, dtype=bool)
    orig_dup_frac = float(np.mean(dup_mask)) if n > 0 else 0.0
    sim_dup_frac = float(np.mean(dup_mask[selected])) if retained_count > 0 else 0.0

    noise_reduction = float(np.clip(orig_mean_noise - sim_mean_noise + 0.25 * (orig_dup_frac - sim_dup_frac), -0.5, 0.5))
    # Penalize wrong-relabel expected risk and diversity/rare-pattern loss
    expected_relabel_error = float(np.sum(relabel_risk[(actions == "RELABEL") & selected]) / max(1, retained_count))
    diversity_delta = diversity_score - 1.0
    balance_delta = sim_entropy - orig_entropy
    rare_loss_penalty = (1.0 - rare_retention) * 0.35

    net_proxy = (
        float(cfg["noise_reduction_weight"]) * noise_reduction
        + float(cfg["diversity_weight"]) * diversity_delta
        + float(cfg["balance_weight"]) * balance_delta
        - 0.50 * expected_relabel_error
        - rare_loss_penalty
    )
    est_acc_delta = float(np.clip(net_proxy * float(cfg["max_estimated_accuracy_gain_scale"]) / 0.15, -0.15, 0.10))
    est_f1_delta = float(np.clip((net_proxy - 0.5 * rare_loss_penalty) * float(cfg["max_estimated_f1_gain_scale"]) / 0.15, -0.18, 0.10))

    if scenario_name == "KEEP_ORIGINAL":
        est_acc_delta = 0.0
        est_f1_delta = 0.0

    # Mean confidence of non-KEEP decisions
    changed = actions != "KEEP"
    mean_action_conf = float(np.mean(relabel_conf[changed])) if changed.any() else 1.0

    return {
        "scenario": scenario_name,
        "result_type": "SIMULATED_ESTIMATE",
        "is_predicted_estimate": True,
        "total_samples": n,
        "retained_samples": retained_count,
        "excluded_samples": excluded_count,
        "removed_samples": removed_count,
        "quarantined_samples": quarantined_count,
        "relabeled_samples": relabeled_count,
        "class_balance_entropy_before": round(orig_entropy, 4),
        "class_balance_entropy_after": round(sim_entropy, 4),
        "cluster_coverage_ratio": round(cluster_coverage, 4),
        "image_diversity_score": round(diversity_score, 4),
        "rare_pattern_retention_rate": round(rare_retention, 4),
        "estimated_noise_score_before": round(orig_mean_noise, 4),
        "estimated_noise_score_after": round(sim_mean_noise, 4),
        "safeguard_violations": safeguard_violations,
        "mean_repair_confidence": round(mean_action_conf, 4),
        "predicted_accuracy_delta": round(est_acc_delta, 4),
        "predicted_macro_f1_delta": round(est_f1_delta, 4),
        "class_counts_before": {int(c): int(cnt) for c, cnt in zip(all_classes, orig_counts)},
        "class_counts_after": {int(c): int(cnt) for c, cnt in zip(all_classes, sim_counts)},
    }


def simulate_counterfactual_scenarios(
    samples: pd.DataFrame,
    evidence: pd.DataFrame,
    rare_patterns: pd.DataFrame,
    risk_metrics: pd.DataFrame,
    decisions: pd.DataFrame,
    *,
    embeddings: np.ndarray | None = None,
    config: dict | None = None,
) -> pd.DataFrame:
    """Compare original dataset against simulated KEEP, REMOVE, RELABEL, QUARANTINE, and Safe-Repair scenarios."""
    validate_visible(samples)
    validate_visible(evidence)
    validate_visible(rare_patterns)
    validate_visible(risk_metrics)
    validate_visible(decisions)

    cfg = _default_sim_config(config)
    ordered = samples.reset_index(drop=True)
    ev = evidence.set_index("sample_id").loc[ordered.sample_id].reset_index()
    rp = rare_patterns.set_index("sample_id").loc[ordered.sample_id].reset_index()
    rm = risk_metrics.set_index("sample_id").loc[ordered.sample_id].reset_index()
    dc = decisions.set_index("sample_id").loc[ordered.sample_id].reset_index()

    n = len(ordered)
    orig_labels = ordered.observed_label.to_numpy(dtype=int)
    sug_labels = (
        ev["top_probable_label"].fillna(ordered.observed_label).to_numpy(dtype=int)
        if "top_probable_label" in ev
        else orig_labels.copy()
    )
    suspicious = dc["is_suspicious"].to_numpy(dtype=bool)
    has_diff_sug = sug_labels != orig_labels

    # Scenario 1: KEEP (baseline original dataset)
    keep_actions = np.full(n, "KEEP", dtype=object)

    # Scenario 2: Aggressive REMOVE all suspicious samples
    remove_actions = np.where(suspicious, "REMOVE", "KEEP")

    # Scenario 3: Aggressive RELABEL all suspicious label-mismatch samples (else KEEP)
    relabel_actions = np.where(suspicious & has_diff_sug, "RELABEL", "KEEP")
    relabel_labels = np.where(relabel_actions == "RELABEL", sug_labels, orig_labels)

    # Scenario 4: QUARANTINE all suspicious samples
    quarantine_actions = np.where(suspicious, "QUARANTINE", "KEEP")

    # Scenario 5: Proposed Predictive Safe-Repair Engine policy
    safe_actions = dc["recommended_action"].to_numpy(dtype=object)
    safe_suggested = dc["suggested_label"].fillna(ordered.observed_label).to_numpy(dtype=int)
    safe_labels = np.where(safe_actions == "RELABEL", safe_suggested, orig_labels)

    scenarios = [
        ("KEEP_ORIGINAL", keep_actions, orig_labels),
        ("REMOVE_ALL_SUSPICIOUS", remove_actions, orig_labels),
        ("RELABEL_ALL_SUSPICIOUS", relabel_actions, relabel_labels),
        ("QUARANTINE_ALL_SUSPICIOUS", quarantine_actions, orig_labels),
        ("PREDICTIVE_SAFE_REPAIR", safe_actions, safe_labels),
    ]

    rows = [
        _evaluate_scenario_metrics(name, act, lbl, ordered, ev, rp, rm, embeddings, cfg)
        for name, act, lbl in scenarios
    ]
    return pd.DataFrame(rows)


def simulate_sample_counterfactuals(
    sample_id: str,
    samples: pd.DataFrame,
    evidence: pd.DataFrame,
    rare_patterns: pd.DataFrame,
    risk_metrics: pd.DataFrame,
    *,
    config: dict | None = None,
) -> pd.DataFrame:
    """Simulate the 4 candidate actions (KEEP, REMOVE, RELABEL, QUARANTINE) for one image."""
    validate_visible(samples)
    cfg = _default_sim_config(config)

    s_row = samples.set_index("sample_id").loc[sample_id]
    e_row = evidence.set_index("sample_id").loc[sample_id]
    r_row = rare_patterns.set_index("sample_id").loc[sample_id]
    m_row = risk_metrics.set_index("sample_id").loc[sample_id]

    obs_lbl = int(s_row["observed_label"])
    class_count = int((samples.observed_label == obs_lbl).sum())
    max_loss_frac = float(cfg["max_class_loss_fraction"])
    min_ret = int(cfg["min_retained_per_class"])
    rare_score = float(r_row["rare_pattern_score"])
    rare_prot = bool(r_row["rare_pattern_protected"])
    unique_rep = bool(r_row["is_unique_representative"])
    subcluster_size = int(r_row["subcluster_size"])
    top_prob = e_row.get("top_probable_label")
    has_sug = bool(pd.notna(top_prob) and int(top_prob) != obs_lbl)
    l_inc = float(e_row["label_inconsistency"]) if pd.notna(e_row.get("label_inconsistency")) else 0.0
    q_sev = float(e_row["quality_severity"]) if pd.notna(e_row.get("quality_severity")) else 0.0
    dup_conflict = bool(e_row.get("duplicate_conflict", False))

    # Approximate single-sample deltas relative to KEEP
    rows = []
    for action in REPAIR_ACTIONS:
        benefit = float(m_row[f"{action.lower()}_benefit"])
        risk = float(m_row[f"{action.lower()}_risk"])
        safeguard_violation = False
        available = True

        if action == "KEEP":
            class_delta = 0
            diversity_impact = 0.0
            rare_impact = 0.0
            noise_delta = 0.0
            est_perf_delta = 0.0
            note = "Retains original sample and label; preserves diversity and rare patterns."
        elif action == "REMOVE":
            class_delta = -1
            if class_count - 1 < min_ret or (1.0 / max(1, class_count)) > max_loss_frac:
                safeguard_violation = True
            if rare_prot:
                safeguard_violation = True
            diversity_impact = 0.0 if not unique_rep else -round(1.0 / max(1, subcluster_size), 4)
            rare_impact = 0.0 if not unique_rep else -round(rare_score, 4)
            noise_delta = round(0.7 * l_inc + 0.3 * q_sev, 4)
            est_perf_delta = round((benefit - risk) * 0.002, 5)
            note = (
                "Safe redundant copy removal; identical sibling remains."
                if not unique_rep and not dup_conflict
                else "WARNING: Removes unique visual sample; blocked if rare-pattern protected or class safeguard exceeded."
            )
        elif action == "RELABEL":
            available = has_sug and not bool(e_row.get("decode_failure", False))
            class_delta = -1 if available else 0
            if available and (class_count - 1 < min_ret):
                safeguard_violation = True
            diversity_impact = 0.0
            rare_impact = round(-0.2 * rare_score if available else 0.0, 4)
            noise_delta = round((l_inc - risk) if available else 0.0, 4)
            est_perf_delta = round((benefit - risk) * 0.0025 if available else -0.005, 5)
            note = (
                f"Reassigns label {obs_lbl} -> {int(top_prob)}; safe only under high model + neighbor consensus."
                if available
                else "No distinct valid replacement label suggested."
            )
        else:  # QUARANTINE
            class_delta = -1
            if class_count - 1 < min_ret:
                safeguard_violation = True
            diversity_impact = 0.0 if not unique_rep else -round(0.5 / max(1, subcluster_size), 4)
            rare_impact = 0.0 if not unique_rep else -round(0.5 * rare_score, 4)
            noise_delta = round(0.5 * max(l_inc, q_sev), 4)
            est_perf_delta = round((benefit - risk) * 0.0015, 5)
            note = "Isolates image for human verification without permanently deleting source data."

        rows.append(
            {
                "sample_id": sample_id,
                "action": action,
                "available": available,
                "predicted_benefit": round(benefit, 4),
                "predicted_risk": round(risk, 4),
                "net_safety_score": round(benefit - risk, 4),
                "class_count_delta": class_delta,
                "diversity_impact_estimate": diversity_impact,
                "rare_pattern_impact_estimate": rare_impact,
                "estimated_noise_reduction": noise_delta,
                "predicted_performance_delta": est_perf_delta,
                "is_predicted_estimate": True,
                "safeguard_violation": safeguard_violation,
                "impact_summary": note,
            }
        )
    return pd.DataFrame(rows)

