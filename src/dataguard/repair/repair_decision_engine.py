"""Uncertainty-aware Predictive Safe-Repair decision engine.

Combines detector signals, rare-pattern preservation, counterfactual risk/benefit
estimates, and predictive uncertainty to either recommend an automatic safe repair,
protect rare patterns, or explicitly abstain and route to human review.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dataguard.contracts.validators import validate_visible


def _default_decision_config(config: dict | None = None) -> dict:
    base = {
        "suspicious_priority_threshold": 45.0,
        "suspicious_anomaly_threshold": 0.80,
        "suspicious_quality_threshold": 0.80,
        "auto_repair_confidence_min": 0.78,
        "auto_repair_risk_max": 0.28,
        "max_entropy_for_auto": 0.50,
        "enable_auto_relabel": True,
        "relabel_prob_min": 0.85,
        "relabel_prob_margin_min": 0.55,
        "relabel_label_inconsistency_min": 0.82,
        "relabel_neighbor_agreement_min": 0.50,
        "quarantine_decode_failure": True,
        "quarantine_quality_min": 0.92,
        "remove_exact_duplicate_same_label": True,
        "abstain_on_conflict": True,
        "max_class_loss_fraction": 0.10,
        "min_retained_per_class": 2,
    }
    if config:
        for key in ("suspicious_priority_threshold", "suspicious_anomaly_threshold", "suspicious_quality_threshold"):
            if key in config:
                base[key] = config[key]
        for section_name in ("uncertainty", "decision_policy", "safeguards"):
            section = config.get(section_name, {})
            for key in base:
                if key in section:
                    base[key] = section[key]
        for key in base:
            if key in config:
                base[key] = config[key]
    return base


def evaluate_repair_decisions(
    samples: pd.DataFrame,
    evidence: pd.DataFrame,
    scores: pd.DataFrame,
    rare_patterns: pd.DataFrame,
    risk_metrics: pd.DataFrame,
    *,
    config: dict | None = None,
) -> pd.DataFrame:
    """Produce uncertainty-aware repair recommendations joined by sample_id."""
    validate_visible(samples)
    validate_visible(evidence)
    validate_visible(scores)
    validate_visible(rare_patterns)
    validate_visible(risk_metrics)

    cfg = _default_decision_config(config)
    ordered = samples.reset_index(drop=True)
    ev = evidence.set_index("sample_id").loc[ordered.sample_id].reset_index()
    sc = scores.set_index("sample_id").loc[ordered.sample_id].reset_index()
    rp = rare_patterns.set_index("sample_id").loc[ordered.sample_id].reset_index()
    rm = risk_metrics.set_index("sample_id").loc[ordered.sample_id].reset_index()

    n = len(ordered)
    if n == 0:
        return pd.DataFrame(
            {
                "sample_id": pd.Series(dtype=str),
                "observed_label": pd.Series(dtype=int),
                "suggested_label": pd.Series(dtype=object),
                "priority_score": pd.Series(dtype=float),
                "is_suspicious": pd.Series(dtype=bool),
                "rare_pattern_score": pd.Series(dtype=float),
                "rare_pattern_protected": pd.Series(dtype=bool),
                "confidence_score": pd.Series(dtype=float),
                "uncertainty_score": pd.Series(dtype=float),
                "recommended_action": pd.Series(dtype=object),
                "predicted_benefit": pd.Series(dtype=float),
                "predicted_risk": pd.Series(dtype=float),
                "auto_repaired": pd.Series(dtype=bool),
                "needs_human_review": pd.Series(dtype=bool),
                "abstained": pd.Series(dtype=bool),
                "rejected_for_removal": pd.Series(dtype=bool),
                "decision_source": pd.Series(dtype=object),
                "explanation": pd.Series(dtype=object),
            }
        )
    labels = ordered.observed_label.to_numpy(dtype=int)
    class_counts = pd.Series(labels).value_counts().to_dict()
    max_loss = float(cfg["max_class_loss_fraction"])
    min_ret = int(cfg["min_retained_per_class"])
    class_exclusion_budget = {
        cls: max(0, min(int(np.floor(cnt * max_loss)), cnt - min_ret))
        for cls, cnt in class_counts.items()
    }

    # Pre-rank deterministic execution order by confidence descending, priority descending, sample_id ascending
    order_df = pd.DataFrame(
        {
            "pos": np.arange(n),
            "sample_id": ordered.sample_id.astype(str),
            "confidence": rm["confidence_score"].to_numpy(dtype=float),
            "priority": sc["priority_score"].fillna(0.0).to_numpy(dtype=float),
        }
    ).sort_values(["confidence", "priority", "sample_id"], ascending=[False, False, True], kind="stable")

    records: list[dict | None] = [None] * n
    conf_min = float(cfg["auto_repair_confidence_min"])
    risk_max = float(cfg["auto_repair_risk_max"])
    ent_max = float(cfg["max_entropy_for_auto"])
    susp_prio_thresh = float(cfg["suspicious_priority_threshold"])
    susp_anom_thresh = float(cfg["suspicious_anomaly_threshold"])
    susp_qual_thresh = float(cfg["suspicious_quality_threshold"])
    q_min_quarantine = float(cfg["quarantine_quality_min"])

    s_ids = ordered.sample_id.astype(str).tolist()
    obs_labels = labels.tolist()
    priorities = sc["priority_score"].fillna(0.0).to_numpy(dtype=float) if "priority_score" in sc else np.zeros(n)
    group_sizes = ev["group_size"].fillna(1).to_numpy(dtype=int) if "group_size" in ev else np.ones(n, dtype=int)
    dup_conflicts = ev["duplicate_conflict"].fillna(False).to_numpy(dtype=bool) if "duplicate_conflict" in ev else np.zeros(n, dtype=bool)
    decode_fails = ev["decode_failure"].fillna(False).to_numpy(dtype=bool) if "decode_failure" in ev else np.zeros(n, dtype=bool)
    label_flags = ev["label_issue_flag"].fillna(False).to_numpy(dtype=bool) if "label_issue_flag" in ev else np.zeros(n, dtype=bool)
    l_incs = ev["label_inconsistency"].to_numpy(dtype=float) if "label_inconsistency" in ev else np.full(n, np.nan)
    a_sevs = ev["anomaly_severity"].to_numpy(dtype=float) if "anomaly_severity" in ev else np.full(n, np.nan)
    q_sevs = ev["quality_severity"].fillna(0.0).to_numpy(dtype=float) if "quality_severity" in ev else np.zeros(n, dtype=float)
    top_prob_lbls = ev["top_probable_label"].to_numpy(dtype=float) if "top_probable_label" in ev else np.full(n, np.nan)

    rare_scores = rp["rare_pattern_score"].to_numpy(dtype=float)
    rare_prots = rp["rare_pattern_protected"].to_numpy(dtype=bool)
    unique_reps = rp["is_unique_representative"].to_numpy(dtype=bool)
    confs = rm["confidence_score"].to_numpy(dtype=float)
    uncs = rm["uncertainty_score"].to_numpy(dtype=float)
    oof_ents = rm["oof_entropy"].to_numpy(dtype=float) if "oof_entropy" in rm else np.full(n, np.nan)
    oof_tops = rm["oof_top_prob"].to_numpy(dtype=float) if "oof_top_prob" in rm else np.full(n, np.nan)
    oof_margins = rm["oof_margin"].to_numpy(dtype=float) if "oof_margin" in rm else np.full(n, np.nan)
    nn_sug_agrees = rm["neighbor_suggested_agreement"].to_numpy(dtype=float) if "neighbor_suggested_agreement" in rm else np.full(n, np.nan)
    benefits_by_action = {a: rm[f"{a.lower()}_benefit"].to_numpy(dtype=float) for a in ("KEEP", "REMOVE", "RELABEL", "QUARANTINE")}
    risks_by_action = {a: rm[f"{a.lower()}_risk"].to_numpy(dtype=float) for a in ("KEEP", "REMOVE", "RELABEL", "QUARANTINE")}

    for pos in order_df["pos"].tolist():
        sid = s_ids[pos]
        obs_lbl = obs_labels[pos]
        priority = float(priorities[pos])
        group_size = int(group_sizes[pos])
        dup_conflict = bool(dup_conflicts[pos])
        decode_fail = bool(decode_fails[pos])
        label_flag = bool(label_flags[pos])
        l_inc = float(l_incs[pos])
        a_sev = float(a_sevs[pos])
        q_sev = float(q_sevs[pos])
        top_prob_lbl = top_prob_lbls[pos]
        has_sug_lbl = bool(np.isfinite(top_prob_lbl) and int(top_prob_lbl) != obs_lbl)
        sug_lbl = int(top_prob_lbl) if has_sug_lbl else None

        rare_score = float(rare_scores[pos])
        rare_prot = bool(rare_prots[pos])
        unique_rep = bool(unique_reps[pos])
        conf = float(confs[pos])
        unc = float(uncs[pos])
        oof_ent = float(oof_ents[pos])
        oof_top = float(oof_tops[pos])
        oof_margin = float(oof_margins[pos])
        nn_sug_agree = float(nn_sug_agrees[pos])

        is_suspicious = bool(
            decode_fail
            or dup_conflict
            or group_size > 1
            or label_flag
            or priority >= susp_prio_thresh
            or (np.isfinite(a_sev) and a_sev >= susp_anom_thresh)
            or q_sev >= susp_qual_thresh
        )

        # Default decision fields
        rec_action = "KEEP"
        auto_approved = False
        needs_human_review = False
        abstained = False
        rejected_for_removal = False
        decision_source = "clean_keep"
        explanation = "No suspicious anomaly, quality, duplicate, or label conflict signals detected."

        if is_suspicious:
            is_redundant_copy = bool(group_size > 1 and not unique_rep and not dup_conflict)
            entropy_ok = (not np.isfinite(oof_ent)) or (oof_ent <= ent_max)

            # Case 1: Unreadable/corrupted file -> Quarantine automatically
            if decode_fail and bool(cfg["quarantine_decode_failure"]):
                if class_exclusion_budget[obs_lbl] > 0:
                    rec_action = "QUARANTINE"
                    auto_approved = True
                    class_exclusion_budget[obs_lbl] -= 1
                    decision_source = "predictive_engine_auto_decode_quarantine"
                    explanation = "Image failed decoding; quarantined automatically to prevent training crashes while preserving source file reference."
                else:
                    rec_action = "QUARANTINE"
                    needs_human_review = True
                    abstained = True
                    decision_source = "safeguard_human_review"
                    explanation = "Image failed decoding, but per-class exclusion limit was reached; flagged for human review."

            # Case 2: Redundant exact copy with matching observed label -> Safe REMOVE (maps to DEDUPLICATE)
            elif is_redundant_copy and bool(cfg["remove_exact_duplicate_same_label"]):
                if class_exclusion_budget[obs_lbl] > 0 and float(risks_by_action["REMOVE"][pos]) <= risk_max:
                    rec_action = "REMOVE"
                    auto_approved = True
                    class_exclusion_budget[obs_lbl] -= 1
                    decision_source = "predictive_engine_auto_dedup"
                    explanation = "Byte-identical duplicate with matching label and retained sibling; safe automatic removal."
                else:
                    rec_action = "KEEP"
                    needs_human_review = True
                    abstained = True
                    rejected_for_removal = True
                    decision_source = "class_safeguard_abstain"
                    explanation = "Exact duplicate copy rejected from automatic removal due to per-class retention safeguard."

            # Case 3: Duplicate with conflicting labels -> Explicit abstain / human verification
            elif dup_conflict and bool(cfg["abstain_on_conflict"]):
                rec_action = "QUARANTINE"
                needs_human_review = True
                abstained = True
                rejected_for_removal = True
                decision_source = "conflict_abstain_human_review"
                explanation = "Identical image content appears with conflicting labels; abstaining from auto-repair and routing to human review."

            # Case 4: Rare-pattern protection guard prevents removal/exclusion of rare valid sub-patterns
            elif rare_prot and not label_flag and q_sev < q_min_quarantine:
                rec_action = "KEEP"
                auto_approved = False
                needs_human_review = True
                abstained = True
                rejected_for_removal = True
                decision_source = "rare_pattern_guard"
                explanation = (
                    f"Protected as a rare intra-class visual pattern (score {rare_score:.2f}); "
                    "rejected for removal and kept pending optional human verification."
                )

            # Case 5: High-confidence RELABEL candidate (skip representatives of multi-member groups
            # so deduplicated siblings never diverge in effective_label inside the version store)
            elif (
                bool(cfg["enable_auto_relabel"])
                and group_size == 1
                and has_sug_lbl
                and label_flag
                and np.isfinite(l_inc)
                and l_inc >= float(cfg["relabel_label_inconsistency_min"])
                and np.isfinite(oof_top)
                and oof_top >= float(cfg["relabel_prob_min"])
                and np.isfinite(oof_margin)
                and oof_margin >= float(cfg["relabel_prob_margin_min"])
                and (not np.isfinite(nn_sug_agree) or nn_sug_agree >= float(cfg["relabel_neighbor_agreement_min"]))
                and conf >= conf_min
                and entropy_ok
                and float(risks_by_action["RELABEL"][pos]) <= risk_max
                and not rare_prot
            ):
                rec_action = "RELABEL"
                auto_approved = True
                decision_source = "predictive_engine_auto_relabel"
                explanation = (
                    f"High-confidence label correction ({obs_lbl} -> {sug_lbl}; OOF p={oof_top:.2f}, "
                    f"confidence={conf:.2f}, risk={float(risks_by_action['RELABEL'][pos]):.2f})."
                )

            # Case 6: Severe image quality degradation (non-rare, non-duplicate-representative) -> Quarantine if safe & confident
            elif (
                q_sev >= q_min_quarantine
                and group_size == 1
                and not rare_prot
                and conf >= conf_min
                and float(risks_by_action["QUARANTINE"][pos]) <= risk_max
                and class_exclusion_budget[obs_lbl] > 0
            ):
                rec_action = "QUARANTINE"
                auto_approved = True
                class_exclusion_budget[obs_lbl] -= 1
                decision_source = "predictive_engine_auto_quality_quarantine"
                explanation = (
                    f"Severe image quality degradation (severity {q_sev:.2f}) with low rare-pattern risk; "
                    "quarantined safely while preserving original image."
                )

            # Case 7: Uncertain / insufficient evidence / rare-pattern label suspicion -> Abstain & human review
            else:
                needs_human_review = True
                abstained = True
                # If removal was risky (e.g. high anomaly / rare pattern / high uncertainty), reject removal and keep/quarantine safely
                if rare_prot or float(risks_by_action["REMOVE"][pos]) > risk_max:
                    rejected_for_removal = True
                if np.isfinite(l_inc) and l_inc >= 0.70 and conf >= 0.55 and not rare_prot:
                    rec_action = "QUARANTINE"
                    decision_source = "uncertain_quarantine_for_review"
                    explanation = (
                        f"Suspicious label/quality signal with moderate uncertainty ({unc:.2f}); "
                        "isolated in quarantine for human verification."
                    )
                else:
                    rec_action = "KEEP"
                    decision_source = "abstain_preserve_original"
                    explanation = (
                        f"Evidence is insufficient or uncertain (confidence {conf:.2f}, rare score {rare_score:.2f}); "
                        "preserving original image and routing to human review."
                    )

        pred_benefit = float(benefits_by_action[rec_action][pos])
        pred_risk = float(risks_by_action[rec_action][pos])

        records[pos] = {
            "sample_id": sid,
            "observed_label": obs_lbl,
            "suggested_label": sug_lbl,
            "priority_score": priority,
            "is_suspicious": is_suspicious,
            "rare_pattern_score": rare_score,
            "rare_pattern_protected": rare_prot,
            "confidence_score": conf,
            "uncertainty_score": unc,
            "recommended_action": rec_action,
            "predicted_benefit": pred_benefit,
            "predicted_risk": pred_risk,
            "auto_repaired": auto_approved,
            "needs_human_review": needs_human_review,
            "abstained": abstained,
            "rejected_for_removal": rejected_for_removal,
            "decision_source": decision_source,
            "explanation": explanation,
        }

    return pd.DataFrame(records)
