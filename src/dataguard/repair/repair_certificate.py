"""Repair Evidence Certificate generation and JSON/CSV export.

Creates auditable, reversible evidence certificates for repair decisions without
modifying original source bytes or exposing evaluator-only columns.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from dataguard.contracts.validators import validate_visible
from dataguard.repair.repair_risk_metrics import REPAIR_ACTIONS


def _clean_float(value) -> float | None:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    try:
        num = float(value)
        return num if np.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def build_repair_certificates(
    samples: pd.DataFrame,
    evidence: pd.DataFrame,
    scores: pd.DataFrame,
    rare_patterns: pd.DataFrame,
    risk_metrics: pd.DataFrame,
    decisions: pd.DataFrame,
    *,
    dataset_version: str = "observed_v0",
    parent_version_id: str = "observed_v0",
    label_names: dict[int, str] | None = None,
    user_overrides: dict[str, dict] | None = None,
    only_suspicious_or_changed: bool = False,
    timestamp: str | None = None,
) -> list[dict]:
    """Build structured Repair Evidence Certificates joined strictly by sample_id."""
    for frame in (samples, evidence, scores, rare_patterns, risk_metrics, decisions):
        validate_visible(frame)

    ordered = samples.reset_index(drop=True)
    ev = evidence.set_index("sample_id").loc[ordered.sample_id].reset_index()
    sc = scores.set_index("sample_id").loc[ordered.sample_id].reset_index()
    rp = rare_patterns.set_index("sample_id").loc[ordered.sample_id].reset_index()
    rm = risk_metrics.set_index("sample_id").loc[ordered.sample_id].reset_index()
    dc = decisions.set_index("sample_id").loc[ordered.sample_id].reset_index()

    overrides = user_overrides or {}
    ts = timestamp or datetime.now(timezone.utc).isoformat()
    names = label_names or {}
    certificates: list[dict] = []

    if only_suspicious_or_changed:
        keep_mask = dc["is_suspicious"].to_numpy(dtype=bool) | (dc["recommended_action"].astype(str) != "KEEP").to_numpy()
        if overrides:
            keep_mask |= ordered["sample_id"].astype(str).isin(overrides.keys()).to_numpy()
        indices = np.flatnonzero(keep_mask)
    else:
        indices = np.arange(len(ordered))

    if len(indices) == 0:
        return []

    sub_s = ordered.iloc[indices]
    sub_e = ev.iloc[indices]
    sub_sc = sc.iloc[indices]
    sub_r = rp.iloc[indices]
    sub_m = rm.iloc[indices]
    sub_d = dc.iloc[indices]

    s_ids = sub_s.sample_id.astype(str).tolist()
    s_obs = sub_s.observed_label.astype(int).tolist()
    s_refs = sub_s.relative_path_or_source_ref.astype(str).tolist()
    s_hashes = sub_s.content_hash.astype(str).tolist()

    d_rec = sub_d.recommended_action.astype(str).tolist()
    d_sug = sub_d.suggested_label.tolist()
    d_susp = sub_d.is_suspicious.astype(bool).tolist()
    d_auto = sub_d.auto_repaired.astype(bool).tolist()
    d_rev = sub_d.needs_human_review.astype(bool).tolist()
    d_rej = sub_d.rejected_for_removal.astype(bool).tolist()
    d_src = sub_d.decision_source.astype(str).tolist()
    d_exp = sub_d.explanation.astype(str).tolist()
    d_pben = sub_d.predicted_benefit.astype(float).tolist()
    d_prisk = sub_d.predicted_risk.astype(float).tolist()

    r_score = sub_r.rare_pattern_score.astype(float).tolist()
    r_prot = sub_r.rare_pattern_protected.astype(bool).tolist()

    m_conf = sub_m.confidence_score.astype(float).tolist()
    m_unc = sub_m.uncertainty_score.astype(float).tolist()
    m_acts = {
        a: (
            sub_m[f"{a.lower()}_benefit"].astype(float).tolist(),
            sub_m[f"{a.lower()}_risk"].astype(float).tolist(),
        )
        for a in REPAIR_ACTIONS
    }

    sc_prio = sub_sc.priority_score.tolist() if "priority_score" in sub_sc else [None] * len(indices)
    e_l = sub_e.label_inconsistency.tolist() if "label_inconsistency" in sub_e else [None] * len(indices)
    e_a = sub_e.anomaly_severity.tolist() if "anomaly_severity" in sub_e else [None] * len(indices)
    e_d = sub_e.duplicate_evidence.tolist() if "duplicate_evidence" in sub_e else [None] * len(indices)
    e_q = sub_e.quality_severity.tolist() if "quality_severity" in sub_e else [None] * len(indices)
    e_lq = sub_e.label_quality.tolist() if "label_quality" in sub_e else [None] * len(indices)
    e_gs = sub_e.group_size.fillna(1).astype(int).tolist() if "group_size" in sub_e else [1] * len(indices)
    e_dc = sub_e.duplicate_conflict.fillna(False).astype(bool).tolist() if "duplicate_conflict" in sub_e else [False] * len(indices)
    e_df = sub_e.decode_failure.fillna(False).astype(bool).tolist() if "decode_failure" in sub_e else [False] * len(indices)
    e_codes = sub_e.explanation_codes.tolist() if "explanation_codes" in sub_e else [None] * len(indices)
    e_sigs = sub_e.signals_available.tolist() if "signals_available" in sub_e else [None] * len(indices)

    for k in range(len(indices)):
        sid = s_ids[k]
        override = overrides.get(sid)
        final_decision = str(override["action"]) if override else d_rec[k]

        obs_lbl = s_obs[k]
        sug_val = d_sug[k]
        if override and override.get("new_label") is not None:
            sug_lbl = int(override["new_label"])
        elif sug_val is not None and pd.notna(sug_val):
            sug_lbl = int(sug_val)
        else:
            sug_lbl = None

        codes = e_codes[k]
        codes_list = [] if (codes is None or isinstance(codes, float)) else [str(c) for c in list(codes)]
        signals = e_sigs[k]
        signals_list = [] if (signals is None or isinstance(signals, float)) else [str(s) for s in list(signals)]

        detection_evidence = {
            "priority_score": _clean_float(sc_prio[k]),
            "L_label_inconsistency": _clean_float(e_l[k]),
            "A_anomaly_severity": _clean_float(e_a[k]),
            "D_duplicate_evidence": _clean_float(e_d[k]),
            "Q_quality_severity": _clean_float(e_q[k]),
            "label_quality": _clean_float(e_lq[k]),
            "group_size": e_gs[k],
            "duplicate_conflict": e_dc[k],
            "decode_failure": e_df[k],
            "explanation_codes": codes_list,
            "signals_available": signals_list,
        }

        candidate_actions = {}
        for action in REPAIR_ACTIONS:
            ben = _clean_float(m_acts[action][0][k])
            rsk = _clean_float(m_acts[action][1][k])
            net = round(ben - rsk, 4) if (ben is not None and rsk is not None) else None
            candidate_actions[action] = {
                "predicted_benefit": round(ben, 4) if ben is not None else None,
                "predicted_risk": round(rsk, 4) if rsk is not None else None,
                "net_safety_score": net,
            }

        if final_decision in REPAIR_ACTIONS:
            raw_ben = _clean_float(m_acts[final_decision][0][k])
            raw_rsk = _clean_float(m_acts[final_decision][1][k])
        else:
            raw_ben = _clean_float(d_pben[k])
            raw_rsk = _clean_float(d_prisk[k])
        final_benefit = round(raw_ben, 4) if raw_ben is not None else None
        final_risk = round(raw_rsk, 4) if raw_rsk is not None else None

        cert_seed = f"{dataset_version}:{sid}:{final_decision}:{obs_lbl}:{sug_lbl}:{ts}"
        cert_id = f"cert_{hashlib.sha256(cert_seed.encode('utf-8')).hexdigest()[:16]}"

        explanation = str(override["reason"]) if override and override.get("reason") else d_exp[k]
        decision_source = "human_review_override" if override else d_src[k]

        certificates.append(
            {
                "certificate_id": cert_id,
                "sample_id": sid,
                "observed_class_label": obs_lbl,
                "observed_class_name": names.get(obs_lbl, str(obs_lbl)),
                "suggested_class_label": sug_lbl,
                "suggested_class_name": names.get(sug_lbl, str(sug_lbl)) if sug_lbl is not None else None,
                "is_suspicious": d_susp[k],
                "detection_evidence": detection_evidence,
                "candidate_actions": candidate_actions,
                "predicted_benefit": final_benefit,
                "predicted_risk": final_risk,
                "rare_pattern_preservation_score": round(_clean_float(r_score[k]) or 0.0, 4),
                "rare_pattern_protected": r_prot[k],
                "confidence_score": round(_clean_float(m_conf[k]) or 0.0, 4),
                "uncertainty_score": round(_clean_float(m_unc[k]) or 0.0, 4),
                "recommended_action": d_rec[k],
                "final_decision": final_decision,
                "auto_repaired": d_auto[k] and override is None,
                "needs_human_review": d_rev[k] and override is None,
                "rejected_for_removal": d_rej[k],
                "decision_source": decision_source,
                "explanation": explanation,
                "timestamp": ts,
                "dataset_version": dataset_version,
                "restoration_info": {
                    "reversible": True,
                    "parent_version_id": parent_version_id,
                    "source_ref": s_refs[k],
                    "content_hash": s_hashes[k],
                    "observed_class_label": obs_lbl,
                    "restore_action": "RESTORE",
                },
            }
        )
    return certificates


def certificates_to_json(certificates: list[dict]) -> str:
    """Serialize Repair Evidence Certificates as formatted JSON."""
    payload = {
        "schema": "dataguard_repair_evidence_certificate_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "certificate_count": len(certificates),
        "certificates": certificates,
    }
    return json.dumps(payload, indent=2)


def certificates_to_csv(certificates: list[dict]) -> str:
    """Serialize Repair Evidence Certificates as flat auditable CSV."""
    output = io.StringIO(newline="")
    fieldnames = [
        "certificate_id",
        "sample_id",
        "observed_class_label",
        "observed_class_name",
        "suggested_class_label",
        "suggested_class_name",
        "is_suspicious",
        "priority_score",
        "explanation_codes",
        "rare_pattern_preservation_score",
        "rare_pattern_protected",
        "confidence_score",
        "uncertainty_score",
        "recommended_action",
        "final_decision",
        "predicted_benefit",
        "predicted_risk",
        "auto_repaired",
        "needs_human_review",
        "rejected_for_removal",
        "decision_source",
        "explanation",
        "timestamp",
        "dataset_version",
        "parent_version_id",
        "source_ref",
        "content_hash",
        "detection_evidence_json",
        "candidate_actions_json",
        "restoration_info_json",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for cert in certificates:
        ev = cert["detection_evidence"]
        rest = cert["restoration_info"]
        writer.writerow(
            {
                "certificate_id": cert["certificate_id"],
                "sample_id": cert["sample_id"],
                "observed_class_label": cert["observed_class_label"],
                "observed_class_name": cert["observed_class_name"],
                "suggested_class_label": "" if cert["suggested_class_label"] is None else cert["suggested_class_label"],
                "suggested_class_name": cert["suggested_class_name"] or "",
                "is_suspicious": cert["is_suspicious"],
                "priority_score": "" if ev.get("priority_score") is None else ev["priority_score"],
                "explanation_codes": ";".join(ev.get("explanation_codes", [])),
                "rare_pattern_preservation_score": cert["rare_pattern_preservation_score"],
                "rare_pattern_protected": cert["rare_pattern_protected"],
                "confidence_score": cert["confidence_score"],
                "uncertainty_score": cert["uncertainty_score"],
                "recommended_action": cert["recommended_action"],
                "final_decision": cert["final_decision"],
                "predicted_benefit": cert["predicted_benefit"],
                "predicted_risk": cert["predicted_risk"],
                "auto_repaired": cert["auto_repaired"],
                "needs_human_review": cert["needs_human_review"],
                "rejected_for_removal": cert["rejected_for_removal"],
                "decision_source": cert["decision_source"],
                "explanation": cert["explanation"],
                "timestamp": cert["timestamp"],
                "dataset_version": cert["dataset_version"],
                "parent_version_id": rest["parent_version_id"],
                "source_ref": rest["source_ref"],
                "content_hash": rest["content_hash"],
                "detection_evidence_json": json.dumps(ev, sort_keys=True),
                "candidate_actions_json": json.dumps(cert["candidate_actions"], sort_keys=True),
                "restoration_info_json": json.dumps(rest, sort_keys=True),
            }
        )
    return output.getvalue()
