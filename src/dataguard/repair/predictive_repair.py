"""Predictive Safe-Repair Intelligence Engine orchestrator.

Integrates rare-pattern analysis, uncertainty-aware risk estimation, counterfactual
pre-repair simulation, decision routing, Repair Evidence Certificate generation,
and safe conversion to immutable DataGuard dataset version events.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from dataguard.contracts.validators import validate_visible
from dataguard.repair.counterfactual_simulator import (
    simulate_counterfactual_scenarios,
    simulate_sample_counterfactuals,
)
from dataguard.repair.rare_pattern_analyzer import analyze_rare_patterns
from dataguard.repair.repair_certificate import (
    build_repair_certificates,
    certificates_to_csv,
    certificates_to_json,
)
from dataguard.repair.repair_decision_engine import evaluate_repair_decisions
from dataguard.repair.repair_risk_metrics import compute_repair_risk_metrics
from dataguard.utils.config import load_predictive_repair_config


@dataclass
class PredictiveRepairResult:
    rare_patterns: pd.DataFrame
    risk_metrics: pd.DataFrame
    decisions: pd.DataFrame
    scenarios: pd.DataFrame
    certificates: list[dict]
    summary: dict


def run_predictive_repair_engine(
    samples: pd.DataFrame,
    evidence: pd.DataFrame,
    scores: pd.DataFrame,
    *,
    embeddings: np.ndarray | None = None,
    embedding_index: pd.DataFrame | None = None,
    oof: pd.DataFrame | None = None,
    config: dict | None = None,
    dataset_version: str = "observed_v0",
    parent_version_id: str = "observed_v0",
    label_names: dict[int, str] | None = None,
    user_overrides: dict[str, dict] | None = None,
    certificates_only_suspicious: bool = True,
) -> PredictiveRepairResult:
    """Execute the full Predictive Safe-Repair Intelligence Engine pipeline."""
    validate_visible(samples)
    validate_visible(evidence)
    validate_visible(scores)

    cfg = config if config is not None else load_predictive_repair_config()

    rare_patterns = analyze_rare_patterns(
        samples,
        evidence,
        embeddings=embeddings,
        embedding_index=embedding_index,
        oof=oof,
        config=cfg,
    )
    risk_metrics = compute_repair_risk_metrics(
        samples,
        evidence,
        scores,
        rare_patterns,
        oof=oof,
        config=cfg,
    )
    decisions = evaluate_repair_decisions(
        samples,
        evidence,
        scores,
        rare_patterns,
        risk_metrics,
        config=cfg,
    )
    scenarios = simulate_counterfactual_scenarios(
        samples,
        evidence,
        rare_patterns,
        risk_metrics,
        decisions,
        embeddings=embeddings,
        config=cfg,
    )
    certificates = build_repair_certificates(
        samples,
        evidence,
        scores,
        rare_patterns,
        risk_metrics,
        decisions,
        dataset_version=dataset_version,
        parent_version_id=parent_version_id,
        label_names=label_names,
        user_overrides=user_overrides,
        only_suspicious_or_changed=certificates_only_suspicious,
    )

    susp_mask = decisions.is_suspicious.astype(bool)
    suspicious = decisions[susp_mask]
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_version": dataset_version,
        "total_samples": int(len(decisions)),
        "total_suspicious_images": int(susp_mask.sum()),
        "recommended_auto_repair": int((susp_mask & decisions.auto_repaired.astype(bool)).sum()),
        "requires_human_review": int((susp_mask & decisions.needs_human_review.astype(bool)).sum()),
        "protected_rare_pattern": int((susp_mask & decisions.rare_pattern_protected.astype(bool)).sum()),
        "rejected_for_removal": int((susp_mask & decisions.rejected_for_removal.astype(bool)).sum()),
        "action_counts_all": decisions.recommended_action.value_counts().to_dict(),
        "action_counts_suspicious": suspicious.recommended_action.value_counts().to_dict(),
        "mean_suspicious_confidence": round(float(suspicious.confidence_score.mean()), 4) if not suspicious.empty else 1.0,
        "mean_suspicious_risk": round(float(suspicious.predicted_risk.mean()), 4) if not suspicious.empty else 0.0,
        "certificate_count": len(certificates),
    }
    return PredictiveRepairResult(
        rare_patterns=rare_patterns,
        risk_metrics=risk_metrics,
        decisions=decisions,
        scenarios=scenarios,
        certificates=certificates,
        summary=summary,
    )


def map_decisions_to_version_events(
    samples: pd.DataFrame,
    evidence: pd.DataFrame,
    decisions: pd.DataFrame,
    *,
    overrides: dict[str, dict] | None = None,
    include_auto_decisions: bool = True,
    actor: str = "Predictive Safe-Repair Engine",
    effective_labels: dict[str, int] | None = None,
    selected_states: dict[str, bool] | None = None,
) -> list[dict]:
    """Translate engine recommendations + human overrides into DataGuard version-store events."""
    validate_visible(samples)
    validate_visible(evidence)
    validate_visible(decisions)

    ev_idx = evidence.set_index("sample_id")
    s_idx = samples.set_index("sample_id")
    override_map = overrides or {}
    events: list[dict] = []
    auto_dedup_indices: list[int] = []

    for row in decisions.itertuples():
        sid = str(row.sample_id)
        override = override_map.get(sid)
        is_auto = False
        if override is not None:
            action = str(override["action"])
            reason = str(override.get("reason", "Human review decision")).strip() or "Human review decision"
            ev_actor = str(override.get("actor", "Human reviewer")).strip() or "Human reviewer"
            new_label = override.get("new_label")
        elif include_auto_decisions and bool(row.auto_repaired) and str(row.recommended_action) != "KEEP":
            action = str(row.recommended_action)
            reason = str(row.explanation)
            ev_actor = actor
            new_label = int(row.suggested_label) if pd.notna(row.suggested_label) else None
            is_auto = True
        elif override is None and bool(row.needs_human_review):
            # Explicit abstention: preserve the original image in DEFER status until human verification
            action = "DEFER"
            reason = str(row.explanation)
            ev_actor = actor
            new_label = None
        else:
            continue

        # Map engine 'REMOVE' to store-compatible action ('DEDUPLICATE' for safe exact same-label copy, else 'QUARANTINE')
        if action == "REMOVE":
            e_row = ev_idx.loc[sid]
            group_size = int(e_row.get("group_size", 1))
            dup_conflict = bool(e_row.get("duplicate_conflict", False))
            rep_id = str(e_row.get("representative_id", sid))
            if group_size > 1 and not dup_conflict and sid != rep_id:
                store_action = "DEDUPLICATE"
            else:
                store_action = "QUARANTINE"
        else:
            store_action = action

        if store_action == "KEEP":
            event = {"sample_id": sid, "action": "KEEP", "actor": ev_actor, "reason": reason}
        elif store_action == "RELABEL":
            base_lbl = (
                int(effective_labels[sid])
                if effective_labels is not None and sid in effective_labels
                else int(s_idx.loc[sid, "observed_label"])
            )
            if new_label is None or int(new_label) == base_lbl:
                continue
            event = {
                "sample_id": sid,
                "action": "RELABEL",
                "new_label": int(new_label),
                "actor": ev_actor,
                "reason": reason,
            }
        elif store_action in {"DEDUPLICATE", "QUARANTINE", "DEFER", "RESTORE"}:
            event = {"sample_id": sid, "action": store_action, "actor": ev_actor, "reason": reason}
        else:
            raise ValueError(f"Unsupported repair action: {action}")
        if is_auto and store_action == "DEDUPLICATE":
            auto_dedup_indices.append(len(events))
        events.append(event)

    # Reconcile auto-DEDUPLICATE events with any human overrides in the same content_hash group
    # so overriding a representative to QUARANTINE/RELABEL never creates an unsafe deduplication error.
    if auto_dedup_indices and override_map:
        sim_labels = {
            str(sid): (int(effective_labels[str(sid)]) if effective_labels and str(sid) in effective_labels else int(lbl))
            for sid, lbl in zip(samples.sample_id, samples.observed_label)
        }
        sim_selected = {
            str(sid): (bool(selected_states[str(sid)]) if selected_states and str(sid) in selected_states else True)
            for sid in samples.sample_id
        }
        for ev in events:
            sid = ev["sample_id"]
            act = ev["action"]
            if act == "RELABEL":
                sim_labels[sid] = int(ev["new_label"])
                sim_selected[sid] = True
            elif act == "RESTORE":
                sim_labels[sid] = int(s_idx.loc[sid, "observed_label"])
                sim_selected[sid] = True
            elif act in {"DEDUPLICATE", "QUARANTINE"}:
                sim_selected[sid] = False
            else:
                sim_selected[sid] = True

        hash_groups = samples.groupby("content_hash")["sample_id"].apply(lambda s: [str(x) for x in s]).to_dict()
        for idx in auto_dedup_indices:
            ev = events[idx]
            sid = ev["sample_id"]
            chash = str(s_idx.loc[sid, "content_hash"])
            siblings = hash_groups.get(chash, [sid])
            grp_labels = {sim_labels[s] for s in siblings}
            other_selected = any(sim_selected[s] for s in siblings if s != sid)
            if len(grp_labels) != 1 or not other_selected:
                events[idx] = {
                    "sample_id": sid,
                    "action": "DEFER",
                    "actor": ev["actor"],
                    "reason": "Preserved pending human review after override on matching duplicate group member.",
                }
                sim_selected[sid] = True
    return events


def save_predictive_repair_artifacts(result: PredictiveRepairResult, output_dir: Path) -> dict[str, str]:
    """Persist Predictive Safe-Repair outputs into an isolated directory."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "rare_patterns": output_dir / "rare_patterns.parquet",
        "risk_metrics": output_dir / "risk_metrics.parquet",
        "decisions": output_dir / "decisions.parquet",
        "scenarios": output_dir / "counterfactual_scenarios.json",
        "certificates_json": output_dir / "repair_certificates.json",
        "certificates_csv": output_dir / "repair_certificates.csv",
        "summary": output_dir / "summary.json",
    }
    result.rare_patterns.to_parquet(paths["rare_patterns"], index=False)
    result.risk_metrics.to_parquet(paths["risk_metrics"], index=False)
    result.decisions.to_parquet(paths["decisions"], index=False)
    paths["scenarios"].write_text(result.scenarios.to_json(orient="records", indent=2), encoding="utf-8")
    paths["certificates_json"].write_text(certificates_to_json(result.certificates), encoding="utf-8")
    paths["certificates_csv"].write_text(certificates_to_csv(result.certificates), encoding="utf-8")
    paths["summary"].write_text(json.dumps(result.summary, indent=2), encoding="utf-8")
    return {k: str(v) for k, v in paths.items()}


def explain_sample_prediction(
    sample_id: str,
    samples: pd.DataFrame,
    evidence: pd.DataFrame,
    result: PredictiveRepairResult,
    *,
    config: dict | None = None,
) -> dict:
    """Return single-sample counterfactual table and decision details for UI inspection."""
    cfg = config if config is not None else load_predictive_repair_config()
    cf = simulate_sample_counterfactuals(
        sample_id,
        samples,
        evidence,
        result.rare_patterns,
        result.risk_metrics,
        config=cfg,
    )
    decision_row = result.decisions.set_index("sample_id").loc[sample_id].to_dict()
    rare_row = result.rare_patterns.set_index("sample_id").loc[sample_id].to_dict()
    risk_row = result.risk_metrics.set_index("sample_id").loc[sample_id].to_dict()
    return {
        "sample_id": sample_id,
        "decision": decision_row,
        "rare_pattern": rare_row,
        "risk": risk_row,
        "counterfactuals": cf,
    }
