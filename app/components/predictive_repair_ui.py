"""User-friendly Streamlit UI for Predictive Safe-Repair Intelligence."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from dataguard.repair.counterfactual_simulator import simulate_sample_counterfactuals
from dataguard.repair.predictive_repair import (
    map_decisions_to_version_events,
    run_predictive_repair_engine,
)
from dataguard.repair.repair_certificate import (
    build_repair_certificates,
    certificates_to_csv,
    certificates_to_json,
)
from dataguard.utils.config import ROOT, load_predictive_repair_config
from dataguard.versioning.store import commit_version, load_effective_state, preview_version


FRIENDLY_CODE_TEXT = {
    "LABEL_MODEL_DISAGREEMENT": "The item looks closer to a different category than its current label.",
    "EXACT_DUPLICATE": "An identical copy of this item appears elsewhere in the dataset.",
    "LABEL_CONFLICT_IN_DUPLICATE_GROUP": "Identical copies have conflicting labels.",
    "HIGH_ANOMALY": "This item looks unusual compared to other items in the dataset.",
    "LOW_IMAGE_QUALITY": "This image appears blurry, very dark, or very bright.",
    "POSSIBLE_NEAR_DUPLICATE": "A very similar item exists nearby in the dataset.",
    "DECODE_FAILURE": "This item is unreadable, corrupted, or severely malformed.",
    "INVALID_ENCODING": "This text file contains invalid byte encoding or unreadable characters.",
    "EMPTY_TEXT": "This text entry is empty or contains only missing/placeholder text.",
    "EXTREMELY_SHORT_TEXT": "This text entry is unusually short (fewer than 3 words or 10 characters).",
    "EXTREMELY_LONG_TEXT": "This text entry is much longer than typical entries in this dataset.",
    "MISSING_VALUES": "This row has missing feature values.",
    "INVALID_DATA_TYPE": "This row contains values whose format does not match the expected column type.",
    "INCONSISTENT_CATEGORY": "This row uses a non-standard spelling or capitalization for a category.",
    "OUTLIER_ROW": "This row has extreme numeric values compared to the rest of the table.",
}

FRIENDLY_ACTION = {
    "KEEP": "Keep Original",
    "REMOVE": "Remove Redundant Copy",
    "RELABEL": "Update Label",
    "QUARANTINE": "Hold for Human Review",
}


def _risk_level_badge(risk: float) -> tuple[str, str]:
    if risk <= 0.25:
        return "Low Risk", "dg-pill-green"
    if risk <= 0.55:
        return "Medium Risk", "dg-pill-orange"
    return "High Risk", "dg-pill-red"


def _confidence_level_label(conf: float) -> str:
    if conf >= 0.80:
        return "High"
    if conf >= 0.55:
        return "Moderate"
    return "Low"


@st.cache_data(show_spinner="Analyzing repair safety and rare visual patterns...")
def compute_cached_engine(
    dataset_id: str,
    version_id: str,
    audit_root_str: str,
    samples_mtime: int,
    evidence_mtime: int,
    samples_path: str,
    evidence_path: str,
    scores_path: str,
    embeddings_path: str | None,
    emb_index_path: str | None,
    oof_path: str | None,
    label_names: dict[int, str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict], dict]:
    samples = pd.read_parquet(samples_path)
    evidence = pd.read_parquet(evidence_path)
    scores = pd.read_parquet(scores_path)
    embeddings = np.load(embeddings_path) if embeddings_path and Path(embeddings_path).is_file() else None
    emb_index = pd.read_parquet(emb_index_path) if emb_index_path and Path(emb_index_path).is_file() else None
    oof = pd.read_parquet(oof_path) if oof_path and Path(oof_path).is_file() else None

    result = run_predictive_repair_engine(
        samples,
        evidence,
        scores,
        embeddings=embeddings,
        embedding_index=emb_index,
        oof=oof,
        config=load_predictive_repair_config(),
        dataset_version=version_id,
        parent_version_id=version_id,
        label_names=label_names,
        certificates_only_suspicious=True,
    )
    return (
        result.rare_patterns,
        result.risk_metrics,
        result.decisions,
        result.scenarios,
        result.certificates,
        result.summary,
    )


def load_engine_for_workspace(current, labels_map: dict[int, str]):
    """Load or compute cached Predictive Safe-Repair results for the active workspace."""
    if current.demo:
        samples_path = current.root / "manifests/samples.parquet"
        evidence_path = current.audit_root / "evidence/evidence.parquet"
        scores_path = current.audit_root / "scores/scores.parquet"
    else:
        samples_path = current.root / "samples.parquet"
        evidence_path = current.audit_root / "evidence.parquet"
        scores_path = current.audit_root / "scores.parquet"

    emb_path = current.audit_root / "embeddings/embeddings.npy"
    idx_path = current.audit_root / "embeddings/embedding_index.parquet"
    oof_path = current.audit_root / "evidence/oof_predictions.parquet"

    return compute_cached_engine(
        f"{current.dataset_id}:{getattr(current, 'modality', 'image')}",
        current.version_id,
        str(current.audit_root),
        samples_path.stat().st_mtime_ns,
        evidence_path.stat().st_mtime_ns,
        str(samples_path),
        str(evidence_path),
        str(scores_path),
        str(emb_path) if emb_path.is_file() else None,
        str(idx_path) if idx_path.is_file() else None,
        str(oof_path) if oof_path.is_file() else None,
        labels_map,
    )


def render_predictive_repair_section(
    current,
    samples: pd.DataFrame,
    scores: pd.DataFrame,
    evidence: pd.DataFrame,
    labels_map: dict[int, str],
    *,
    show_image_fn,
    version_id_fn,
    choose_version_fn,
    show_sample_fn=None,
    unlabeled_label_id: int | None = None,
) -> None:
    """Render a clean, beginner-friendly Predictive Safe-Repair dashboard inside Review & Clean."""
    modality = getattr(current, "modality", "image")
    is_image = modality == "image"
    item_noun = "images" if is_image else "items"
    st.subheader("Smart Repair Assistant (Predictive Safe-Repair)")
    st.write(
        "Before changing your dataset, DataGuard estimates the risk of each repair, protects rare valid patterns, "
        "and asks for your review whenever evidence is uncertain. **Your original data is never altered.**"
    )

    rare_patterns, risk_metrics, decisions, scenarios, base_certs, summary = load_engine_for_workspace(
        current, labels_map
    )

    # 1. Clean 5-metric summary row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total suspicious images" if is_image else f"Total suspicious {item_noun}", f"{summary['total_suspicious_images']:,}")
    c2.metric("Recommended auto-repair", f"{summary['recommended_auto_repair']:,}")
    c3.metric("Requires human review", f"{summary['requires_human_review']:,}")
    c4.metric("Protected (rare pattern)", f"{summary['protected_rare_pattern']:,}")
    c5.metric("Rejected for removal", f"{summary['rejected_for_removal']:,}")

    suspicious_df = decisions[decisions.is_suspicious].copy()
    if suspicious_df.empty:
        st.success(f"All {item_noun} look healthy! No repairs are needed.")
        return

    # 2. Primary Focus: Step-by-Step Image Review & Decision Card
    st.markdown("### 1. Inspect Flagged Images & Choose What to Do")
    filter_choice = st.selectbox(
        "Show images",
        [
            "All suspicious",
            "Recommended for auto-repair",
            "Requires human review",
            "Protected due to rare-pattern risk",
            "Rejected for removal",
        ],
        format_func=lambda opt: {
            "All suspicious": "All flagged images",
            "Recommended for auto-repair": "Safe to fix automatically",
            "Requires human review": "Needs your human review",
            "Protected due to rare-pattern risk": "Protected rare images",
            "Rejected for removal": "Kept safe (removal rejected)",
        }.get(opt, opt),
        key=f"psr_filter_{current.dataset_id}",
    )
    filtered = suspicious_df.copy()
    if filter_choice == "Recommended for auto-repair":
        filtered = filtered[filtered.auto_repaired]
    elif filter_choice == "Requires human review":
        filtered = filtered[filtered.needs_human_review]
    elif filter_choice == "Protected due to rare-pattern risk":
        filtered = filtered[filtered.rare_pattern_protected]
    elif filter_choice == "Rejected for removal":
        filtered = filtered[filtered.rejected_for_removal]

    filtered = filtered.sort_values(["priority_score", "predicted_risk"], ascending=[False, True])
    if filtered.empty:
        st.info("No images match this filter. Choose another filter above.")
        return

    override_key = f"psr_overrides_{current.dataset_id}_{current.version_id}"
    overrides: dict[str, dict] = st.session_state.setdefault(override_key, {})

    dec_idx = decisions.set_index("sample_id")
    ev_idx = evidence.set_index("sample_id")
    rp_idx = rare_patterns.set_index("sample_id")

    inspect_ids = filtered.sample_id.head(250).tolist()
    chosen_sid = st.selectbox(
        "Select an image to inspect",
        inspect_ids,
        format_func=lambda sid: (
            f"{labels_map.get(int(dec_idx.loc[sid, 'observed_label']), str(dec_idx.loc[sid, 'observed_label']))} "
            f"· Suggested: {FRIENDLY_ACTION.get(str(dec_idx.loc[sid, 'recommended_action']), str(dec_idx.loc[sid, 'recommended_action']))} "
            f"· {sid}"
            + (" · [Your choice saved]" if sid in overrides else "")
        ),
        key=f"psr_select_{current.dataset_id}_{current.version_id}",
    )

    d_row = dec_idx.loc[chosen_sid]
    e_row = ev_idx.loc[chosen_sid]
    r_row = rp_idx.loc[chosen_sid]
    s_row = samples.set_index("sample_id").loc[chosen_sid]

    obs_lbl = int(d_row["observed_label"])
    rec_act = str(d_row["recommended_action"])
    risk_val = float(d_row["predicted_risk"])
    conf_val = float(d_row["confidence_score"])
    risk_label, risk_pill = _risk_level_badge(risk_val)
    conf_label = _confidence_level_label(conf_val)
    needs_review = bool(d_row["needs_human_review"])

    codes = list(e_row.get("explanation_codes", [])) if e_row.get("explanation_codes") is not None else []
    plain_reasons = [FRIENDLY_CODE_TEXT.get(c, c.replace("_", " ").capitalize()) for c in codes]
    reason_text = " ".join(plain_reasons) if plain_reasons else "Flagged for inspection by combined quality checks."

    left, right = st.columns([1, 2])
    with left:
        with st.container(border=True):
            if show_sample_fn is not None:
                show_sample_fn(current, s_row, width=240)
            else:
                show_image_fn(current, str(s_row["relative_path_or_source_ref"]), width=240)
            st.markdown(f"**Current label:** {labels_map.get(obs_lbl, str(obs_lbl))}")
            if pd.notna(d_row["suggested_label"]):
                sug_lbl = int(d_row["suggested_label"])
                st.markdown(f"**Suggested label:** {labels_map.get(sug_lbl, str(sug_lbl))}")
            st.caption(f"Sample ID: `{chosen_sid}`")

    with right:
        card_class = "dg-status-orange" if needs_review or bool(d_row["rare_pattern_protected"]) else (
            "dg-status-red" if risk_val > 0.55 else "dg-status-green"
        )
        st.markdown(
            f"<div class='dg-status-card {card_class}'>"
            f"<div class='dg-status-title'>Recommended Action: {FRIENDLY_ACTION.get(rec_act, rec_act)} "
            f"<span class='dg-pill {risk_pill}'>{risk_label} ({risk_val:.0%})</span></div>"
            f"<p><strong>Why it was flagged:</strong> {reason_text}</p>"
            f"<p><strong>Confidence:</strong> {conf_label} ({conf_val:.0%}) &nbsp;|&nbsp; "
            f"<strong>Human review required:</strong> {'Yes — please verify before changing' if needs_review else 'No — meets automatic safety rules'}</p>"
            f"</div>",
            unsafe_allow_html=True,
        )

        if bool(d_row["rare_pattern_protected"]):
            st.warning(
                "**Rare Visual Pattern Protected:** This image has an uncommon style within its class "
                f"(rare-pattern score `{float(d_row['rare_pattern_score']):.2f}`). Deleting it could harm dataset diversity."
            )
        st.caption(f"**Engine note:** {d_row['explanation']}")

        relabel_choices = sorted(
            k for k in labels_map if k != obs_lbl and (unlabeled_label_id is None or k != unlabeled_label_id)
        )
        chosen_relabel = None
        if relabel_choices and obs_lbl != unlabeled_label_id and (rec_act == "RELABEL" or pd.notna(d_row["suggested_label"])):
            default_sug = (
                int(d_row["suggested_label"])
                if pd.notna(d_row["suggested_label"]) and int(d_row["suggested_label"]) in relabel_choices
                else relabel_choices[0]
            )
            chosen_relabel = st.selectbox(
                "New label if approving label update",
                relabel_choices,
                index=relabel_choices.index(default_sug) if default_sug in relabel_choices else 0,
                format_func=lambda idx: labels_map.get(idx, str(idx)),
                key=f"psr_relabel_target_{chosen_sid}",
            )

        if chosen_sid in overrides:
            st.success(f"Your saved choice for this image: **{overrides[chosen_sid]['action']}**")

        b1, b2, b3, b4 = st.columns(4)
        if b1.button("Approve Repair", key=f"psr_btn_approve_{chosen_sid}", type="primary", width="stretch"):
            entry = {
                "sample_id": chosen_sid,
                "action": rec_act,
                "actor": "Human reviewer (approved recommendation)",
                "reason": f"Approved {rec_act}: {d_row['explanation']}",
            }
            if rec_act == "RELABEL" and chosen_relabel is not None:
                entry["new_label"] = int(chosen_relabel)
            overrides[chosen_sid] = entry
            st.toast(f"Approved {FRIENDLY_ACTION.get(rec_act, rec_act)}")
            st.rerun()

        if b2.button("Reject Repair", key=f"psr_btn_reject_{chosen_sid}", width="stretch"):
            overrides[chosen_sid] = {
                "sample_id": chosen_sid,
                "action": "KEEP",
                "actor": "Human reviewer",
                "reason": "Rejected repair; kept original image and label",
            }
            st.toast("Rejected repair — original image will be kept")
            st.rerun()

        if b3.button("Send for Human Review", key=f"psr_btn_review_{chosen_sid}", width="stretch"):
            overrides[chosen_sid] = {
                "sample_id": chosen_sid,
                "action": "QUARANTINE",
                "actor": "Human reviewer",
                "reason": "Sent to quarantine for human verification",
            }
            st.toast("Held for human verification")
            st.rerun()

        if b4.button("Restore Original", key=f"psr_btn_restore_{chosen_sid}", width="stretch"):
            overrides[chosen_sid] = {
                "sample_id": chosen_sid,
                "action": "RESTORE",
                "actor": "Human reviewer",
                "reason": "Restored original observed image and label",
            }
            st.toast("Marked to restore original image & label")
            st.rerun()

    # 3. Preview Consequences & Save Reversible Version
    st.divider()
    st.markdown("### 2. Preview Consequences & Save Clean Version")
    include_auto = st.checkbox(
        "Include automatic high-confidence safe repairs (exact copies & verified fixes)",
        value=True,
        key=f"psr_include_auto_{current.dataset_id}",
    )
    parent_state = load_effective_state(samples, current.state_root, current.version_id)
    effective_labels = dict(zip(parent_state.sample_id.astype(str), parent_state.effective_label.astype(int)))
    selected_states = dict(zip(parent_state.sample_id.astype(str), parent_state.selected.astype(bool)))
    pending_events = map_decisions_to_version_events(
        samples,
        evidence,
        decisions,
        overrides=overrides,
        include_auto_decisions=include_auto,
        effective_labels=effective_labels,
        selected_states=selected_states,
    )

    if pending_events:
        try:
            proposed, balance = preview_version(samples, current.state_root, current.version_id, pending_events)
            parent_idx = parent_state.set_index("sample_id")
            prop_idx = proposed.set_index("sample_id").loc[parent_idx.index]
            before_cnt = int(parent_idx.selected.sum())
            after_cnt = int(prop_idx.selected.sum())
            removed_cnt = max(0, before_cnt - after_cnt)
            relabeled_cnt = int((prop_idx.effective_label != parent_idx.effective_label).sum())

            st.info(
                f"**What this save will do:** Keep **{after_cnt:,}** of **{before_cnt:,}** images, "
                f"leave out **{removed_cnt:,}** redundant/excluded images, and update **{relabeled_cnt:,}** labels. "
                "Your original images and labels remain untouched and can be restored anytime."
            )
            if balance.warning.any():
                st.warning("Class-balance protection stopped this save because too many images from one category would be excluded.")

            col_name, col_confirm = st.columns([1, 2])
            new_ver_name = col_name.text_input(
                "Name for new clean version",
                value=f"clean_{datetime.now():%Y%m%d}",
                key=f"psr_version_name_{current.dataset_id}",
            )
            confirmed = col_confirm.checkbox(
                "I confirm creating a new immutable dataset version. Original source images and observed labels remain unmodified.",
                value=False,
                key=f"psr_confirm_{current.dataset_id}",
            )
            if st.button(
                "Commit Predictive Safe-Repair Version",
                type="primary",
                disabled=(not confirmed) or bool(balance.warning.any()),
                key=f"psr_commit_{current.dataset_id}",
            ):
                slug = re.sub(r"[^A-Za-z0-9_-]+", "_", new_ver_name.strip()).strip("_-")[:24]
                if not slug:
                    st.error("Please enter a version name using letters or numbers.")
                else:
                    new_id = version_id_fn(f"psr_{slug}")[:64]
                    saved = commit_version(
                        samples,
                        current.state_root,
                        new_id,
                        current.version_id,
                        pending_events,
                        config={
                            "run_name": "predictive_safe_repair",
                            "policy": "predictive_safe_repair_engine",
                            "certificate_count": len(base_certs),
                        },
                    )
                    overrides.clear()
                    choose_version_fn(current, saved["version_id"])
                    st.session_state["clean_success"] = (current.dataset_id, saved["version_id"])
                    st.success(f"Saved clean version `{saved['version_id']}` ({saved['selected_count']:,} images).")
                    st.rerun()
        except (ValueError, FileExistsError, OSError) as error:
            st.warning(f"Safety rules blocked this save: {error}")
    else:
        st.info("No repairs are currently queued. Approve a repair above or enable automatic safe fixes to create a clean version.")

    # 4. Certificate Exports
    updated_certs = (
        base_certs
        if not overrides
        else build_repair_certificates(
            samples,
            evidence,
            scores,
            rare_patterns,
            risk_metrics,
            decisions,
            dataset_version=current.version_id,
            parent_version_id=current.version_id,
            label_names=labels_map,
            user_overrides=overrides,
            only_suspicious_or_changed=True,
        )
    )
    exp1, exp2 = st.columns(2)
    exp1.download_button(
        "Export Repair Certificates (JSON)",
        data=certificates_to_json(updated_certs).encode("utf-8"),
        file_name=f"repair_certificates_{current.dataset_id.replace(':', '_')}_{current.version_id}.json",
        mime="application/json",
        width="stretch",
    )
    exp2.download_button(
        "Export Repair Certificates (CSV)",
        data=certificates_to_csv(updated_certs).encode("utf-8"),
        file_name=f"repair_certificates_{current.dataset_id.replace(':', '_')}_{current.version_id}.csv",
        mime="text/csv",
        width="stretch",
    )

    # 5. Advanced Details (Collapsed by default so beginners aren't overwhelmed)
    with st.expander("Advanced Details · Counterfactual Simulator, Risk Charts & Evidence Certificates"):
        st.markdown("**Simulated Before-Modification Scenarios** *(predicted estimates, not measured CNN accuracy)*")
        scen_display = scenarios[
            [
                "scenario",
                "retained_samples",
                "removed_samples",
                "quarantined_samples",
                "relabeled_samples",
                "image_diversity_score",
                "rare_pattern_retention_rate",
                "predicted_accuracy_delta",
                "predicted_macro_f1_delta",
                "result_type",
            ]
        ].rename(
            columns={
                "scenario": "Scenario",
                "retained_samples": "Retained",
                "removed_samples": "Removed",
                "quarantined_samples": "Quarantined",
                "relabeled_samples": "Relabeled",
                "image_diversity_score": "Diversity Score",
                "rare_pattern_retention_rate": "Rare-Pattern Retention",
                "predicted_accuracy_delta": "Est. Acc Delta (Sim.)",
                "predicted_macro_f1_delta": "Est. F1 Delta (Sim.)",
                "result_type": "Estimate Type",
            }
        )
        st.dataframe(scen_display, hide_index=True, width="stretch")

        st.markdown("**Action Counterfactual Comparison for Selected Image**")
        sample_cf = simulate_sample_counterfactuals(
            chosen_sid,
            samples,
            evidence,
            rare_patterns,
            risk_metrics,
            config=load_predictive_repair_config(),
        )
        st.dataframe(
            sample_cf[
                [
                    "action",
                    "available",
                    "predicted_benefit",
                    "predicted_risk",
                    "class_count_delta",
                    "rare_pattern_impact_estimate",
                    "safeguard_violation",
                    "impact_summary",
                ]
            ],
            hide_index=True,
            width="stretch",
        )

        col_hist, col_act = st.columns(2)
        with col_hist:
            fig_risk = px.histogram(
                suspicious_df,
                x="predicted_risk",
                nbins=20,
                color="recommended_action",
                title="Repair Risk Distribution",
            )
            fig_risk.update_layout(margin=dict(l=10, r=10, t=40, b=10), height=280)
            st.plotly_chart(fig_risk, width="stretch")
        with col_act:
            act_counts = suspicious_df.recommended_action.value_counts().rename_axis("Action").reset_index(name="Images")
            fig_act = px.bar(act_counts, x="Action", y="Images", color="Action", title="Action Breakdown")
            fig_act.update_layout(margin=dict(l=10, r=10, t=40, b=10), height=280, showlegend=False)
            st.plotly_chart(fig_act, width="stretch")

        selected_cert = next((c for c in updated_certs if c["sample_id"] == chosen_sid), None)
        if selected_cert:
            st.markdown("**Selected Image Evidence Certificate (JSON)**")
            st.json(selected_cert)

        if pending_events:
            st.markdown("**Class Retention & Pending Audit Events**")
            st.dataframe(balance, hide_index=True, width="stretch")
            st.dataframe(pd.DataFrame(pending_events).head(100), hide_index=True, width="stretch")
