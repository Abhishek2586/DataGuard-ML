"""Read-only product view of measured final End-Sem artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from components.dashboard import CSS, ROOT, chart

FINAL = ROOT / "artifacts/endsem/final/mixed_issues_v1"
NAMES = {"clean_reference": "Clean reference", "observed": "Observed data",
         "random_matched": "Matched random removal", "cleanlab_only": "Cleanlab-only removal",
         "dataguard_automatic": "DataGuard automatic", "oracle_assisted_reviewed": "Oracle-assisted simulation"}


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def show_final_evaluation():
    st.set_page_config(page_title="Final evaluation · DataGuard ML", page_icon="🛡️", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("Benchmark Evaluation")
    st.write("See what dataset review found and how saved classifier experiments performed. These numbers come from measured benchmark artifacts; your own uploaded dataset does not have hidden correct labels or benchmark accuracy.")
    protocol_path = FINAL / "manifests/final_protocol.json"
    if not protocol_path.is_file():
        st.info("A final-scale benchmark has not been saved yet.")
        return
    protocol = _json(protocol_path)
    st.caption(f"CIFAR-10 · {protocol['audit_source_count']:,} source images · {protocol['observed_occurrences']:,} training entries · {protocol['official_test_count']:,} separate test images")
    model_tab, review_tab, human_tab, version_tab = st.tabs(["Model Results", "Review Efficiency", "Human-Noise Check", "Dataset Versions"])
    with model_tab:
        aggregate_path = FINAL / "downstream/metrics/aggregate.json"
        fairness_path = FINAL / "downstream/fairness_validation.json"
        if not aggregate_path.is_file() or not fairness_path.is_file():
            st.info("The paired model comparison is still being completed. Detector findings and dataset versions may already be available in the other tabs.")
        else:
            fairness = _json(fairness_path)
            frame = pd.DataFrame(_json(aggregate_path))
            if fairness.get("state") != "complete" or len(frame) != 6:
                st.warning("The saved model comparison is incomplete, so no final aggregate is shown.")
            else:
                frame["Dataset"] = frame.condition.map(NAMES)
                st.subheader("What changed for the classifier?")
                st.write("The same small CNN was trained for the same number of optimizer updates under each condition. The table shows the mean and standard deviation across three paired seeds on the untouched CIFAR-10 test set.")
                display = frame[["Dataset", "mean_accuracy", "std_accuracy", "mean_macro_f1", "std_macro_f1"]].copy()
                display.columns = ["Training data", "Mean accuracy", "Accuracy SD", "Mean macro F1", "Macro F1 SD"]
                st.dataframe(display.style.format({col: "{:.2%}" for col in display.columns[1:]}), hide_index=True, width="stretch")
                fig = px.bar(frame, x="Dataset", y="mean_accuracy", error_y="std_accuracy",
                             labels={"mean_accuracy": "Test accuracy", "Dataset": "Training data"},
                             color_discrete_sequence=["#087f8c"])
                fig.update_yaxes(tickformat=".0%", range=[0, 1])
                chart(fig)
                observed = frame.set_index("condition").loc["observed", "mean_accuracy"]
                for key, label in (("dataguard_automatic", "Automatic version"),
                                   ("oracle_assisted_reviewed", "Oracle-assisted simulation")):
                    delta = 100 * (frame.set_index("condition").loc[key, "mean_accuracy"] - observed)
                    st.write(f"{label}: {delta:+.2f} percentage points versus observed data across these seeds.")
                st.caption("The oracle-assisted version used evaluator reference answers to simulate relabeling. It is a research comparison, not a human-reviewed result or a product default.")
                with st.expander("Technical details · seeds and fairness checks"):
                    st.json(fairness)
                    rows = []
                    for path in sorted((FINAL / "downstream/metrics").glob("*_seed*.json")):
                        item = _json(path)
                        rows.append({key: item[key] for key in ("condition", "seed", "training_size", "accuracy", "macro_precision", "macro_recall", "macro_f1", "optimizer_updates")})
                    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    with review_tab:
        detector_path = FINAL / "metrics/final_detector.json"
        budget_path = ROOT / "artifacts/endsem/review_budget/final/mixed_issues_v1/report.json"
        if detector_path.is_file():
            detector = _json(detector_path)
            st.subheader("Issues found in the controlled benchmark")
            rows = [{"Issue type": name.replace("_", " ").title(), **values}
                    for name, values in detector["detector_metrics"].items()]
            st.dataframe(pd.DataFrame(rows)[["Issue type", "known_occurrences", "flagged", "precision", "recall", "f1"]], hide_index=True, width="stretch")
            st.caption("Known issues come from hidden evaluator truth. A warning is a candidate for review, not proof of an error.")
        if budget_path.is_file():
            report = _json(budget_path)
            frame = pd.DataFrame(report["budgets"])
            st.subheader("How much does the review queue find?")
            fig = px.line(frame, x="budget", y="found_issues", color="condition", markers=True,
                          labels={"budget": "Images reviewed", "found_issues": "Known issues found", "condition": "Queue"})
            chart(fig)
            st.dataframe(frame[["budget", "condition", "found_issues", "precision_at_budget", "recall_at_budget"]], hide_index=True, width="stretch")
            st.caption("Class-matched random review is a comparison. Leaving out every reviewed image is only a counterfactual; the product keeps uncertain cases until a person decides otherwise.")
            downstream_path = budget_path.parent / "budget_downstream.json"
            if downstream_path.is_file():
                downstream = _json(downstream_path)
                figures = pd.DataFrame(downstream["budget_results"])
                st.subheader("What happened after simulated corrections?")
                st.write("One exploratory seed was trained separately after each evaluator-assisted review budget. The same automatic model at that seed is shown as a reference.")
                fig = px.line(figures, x="budget", y="accuracy", markers=True,
                              labels={"budget": "Images in review queue", "accuracy": "Test accuracy"})
                fig.add_hline(y=figures.automatic_seed42_accuracy.iloc[0], line_dash="dash",
                              annotation_text="Automatic, same seed")
                fig.update_yaxes(tickformat=".0%")
                chart(fig)
                st.caption("This curve used evaluator answers and one seed. It is not a human-reviewed improvement claim or a significance test.")
        if not detector_path.is_file() and not budget_path.is_file():
            st.info("Saved review measurements are not available yet.")
    with human_tab:
        st.subheader("CIFAR-10N human-label benchmark")
        st.write("This separate check uses human-provided noisy labels as detector input. Original CIFAR-10 labels are reserved for evaluator measurement.")
        rows = []
        for name in ("aggregate", "worst", "random1", "random2", "random3"):
            path = ROOT / "artifacts/endsem/cifar10n/final" / name / "metrics/cifar10n_detector.json"
            if path.is_file():
                result = _json(path)
                if result.get("status") == "final_full_audit":
                    rows.append({"Label variant": name, "Audit images": result["audit_count"], **result["detector_label_metrics"]})
        if rows:
            st.dataframe(pd.DataFrame(rows)[["Label variant", "Audit images", "known_label_issues", "flagged", "precision", "recall", "f1", "average_precision"]], hide_index=True, width="stretch")
            st.caption("Each variant is measured separately. Its metrics are not mixed with synthetic issue counts or classifier accuracy.")
        else:
            st.info("Full human-label detector results are not saved yet.")
    with version_tab:
        automatic = FINAL / "versions/v1/dataset_version.json"
        assisted = FINAL / "oracle_assisted_review_protocol.json"
        if automatic.is_file():
            record = _json(automatic)
            st.subheader("Automatic dataset version")
            st.metric("Selected training entries", f"{len(record['selected_sample_ids']):,}")
            st.write(f"{len(record['excluded_sample_ids']):,} entries were excluded by the saved automatic policy. The original images and labels remain available.")
        if assisted.is_file():
            protocol = _json(assisted)
            st.subheader("Oracle-assisted research version")
            st.write(f"Its event history records {protocol['relabels']} reference-assisted relabels and {protocol['deferred']} unresolved decisions from a {protocol['budget']}-image queue.")
            st.caption("Evaluator reference answers informed these decisions. Human review and approval remain separate.")
            with st.expander("Version lineage and decision provenance"):
                st.json(protocol)
        records = []
        for path in sorted((FINAL / "endsem_versions").glob("*/dataset_version.json")):
            record = _json(path)
            records.append({"Version": record["version_id"], "Based on": record["parent_id"],
                            "Selected": record["selected_count"], "Decisions": record["event_count"],
                            "Provenance": "Evaluator-assisted simulation" if record["version_id"].startswith("oracle_assisted_") else "Recorded decisions"})
        if records:
            st.subheader("Saved version lineage")
            st.dataframe(pd.DataFrame(records), hide_index=True, width="stretch")
            with st.expander("Decision events"):
                chosen = st.selectbox("Version events", [item["Version"] for item in records])
                event_path = FINAL / "endsem_versions" / chosen / "review_events.jsonl"
                events = [json.loads(line) for line in event_path.read_text(encoding="utf-8").splitlines()]
                st.dataframe(pd.DataFrame(events), hide_index=True, width="stretch")
        st.page_link("pages/7_Audit_Workspace.py", label="Open the dataset review workspace", icon="📋")
