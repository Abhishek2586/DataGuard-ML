"""Package measured final artifacts without recomputing or changing experiment results."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataguard.utils.hashing import file_hash


def read(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main():
    run = ROOT / "artifacts/endsem/final/mixed_issues_v1"
    target = ROOT / "artifacts/endsem/final/report"
    if target.exists():
        raise FileExistsError("Final report package already exists")
    summary = read(run / "downstream/metrics/aggregate.json")
    fairness = read(run / "downstream/fairness_validation.json")
    detector = read(run / "metrics/final_detector.json")
    protocol = read(run / "manifests/final_protocol.json")
    budget = read(ROOT / "artifacts/endsem/review_budget/final/mixed_issues_v1/report.json")
    budget_downstream = read(ROOT / "artifacts/endsem/review_budget/final/mixed_issues_v1/budget_downstream.json")
    ablation = read(ROOT / "artifacts/endsem/ablations/final/mixed_issues_v1/report.json")
    cifar = {name: read(ROOT / "artifacts/endsem/cifar10n/final" / name / "metrics/cifar10n_detector.json")
             for name in ("aggregate", "worst", "random1", "random2", "random3")}
    cifar_protocols = {name: read(ROOT / "artifacts/endsem/cifar10n/final" / name / "protocol.json")
                       for name in cifar}
    if fairness["state"] != "complete" or fairness["per_seed_runs"] != 18 or len(summary) != 6:
        raise ValueError("Final paired experiment is incomplete")
    if any(item.get("status") != "final_full_audit" or item["audit_count"] != 40_000
           for item in cifar.values()):
        raise ValueError("Full CIFAR-10N evaluation is incomplete")
    automatic = read(run / "versions/v1/dataset_version.json")
    assisted = read(run / "oracle_assisted_review_protocol.json")
    if assisted["mode"] != "oracle_assisted_evaluator_simulation_not_human_review":
        raise ValueError("Assisted condition provenance is missing")
    per_seed = [read(path) for path in sorted((run / "downstream/metrics").glob("*_seed*.json"))]
    if len(per_seed) != 18:
        raise ValueError("Expected 18 paired condition/seed metrics")
    version_summary = {"automatic": {"selected": len(automatic["selected_sample_ids"]),
                                      "excluded": len(automatic["excluded_sample_ids"]),
                                      "version_id": "midsem_v1"},
                       "assisted": assisted, "human_reviewed_version_available": False}
    limitations = [
        "One image benchmark (CIFAR-10) and one SmallCNN architecture; external generalization is untested.",
        "The reviewed condition is evaluator-oracle-assisted simulation, not human review.",
        "Review-budget exclusion counts are counterfactual; queue placement does not delete entries.",
        "Review-budget downstream curve is exploratory with one seed and evaluator-assisted labels; component-specific downstream models were not trained.",
        "No statistical significance test is claimed from three seeds.",
        "Exact-duplicate precision compares all flagged group members with truth that marks appended copies only.",
    ]
    target.mkdir(parents=True)
    source_paths = [run / "downstream/metrics/aggregate.json", run / "downstream/fairness_validation.json",
                    run / "metrics/final_detector.json",
                    ROOT / "artifacts/endsem/review_budget/final/mixed_issues_v1/report.json",
                    ROOT / "artifacts/endsem/review_budget/final/mixed_issues_v1/budget_downstream.json",
                    ROOT / "artifacts/endsem/ablations/final/mixed_issues_v1/report.json"]
    results = {"state": "measured_final_package", "source_run": protocol["run_name"],
               "dataset_counts": {"audit_source": protocol["audit_source_count"],
                                  "observed_occurrences": detector["audit_count"],
                                  "detector_development": protocol["detector_development_count"],
                                  "validation": protocol["model_validation_count"],
                                  "official_test": protocol["official_test_count"]},
               "paired_conditions": summary, "detector": detector, "review_budget": budget,
               "review_budget_downstream": budget_downstream,
               "ablations": ablation, "cifar10n": cifar, "cifar10n_protocols": cifar_protocols,
               "versions": version_summary,
               "fairness": fairness, "limitations": limitations,
               "source_sha256": {str(path.relative_to(ROOT)): file_hash(path) for path in source_paths}}
    save(target / "final_results.json", results)
    save(target / "detector_metrics.json", detector)
    save(target / "multi_seed_aggregates.json", summary)
    save(target / "review_budget_results.json", budget)
    save(target / "review_budget_downstream.json", budget_downstream)
    save(target / "ablation_results.json", ablation)
    save(target / "cifar10n_results.json", cifar)
    save(target / "cifar10n_protocols.json", cifar_protocols)
    save(target / "version_summary.json", version_summary)
    save(target / "fairness_validation.json", fairness)
    save(target / "final_limitations.json", limitations)
    pd.DataFrame(summary).to_csv(target / "final_results.csv", index=False)
    pd.DataFrame(per_seed).drop(columns=["confusion_matrix", "per_class_precision", "per_class_recall", "per_class_f1"], errors="ignore").to_csv(target / "per_seed_metrics.csv", index=False)
    pd.DataFrame(budget["budgets"]).to_csv(target / "review_budget_results.csv", index=False)
    pd.DataFrame(ablation["component_study"]).to_csv(target / "ablation_results.csv", index=False)
    pd.DataFrame([{"variant": name, **item["detector_label_metrics"]} for name, item in cifar.items()]).to_csv(target / "cifar10n_results.csv", index=False)
    frame = pd.DataFrame(summary).sort_values("condition")
    fig, ax = plt.subplots(figsize=(9, 5))
    x = range(len(frame))
    ax.bar([i-.18 for i in x], frame.mean_accuracy, width=.36, label="Accuracy")
    ax.bar([i+.18 for i in x], frame.mean_macro_f1, width=.36, label="Macro F1")
    ax.set_xticks(list(x), frame.condition, rotation=30, ha="right")
    ax.set(ylabel="Test score", ylim=(0, 1), title="Paired baseline comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(target / "baseline_accuracy_macro_f1.png", dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.errorbar(frame.condition, frame.mean_accuracy, yerr=frame.std_accuracy, fmt="o", capsize=5, label="Accuracy")
    ax.errorbar(frame.condition, frame.mean_macro_f1, yerr=frame.std_macro_f1, fmt="s", capsize=5, label="Macro F1")
    ax.tick_params(axis="x", rotation=30)
    ax.set(ylabel="Mean ± sample SD across three seeds", ylim=(0, 1), title="Three paired seeds")
    ax.legend()
    fig.tight_layout()
    fig.savefig(target / "paired_seed_mean_std.png", dpi=200)
    plt.close(fig)
    review = pd.DataFrame(budget["budgets"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, part in review.groupby("condition"):
        ax.plot(part.budget, part.found_issues, marker="o", label=name)
    ax.set(xlabel="Review budget", ylabel="Known issues found", title="Review efficiency")
    ax.legend()
    fig.tight_layout()
    fig.savefig(target / "review_budget_issue_yield.png", dpi=200)
    plt.close(fig)
    shutil.copy2(ROOT / "artifacts/endsem/review_budget/final/mixed_issues_v1/budget_downstream.png",
                 target / "review_budget_downstream.png")
    components = pd.DataFrame(ablation["component_study"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(components.condition, components.found_issues)
    ax.tick_params(axis="x", rotation=25)
    ax.set(ylabel="Known issues in top 100", title="Evidence ablations")
    fig.tight_layout()
    fig.savefig(target / "ablation_comparison.png", dpi=200)
    plt.close(fig)
    human = pd.DataFrame([{"variant": name, **item["detector_label_metrics"]} for name, item in cifar.items()])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(human.variant, human.average_precision)
    ax.set(ylabel="Average precision", ylim=(0, 1), title="CIFAR-10N label detection by annotation variant")
    fig.tight_layout()
    fig.savefig(target / "cifar10n_label_detection.png", dpi=200)
    plt.close(fig)
    before = pd.read_parquet(run / "manifests/samples.parquet").observed_label.value_counts().reindex(range(10), fill_value=0).sort_index()
    after = pd.read_parquet(run / "baselines/dataguard_automatic.parquet")
    samples = pd.read_parquet(run / "manifests/samples.parquet")
    retained = samples.loc[after.selected.to_numpy(), "observed_label"].value_counts().reindex(range(10), fill_value=0).sort_index()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar([i-.2 for i in range(10)], before, width=.4, label="Observed")
    ax.bar([i+.2 for i in range(10)], retained, width=.4, label="Automatic version")
    ax.set_xticks(range(10))
    ax.set(xlabel="Observed class", ylabel="Training entries", title="Class retention")
    ax.legend()
    fig.tight_layout()
    fig.savefig(target / "class_retention.png", dpi=200)
    plt.close(fig)
    paired = frame.set_index("condition").loc[["observed", "dataguard_automatic", "oracle_assisted_reviewed"]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(paired.index, paired.mean_accuracy, yerr=paired.std_accuracy, capsize=5)
    ax.tick_params(axis="x", rotation=20)
    ax.set(ylabel="Test accuracy mean ± SD", ylim=(0, 1), title="Automatic vs oracle-assisted simulation")
    fig.tight_layout()
    fig.savefig(target / "automatic_vs_oracle_assisted.png", dpi=200)
    plt.close(fig)
    print(json.dumps({"target": str(target), "conditions": len(summary), "cifar10n_variants": len(cifar)}, indent=2))


if __name__ == "__main__":
    main()
