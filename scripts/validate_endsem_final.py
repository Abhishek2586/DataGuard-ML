"""Validate measured final evidence and immutable Mid-Sem checksums."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataguard.evaluation.metrics import classification_metrics
from dataguard.utils.hashing import file_hash
from dataguard.versioning.store import load_effective_state


def _unique_equal(*frames):
    reference = set(frames[0].sample_id)
    if any(frame.sample_id.duplicated().any() or set(frame.sample_id) != reference for frame in frames):
        raise ValueError("Sample-ID join invariant failed")


def main():
    frozen = ROOT / "artifacts/midsem/demo_run"
    manifest = json.loads((frozen / "run_manifest.json").read_text())
    failures = [name for name, expected in manifest["artifact_hashes"].items()
                if not (frozen / name).is_file() or file_hash(frozen / name) != expected]
    if failures:
        raise ValueError(f"Frozen Mid-Sem checksum mismatch: {failures[:5]}")
    run = ROOT / "artifacts/endsem/final/mixed_issues_v1"
    protocol = json.loads((run / "manifests/final_protocol.json").read_text())
    samples = pd.read_parquet(run / "manifests/samples.parquet")
    evidence = pd.read_parquet(run / "evidence/evidence.parquet")
    scores = pd.read_parquet(run / "scores/scores.parquet")
    oof = pd.read_parquet(run / "evidence/oof_predictions.parquet")
    groups = pd.read_parquet(run / "evidence/duplicate_groups.parquet")
    truth = pd.read_parquet(ROOT / "data/evaluator_only/endsem/mixed_issues_v1_truth.parquet")
    _unique_equal(samples, evidence, scores, oof, groups, truth)
    forbidden = {"reference_label", "issue_types", "corruption_parameters", "is_label_issue"}
    if any(forbidden & set(frame) for frame in (samples, evidence, scores, oof)):
        raise ValueError("Evaluator-only truth column leaked into observable detector artifacts")
    if len(samples) != protocol["observed_occurrences"] or file_hash(run / "manifests/samples.parquet") != protocol["samples_hash"]:
        raise ValueError("Synthetic manifest count/hash mismatch")
    split_sets = {name: set(pd.read_parquet(run / "manifests" / f"{name}.parquet").source_index)
                  for name in ("audit_train", "detector_development", "model_validation")}
    if any(split_sets[a] & split_sets[b] for a, b in (("audit_train", "detector_development"),
                                                     ("audit_train", "model_validation"),
                                                     ("detector_development", "model_validation"))):
        raise ValueError("Final CIFAR training splits overlap")
    if [len(split_sets[name]) for name in ("audit_train", "detector_development", "model_validation")] != [40_000, 5_000, 5_000]:
        raise ValueError("Final split sizes differ from protocol")
    automatic = load_effective_state(samples, run, "midsem_v1")
    assisted_protocol = json.loads((run / "oracle_assisted_review_protocol.json").read_text())
    if assisted_protocol["mode"] != "oracle_assisted_evaluator_simulation_not_human_review":
        raise ValueError("Assisted review was not labeled as evaluator simulation")
    assisted = load_effective_state(samples, run, assisted_protocol["version_id"])
    if int(automatic.selected.sum()) != 40_000 or len(assisted) != len(samples):
        raise ValueError("Dataset-version state mismatch")
    fairness = json.loads((run / "downstream/fairness_validation.json").read_text())
    aggregate = json.loads((run / "downstream/metrics/aggregate.json").read_text())
    if fairness["state"] != "complete" or fairness["per_seed_runs"] != 18 or len(aggregate) != 6:
        raise ValueError("Final downstream aggregation is incomplete")
    metrics = []
    for path in sorted((run / "downstream/metrics").glob("*_seed*.json")):
        item = json.loads(path.read_text())
        suffix = path.stem
        predictions = pd.read_parquet(run / "downstream/predictions" / f"{suffix}.parquet")
        if len(predictions) != 10_000 or predictions.sample_id.duplicated().any():
            raise ValueError(f"Bad official-test predictions: {suffix}")
        computed = classification_metrics(predictions.evaluation_label, predictions.predicted_label)
        if any(abs(float(computed[key]) - float(item[key])) > 1e-12
               for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1")):
            raise ValueError(f"Prediction-derived metric mismatch: {suffix}")
        metrics.append(item)
    if len(metrics) != 18 or {item["seed"] for item in metrics} != {42, 123, 777}:
        raise ValueError("Paired three-seed coverage failed")
    if len({item["test_split_hash"] for item in metrics}) != 1 or len({item["training_config_hash"] for item in metrics}) != 1:
        raise ValueError("Paired test or training budget differs")
    budget_root = ROOT / "artifacts/endsem/review_budget/final/mixed_issues_v1"
    budget_report = json.loads((budget_root / "report.json").read_text())
    budget_downstream = json.loads((budget_root / "budget_downstream.json").read_text())
    if {int(row["budget"]) for row in budget_report["budgets"]} != {25, 50, 100, 250, 500} or len(budget_downstream["budget_results"]) != 5:
        raise ValueError("Final review-budget coverage failed")
    reference = next(item for item in metrics if item["condition"] == "dataguard_automatic" and item["seed"] == 42)
    for k in (25, 50, 100, 250, 500):
        suffix = f"oracle_budget_{k}_seed42"
        output = budget_root / "downstream"
        for path in (output / "models" / f"{suffix}.pt", output / "plots" / f"{suffix}_confusion_matrix.png",
                     output / "logs" / f"{suffix}_training_log.csv"):
            if not path.is_file():
                raise ValueError(f"Incomplete budget-specific training: {suffix}")
        item = json.loads((output / "metrics" / f"{suffix}.json").read_text())
        predictions = pd.read_parquet(output / "predictions" / f"{suffix}.parquet")
        computed = classification_metrics(predictions.evaluation_label, predictions.predicted_label)
        if (item["training_config_hash"] != reference["training_config_hash"] or
                item["test_split_hash"] != reference["test_split_hash"] or
                any(abs(float(computed[key]) - float(item[key])) > 1e-12
                    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"))):
            raise ValueError(f"Budget-specific metric/protocol mismatch: {suffix}")
        events = json.loads((output / "states" / f"oracle_budget_{k}_events.json").read_text())
        if events["mode"] != "oracle_assisted_evaluator_simulation_not_human_review":
            raise ValueError("Budget-specific oracle provenance is missing")
    ablation = json.loads((ROOT / "artifacts/endsem/ablations/final/mixed_issues_v1/report.json").read_text())
    if len(ablation["component_study"]) != 5:
        raise ValueError("Final component ablations are incomplete")
    cifar_rows = {}
    for variant in ("aggregate", "worst", "random1", "random2", "random3"):
        target = ROOT / "artifacts/endsem/cifar10n/final" / variant
        result = json.loads((target / "metrics/cifar10n_detector.json").read_text())
        variant_protocol = json.loads((target / "protocol.json").read_text())
        visible = pd.read_parquet(target / "samples.parquet")
        evaluated = pd.read_parquet(ROOT / "data/evaluator_only/endsem" / f"final_{variant}_truth.parquet")
        detected = pd.read_parquet(target / "scores/scores.parquet")
        _unique_equal(visible, evaluated, detected)
        if (len(visible) != 40_000 or result["status"] != "final_full_audit" or
                variant_protocol["variant"] != variant or forbidden & set(visible)):
            raise ValueError(f"CIFAR-10N final integrity failed: {variant}")
        cifar_rows[variant] = len(visible)
    report = ROOT / "artifacts/endsem/final/report"
    if not (report / "final_results.json").is_file():
        raise ValueError("Final report package is missing")
    plots = ("baseline_accuracy_macro_f1.png", "paired_seed_mean_std.png",
             "review_budget_issue_yield.png", "review_budget_downstream.png",
             "ablation_comparison.png", "cifar10n_label_detection.png",
             "class_retention.png", "automatic_vs_oracle_assisted.png")
    if not all((report / name).is_file() for name in plots):
        raise ValueError("Final report plots are incomplete")
    result = {"state": "passed", "frozen_midsem_hashes_passed": len(manifest["artifact_hashes"]),
              "synthetic_observed_entries": len(samples), "synthetic_joined_entries": len(scores),
              "split_sizes": {key: len(value) for key, value in split_sets.items()},
              "paired_runs": len(metrics), "prediction_metric_checks": len(metrics),
              "exploratory_budget_runs": 5, "ablation_components": len(ablation["component_study"]),
              "report_plots": len(plots),
              "cifar10n_variants": cifar_rows, "truth_isolation": "observable_columns_checked",
              "reviewed_provenance": assisted_protocol["mode"]}
    (report / "validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
