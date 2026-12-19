"""Run one paired final condition/seed at a time, then validate aggregation."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataguard.data.load_cifar10 import load_cifar10
from dataguard.evaluation.final_train import (TrainingBudget, aggregate_seed_metrics,
                                              dataset_from_state, train_condition_fixed_updates)
from dataguard.evaluation.metrics import classification_metrics
from dataguard.evaluation.train import tensors
from dataguard.utils.hashing import config_hash, file_hash
from dataguard.versioning.store import load_effective_state


def _settings(path: Path):
    settings = yaml.safe_load(path.read_text())
    if settings["protocol"] != "exact_optimizer_updates_v1" or len(settings["seeds"]) != 3:
        raise ValueError("Final paired protocol requires three seeds and fixed updates")
    budget = TrainingBudget(optimizer_updates=int(settings["optimizer_updates"]),
                            batch_size=int(settings["batch_size"]),
                            learning_rate=float(settings["learning_rate"]),
                            log_every=int(settings["log_every"]),
                            threads=int(settings["threads"]))
    return settings, budget


def _paths(run_name: str):
    run = ROOT / "artifacts/endsem/final" / run_name
    output = run / "downstream"
    protocol = json.loads((run / "manifests/final_protocol.json").read_text())
    if protocol["run_name"] != run_name or protocol["samples_hash"] != file_hash(run / "manifests/samples.parquet"):
        raise ValueError("Final observable sample manifest changed")
    samples = pd.read_parquet(run / "manifests/samples.parquet")
    return run, output, samples


def _condition_dataset(name: str, run: Path, samples: pd.DataFrame, train):
    if name == "clean_reference":
        index = pd.read_parquet(run / "manifests/audit_train.parquet").source_index.to_numpy()
        return tensors(train.data[index], pd.Series(train.targets).to_numpy()[index])
    if name == "observed":
        state = load_effective_state(samples, run, "observed_v0")
    elif name == "oracle_assisted_reviewed":
        protocol = json.loads((run / "oracle_assisted_review_protocol.json").read_text())
        if protocol["mode"] != "oracle_assisted_evaluator_simulation_not_human_review":
            raise ValueError("Reviewed condition provenance is not explicit")
        state = load_effective_state(samples, run, protocol["version_id"])
    else:
        state = pd.read_parquet(run / "baselines" / f"{name}.parquet")
    return dataset_from_state(samples, state, ROOT)


def _aggregate(run: Path, output: Path, settings: dict, budget: TrainingBudget):
    expected = {(name, seed) for name in settings["conditions"] for seed in settings["seeds"]}
    results = []
    for name, seed in sorted(expected):
        suffix = f"{name}_seed{seed}"
        metric_path = output / "metrics" / f"{suffix}.json"
        prediction_path = output / "predictions" / f"{suffix}.parquet"
        for path in (metric_path, prediction_path, output / "models" / f"{suffix}.pt",
                     output / "logs" / f"{suffix}_training_log.csv",
                     output / "plots" / f"{suffix}_confusion_matrix.png"):
            if not path.is_file():
                raise ValueError(f"Incomplete final condition: {suffix} lacks {path.name}")
        metrics = json.loads(metric_path.read_text())
        predictions = pd.read_parquet(prediction_path)
        recomputed = classification_metrics(predictions.evaluation_label, predictions.predicted_label)
        if any(abs(float(metrics[key]) - float(recomputed[key])) > 1e-12
               for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1")):
            raise ValueError(f"Prediction-derived metric mismatch for {suffix}")
        if metrics["optimizer_updates"] != budget.optimizer_updates or metrics["training_budget"] != settings["protocol"]:
            raise ValueError(f"Training-budget mismatch for {suffix}")
        if metrics["model_id"] != "small_cnn_v1" or metrics["preprocessing"] != "cifar10_normalization_v1":
            raise ValueError(f"Model/preprocessing mismatch for {suffix}")
        results.append(metrics)
    if len({item["test_split_hash"] for item in results}) != 1 or len({item["validation_size"] for item in results}) != 1:
        raise ValueError("Final test/validation protocol differs across conditions")
    if len({item["training_config_hash"] for item in results}) != 1:
        raise ValueError("Training configuration differs across conditions")
    samples = pd.read_parquet(run / "manifests/samples.parquet")
    by_class = {}
    for name in ("random_matched", "cleanlab_only", "dataguard_automatic"):
        state = pd.read_parquet(run / "baselines" / f"{name}.parquet")
        if state.sample_id.duplicated().any() or set(state.sample_id) != set(samples.sample_id):
            raise ValueError(f"Baseline membership mismatch: {name}")
        aligned = state.set_index("sample_id").loc[samples.sample_id]
        by_class[name] = samples.loc[~aligned.selected.to_numpy(), "observed_label"].value_counts().reindex(range(10), fill_value=0).to_dict()
    if by_class["random_matched"] != by_class["dataguard_automatic"] or by_class["cleanlab_only"] != by_class["dataguard_automatic"]:
        raise ValueError("Random/Cleanlab baseline exclusions are not class matched")
    summary = aggregate_seed_metrics(results)
    output.mkdir(parents=True, exist_ok=True)
    report = {"state": "complete", "conditions": len(settings["conditions"]),
              "paired_seeds": settings["seeds"], "per_seed_runs": len(results),
              "optimizer_updates_each": budget.optimizer_updates,
              "architecture": "small_cnn_v1", "preprocessing": "cifar10_normalization_v1",
              "test_split_hash": results[0]["test_split_hash"],
              "validation_manifest_sha256": file_hash(run / "manifests/model_validation.parquet"),
              "training_config_hash": results[0]["training_config_hash"],
              "source_samples_sha256": file_hash(run / "manifests/samples.parquet"),
              "matched_exclusions_by_observed_class": by_class,
              "truth_provenance": {
                  "detector_and_observable_baselines": "no_evaluator_truth",
                  "clean_reference": "original_CIFAR10_training_labels",
                  "oracle_assisted_reviewed": "evaluator_truth_used_to_construct_research_simulation_version",
                  "validation_and_test": "clean_reference_labels_for_scoring_only"},
              "reviewed_condition": settings["review_label"],
              "prediction_metric_check": "all_passed"}
    if (output / "metrics/aggregate.json").exists() or (output / "fairness_validation.json").exists():
        raise FileExistsError("Final aggregate already exists")
    (output / "metrics/aggregate.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output / "fairness_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _validated_cached(output: Path, condition: str, seed: int, budget: TrainingBudget):
    suffix = f"{condition}_seed{seed}"
    paths = [output / "metrics" / f"{suffix}.json",
             output / "predictions" / f"{suffix}.parquet",
             output / "models" / f"{suffix}.pt",
             output / "logs" / f"{suffix}_training_log.csv",
             output / "plots" / f"{suffix}_confusion_matrix.png"]
    present = [path.exists() for path in paths]
    if not any(present):
        return None
    if not all(present):
        raise ValueError(f"Partial output for {suffix}; preserve it for investigation before retrying")
    metrics = json.loads(paths[0].read_text())
    predictions = pd.read_parquet(paths[1])
    recomputed = classification_metrics(predictions.evaluation_label, predictions.predicted_label)
    if (metrics["condition"] != condition or metrics["seed"] != seed or
            metrics["optimizer_updates"] != budget.optimizer_updates or
            metrics["training_config_hash"] != config_hash(asdict(budget))):
        raise ValueError(f"Cached condition/budget mismatch for {suffix}")
    if any(abs(float(metrics[key]) - float(recomputed[key])) > 1e-12
           for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1")):
        raise ValueError(f"Cached prediction metrics mismatch for {suffix}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="mixed_issues_v1")
    parser.add_argument("--condition")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--budget-config", type=Path, default=ROOT / "configs/endsem_final.yaml")
    args = parser.parse_args()
    if not args.run_name.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Unsafe final run name")
    if args.run_name == "mixed_issues_v1" and args.budget_config.resolve() != (ROOT / "configs/endsem_final.yaml").resolve():
        raise ValueError("The measured final run requires its predeclared training config")
    settings, budget = _settings(args.budget_config)
    run, output, samples = _paths(args.run_name)
    if args.aggregate:
        print(json.dumps(_aggregate(run, output, settings, budget), indent=2))
        return
    if args.condition not in settings["conditions"] or args.seed not in settings["seeds"]:
        raise ValueError("Condition and seed must match the predeclared final protocol")
    cached = _validated_cached(output, args.condition, args.seed, budget)
    if cached is not None:
        print(json.dumps({"condition": args.condition, "seed": args.seed,
                          "status": "cached_valid", "accuracy": cached["accuracy"]}, indent=2))
        return
    train, test = load_cifar10(True), load_cifar10(False)
    val_indices = pd.read_parquet(run / "manifests/model_validation.parquet").source_index.to_numpy()
    validation = tensors(train.data[val_indices], pd.Series(train.targets).to_numpy()[val_indices])
    testing = tensors(test.data, test.targets)
    dataset = _condition_dataset(args.condition, run, samples, train)
    test_ids = [f"cifar10_test_{i:08d}" for i in range(len(test))]
    result = train_condition_fixed_updates(args.condition, args.seed, dataset, validation,
                testing, test_ids, output, budget, status="final_mixed_issues")
    print(json.dumps({"condition": args.condition, "seed": args.seed,
                      "training_size": result["training_size"],
                      "optimizer_updates": result["optimizer_updates"],
                      "accuracy": result["accuracy"]}, indent=2))


if __name__ == "__main__":
    main()
