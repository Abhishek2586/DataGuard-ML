"""Exploratory one-seed CNN response to oracle-assisted review budgets."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataguard.data.load_cifar10 import load_cifar10
from dataguard.evaluation.final_train import TrainingBudget, dataset_from_state, train_condition_fixed_updates
from dataguard.evaluation.metrics import classification_metrics
from dataguard.evaluation.train import tensors
from dataguard.review.queue import build_review_queue
from dataguard.utils.hashing import config_hash, file_hash
from dataguard.versioning.store import load_effective_state

BUDGETS = (25, 50, 100, 250, 500)
RUN = ROOT / "artifacts/endsem/final/mixed_issues_v1"
OUT = ROOT / "artifacts/endsem/review_budget/final/mixed_issues_v1"


def settings():
    data = yaml.safe_load((ROOT / "configs/endsem_final.yaml").read_text())
    budget = TrainingBudget(data["optimizer_updates"], data["batch_size"], data["learning_rate"],
                            data["log_every"], data["threads"])
    return budget


def _candidate_queue(samples, k):
    scores = pd.read_parquet(RUN / "scores/scores.parquet")
    groups = pd.read_parquet(RUN / "evidence/duplicate_groups.parquet")
    candidates = samples[["sample_id", "observed_label"]].merge(
        scores[["sample_id", "priority_score"]], on="sample_id", validate="one_to_one").merge(
        groups[["sample_id", "duplicate_group_id"]], on="sample_id", validate="one_to_one")
    queue, _ = build_review_queue(candidates, k)
    return queue


def one(k: int):
    budget = settings()
    condition = f"oracle_budget_{k}"
    output = OUT / "downstream"
    metric_path = output / "metrics" / f"{condition}_seed42.json"
    if metric_path.is_file():
        predictions = pd.read_parquet(output / "predictions" / f"{condition}_seed42.parquet")
        metric = json.loads(metric_path.read_text())
        calculated = classification_metrics(predictions.evaluation_label, predictions.predicted_label)
        if metric["training_config_hash"] != config_hash(asdict(budget)) or any(
                abs(float(metric[key]) - float(calculated[key])) > 1e-12
                for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1")):
            raise ValueError("Cached budget result failed validation")
        print(json.dumps({"budget": k, "status": "cached_valid", "accuracy": metric["accuracy"]}))
        return
    samples = pd.read_parquet(RUN / "manifests/samples.parquet")
    if file_hash(RUN / "manifests/samples.parquet") != json.loads((RUN / "manifests/final_protocol.json").read_text())["samples_hash"]:
        raise ValueError("Observable source changed")
    truth = pd.read_parquet(ROOT / "data/evaluator_only/endsem/mixed_issues_v1_truth.parquet")
    if truth.sample_id.duplicated().any() or set(truth.sample_id) != set(samples.sample_id):
        raise ValueError("Evaluator truth membership mismatch")
    state = load_effective_state(samples, RUN, "midsem_v1")
    queue = _candidate_queue(samples, k)
    answers = truth.set_index("sample_id")
    positions = state.set_index("sample_id")
    events = []
    for sid in queue.sample_id:
        answer = answers.loc[sid]
        if "label_flip" in answer.issue_types and bool(positions.loc[sid, "selected"]):
            old = int(positions.loc[sid, "effective_label"])
            new = int(answer.reference_label)
            positions.loc[sid, "effective_label"] = new
            events.append({"sample_id": sid, "old_label": old, "new_label": new,
                           "actor": "evaluator_oracle_simulation",
                           "reason": "reference-confirmed injected flip in fixed review queue"})
    state = positions.loc[samples.sample_id].reset_index()
    state_path = output / "states" / f"{condition}.parquet"
    event_path = output / "states" / f"{condition}_events.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    if state_path.exists() != event_path.exists():
        raise FileExistsError("Partial budget state exists; inspect before retry")
    if state_path.exists():
        pd.testing.assert_frame_equal(state, pd.read_parquet(state_path))
        stored_events = json.loads(event_path.read_text())
        if stored_events["mode"] != "oracle_assisted_evaluator_simulation_not_human_review" or stored_events["events"] != events:
            raise ValueError("Saved budget events differ from deterministic replay")
    else:
        state.to_parquet(state_path, index=False)
        event_path.write_text(json.dumps({"mode": "oracle_assisted_evaluator_simulation_not_human_review",
                                          "review_budget": k, "queue_count": len(queue), "relabels": len(events),
                                          "source_samples_sha256": file_hash(RUN / "manifests/samples.parquet"),
                                          "events": events}, indent=2), encoding="utf-8")
    train, test = load_cifar10(True), load_cifar10(False)
    val_indices = pd.read_parquet(RUN / "manifests/model_validation.parquet").source_index.to_numpy()
    validation = tensors(train.data[val_indices], pd.Series(train.targets).to_numpy()[val_indices])
    testing = tensors(test.data, test.targets)
    training = dataset_from_state(samples, state, ROOT)
    ids = [f"cifar10_test_{i:08d}" for i in range(len(test))]
    result = train_condition_fixed_updates(condition, 42, training, validation, testing, ids,
                                           output, budget, status="exploratory_oracle_budget_single_seed")
    print(json.dumps({"budget": k, "relabels": len(events), "accuracy": result["accuracy"]}, indent=2))


def aggregate():
    reference = json.loads((RUN / "downstream/metrics/dataguard_automatic_seed42.json").read_text())
    rows = []
    for k in BUDGETS:
        condition = f"oracle_budget_{k}"
        output = OUT / "downstream"
        metric = json.loads((output / "metrics" / f"{condition}_seed42.json").read_text())
        events = json.loads((output / "states" / f"{condition}_events.json").read_text())
        if metric["training_config_hash"] != reference["training_config_hash"] or metric["test_split_hash"] != reference["test_split_hash"]:
            raise ValueError("Budget downstream protocol differs from automatic baseline")
        rows.append({"budget": k, "relabels": events["relabels"], "seed": 42,
                     "accuracy": metric["accuracy"], "macro_f1": metric["macro_f1"],
                     "automatic_seed42_accuracy": reference["accuracy"],
                     "accuracy_delta_vs_automatic_seed42": metric["accuracy"] - reference["accuracy"]})
    path = OUT / "budget_downstream.json"
    if path.exists():
        raise FileExistsError(path)
    report = {"status": "exploratory_single_seed_oracle_assisted_not_human_review",
              "seed": 42, "optimizer_updates": reference["optimizer_updates"],
              "budget_results": rows,
              "limitation": "One seed; post-hoc exploratory budget curve, no significance or human-review claim"}
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT / "budget_downstream.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    frame = pd.DataFrame(rows)
    ax.plot(frame.budget, frame.accuracy, marker="o", label="Oracle-assisted budget")
    ax.axhline(reference["accuracy"], linestyle="--", color="gray", label="Automatic, seed 42")
    ax.set(xlabel="Images in review queue", ylabel="Official-test accuracy (one seed)",
           title="Exploratory budget response")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "budget_downstream.png", dpi=200)
    plt.close(fig)
    combined = OUT / "report.json"
    original = json.loads(combined.read_text())
    original["downstream_per_budget"] = {"status": report["status"], "path": str(path.relative_to(ROOT)),
                                         "seed": 42, "optimizer_updates": reference["optimizer_updates"]}
    combined.write_text(json.dumps(original, indent=2), encoding="utf-8")
    print(json.dumps({"budgets": len(rows), "path": str(path)}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, choices=BUDGETS)
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    if args.aggregate:
        aggregate()
    elif args.budget:
        one(args.budget)
    else:
        parser.error("Choose --budget or --aggregate")


if __name__ == "__main__":
    main()
