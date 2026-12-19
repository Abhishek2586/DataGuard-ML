"""Two-update smoke check of the matched-training writer, not a result claim."""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataguard.data.load_cifar10 import load_cifar10
from dataguard.evaluation.final_train import (TrainingBudget, dataset_from_state,
                                              run_paired_conditions)
from dataguard.evaluation.train import tensors


def main():
    root = ROOT / "artifacts/endsem/multi_seed/smoke_fixed_updates"
    if root.exists():
        raise FileExistsError("Training smoke outputs already exist")
    samples = pd.read_parquet(ROOT / "artifacts/endsem/cifar10n/aggregate_smoke_10/samples.parquet")
    observed = pd.DataFrame({"sample_id": samples.sample_id,
                             "effective_label": samples.observed_label, "selected": True})
    smaller = observed.copy()
    smaller.loc[smaller.groupby("effective_label").head(1).index, "selected"] = False
    conditions = {"observed_smoke_100": dataset_from_state(samples, observed, ROOT),
                  "subset_smoke_90": dataset_from_state(samples, smaller, ROOT)}
    train, test = load_cifar10(True), load_cifar10(False)
    indices = pd.read_parquet(ROOT / "artifacts/endsem/cifar10n/aggregate_smoke_10/model_validation.parquet").source_index[:20]
    validation = tensors(train.data[indices], pd.Series(train.targets).iloc[indices])
    testing = tensors(test.data[:20], test.targets[:20])
    summary = run_paired_conditions(conditions, validation, testing,
                                    [f"cifar10_test_{i:08d}" for i in range(20)],
                                    root, TrainingBudget(optimizer_updates=2, batch_size=16,
                                                         log_every=1), seeds=(42,), status="smoke_only")
    print(json.dumps({"output": str(root), "conditions": len(summary),
                      "optimizer_updates_each": 2}, indent=2))


if __name__ == "__main__":
    main()
