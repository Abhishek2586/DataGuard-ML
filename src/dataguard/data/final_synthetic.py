"""Separate final-scale mixed-issue benchmark preparation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from dataguard.data.corrupt import generate_corruption
from dataguard.data.final_protocol import final_cifar10_splits
from dataguard.data.load_cifar10 import load_cifar10
from dataguard.data.sample_ids import sample_id
from dataguard.utils.config import ROOT
from dataguard.utils.hashing import config_hash, file_hash


def prepare_final_synthetic(config: dict, *, smoke_per_class: int | None = None) -> dict:
    """Create visible mixed corruption and hidden answers in separate roots."""
    run_name = config["run_name"]
    if not run_name.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Unsafe final run name")
    run = ROOT / config["artifact_root"]
    truth_path = ROOT / "data/evaluator_only/endsem" / f"{run_name}_truth.parquet"
    image_dir = ROOT / "data/processed/endsem" / run_name
    saved_protocol = run / "manifests/final_protocol.json"
    if saved_protocol.is_file():
        report = json.loads(saved_protocol.read_text())
        sample_path = run / "manifests/samples.parquet"
        if (report["config_hash"] != config_hash(config) or
                report.get("smoke_per_class") != smoke_per_class or
                not truth_path.is_file() or not image_dir.is_dir() or
                file_hash(sample_path) != report["samples_hash"]):
            raise ValueError("Completed final preparation failed resume validation")
        return {**report, "resume_status": "cached_valid"}
    if run.exists() or truth_path.exists() or image_dir.exists():
        raise FileExistsError("Incomplete final preparation exists; preserve it for investigation")
    if smoke_per_class is not None and not 1 <= smoke_per_class <= 4_000:
        raise ValueError("smoke_per_class must be 1..4,000")
    train, test = load_cifar10(True), load_cifar10(False)
    splits = final_cifar10_splits(train.targets, config["seed"])
    clean = np.asarray(train.targets)
    indices = splits["audit_train"]
    if smoke_per_class is not None:
        indices = np.sort(np.concatenate([indices[clean[indices] == cls][:smoke_per_class]
                                          for cls in range(10)]))
    if set(splits["audit_train"]) & set(splits["detector_development"]) or set(splits["audit_train"]) & set(splits["model_validation"]):
        raise ValueError("Final split overlap")
    if len(test) != 10_000:
        raise ValueError("Expected untouched 10,000-image CIFAR-10 test set")
    run.mkdir(parents=True)
    for folder in ("manifests", "embeddings", "evidence", "scores", "versions",
                   "models", "predictions", "metrics", "plots", "logs"):
        (run / folder).mkdir(exist_ok=True)
    truth_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        visible, truth = generate_corruption(train.data[indices], clean[indices], indices,
                                              config, image_dir)
        visible.to_parquet(run / "manifests/samples.parquet", index=False)
        truth.to_parquet(truth_path, index=False)
        for name, values in splits.items():
            pd.DataFrame({"sample_id": [sample_id(int(i)) for i in values],
                          "source_index": values, "split": name}).to_parquet(
                              run / "manifests" / f"{name}.parquet", index=False)
        report = {"run_name": run_name, "config_hash": config_hash(config),
                  "audit_source_count": len(indices), "observed_occurrences": len(visible),
                  "detector_development_count": len(splits["detector_development"]),
                  "model_validation_count": len(splits["model_validation"]),
                  "official_test_count": len(test), "smoke_per_class": smoke_per_class,
                  "corruption": config["corruption"],
                  "samples_hash": file_hash(run / "manifests/samples.parquet"),
                  "truth_policy": "Evaluator-only file outside detector run"}
        (run / "manifests/final_protocol.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    except Exception:
        # Preserve any generated images for deterministic investigation/resume;
        # incomplete runs remain visibly incomplete and are never accepted.
        raise
