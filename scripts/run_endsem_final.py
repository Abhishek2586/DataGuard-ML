"""Staged final mixed-issue benchmark, separate from the frozen Mid-Sem run."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataguard.data.final_synthetic import prepare_final_synthetic
from dataguard.pipeline import detect
from dataguard.repair.export_version import export_version
from dataguard.utils.config import load_config
from dataguard.utils.hashing import config_hash, file_hash


def config_for(run_name: str) -> dict:
    if not run_name.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Unsafe final run name")
    config = load_config()
    config["run_name"] = run_name
    config["artifact_root"] = f"artifacts/endsem/final/{run_name}"
    config["seed"] = 2026
    config["dataset"].update(subset_size=40_000, validation_size=5_000, test_size=10_000)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["preflight", "prepare", "detect", "version", "metrics"], required=True)
    parser.add_argument("--run-name", default="mixed_issues_v1")
    parser.add_argument("--smoke-per-class", type=int)
    args = parser.parse_args()
    config = config_for(args.run_name)
    if args.smoke_per_class is not None:
        config["dataset"]["subset_size"] = args.smoke_per_class * 10
    run = ROOT / config["artifact_root"]
    if args.stage == "preflight":
        from dataguard.data.load_cifar10 import load_cifar10
        train, test = load_cifar10(True), load_cifar10(False)
        if len(train) != 50_000 or len(test) != 10_000:
            raise ValueError("CIFAR-10 local coverage is incomplete")
        free_gb = shutil.disk_usage(ROOT).free / 1e9
        if free_gb < 15:
            raise ValueError("Less than 15 GB free for final artifacts")
        print(json.dumps({"train_images": len(train), "official_test_images": len(test),
                          "intended_audit": args.smoke_per_class * 10 if args.smoke_per_class else 40_000,
                          "estimated_processed_png_gb": 0.15 if args.smoke_per_class else 1.2,
                          "estimated_embeddings_gb": .08,
                          "free_disk_gb": round(free_gb, 1), "cuda": torch.cuda.is_available(),
                          "config_hash": config_hash(config),
                          "warning": "CPU feature extraction and paired training may take many hours"}, indent=2))
        return
    if args.stage == "prepare":
        print(json.dumps(prepare_final_synthetic(config, smoke_per_class=args.smoke_per_class), indent=2))
        return
    protocol_path = run / "manifests/final_protocol.json"
    if not protocol_path.is_file():
        raise ValueError("Prepare the final run first")
    protocol = json.loads(protocol_path.read_text())
    if protocol["config_hash"] != config_hash(config):
        raise ValueError("Final run configuration differs from preparation")
    if file_hash(run / "manifests/samples.parquet") != protocol["samples_hash"]:
        raise ValueError("Observable sample manifest changed")
    if args.stage == "detect":
        if (run / "scores/scores.parquet").exists():
            raise FileExistsError("Detector output exists; it was not overwritten")
        torch.hub.set_dir(str(ROOT / "data/raw/torch_hub"))
        detect(run, config)
        print(json.dumps({"stage": "detect", "rows": len(pd.read_parquet(run / "scores/scores.parquet"))}, indent=2))
        return
    if args.stage == "metrics":
        from dataguard.evaluation.final_detector_metrics import evaluate_final_synthetic
        output = run / "metrics/final_detector.json"
        if output.exists():
            raise FileExistsError("Final detector metrics already exist")
        truth = ROOT / "data/evaluator_only/endsem" / f"{args.run_name}_truth.parquet"
        result = evaluate_final_synthetic(run, truth)
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({"stage": "metrics", "audit_count": result["audit_count"],
                          "report": str(output)}, indent=2))
        return
    if not (run / "scores/scores.parquet").is_file():
        raise ValueError("Run detection before versioning")
    result = export_version(pd.read_parquet(run / "manifests/samples.parquet"),
                            pd.read_parquet(run / "scores/scores.parquet"), run, config)
    print(json.dumps({"stage": "version", "selected": len(result["selected_sample_ids"]),
                      "excluded": len(result["excluded_sample_ids"])}, indent=2))


if __name__ == "__main__":
    main()
