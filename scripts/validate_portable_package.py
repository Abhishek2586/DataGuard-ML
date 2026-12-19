"""Check the runtime inputs shipped in a complete Windows handoff package.

This is read-only and does not train a model or repair a missing artifact.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REQUIRED = (
    "app/Home.py", "requirements.txt", "requirements-lock.txt",
    "configs/midsem.yaml", "Setup.ps1", "Start-DataGuard.ps1",
    "data/raw/CIFAR-10_human.pt",
    "data/raw/torch_hub/checkpoints/resnet18-f37072fd.pth",
    "data/processed/midsem_v1",
    "data/processed/endsem/mixed_issues_v1",
    "data/processed/endsem_cifar10n/final",
    "data/evaluator_only/endsem/mixed_issues_v1_truth.parquet",
    "artifacts/midsem/demo_run/run_manifest.json",
    "artifacts/endsem/final/mixed_issues_v1/manifests/samples.parquet",
    "artifacts/endsem/final/mixed_issues_v1/downstream/metrics/aggregate.json",
    "artifacts/endsem/final/report/final_results.json",
    "artifacts/endsem/review_budget/final/mixed_issues_v1/report.json",
    "artifacts/endsem/ablations/final/mixed_issues_v1/report.json",
)
VARIANTS = ("aggregate", "worst", "random1", "random2", "random3")


def main() -> None:
    missing = [item for item in REQUIRED if not (ROOT / item).exists()]
    batches = ROOT / "data/raw/cifar-10-batches-py"
    missing += [f"data/raw/cifar-10-batches-py/{name}" for name in
                ("data_batch_1", "data_batch_2", "data_batch_3", "data_batch_4", "data_batch_5", "test_batch")
                if not (batches / name).is_file()]
    for variant in VARIANTS:
        for suffix in ("samples.parquet", "scores/scores.parquet", "metrics/cifar10n_detector.json"):
            relative = f"artifacts/endsem/cifar10n/final/{variant}/{suffix}"
            if not (ROOT / relative).is_file():
                missing.append(relative)
    if missing:
        raise SystemExit("Missing package inputs: " + ", ".join(missing[:12]))

    checkpoint = ROOT / "data/raw/torch_hub/checkpoints/resnet18-f37072fd.pth"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if not digest.startswith("f37072fd"):
        raise SystemExit("Bundled ResNet-18 checkpoint failed its published hash prefix")

    final = ROOT / "artifacts/endsem/final/mixed_issues_v1"
    model_count = len(list((final / "downstream/models").glob("*.pt")))
    prediction_count = len(list((final / "downstream/predictions").glob("*.parquet")))
    if model_count < 18 or prediction_count < 18:
        raise SystemExit(f"Final checkpoint/prediction coverage is incomplete: {model_count} models, {prediction_count} predictions")
    budget_models = ROOT / "artifacts/endsem/review_budget/final/mixed_issues_v1/downstream/models"
    if len(list(budget_models.glob("oracle_budget_*_seed42.pt"))) != 5:
        raise SystemExit("Five saved review-budget checkpoints are required")

    manifests = [ROOT / "artifacts/midsem/demo_run/manifests/samples.parquet",
                 final / "manifests/samples.parquet"]
    manifests += [ROOT / f"artifacts/endsem/cifar10n/final/{name}/samples.parquet" for name in VARIANTS]
    references: set[str] = set()
    for manifest in manifests:
        samples = pd.read_parquet(manifest, columns=["relative_path_or_source_ref"])
        references.update(str(value) for value in samples.relative_path_or_source_ref)
    root = ROOT.resolve()
    absent = []
    for reference in references:
        path = (root / reference).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            absent.append(reference)
    if absent:
        raise SystemExit(f"{len(absent)} saved image references are missing or unsafe; first: {absent[0]}")

    summary = {"state": "passed", "final_models": model_count,
               "final_predictions": prediction_count, "review_budget_models": 5,
               "saved_image_references": len(references),
               "pretrained_resnet18": "sha256_prefix_verified"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
