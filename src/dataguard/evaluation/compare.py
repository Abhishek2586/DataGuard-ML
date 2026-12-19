import json
import pandas as pd
from dataguard.contracts.validators import validate_visible, validate_probabilities
from .metrics import classification_metrics

def validate_artifacts(root) -> dict:
    samples = pd.read_parquet(root / "manifests/samples.parquet")
    for folder in ["manifests", "embeddings", "evidence", "scores"]:
        for file in (root / folder).glob("*.parquet"):
            table = pd.read_parquet(file)
            validate_visible(table)
    oof = pd.read_parquet(root / "evidence/oof_predictions.parquet")
    validate_probabilities(oof[[f"p_class_{i}" for i in range(10)]].to_numpy())
    evidence = pd.read_parquet(root / "evidence/evidence.parquet")
    if set(samples.sample_id) != set(evidence.sample_id):
        raise ValueError("Evidence membership mismatch")
    if evidence.groupby("duplicate_group_id").sample_id.apply(lambda ids: oof.set_index("sample_id").loc[ids, "fold_id"].nunique()).max() > 1:
        raise ValueError("OOF duplicate-family leakage")
    subset = pd.read_parquet(root / "manifests/subset_manifest.parquet")
    validation = pd.read_parquet(root / "manifests/validation_manifest.parquet")
    if set(samples.source_index) & set(validation.source_index):
        raise ValueError("Validation leaks into audit/training data")
    if set(subset.source_index) & set(validation.source_index):
        raise ValueError("Reference training/validation overlap")
    selected = pd.read_parquet(root / "versions/v1/selected_samples.parquet")
    excluded = pd.read_parquet(root / "versions/v1/excluded_samples.parquet")
    if set(selected.sample_id) & set(excluded.sample_id) or set(selected.sample_id) | set(excluded.sample_id) != set(samples.sample_id):
        raise ValueError("Version reconciliation failure")
    results = json.loads((root / "metrics/comparison.json").read_text())
    if len({item["split_hash"] for item in results}) != 1:
        raise ValueError("Comparison uses different evaluation splits")
    for item in results:
        predictions = pd.read_parquet(root / f"predictions/{item['condition']}_seed{item['seed']}.parquet")
        recomputed = classification_metrics(predictions.evaluation_label, predictions.predicted_label)
        for key in ["accuracy", "macro_precision", "macro_recall", "macro_f1", "per_class_recall", "confusion_matrix"]:
            if recomputed[key] != item[key]:
                raise ValueError(f"Saved metrics disagree with predictions: {key}")
    report = {"status": "passed", "visible_contracts": True, "oof_probabilities": True, "duplicate_folds": True, "validation_isolation": True, "version_reconciliation": True, "metrics_recomputed": True, "samples": len(samples)}
    (root / "metrics/validation_report.json").write_text(json.dumps(report, indent=2))
    return report
