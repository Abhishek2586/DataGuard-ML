import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

def classification_metrics(labels, predicted) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predicted, labels=range(10), average="macro", zero_division=0)
    _, per_class, _, _ = precision_recall_fscore_support(labels, predicted, labels=range(10), average=None, zero_division=0)
    return {"accuracy": float(accuracy_score(labels, predicted)), "macro_precision": float(precision), "macro_recall": float(recall), "macro_f1": float(f1), "per_class_recall": per_class.tolist(), "confusion_matrix": confusion_matrix(labels, predicted, labels=range(10)).tolist(), "evaluation_size": len(labels)}

def evaluate_detector(samples, evidence, scores, root, config) -> dict:
    """Only evaluation code reads the hidden answer file."""
    import pandas as pd
    from dataguard.utils.config import ROOT
    from sklearn.metrics import precision_score, recall_score, average_precision_score
    truth = pd.read_parquet(ROOT / "data/evaluator_only" / f"{config['run_name']}_truth.parquet")
    table = truth.merge(evidence, on="sample_id", validate="one_to_one").merge(scores[["sample_id", "priority_score"]], on="sample_id", validate="one_to_one")
    result = {}
    for family, flag, strength in [("label_flip", "label_issue_flag", "label_inconsistency"), ("exact_duplicate", "duplicate_evidence", "duplicate_evidence"), ("degradation", "quality_severity", "quality_severity")]:
        actual = table.issue_types.map(lambda items: family in items).to_numpy()
        predicted = table[flag].to_numpy() >= (0.8 if family == "degradation" else 0.5)
        result[family] = {"precision": float(precision_score(actual, predicted, zero_division=0)), "recall": float(recall_score(actual, predicted, zero_division=0)), "average_precision": float(average_precision_score(actual, table[strength])) if actual.any() else None, "injected_occurrences": int(actual.sum()), "flagged_occurrences": int(predicted.sum())}
    # Both members of a duplicate group are rightly flagged; the injection truth marks
    # appended occurrences only. Report group recovery separately to avoid penalizing originals.
    duplicate_truth = table.issue_types.map(lambda items: "exact_duplicate" in items)
    result["duplicate_group_recovery"] = float((table.loc[duplicate_truth, "group_size"] > 1).mean()) if duplicate_truth.any() else None
    result["duplicate_precision_caveat"] = "Injection truth marks appended occurrences; detection flags both original and copied occurrences."
    result["priority_top_100_issue_fraction"] = float(table.nlargest(min(100, len(table)), "priority_score").issue_types.map(lambda x: len(x) > 0).mean())
    return result
