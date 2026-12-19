import numpy as np
import pandas as pd
from cleanlab.rank import get_label_quality_scores
from cleanlab.filter import find_label_issues
from dataguard.contracts.validators import validate_probabilities, validate_visible

def detect_label_issues(oof: pd.DataFrame) -> pd.DataFrame:
    validate_visible(oof)
    probs = oof[[f"p_class_{i}" for i in range(10)]].to_numpy()
    validate_probabilities(probs)
    labels = oof.observed_label.to_numpy()
    quality = get_label_quality_scores(labels=labels, pred_probs=probs, method="self_confidence")
    flags = find_label_issues(labels=labels, pred_probs=probs, n_jobs=1)
    return pd.DataFrame({"sample_id": oof.sample_id, "label_quality": quality, "label_inconsistency": 1 - quality, "label_issue_flag": flags, "top_probable_label": probs.argmax(axis=1), "model_disagreement": probs.argmax(axis=1) != labels})
