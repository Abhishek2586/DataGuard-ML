import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from dataguard.contracts.validators import validate_samples, validate_probabilities, join_artifact

def generate_oof_predictions(samples, embeddings, duplicate_groups, root, folds: int, seed: int) -> pd.DataFrame:
    validate_samples(samples)
    joined = join_artifact(samples, duplicate_groups)
    groups = joined.duplicate_group_id.to_numpy()
    labels = samples.observed_label.to_numpy()
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    probs = np.zeros((len(samples), 10))
    fold_ids = np.full(len(samples), -1)
    provenance = []
    for fold, (train, held_out) in enumerate(splitter.split(embeddings, labels, groups)):
        if set(groups[train]) & set(groups[held_out]):
            raise ValueError("Duplicate family crosses an OOF fold")
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500, C=0.1, random_state=seed))
        model.fit(embeddings[train], labels[train])
        probs[np.ix_(held_out, model.classes_.astype(int))] = model.predict_proba(embeddings[held_out])
        fold_ids[held_out] = fold
        joblib.dump(model, root / f"models/oof_fold_{fold}.joblib")
        provenance.append({"fold_id": fold, "training_ids": samples.sample_id.iloc[train].tolist(), "held_out_ids": samples.sample_id.iloc[held_out].tolist()})
    validate_probabilities(probs)
    result = pd.DataFrame({"sample_id": samples.sample_id, "fold_id": fold_ids, "observed_label": labels})
    for cls in range(10):
        result[f"p_class_{cls}"] = probs[:, cls]
    (root / "evidence/oof_protocol.json").write_text(json.dumps({"class_order": list(range(10)), "grouping": "Decoded RGB content hash", "folds": provenance}, indent=2))
    return result
