import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

def compute_anomaly_evidence(embeddings, ids, root, seed: int) -> pd.DataFrame:
    pca = PCA(n_components=min(64, len(ids) - 1, embeddings.shape[1]), random_state=seed)
    reduced = pca.fit_transform(embeddings)
    model = IsolationForest(n_estimators=150, contamination="auto", random_state=seed, n_jobs=1).fit(reduced)
    raw = -model.score_samples(reduced)
    severity = (raw - raw.min()) / max(float(np.ptp(raw)), 1e-12)
    joblib.dump({"pca": pca, "model": model, "minimum": float(raw.min()), "range": float(np.ptp(raw))}, root / "models/anomaly.joblib")
    return pd.DataFrame({"sample_id": ids, "anomaly_raw": raw, "anomaly_severity": severity})
