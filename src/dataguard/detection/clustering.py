import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

def cluster_context(embeddings, ids, root, clusters: int, seed: int) -> pd.DataFrame:
    model = MiniBatchKMeans(n_clusters=min(clusters, len(ids)), random_state=seed, n_init=3, batch_size=256).fit(embeddings)
    joblib.dump(model, root / "models/clustering.joblib")
    labels = model.predict(embeddings)
    distance = np.linalg.norm(embeddings - model.cluster_centers_[labels], axis=1)
    return pd.DataFrame({"sample_id": ids, "cluster_id": labels, "distance_to_centroid": distance})
