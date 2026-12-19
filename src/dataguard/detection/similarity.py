import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

def retrieve_neighbors(embeddings: np.ndarray, ids, top_k: int = 10, chunk_size: int = 256) -> pd.DataFrame:
    """Chunked cosine top-k; never materialize the full N x N matrix."""
    unit = normalize(embeddings)
    ids = np.asarray(ids)
    k = min(top_k, len(ids) - 1)
    if k < 1:
        raise ValueError("At least two samples required")
    rows = []
    for start in range(0, len(ids), chunk_size):
        stop = min(start + chunk_size, len(ids))
        sim = unit[start:stop] @ unit.T
        sim[np.arange(stop - start), np.arange(start, stop)] = -np.inf
        for offset, vector in enumerate(sim):
            candidates = np.argpartition(-vector, k - 1)[:k]
            candidates = candidates[np.lexsort((ids[candidates], -vector[candidates]))]
            rows.append({"sample_id": ids[start + offset], "nearest_neighbor_ids": ids[candidates].tolist(), "nearest_neighbor_similarities": np.clip(vector[candidates], -1, 1).tolist()})
    return pd.DataFrame(rows)
