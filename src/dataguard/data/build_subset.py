import numpy as np

def stratified_indices(labels, size: int, seed: int) -> np.ndarray:
    if size % 10 or size <= 0:
        raise ValueError("Subset must be positive and divisible by 10")
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    chosen = []
    for cls in range(10):
        pool = np.flatnonzero(labels == cls)
        chosen.extend(rng.choice(pool, size // 10, replace=False))
    return np.sort(chosen)
