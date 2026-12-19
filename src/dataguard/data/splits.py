import numpy as np
from .build_subset import stratified_indices

def reserve_validation(labels, audit_indices, size: int, seed: int) -> np.ndarray:
    remaining = np.setdiff1d(np.arange(len(labels)), audit_indices)
    positions = stratified_indices(np.asarray(labels)[remaining], size, seed + 1)
    return remaining[positions]
