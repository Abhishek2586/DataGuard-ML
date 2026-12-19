"""Deterministic End-Sem benchmark split and duplicate-family fold assignment.

These functions prepare indices only. They do not download data or alter the
small frozen Mid-Sem subset and its measured model results.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def final_cifar10_splits(labels, seed: int = 2026) -> dict[str, np.ndarray]:
    """Partition all 50k official training images into 40k/5k/5k.

The official 10k test set is deliberately outside this function. Each split
    keeps the 10 CIFAR classes balanced by the clean training labels.
    """
    labels = np.asarray(labels)
    if labels.shape != (50_000,) or not np.isin(labels, np.arange(10)).all():
        raise ValueError("Expected all 50,000 canonical CIFAR-10 training labels")
    if not np.array_equal(np.bincount(labels.astype(int), minlength=10), np.full(10, 5_000)):
        raise ValueError("Expected 5,000 training images per class")
    rng = np.random.default_rng(seed)
    parts = {"audit_train": [], "detector_development": [], "model_validation": []}
    for cls in range(10):
        indices = rng.permutation(np.flatnonzero(labels == cls))
        parts["audit_train"].extend(indices[:4_000])
        parts["detector_development"].extend(indices[4_000:4_500])
        parts["model_validation"].extend(indices[4_500:])
    return {name: np.sort(np.asarray(indices, dtype=np.int64)) for name, indices in parts.items()}


def duplicate_safe_oof_folds(labels, duplicate_group_ids, *, folds: int = 5,
                             seed: int = 2026) -> np.ndarray:
    """Assign each source row a fold while keeping exact families together."""
    labels = np.asarray(labels)
    groups = np.asarray(duplicate_group_ids)
    if labels.ndim != 1 or groups.shape != labels.shape or len(labels) < folds or folds < 2:
        raise ValueError("Invalid labels, groups or fold count")
    if any(group is None or (isinstance(group, (float, np.floating)) and np.isnan(group)) for group in groups) or len(set(groups)) < folds:
        raise ValueError("Every row needs a group and at least one group per fold")
    output = np.full(len(labels), -1, dtype=np.int64)
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold, (_, validation) in enumerate(splitter.split(np.zeros(len(labels)), labels, groups)):
        output[validation] = fold
    if (output < 0).any():
        raise RuntimeError("Incomplete fold assignment")
    for group in set(groups):
        if len(set(output[groups == group])) != 1:
            raise RuntimeError("A duplicate family crossed OOF folds")
    return output
