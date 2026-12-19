import numpy as np
import pandas as pd
from .schemas import SAMPLE_COLUMNS, FORBIDDEN

def validate_visible(frame: pd.DataFrame) -> None:
    leaked = FORBIDDEN.intersection(frame.columns)
    if leaked:
        raise ValueError(f"Evaluator-only columns leaked: {sorted(leaked)}")
    if "sample_id" not in frame or frame.sample_id.isna().any() or frame.sample_id.duplicated().any():
        raise ValueError("sample_id must be unique and non-null")

def validate_samples(frame: pd.DataFrame) -> None:
    validate_visible(frame)
    if set(SAMPLE_COLUMNS) - set(frame.columns):
        raise ValueError("Incomplete observable sample contract")
    if not frame.observed_label.isin(range(10)).all():
        raise ValueError("Labels must use canonical CIFAR-10 class order")
    if not frame.split.isin(["train", "validation", "test"]).all():
        raise ValueError("Unknown split")

def validate_probabilities(probs: np.ndarray) -> None:
    if probs.ndim != 2 or probs.shape[1] != 10 or not np.isfinite(probs).all():
        raise ValueError("Expected finite N x 10 class probabilities")
    if (probs < 0).any() or not np.allclose(probs.sum(axis=1), 1, atol=1e-6):
        raise ValueError("Probabilities must be nonnegative and sum to one")

def join_artifact(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    validate_visible(left)
    validate_visible(right)
    if set(left.sample_id) != set(right.sample_id):
        raise ValueError("Artifact sample membership mismatch")
    return left.merge(right, on="sample_id", how="left", validate="one_to_one")
