import numpy as np
import pandas as pd
from dataguard.contracts.validators import validate_visible
from .components import component_table

def compute_priority(evidence: pd.DataFrame, config: dict) -> pd.DataFrame:
    validate_visible(evidence)
    result = component_table(evidence)
    weights = np.asarray([config["scoring"][f"{key}_weight"] for key in ("label", "anomaly", "duplicate", "quality")])
    if (weights < 0).any() or not np.isclose(weights.sum(), 1):
        raise ValueError("Scoring weights must be nonnegative and sum to one")
    values = result[list("LADQ")].to_numpy()
    available = np.isfinite(values)
    denominator = available @ weights
    weighted = np.where(available, values, 0) @ weights
    result["priority_score"] = np.divide(100 * weighted, denominator, out=np.full(len(result), np.nan), where=denominator > 0)
    result["missing_components"] = [[name for name, present in zip("LADQ", row) if not present] for row in available]
    result["score_version"] = "heuristic_v1_available_weight_renormalized"
    return result
