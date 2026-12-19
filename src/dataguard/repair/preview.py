import pandas as pd
from dataguard.contracts.validators import join_artifact

def preview_version(samples: pd.DataFrame, decisions: pd.DataFrame, cap: float = 0.1) -> pd.DataFrame:
    table = join_artifact(samples, decisions[["sample_id", "action"]])
    table["excluded"] = table.action.isin(["DEDUPLICATE", "QUARANTINE"])
    result = table.groupby("observed_label").agg(original=("sample_id", "size"), excluded=("excluded", "sum")).reset_index()
    result["retained"] = result.original - result.excluded
    result["excluded_fraction"] = result.excluded / result.original
    result["warning"] = result.excluded_fraction > cap
    return result
