import pandas as pd
from dataguard.contracts.validators import validate_samples

def infer_exact_duplicate_groups(samples: pd.DataFrame) -> pd.DataFrame:
    validate_samples(samples)
    rows = []
    for content, group in samples.groupby("content_hash", sort=True):
        representative = min(group.sample_id)
        conflict = group.observed_label.nunique() > 1
        for sid in group.sample_id:
            rows.append({"sample_id": sid, "duplicate_group_id": content, "representative_id": representative, "group_size": len(group), "duplicate_conflict": bool(conflict), "duplicate_evidence": float(len(group) > 1)})
    return pd.DataFrame(rows)
