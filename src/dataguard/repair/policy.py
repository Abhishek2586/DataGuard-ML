import pandas as pd
from dataguard.contracts.validators import join_artifact

def score_and_route(evidence: pd.DataFrame, scores: pd.DataFrame, threshold: float) -> pd.DataFrame:
    joined = join_artifact(evidence, scores)
    actions = []
    for row in joined.itertuples():
        if row.decode_failure:
            action = "QUARANTINE"
        elif row.duplicate_conflict:
            action = "REVIEW"
        elif row.group_size > 1 and row.sample_id != row.representative_id:
            action = "DEDUPLICATE"
        elif row.priority_score >= threshold or row.label_issue_flag or row.anomaly_severity >= 0.8 or row.quality_severity >= 0.8:
            action = "REVIEW"
        else:
            action = "KEEP"
        actions.append(action)
    result = scores.copy()
    action_by_id = dict(zip(joined.sample_id, actions))
    result["suggested_action"] = result.sample_id.map(action_by_id)
    return result
