import pandas as pd

def component_table(evidence: pd.DataFrame) -> pd.DataFrame:
    result = evidence[["sample_id", "label_inconsistency", "anomaly_severity", "duplicate_evidence", "quality_severity"]].rename(columns={"label_inconsistency": "L", "anomaly_severity": "A", "duplicate_evidence": "D", "quality_severity": "Q"})
    for name in "LADQ":
        if not result[name].dropna().between(0, 1).all():
            raise ValueError(f"Component {name} is outside [0,1]")
    return result
