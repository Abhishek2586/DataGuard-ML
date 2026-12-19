def trust_score(scores) -> float:
    return float(100 - scores.priority_score.mean())
