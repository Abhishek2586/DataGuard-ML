"""Export the observable top-100 queue for independent human review."""

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataguard.review.queue import build_review_queue


def main():
    run = ROOT / "artifacts/endsem/final/mixed_issues_v1"
    output = ROOT / "review_assets/endsem/top100_human_review_queue.csv"
    if output.exists():
        raise FileExistsError(output)
    samples = pd.read_parquet(run / "manifests/samples.parquet")
    scores = pd.read_parquet(run / "scores/scores.parquet")
    groups = pd.read_parquet(run / "evidence/duplicate_groups.parquet")
    evidence = pd.read_parquet(run / "evidence/evidence.parquet")
    candidates = samples[["sample_id", "observed_label", "relative_path_or_source_ref"]].merge(
        scores[["sample_id", "priority_score"]], on="sample_id", validate="one_to_one").merge(
        groups[["sample_id", "duplicate_group_id", "group_size"]], on="sample_id", validate="one_to_one")
    queue, _ = build_review_queue(candidates, 100)
    visible = queue.merge(evidence[["sample_id", "explanation_codes", "top_probable_label", "label_quality",
                                    "anomaly_severity", "quality_severity"]], on="sample_id", validate="one_to_one")
    visible["explanation_codes"] = visible.explanation_codes.map(lambda values: "; ".join(values))
    visible["human_decision"] = ""
    visible["new_label_if_relabel"] = ""
    visible["reviewer_name"] = ""
    visible["reason"] = ""
    forbidden = {"reference_label", "issue_types", "is_label_issue"}
    if forbidden & set(visible):
        raise ValueError("Evaluator truth must not appear in human-review handoff")
    output.parent.mkdir(parents=True, exist_ok=True)
    visible.to_csv(output, index=False)
    print(f"Saved {len(visible)} observable review candidates to {output}")


if __name__ == "__main__":
    main()
