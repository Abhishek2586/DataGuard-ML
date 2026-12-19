"""Explicit evaluator-assisted simulation; never presented as human review."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from dataguard.review.queue import build_review_queue
from dataguard.versioning.store import commit_version, load_effective_state


def simulate_oracle_review(run: Path, truth_path: Path, *, budget: int = 100,
                           version_id: str = "oracle_assisted_top100") -> dict:
    """Replay reference-assisted relabels; label all events as evaluator simulation."""
    run = Path(run)
    protocol_path = run / "oracle_assisted_review_protocol.json"
    if protocol_path.exists():
        raise FileExistsError("Oracle simulation already exists")
    samples = pd.read_parquet(run / "manifests/samples.parquet")
    scores = pd.read_parquet(run / "scores/scores.parquet")
    groups = pd.read_parquet(run / "evidence/duplicate_groups.parquet")
    truth = pd.read_parquet(truth_path)
    if truth.sample_id.duplicated().any() or set(truth.sample_id) != set(samples.sample_id):
        raise ValueError("Evaluator truth membership mismatch")
    candidates = samples[["sample_id", "observed_label"]].merge(
        scores[["sample_id", "priority_score"]], on="sample_id", validate="one_to_one").merge(
        groups[["sample_id", "duplicate_group_id"]], on="sample_id", validate="one_to_one")
    queue, _ = build_review_queue(candidates, budget)
    answers = truth.set_index("sample_id")
    parent = load_effective_state(samples, run, "midsem_v1").set_index("sample_id")
    decisions = []
    for sid in queue.sample_id:
        row = answers.loc[sid]
        if "label_flip" in row.issue_types and bool(parent.loc[sid, "selected"]):
            decisions.append({"sample_id": sid, "action": "RELABEL",
                              "new_label": int(row.reference_label),
                              "actor": "evaluator_oracle_simulation",
                              "reason": "Oracle-assisted simulation: evaluator reference confirms injected label flip"})
        elif bool(parent.loc[sid, "selected"]):
            decisions.append({"sample_id": sid, "action": "DEFER",
                              "actor": "evaluator_oracle_simulation",
                              "reason": "Oracle-assisted simulation: no reference-confirmed flip; retained for human judgment"})
    manifest = commit_version(samples, run, version_id, "midsem_v1", decisions,
                              config={"run_name": run.name,
                                      "review_mode": "oracle_assisted_evaluator_simulation"})
    report = {"mode": "oracle_assisted_evaluator_simulation_not_human_review",
              "budget": budget, "queue_count": len(queue), "decision_count": len(decisions),
              "relabels": sum(item["action"] == "RELABEL" for item in decisions),
              "deferred": sum(item["action"] == "DEFER" for item in decisions),
              "version_id": version_id, "parent_id": "midsem_v1",
              "truth_used_for_decisions": True,
              "limitation": "Research upper-bound simulation; does not satisfy manual review acceptance"}
    protocol_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
