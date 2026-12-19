import json
from datetime import datetime, timezone
import pandas as pd
from dataguard.contracts.schemas import ACTIONS
from dataguard.contracts.validators import validate_samples, join_artifact
from dataguard.utils.hashing import config_hash
from .preview import preview_version

def export_version(samples: pd.DataFrame, scores: pd.DataFrame, root, config: dict, version_id: str = "v1", overrides: dict | None = None) -> dict:
    """Export selections and decisions; preserve original pixels and observed labels."""
    validate_samples(samples)
    if not version_id.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Unsafe version ID")
    path = root / "versions" / version_id
    if path.exists():
        raise FileExistsError(f"Version {version_id} is immutable; choose a new ID")
    decisions = scores[["sample_id", "suggested_action", "priority_score"]].rename(columns={"suggested_action": "action"}).copy()
    decisions["reason"] = "heuristic_policy_v1"
    if overrides:
        if set(overrides) - set(samples.sample_id):
            raise ValueError("Review contains unknown IDs")
        for sid, event in overrides.items():
            if event["action"] not in ACTIONS or not event["reason"].strip():
                raise ValueError("Every review requires a valid action and reason")
            decisions.loc[decisions.sample_id == sid, ["action", "reason"]] = [event["action"], event["reason"]]
    joined = join_artifact(samples, decisions)
    # Dedupe is permitted only with an identical retained occurrence and matching label.
    for row in joined[joined.action == "DEDUPLICATE"].itertuples():
        candidates = joined[(joined.content_hash == row.content_hash) & (joined.observed_label == row.observed_label) & ~joined.action.isin(["DEDUPLICATE", "QUARANTINE"])]
        if candidates.empty or joined[joined.content_hash == row.content_hash].observed_label.nunique() > 1:
            raise ValueError("Unsafe deduplication: no matching retained representative or conflicting labels")
    preview = preview_version(samples, decisions, config["review"]["max_auto_exclusion_fraction_per_class"])
    if preview.warning.any():
        # Automatic exclusions exceeding the class cap are deferred for review.
        if overrides:
            raise ValueError("Class retention guard blocks this export; revise exclusions")
        unsafe_classes = preview.loc[preview.warning, "observed_label"]
        deferred_ids = samples.loc[samples.observed_label.isin(unsafe_classes), "sample_id"]
        mask = decisions.sample_id.isin(deferred_ids) & decisions.action.isin(["DEDUPLICATE", "QUARANTINE"])
        decisions.loc[mask, "action"] = "REVIEW"
        decisions.loc[mask, "reason"] = "CLASS_RETENTION_GUARD"
        joined = join_artifact(samples, decisions)
        preview = preview_version(samples, decisions, config["review"]["max_auto_exclusion_fraction_per_class"])
    excluded = joined.action.isin(["DEDUPLICATE", "QUARANTINE"])
    selected = joined.loc[~excluded, samples.columns].copy()
    removed = joined.loc[excluded, samples.columns].copy()
    identity = config_hash({"selected": sorted(selected.sample_id), "decisions": decisions.sort_values("sample_id").to_dict("records"), "config": config})
    manifest = {"version_id": version_id, "parent_version_id": "observed_v0", "created_at": datetime.now(timezone.utc).isoformat(), "source_run_id": config["run_name"], "selected_sample_ids": selected.sample_id.tolist(), "label_overrides": {}, "excluded_sample_ids": removed.sample_id.tolist(), "decision_summary": decisions.action.value_counts().to_dict(), "config_hash": config_hash(config), "input_hash": identity, "selected_ids_ref": "selected_samples.parquet", "exclusion_policy": "REVIEW samples retained; only validated duplicates and quarantine excluded"}
    path.mkdir(parents=True)
    selected.to_parquet(path / "selected_samples.parquet", index=False)
    removed.to_parquet(path / "excluded_samples.parquet", index=False)
    pd.DataFrame({"sample_id": pd.Series(dtype=str), "new_label": pd.Series(dtype=int)}).to_parquet(path / "label_overlay.parquet", index=False)
    decisions.to_parquet(path / "decision_manifest.parquet", index=False)
    preview.to_parquet(path / "class_retention.parquet", index=False)
    (path / "dataset_version.json").write_text(json.dumps(manifest, indent=2))
    return manifest
