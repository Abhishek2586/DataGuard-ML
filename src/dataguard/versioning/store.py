"""Append-only review events and immutable dataset-version snapshots.

The Mid-Sem ``versions/v1`` folder is only ever read. End-Sem snapshots live in
``endsem_versions`` and reproduce membership/effective labels from an original
sample table plus overlays. No source image or observed label is modified.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from dataguard.contracts.validators import validate_visible
from dataguard.utils.hashing import config_hash, file_hash

_VERSION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
_ACTIONS = {"KEEP", "RELABEL", "DEDUPLICATE", "QUARANTINE", "DEFER", "RESTORE"}
_EXCLUDED = {"DEDUPLICATE", "QUARANTINE"}


def _validate_source(samples: pd.DataFrame) -> None:
    """Accept the common observable contract without imposing CIFAR class IDs."""
    validate_visible(samples)
    required = {"sample_id", "observed_label", "content_hash"}
    if required - set(samples):
        raise ValueError("Versioning needs observable IDs, labels and content hashes")
    labels = pd.to_numeric(samples.observed_label, errors="coerce")
    if labels.isna().any() or (labels < 0).any() or (labels % 1 != 0).any():
        raise ValueError("Observed labels must be nonnegative integer class IDs")
    if samples.content_hash.isna().any():
        raise ValueError("Content hashes must be present")


def _version_path(run_root: Path, version_id: str) -> Path:
    if not _VERSION_ID.fullmatch(version_id):
        raise ValueError("Unsafe version ID")
    return Path(run_root) / "endsem_versions" / version_id


def _source_state(samples: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"sample_id": samples.sample_id.astype(str),
                         "effective_label": samples.observed_label.astype(int),
                         "selected": True, "status": "KEEP"})


def load_effective_state(samples: pd.DataFrame, run_root: Path, version_id: str = "observed_v0") -> pd.DataFrame:
    """Reconstruct an existing snapshot or the untouched observable source state."""
    _validate_source(samples)
    if version_id == "observed_v0":
        return _source_state(samples).reset_index(drop=True)
    if version_id == "midsem_v1":
        parent = Path(run_root) / "versions" / "v1"
        manifest = json.loads((parent / "dataset_version.json").read_text())
        overlay = pd.read_parquet(parent / "label_overlay.parquet")
        state = _source_state(samples)
        state["selected"] = state.sample_id.isin(manifest["selected_sample_ids"])
        state["status"] = state.selected.map({True: "KEEP", False: "DEDUPLICATE"})
        if not overlay.empty:
            state.loc[state.sample_id.isin(overlay.sample_id), "effective_label"] = state.sample_id.map(overlay.set_index("sample_id").new_label).fillna(state.effective_label).astype(int)
        return state
    path = _version_path(run_root, version_id)
    manifest = json.loads((path / "dataset_version.json").read_text())
    if config_hash(samples.sort_values("sample_id").to_dict("records")) != manifest["input_hash"]:
        raise ValueError("Version source hash mismatch")
    state_path = path / manifest["state_ref"]
    if file_hash(state_path) != manifest["state_hash"]:
        raise ValueError("Saved version state hash mismatch")
    state = pd.read_parquet(state_path)
    if state.sample_id.duplicated().any() or set(state.sample_id) != set(samples.sample_id):
        raise ValueError("Version membership disagrees with observable source")
    return state.set_index("sample_id").loc[samples.sample_id].reset_index()


def _check_decisions(samples: pd.DataFrame, state: pd.DataFrame, decisions: list[dict],
                     max_exclusion_fraction: float, min_retained_per_class: int) -> tuple[pd.DataFrame, list[dict], pd.DataFrame]:
    if not 0 <= max_exclusion_fraction <= 1 or min_retained_per_class < 0:
        raise ValueError("Invalid class-retention limits")
    source = samples.set_index("sample_id")
    updated = state.set_index("sample_id").copy()
    events = []
    seen = set()
    for decision in decisions:
        sid = decision.get("sample_id")
        action = decision.get("action")
        if sid not in updated.index or sid in seen or action not in _ACTIONS:
            raise ValueError("Unknown, repeated or invalid review decision")
        seen.add(sid)
        actor = str(decision.get("actor", "")).strip()
        reason = str(decision.get("reason", "")).strip()
        if not actor or not reason:
            raise ValueError("Every review event needs an actor and reason")
        old = updated.loc[sid].copy()
        if action == "RELABEL":
            label = decision.get("new_label")
            if not isinstance(label, int) or isinstance(label, bool) or label not in set(source.observed_label):
                raise ValueError("RELABEL needs a canonical integer class")
            if label == int(old.effective_label):
                raise ValueError("RELABEL must change the effective label")
            updated.at[sid, "effective_label"] = label
            updated.at[sid, "selected"] = True
        elif action == "RESTORE":
            updated.at[sid, "effective_label"] = int(source.loc[sid, "observed_label"])
            updated.at[sid, "selected"] = True
        elif action in _EXCLUDED:
            updated.at[sid, "selected"] = False
        else:
            updated.at[sid, "selected"] = True
        updated.at[sid, "status"] = action
        events.append({"sample_id": sid, "action": action, "old_label": int(old.effective_label),
                       "new_label": int(updated.at[sid, "effective_label"]),
                       "old_status": str(old.status), "new_status": action,
                       "old_selected": bool(old.selected), "new_selected": bool(updated.at[sid, "selected"]),
                       "actor": actor, "reason": reason})
    # A copy can only be excluded when a same-label exact representative remains.
    for event in events:
        if event["action"] != "DEDUPLICATE":
            continue
        sid = event["sample_id"]
        siblings = source.index[source.content_hash == source.loc[sid, "content_hash"]]
        labels = updated.loc[siblings, "effective_label"]
        if labels.nunique() != 1 or not updated.loc[siblings.difference([sid]), "selected"].any():
            raise ValueError("Unsafe deduplication: no matching retained representative or label conflict")
    preview = source[["observed_label"]].join(updated[["selected", "effective_label"]])
    summary = preview.groupby("observed_label", sort=True).agg(source=("selected", "size"),
                      retained=("selected", "sum")).reset_index()
    summary["excluded"] = summary.source - summary.retained
    summary["excluded_fraction"] = summary.excluded / summary.source
    summary["relabel_out"] = [int(((preview.observed_label == cls) & (preview.effective_label != cls) & preview.selected).sum()) for cls in summary.observed_label]
    summary["relabel_in"] = [int(((preview.observed_label != cls) & (preview.effective_label == cls) & preview.selected).sum()) for cls in summary.observed_label]
    summary["effective_retained"] = summary.retained - summary.relabel_out + summary.relabel_in
    summary["warning"] = (summary.excluded_fraction > max_exclusion_fraction) | (summary.effective_retained < min_retained_per_class)
    return updated.reset_index(), events, summary


def preview_version(samples: pd.DataFrame, run_root: Path, parent_id: str,
                    decisions: list[dict], max_exclusion_fraction: float = .1,
                    min_retained_per_class: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute the proposed state and class impact without writing anything."""
    _validate_source(samples)
    state = load_effective_state(samples, run_root, parent_id)
    proposed, _, summary = _check_decisions(samples, state, decisions,
                                              max_exclusion_fraction, min_retained_per_class)
    return proposed, summary


def _persist(samples: pd.DataFrame, run_root: Path, version_id: str, parent_id: str,
             state: pd.DataFrame, events: list[dict], preview: pd.DataFrame,
             config: dict | None, rollback_of: str | None = None) -> dict:
    target = _version_path(run_root, version_id)
    if target.exists() or version_id in {"observed_v0", "midsem_v1"}:
        raise FileExistsError("Choose a new immutable version ID")
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = target.parent / f".{version_id}-{uuid.uuid4().hex}.tmp"
    stage.mkdir()
    try:
        timestamp = datetime.now(timezone.utc).isoformat()
        for i, event in enumerate(events):
            event.update(event_id=hashlib.sha256(f"{version_id}:{i}:{event['sample_id']}".encode()).hexdigest()[:24],
                         version_id=version_id, parent_event_id=None, timestamp=timestamp,
                         evidence_run_id=(config or {}).get("run_name"))
        state.to_parquet(stage / "effective_state.parquet", index=False)
        preview.to_parquet(stage / "class_retention.parquet", index=False)
        pd.DataFrame({"sample_id": state.sample_id[state.selected].to_list(),
                      "effective_label": state.effective_label[state.selected].to_list()}).to_parquet(stage / "selected_samples.parquet", index=False)
        (stage / "review_events.jsonl").write_text("".join(json.dumps(event, sort_keys=True) + "\n" for event in events), encoding="utf-8")
        manifest = {"version_id": version_id, "parent_id": parent_id, "created_at": timestamp,
                    "source_run_id": (config or {}).get("run_name"), "state_ref": "effective_state.parquet",
                    "state_hash": file_hash(stage / "effective_state.parquet"),
                    "events_ref": "review_events.jsonl", "events_hash": file_hash(stage / "review_events.jsonl"),
                    "selected_ref": "selected_samples.parquet", "selected_count": int(state.selected.sum()),
                    "excluded_count": int((~state.selected).sum()), "event_count": len(events),
                    "input_hash": config_hash(samples.sort_values("sample_id").to_dict("records")),
                    "config_hash": config_hash(config or {}), "rollback_of": rollback_of}
        (stage / "dataset_version.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        stage.rename(target)
        return manifest
    finally:
        if stage.exists():
            for child in stage.iterdir():
                child.unlink()
            stage.rmdir()


def commit_version(samples: pd.DataFrame, run_root: Path, version_id: str, parent_id: str,
                   decisions: list[dict], *, max_exclusion_fraction: float = .1,
                   min_retained_per_class: int = 1, config: dict | None = None) -> dict:
    """Commit an immutable overlay; reject unsafe exclusions before writing."""
    _validate_source(samples)
    parent = load_effective_state(samples, run_root, parent_id)
    state, events, preview = _check_decisions(samples, parent, decisions,
                                               max_exclusion_fraction, min_retained_per_class)
    if preview.warning.any():
        raise ValueError("Class-retention safeguard blocks the proposed version")
    return _persist(samples, run_root, version_id, parent_id, state, events, preview, config)


def rollback_version(samples: pd.DataFrame, run_root: Path, version_id: str, parent_id: str,
                     restore_id: str, *, actor: str, reason: str,
                     config: dict | None = None) -> dict:
    """Create a new version equal to a prior state; retain all older versions."""
    if not actor.strip() or not reason.strip():
        raise ValueError("Rollback requires actor and reason")
    current = load_effective_state(samples, run_root, parent_id).set_index("sample_id")
    target = load_effective_state(samples, run_root, restore_id).set_index("sample_id")
    events = []
    for sid in samples.sample_id:
        old, new = current.loc[sid], target.loc[sid]
        if (int(old.effective_label), bool(old.selected), str(old.status)) == (int(new.effective_label), bool(new.selected), str(new.status)):
            continue
        events.append({"sample_id": sid, "action": "ROLLBACK", "old_label": int(old.effective_label),
                       "new_label": int(new.effective_label), "old_status": str(old.status),
                       "new_status": str(new.status), "old_selected": bool(old.selected),
                       "new_selected": bool(new.selected), "actor": actor.strip(), "reason": reason.strip()})
    target = target.loc[samples.sample_id].reset_index()
    original = samples.set_index("sample_id")
    report = original[["observed_label"]].join(target.set_index("sample_id")[["selected", "effective_label"]])
    preview = report.groupby("observed_label").agg(source=("selected", "size"), retained=("selected", "sum")).reset_index()
    preview["excluded"] = preview.source - preview.retained
    preview["excluded_fraction"] = preview.excluded / preview.source
    preview["relabel_out"] = [int(((report.observed_label == cls) & (report.effective_label != cls) & report.selected).sum()) for cls in preview.observed_label]
    preview["relabel_in"] = [int(((report.observed_label != cls) & (report.effective_label == cls) & report.selected).sum()) for cls in preview.observed_label]
    preview["effective_retained"] = preview.retained - preview.relabel_out + preview.relabel_in
    preview["warning"] = False
    return _persist(samples, run_root, version_id, parent_id, target, events, preview,
                    config, rollback_of=restore_id)


def list_version_history(run_root: Path) -> list[dict]:
    """Return ordered metadata records for all saved End-Sem versions under run_root."""
    directory = Path(run_root) / "endsem_versions"
    if not directory.is_dir():
        return []
    records = []
    for manifest_path in sorted(directory.glob("*/dataset_version.json")):
        records.append(json.loads(manifest_path.read_text(encoding="utf-8")))
    records.sort(key=lambda item: item.get("created_at", ""))
    return records


def compare_versions(
    samples: pd.DataFrame,
    run_root: Path,
    before_version_id: str = "observed_v0",
    after_version_id: str = "observed_v0",
) -> dict:
    """Compute non-destructive before-and-after comparison and per-sample diff between two versions."""
    _validate_source(samples)
    before = load_effective_state(samples, run_root, before_version_id).set_index("sample_id")
    after = load_effective_state(samples, run_root, after_version_id).set_index("sample_id")

    joined = before.join(after, lsuffix="_before", rsuffix="_after")
    changed_mask = (
        (joined["selected_before"] != joined["selected_after"])
        | (joined["effective_label_before"] != joined["effective_label_after"])
        | (joined["status_before"] != joined["status_after"])
    )
    changed_rows = joined.loc[changed_mask].reset_index()

    all_classes = sorted(int(c) for c in samples["observed_label"].unique())
    class_rows = []
    for cls in all_classes:
        b_cnt = int(((before["effective_label"] == cls) & before["selected"]).sum())
        a_cnt = int(((after["effective_label"] == cls) & after["selected"]).sum())
        class_rows.append(
            {
                "class_id": cls,
                "before_count": b_cnt,
                "after_count": a_cnt,
                "delta": a_cnt - b_cnt,
            }
        )

    return {
        "before_version_id": before_version_id,
        "after_version_id": after_version_id,
        "before_selected_count": int(before["selected"].sum()),
        "after_selected_count": int(after["selected"].sum()),
        "before_excluded_count": int((~before["selected"]).sum()),
        "after_excluded_count": int((~after["selected"]).sum()),
        "relabeled_count": int((before["effective_label"] != after["effective_label"]).sum()),
        "total_changed_samples": int(changed_mask.sum()),
        "class_comparison": pd.DataFrame(class_rows),
        "sample_diffs": changed_rows,
    }
