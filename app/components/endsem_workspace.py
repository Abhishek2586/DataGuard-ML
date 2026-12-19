"""Product-facing End-Sem review and custom audit workspace."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from components.dashboard import CSS, DISPLAY_CLASSES, ROOT
from dataguard.data.custom_audit import audit_custom_dataset
from dataguard.data.import_custom import import_custom_dataset
from dataguard.review.queue import build_review_queue
from dataguard.utils.config import load_config
from dataguard.versioning.export import export_selected_zip
from dataguard.versioning.store import (commit_version, load_effective_state,
                                        preview_version, rollback_version)

FROZEN = ROOT / "artifacts/midsem/demo_run"
IMPORTED = ROOT / "data/imported"
ENDSEM = ROOT / "artifacts/endsem"
FINAL = ENDSEM / "final/mixed_issues_v1"
ACTIONS = {"KEEP": "Keep", "RELABEL": "Change label", "DEDUPLICATE": "Leave out an exact copy",
           "QUARANTINE": "Leave out of this version", "DEFER": "Keep for later review",
           "RESTORE": "Restore original label and selection"}


def _datasets() -> list[str]:
    names = ["Saved CIFAR-10 audit"]
    if (FINAL / "scores/scores.parquet").is_file():
        names.append("Final CIFAR-10 benchmark")
    if IMPORTED.exists():
        names += [p.name for p in sorted(IMPORTED.iterdir()) if p.is_dir() and (p / "dataset_manifest.json").is_file()]
    return names


def _context(name: str):
    if name in ("Saved CIFAR-10 audit", "Final CIFAR-10 benchmark"):
        source = FROZEN if name == "Saved CIFAR-10 audit" else FINAL
        samples = pd.read_parquet(source / "manifests/samples.parquet")
        scores = pd.read_parquet(source / "scores/scores.parquet")
        groups = pd.read_parquet(source / "evidence/duplicate_groups.parquet")
        candidates = samples[["sample_id", "observed_label", "relative_path_or_source_ref"]].merge(
            scores[["sample_id", "priority_score"]], on="sample_id", validate="one_to_one").merge(
            groups[["sample_id", "duplicate_group_id", "group_size"]], on="sample_id", validate="one_to_one")
        state_root = ENDSEM / "versions/cifar10_saved" if source == FROZEN else FINAL
        return samples, candidates, ROOT, state_root, True
    dataset = IMPORTED / name
    manifest = json.loads((dataset / "dataset_manifest.json").read_text(encoding="utf-8"))
    samples = pd.read_parquet(dataset / "samples.parquet")
    audit = ENDSEM / "custom" / name
    if not (audit / "audit_manifest.json").exists():
        return samples, None, dataset, ENDSEM / "versions" / name, False
    scores = pd.read_parquet(audit / "scores.parquet")
    evidence = pd.read_parquet(audit / "evidence.parquet")
    candidates = samples[["sample_id", "observed_label", "relative_path_or_source_ref"]].merge(
        scores[["sample_id", "priority_score"]], on="sample_id", validate="one_to_one").merge(
        evidence[["sample_id", "duplicate_group_id", "group_size"]], on="sample_id", validate="one_to_one")
    return samples, candidates, dataset, ENDSEM / "versions" / name, False


def _versions(state_root: Path) -> list[dict]:
    records = []
    directory = state_root / "endsem_versions"
    if directory.exists():
        for path in sorted(directory.iterdir()):
            if path.is_dir() and (path / "dataset_version.json").is_file():
                records.append(json.loads((path / "dataset_version.json").read_text(encoding="utf-8")))
    return records


def _show_image(root: Path, reference: str) -> None:
    path = (root / reference).resolve()
    if not path.is_relative_to(root.resolve()):
        st.error("This image path is outside the selected dataset.")
        return
    try:
        with Image.open(path) as image:
            st.image(image, width=240)
    except OSError:
        st.warning("This image could not be displayed.")


def _import_panel() -> str | None:
    st.subheader("Add an image dataset")
    st.write("Upload a ZIP of images and a CSV with `relative_path` and `observed_label` columns.")
    with st.expander("File format example and validation rules"):
        st.code("relative_path,observed_label\nimages/cat_1.png,cat\nimages/dog_1.png,dog", language="csv")
        st.write("The CSV path must match a file inside the ZIP exactly. Each image appears once in the CSV. Supported image types are PNG, JPG, JPEG, WebP and BMP. The importer checks image readability, class labels and safe paths before adding an immutable copy.")
    with st.form("custom_import"):
        archive = st.file_uploader("Images ZIP", type="zip")
        labels = st.file_uploader("Labels CSV", type="csv")
        dataset_id = st.text_input("Dataset name", help="Letters, digits, underscores and hyphens only.")
        submitted = st.form_submit_button("Validate and add dataset")
    if submitted:
        if archive is None or labels is None or not dataset_id:
            st.error("Choose both files and enter a dataset name.")
        else:
            try:
                with tempfile.TemporaryDirectory(prefix="dataguard-upload-") as folder:
                    upload = Path(folder)
                    zip_path, csv_path = upload / "images.zip", upload / "labels.csv"
                    zip_path.write_bytes(archive.getvalue())
                    csv_path.write_bytes(labels.getvalue())
                    result = import_custom_dataset(zip_path, csv_path, IMPORTED, dataset_id)
                return dataset_id
            except (ValueError, OSError, FileExistsError) as error:
                st.error("The dataset could not be added. Check the ZIP, CSV and dataset name.")
                with st.expander("Technical details"):
                    st.code(str(error))
    st.caption("Custom data has no hidden correct labels. Its audit shows evidence, not benchmark accuracy.")
    return None


def _review_panel(name: str, samples: pd.DataFrame, candidates: pd.DataFrame | None,
                  image_root: Path, state_root: Path, benchmark: bool) -> None:
    if candidates is None:
        st.info("This dataset is validated. Run its available audit checks to inspect copies and image quality.")
        if st.button("Run available audit checks"):
            try:
                report = audit_custom_dataset(image_root, ENDSEM / "custom", load_config())
                st.success(f"Checked {report['sample_count']:,} images. Open this dataset again to review them.")
            except (ValueError, OSError, FileExistsError) as error:
                st.error(str(error))
        return
    st.subheader("Choose a review budget")
    st.caption("The queue covers categories where possible and shows one image per identical-content group. Review priority is a heuristic, not an error probability.")
    choices = [amount for amount in (25, 50, 100, 250, 500) if amount <= len(candidates)] or [len(candidates)]
    budget = st.selectbox("Images to inspect", choices, index=min(2, len(choices) - 1))
    queue, skipped = build_review_queue(candidates, int(budget))
    st.metric("Images in review queue", len(queue))
    st.caption(f"{len(skipped):,} other entries remain in the audit; they have not been deleted.")
    records = _versions(state_root)
    parents = ["observed_v0"]
    if (state_root / "versions/v1/dataset_version.json").is_file():
        parents.append("midsem_v1")
    parents += [r["version_id"] for r in records]
    parent = st.selectbox("Starting dataset version", parents,
                          format_func=lambda x: "Original selection" if x == "observed_v0" else
                          "Automatic selection" if x == "midsem_v1" else
                          "Oracle-assisted simulation (not human review)" if x.startswith("oracle_assisted_") else x)
    parent_state = load_effective_state(samples, state_root, parent)
    st.caption(f"Starting version keeps {int(parent_state.selected.sum()):,} of {len(samples):,} training entries.")
    selected_id = st.selectbox("Image to inspect", queue.sample_id.tolist(),
                               format_func=lambda sid: f"{sid} · priority {queue.set_index('sample_id').loc[sid, 'priority_score']:.1f}")
    row = queue.set_index("sample_id").loc[selected_id]
    left, right = st.columns([1, 2])
    with left:
        _show_image(image_root, row.relative_path_or_source_ref)
        label_map = dict(enumerate(DISPLAY_CLASSES)) if benchmark else json.loads((image_root / "dataset_manifest.json").read_text())["label_map"]
        if not benchmark:
            label_map = {int(value): key for key, value in label_map.items()}
        st.write(f"Current label: **{label_map.get(int(row.observed_label), row.observed_label)}**")
    with right:
        st.write(f"Priority: **{row.priority_score:.1f} / 100**")
        st.write(f"Identical-content entries: **{int(row.group_size)}**")
        if not benchmark:
            st.caption("This custom audit currently uses exact-byte copies and image-quality evidence. Label-model and anomaly evidence are unavailable.")
        key = f"pending_{name}_{parent}"
        pending = st.session_state.setdefault(key, {})
        with st.form("new_persistent_decision"):
            action = st.selectbox("Decision", list(ACTIONS), format_func=lambda x: ACTIONS[x])
            new_label = st.selectbox("New label (used only when changing label)", sorted(set(samples.observed_label)),
                                     format_func=lambda x: str(label_map.get(int(x), x)))
            actor = st.text_input("Your name")
            reason = st.text_input("Reason for this decision")
            if st.form_submit_button("Add to version draft"):
                if not actor.strip() or not reason.strip():
                    st.error("Enter your name and a reason.")
                else:
                    event = {"sample_id": selected_id, "action": action, "actor": actor.strip(), "reason": reason.strip()}
                    if action == "RELABEL":
                        event["new_label"] = int(new_label)
                    pending[selected_id] = event
                    st.success("Decision added to the draft. Save a version below to keep it.")
    with st.expander("Browse the review queue"):
        st.dataframe(queue[["review_rank", "sample_id", "observed_label", "priority_score", "group_size"]],
                     hide_index=True, width="stretch")
    decisions = list(pending.values())
    with st.expander("Category balance protection"):
        cap_percent = st.slider("Maximum share of a category to leave out", 0, 100, 10,
                                help="Saving is blocked if a category exceeds this limit or loses every selected image.")
    if decisions:
        try:
            proposed, summary = preview_version(samples, state_root, parent, decisions,
                                                max_exclusion_fraction=cap_percent / 100)
            cols = st.columns(3)
            cols[0].metric("Before: selected", int(parent_state.selected.sum()))
            cols[1].metric("After: selected", int(proposed.selected.sum()))
            cols[2].metric("Draft decisions", len(decisions))
            if summary.warning.any():
                st.warning("The proposed changes exceed a class-balance safeguard. Revise the draft before saving.")
            with st.expander("Category-by-category impact"):
                st.dataframe(summary, hide_index=True, width="stretch")
            with st.expander("Draft decision details"):
                st.json(decisions)
            version_id = st.text_input("New version name", value="reviewed_v1")
            if st.button("Save dataset version", disabled=bool(summary.warning.any())):
                try:
                    result = commit_version(samples, state_root, version_id, parent, decisions,
                                            max_exclusion_fraction=cap_percent / 100)
                    pending.clear()
                    st.success(f"Saved {result['version_id']}: {result['selected_count']:,} entries selected. Original images are unchanged.")
                except (ValueError, FileExistsError, OSError) as error:
                    st.error(str(error))
        except ValueError as error:
            st.warning("The draft cannot be saved yet. Check the decision and class safeguards.")
            with st.expander("Technical details"):
                st.code(str(error))
    else:
        st.info("Add a decision above to preview before and after counts and save a new version.")


def _versions_panel(name: str, samples: pd.DataFrame, image_root: Path,
                    state_root: Path) -> None:
    records = _versions(state_root)
    st.subheader("Dataset version history")
    if not records:
        st.info("No persistent review version has been saved for this dataset yet.")
        return
    lineage = pd.DataFrame([{ "Version": r["version_id"], "Based on": r["parent_id"],
                              "Selected": r["selected_count"], "Decisions": r["event_count"],
                              "Restored from": r.get("rollback_of") or ""} for r in records])
    st.dataframe(lineage, hide_index=True, width="stretch")
    current = st.selectbox("Version to inspect", [r["version_id"] for r in records])
    state = load_effective_state(samples, state_root, current)
    manifest = next(r for r in records if r["version_id"] == current)
    st.write(f"This version keeps **{manifest['selected_count']:,}** entries and leaves out **{manifest['excluded_count']:,}**.")
    event_file = state_root / "endsem_versions" / current / "review_events.jsonl"
    events = [json.loads(line) for line in event_file.read_text(encoding="utf-8").splitlines()]
    with st.expander("Decision history and technical record"):
        st.dataframe(pd.DataFrame(events), hide_index=True, width="stretch")
        st.json(manifest)
    if st.button("Prepare selected dataset download"):
        try:
            st.session_state[f"export_{name}_{current}"] = export_selected_zip(samples, state, image_root, current)
        except (ValueError, OSError) as error:
            st.error(str(error))
    prepared = st.session_state.get(f"export_{name}_{current}")
    if prepared:
        st.download_button("Download images and labels", data=prepared, file_name=f"{name}_{current}.zip", mime="application/zip")
    with st.form("restore_prior_version"):
        restore = st.selectbox("Restore selection from", ["observed_v0"] + [r["version_id"] for r in records if r["version_id"] != current],
                               format_func=lambda x: "Original selection" if x == "observed_v0" else x)
        new_id = st.text_input("New restored version name", value="restored_v2")
        actor = st.text_input("Your name", key="restore_actor")
        reason = st.text_input("Reason for restoring")
        if st.form_submit_button("Save restored version"):
            try:
                result = rollback_version(samples, state_root, new_id, current, restore,
                                          actor=actor, reason=reason)
                st.success(f"Saved {result['version_id']}. Previous versions are still available.")
            except (ValueError, FileExistsError, OSError) as error:
                st.error(str(error))


def render() -> None:
    st.set_page_config(page_title="Audit Workspace · DataGuard ML", page_icon="🛡️", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.title("🛡️ DataGuard ML")
        st.caption("Understand and improve your image data")
        st.divider()
        st.markdown("**Current Dataset**")
        name = st.selectbox("Choose dataset", _datasets(), label_visibility="collapsed")
        st.markdown("**Dataset Version**")
        st.write("Automatic selection available" if name == "Final CIFAR-10 benchmark" else
                 "Dataset Version 1" if name == "Saved CIFAR-10 audit" else "Original selection")
        st.caption("Review changes are stored separately from source images.")
    st.markdown('<div class="dg-eyebrow">DataGuard ML / Image dataset auditing</div>', unsafe_allow_html=True)
    st.title("Audit Workspace")
    st.markdown('<div class="dg-lead">Review the highest-priority images, keep a history of decisions, and save reversible dataset versions.</div>', unsafe_allow_html=True)
    samples, candidates, image_root, state_root, benchmark = _context(name)
    st.caption("Benchmark Evaluation: measured results require known reference labels." if benchmark else
               "Audit Results: this dataset has no reference answers, so benchmark accuracy is unavailable.")
    review_tab, import_tab, history_tab = st.tabs(["Review queue", "Add dataset", "Version history"])
    with review_tab:
        _review_panel(name, samples, candidates, image_root, state_root, benchmark)
    with import_tab:
        _import_panel()
    with history_tab:
        _versions_panel(name, samples, image_root, state_root)
