"""Task-oriented Streamlit interface over saved, observable DataGuard artifacts.

This module does not run or alter the scientific benchmark. Imported datasets use
the validated truth-free custom audit and immutable version store.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import tempfile
import uuid
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

from components.dashboard import CSS, DISPLAY_CLASSES, ROOT
from components.endsem_workspace import _show_image
from components.predictive_repair_ui import load_engine_for_workspace, render_predictive_repair_section
from dataguard.repair.repair_certificate import certificates_to_csv, certificates_to_json
from dataguard.data.custom_audit import audit_custom_dataset
from dataguard.data.import_custom import import_custom_dataset
from dataguard.data.smart_import import (build_plan, import_plan, inspect_archive,
                                         inspect_label_file, normalize_dataset_name)
from dataguard.review.queue import build_review_queue
from dataguard.review.drafts import load_draft, save_draft, clear_draft
from dataguard.utils.config import load_config
from dataguard.utils.hashing import file_hash
from dataguard.versioning.export import export_selected_zip
from dataguard.versioning.store import (commit_version, compare_versions,
                                        load_effective_state, preview_version,
                                        rollback_version)

FINAL = ROOT / "artifacts/endsem/final/mixed_issues_v1"
IMPORTED = ROOT / "data/imported"
CUSTOM_AUDITS = ROOT / "artifacts/endsem/custom"
CUSTOM_VERSIONS = ROOT / "artifacts/endsem/versions"
PAGES = {"home": "views/1_Start.py", "dataset": "views/2_My_Dataset.py",
         "findings": "views/3_Data_Check.py", "clean": "views/4_Clean_and_Review.py",
         "downloads": "views/5_Downloads.py", "research": "views/6_Research_and_Validation.py",
         "history": "views/7_History_and_Help.py"}
DECISIONS = {"KEEP": "Keep this image", "RELABEL": "Change label",
             "DEDUPLICATE": "Remove redundant copy", "QUARANTINE": "Exclude from this version",
             "DEFER": "Decide later", "RESTORE": "Restore original"}
REASONS = ["Label looks correct", "Label appears incorrect", "Exact redundant copy",
           "Poor image quality", "Irrelevant image", "Ambiguous / unsure", "Other"]

PRODUCT_CSS = """
<style>
.stApp{background-color:#ffffff}
.dg-hero{padding:2.2rem 2.4rem;border-radius:20px;background:linear-gradient(135deg,#0f4c5c,#0f766e);color:#ffffff;margin:.4rem 0 1.5rem;box-shadow:0 8px 24px rgba(15,118,110,.12)}
.dg-hero h1{color:#ffffff;margin:0 0 .5rem;font-size:2.5rem;font-weight:750}.dg-hero p{color:#e6fffa;font-size:1.08rem;line-height:1.55;max-width:740px;margin:0}
.dg-kicker{font-size:.75rem;font-weight:800;letter-spacing:.12em;text-transform:uppercase;color:#99f6e4;margin-bottom:.45rem}
.dg-steps3{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1rem;margin:1rem 0 1.4rem}
.dg-step-card{border:1px solid #e2e8f0;background:#f8fafc;border-radius:16px;padding:1.15rem 1.2rem;box-shadow:0 1px 3px rgba(15,23,42,.04)}
.dg-step-num{display:inline-flex;align-items:center;justify-content:center;width:28px;height:28px;border-radius:999px;background:#0f766e;color:#ffffff;font-weight:700;font-size:.85rem;margin-bottom:.55rem}
.dg-step-card h4{margin:0 0 .35rem;font-size:1.05rem;color:#0f172a}
.dg-step-card p{margin:0;color:#475569;font-size:.92rem;line-height:1.45}
.dg-finding-card{border:1px solid #e2e8f0;background:#f8fafc;border-radius:16px;padding:1.15rem 1.2rem;margin-bottom:.5rem;box-shadow:0 1px 3px rgba(15,23,42,.04)}
.dg-finding-card h4{margin:0 0 .25rem;font-size:1.02rem;color:#0f172a}
.dg-finding-num{font-size:1.95rem;font-weight:750;color:#0f172a;line-height:1.2;margin:.15rem 0 .35rem}
.dg-status-card{border-radius:16px;padding:1.1rem 1.25rem;margin:.35rem 0 .85rem;border:1px solid #e2e8f0}
.dg-status-green{background:#ecfdf5;border-color:#a7f3d0;color:#065f46}
.dg-status-orange{background:#fffbeb;border-color:#fde68a;color:#92400e}
.dg-status-red{background:#fef2f2;border-color:#fecaca;color:#991b1b}
.dg-status-title{font-weight:700;font-size:1.08rem;margin-bottom:.45rem;display:flex;align-items:center;gap:.5rem;flex-wrap:wrap}
.dg-pill{display:inline-block;border-radius:999px;padding:.18rem .65rem;font-size:.76rem;font-weight:700}
.dg-pill-green{background:#d1fae5;color:#065f46}
.dg-pill-orange{background:#fef3c7;color:#92400e}
.dg-pill-red{background:#fee2e2;color:#991b1b}
.dg-upload-box{border:2px dashed #94a3b8;background:#f8fafc;border-radius:16px;padding:1.1rem 1.25rem;margin:.5rem 0 .75rem}
.dg-badge{display:inline-block;border-radius:999px;background:#ccfbf1;color:#115e59;padding:.24rem .65rem;font-size:.75rem;font-weight:700}
@media(max-width:850px){.dg-steps3{grid-template-columns:1fr}.dg-hero{padding:1.4rem}.dg-hero h1{font-size:2rem}}
</style>
"""


@dataclass(frozen=True)
class Workspace:
    dataset_id: str
    name: str
    demo: bool
    root: Path
    audit_root: Path | None
    state_root: Path
    version_id: str


@st.cache_data(show_spinner=False)
def _table(path: str, modified: int) -> pd.DataFrame:
    return pd.read_parquet(path)


def table(path: Path) -> pd.DataFrame:
    return _table(str(path), path.stat().st_mtime_ns)


def json_file(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def datasets() -> dict[str, str]:
    found = {}
    if IMPORTED.is_dir():
        for file in sorted(IMPORTED.glob("*/dataset_manifest.json")):
            manifest = json_file(file)
            found[f"custom:{file.parent.name}"] = manifest.get("interpretation", {}).get("title") or file.parent.name.replace("_", " ").replace("-", " ").title()
    if (FINAL / "manifests/samples.parquet").is_file():
        found["demo"] = "CIFAR-10 Demo Dataset"
    return found


def workspace() -> Workspace | None:
    from_url = st.query_params.get("dataset")
    last = st.session_state.get("workflow_last_synced")
    session_dataset = st.session_state.get("workflow_dataset")
    if last and from_url != last[0] and from_url in datasets() and session_dataset == last[0]:
        chosen = from_url
    else:
        chosen = session_dataset or (from_url if from_url in datasets() else None)
    if chosen not in datasets():
        return None
    st.session_state["workflow_dataset"] = chosen
    if chosen == "demo":
        root, state_root = FINAL, FINAL
        audit_root = FINAL if (FINAL / "scores/scores.parquet").is_file() else None
        name = "CIFAR-10 Demo Dataset"
    else:
        slug = chosen.split(":", 1)[1]
        root = IMPORTED / slug
        state_root = CUSTOM_VERSIONS / slug
        possible = CUSTOM_AUDITS / slug
        upgraded = possible / "full_v2"
        audit_root = upgraded if (upgraded / "audit_manifest.json").is_file() else possible if (possible / "audit_manifest.json").is_file() else None
        name = datasets()[chosen]
    options = versions_for(state_root, chosen == "demo")
    key = f"workflow_version_{chosen}"
    session_version = st.session_state.get(key)
    url_version = st.query_params.get("version") if from_url == chosen else None
    if last and chosen == last[0] and url_version != last[1] and session_version == last[1] and url_version in options:
        selected = url_version
    else:
        selected = session_version or url_version or "observed_v0"
    if selected not in options:
        selected = "observed_v0"
    st.session_state[key] = selected
    if st.query_params.get("dataset") != chosen or st.query_params.get("version") != selected:
        st.query_params.update({"dataset": chosen, "version": selected})
    st.session_state["workflow_last_synced"] = (chosen, selected)
    return Workspace(chosen, name, chosen == "demo", root, audit_root, state_root, selected)


def versions_for(state_root: Path, demo: bool) -> dict[str, str]:
    found = {"observed_v0": "Original Dataset"}
    if demo and (FINAL / "versions/v1/dataset_version.json").is_file():
        found["midsem_v1"] = "Automatic Clean · saved demo"
    directory = state_root / "endsem_versions"
    if directory.is_dir():
        for file in sorted(directory.glob("*/dataset_version.json")):
            record = json_file(file)
            if record["version_id"].startswith("oracle_assisted_"):
                continue
            if record.get("rollback_of"):
                title = "Restored Selection"
            elif record["version_id"].startswith("psr_"):
                title = "Predictive Safe-Repair"
            elif record["version_id"].startswith("automatic_clean_"):
                title = "Automatic Clean" if record["excluded_count"] else "Saved Selection"
            else:
                events_file = file.parent / "review_events.jsonl"
                events = [json.loads(line) for line in events_file.read_text(encoding="utf-8").splitlines()] if events_file.is_file() else []
                changed = any(event.get("old_label") != event.get("new_label") or
                              event.get("old_selected") != event.get("new_selected") for event in events)
                title = "Reviewed Clean" if changed else "Reviewed Dataset"
            found[record["version_id"]] = f"{title} · {record['created_at'][:10]}"
    return found


def setup(title: str) -> Workspace | None:
    st.set_page_config(page_title=f"{title} · DataGuard ML", page_icon="🛡️", layout="wide",
                       initial_sidebar_state="auto")
    st.markdown(CSS + PRODUCT_CSS, unsafe_allow_html=True)
    current = workspace()
    with st.sidebar:
        st.markdown("### 🛡️ DataGuard ML")
        if current:
            st.markdown(f"<span class='dg-badge'>{'DEMO DATASET' if current.demo else 'ACTIVE DATASET'}</span>", unsafe_allow_html=True)
            st.write(f"**{current.name}**")
            st.caption("Analysis complete" if current.audit_root else "Ready to analyze")
            st.caption(f"Version: {versions_for(current.state_root, current.demo)[current.version_id]}")
            if st.button("Switch dataset", width="stretch"):
                st.switch_page(PAGES["dataset"])
        else:
            st.caption("No dataset selected yet.")
        st.divider()
        st.caption("Your original images are never modified or deleted.")
    return current


def go(label: str, destination: str, *, primary: bool = False, key: str | None = None) -> None:
    if st.button(label, key=key, type="primary" if primary else "secondary", width="stretch"):
        st.switch_page(PAGES[destination])


def choose_dataset(dataset_id: str, destination: str = "dataset") -> None:
    st.session_state["workflow_dataset"] = dataset_id
    st.session_state[f"workflow_version_{dataset_id}"] = "observed_v0"
    st.query_params.update({"dataset": dataset_id, "version": "observed_v0"})
    st.switch_page(PAGES[destination])


def choose_version(current: Workspace, selected: str) -> None:
    st.session_state[f"workflow_version_{current.dataset_id}"] = selected
    st.query_params.update({"dataset": current.dataset_id, "version": selected})


def require_workspace(current: Workspace | None) -> Workspace:
    if current is None:
        st.info("Add an image dataset to begin, or try the saved demo.")
        go("Add Your Dataset", "dataset", primary=True)
        st.stop()
    return current


def samples_for(current: Workspace) -> pd.DataFrame:
    path = current.root / ("manifests/samples.parquet" if current.demo else "samples.parquet")
    return table(path)


def labels_for(current: Workspace) -> dict[int, str]:
    if current.demo:
        return dict(enumerate(DISPLAY_CLASSES))
    manifest = json_file(current.root / "dataset_manifest.json")
    labels = {int(number): label for label, number in manifest["label_map"].items()}
    if manifest.get("unlabeled_label_id") is not None:
        labels[int(manifest["unlabeled_label_id"])] = "Unlabeled"
    return labels


def unlabeled_id(current: Workspace) -> int | None:
    if current.demo:
        return None
    value = json_file(current.root / "dataset_manifest.json").get("unlabeled_label_id")
    return None if value is None else int(value)


def evidence_for(current: Workspace) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    if current.audit_root is None:
        return None
    if current.demo:
        return (table(current.audit_root / "scores/scores.parquet"),
                table(current.audit_root / "evidence/evidence.parquet"))
    return table(current.audit_root / "scores.parquet"), table(current.audit_root / "evidence.parquet")


def audit_manifest(current: Workspace) -> dict:
    if current.demo or current.audit_root is None:
        return {}
    return json_file(current.audit_root / "audit_manifest.json")


def check_state(current: Workspace, name: str) -> tuple[str, str]:
    """Legacy custom audits explicitly retain their limited signal coverage."""
    if current.demo:
        return "AVAILABLE", "Saved benchmark audit"
    record = audit_manifest(current)
    if "checks" in record:
        item = record["checks"].get(name, {})
        return item.get("status", "NOT_AVAILABLE"), item.get("reason", "")
    if name in {"exact_copies", "image_quality"}:
        return "AVAILABLE", "Earlier limited custom audit"
    return "NOT_AVAILABLE", "Earlier limited custom audit; run a new dataset for full analysis"


def current_state(current: Workspace, samples: pd.DataFrame) -> pd.DataFrame:
    return load_effective_state(samples, current.state_root, current.version_id)


def image_root(current: Workspace) -> Path:
    return ROOT if current.demo else current.root


def image(current: Workspace, reference: str, *, width: int = 220) -> None:
    # Audited custom evidence uses repository-relative refs; the source manifest
    # uses dataset-relative refs. Resolve both under this dataset, never another.
    if current.demo:
        _show_image(ROOT, reference)
        return
    prefix = current.root.resolve().relative_to(ROOT.resolve()).as_posix() + "/"
    relative = reference[len(prefix):] if reference.startswith(prefix) else reference
    _show_image(current.root, relative)


def version_id(prefix: str) -> str:
    return f"{prefix}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:4]}"


def human_date(value: str) -> str:
    try:
        return datetime.fromisoformat(value).astimezone().strftime("%d %b %Y, %I:%M %p")
    except ValueError:
        return value


def describe_issue(row: pd.Series, *, custom: bool) -> str:
    if int(row.get("group_size", 1)) > 1:
        return "Exact copy"
    if bool(row.get("label_issue_flag", False)):
        return "Possible label mismatch"
    if pd.notna(row.get("quality_severity")) and float(row.quality_severity) >= .8:
        return "Image-quality warning"
    if pd.notna(row.get("anomaly_severity")) and float(row.anomaly_severity) >= .8:
        return "Unusual image"
    return "Worth checking"


def priority_label(score: float) -> str:
    return "High" if score >= 70 else "Medium" if score >= 40 else "Low"


def report_payload(current: Workspace, samples: pd.DataFrame, state: pd.DataFrame,
                   evidence: pd.DataFrame, decisions: list[dict] | None = None) -> dict:
    checks = {name: {"status": check_state(current, name)[0],
                     "reason": check_state(current, name)[1]} for name in
              ("exact_copies", "image_quality", "resnet_features", "visual_similarity",
               "unusual_images", "cluster_context", "label_consistency")}
    audit = audit_manifest(current)
    events = decisions if decisions is not None else _lineage_events(current)
    automatic_count = sum(event.get("actor") == "DataGuard automatic copy policy" and
                          event.get("action") == "DEDUPLICATE" for event in events)
    if current.demo and current.version_id != "observed_v0":
        automatic_count = int((~load_effective_state(samples, current.state_root, "midsem_v1").selected).sum())
    source_manifest = {} if current.demo else json_file(current.root / "dataset_manifest.json")
    aligned_state = state.set_index("sample_id").loc[samples.sample_id]
    label_changes = int((aligned_state.effective_label.to_numpy() != samples.observed_label.to_numpy()).sum())
    return {"dataset": current.name, "dataset_type": "demo benchmark" if current.demo else "uploaded images",
            "import_interpretation": source_manifest.get("interpretation", {}),
            "labeled_images": source_manifest.get("labeled_count", len(samples)),
            "unlabeled_images": source_manifest.get("unlabeled_count", 0),
            "audit_run": audit.get("run_id", "saved_final_demo" if current.demo else None),
            "audit_date": audit.get("created_at"), "checks": checks,
            "version": current.version_id,
            "version_name": versions_for(current.state_root, current.demo)[current.version_id],
            "source_images": len(samples), "retained_images": int(state.selected.sum()),
            "excluded_images": int((~state.selected).sum()),
            "exact_copy_members": int((evidence.group_size > 1).sum()),
            "image_quality_warnings": int((evidence.quality_severity >= .8).sum()),
            "possible_label_issues": int(evidence.label_issue_flag.sum()) if checks["label_consistency"]["status"] == "AVAILABLE" else None,
            "unusual_images": int((evidence.anomaly_severity >= .8).sum()) if checks["unusual_images"]["status"] == "AVAILABLE" else None,
            "label_changes": label_changes,
            "safe_automatic_exclusions": automatic_count,
            "safe_automatic_changes": [event for event in events if event.get("actor") == "DataGuard automatic copy policy"],
            "human_decisions": [event for event in events if event.get("actor") != "DataGuard automatic copy policy"],
            "limitations": "Findings are evidence, not confirmed errors. Uploaded data has no hidden ground truth or saved classifier accuracy."
            if not current.demo else "This is a controlled demo; its measured benchmark does not describe uploaded datasets."}


def home() -> None:
    current = setup("Home")
    st.markdown(
        "<div class='dg-hero'><div class='dg-kicker'>SAFE IMAGE DATASET CLEANING</div>"
        "<h1>DataGuard ML</h1>"
        "<p>Automatically find duplicate photos, wrong labels, blurry images, and unusual samples in your dataset. "
        "Review recommended fixes with clear risk ratings and export a clean dataset without ever changing your original files.</p></div>",
        unsafe_allow_html=True,
    )

    if current:
        c_left, c_right = st.columns(2)
        with c_left:
            go("Start New Analysis", "dataset", primary=True, key="home_new_analysis")
        with c_right:
            target = "clean" if current.audit_root else "findings"
            go("Continue Previous Analysis", target, key="home_continue_prev")
        status_text = "Analysis complete · Ready for Review & Clean" if current.audit_root else "Uploaded · Ready to Analyze"
        ver_label = versions_for(current.state_root, current.demo)[current.version_id]
        st.info(f"**Latest dataset:** {current.name} · **Status:** {status_text} · **Version:** {ver_label}")
    else:
        c_left, c_right = st.columns([2, 1])
        with c_left:
            go("Start New Analysis", "dataset", primary=True, key="home_new_analysis")
        with c_right:
            if "demo" in datasets():
                if st.button("Try Sample Dataset", width="stretch", key="home_try_demo"):
                    choose_dataset("demo", "findings")

    st.subheader("How it works in 3 simple steps")
    st.markdown(
        "<div class='dg-steps3'>"
        "<div class='dg-step-card'><div class='dg-step-num'>1</div><h4>Upload Dataset</h4>"
        "<p>Upload a ZIP file of your images. Folder names or a CSV file are read automatically.</p></div>"
        "<div class='dg-step-card'><div class='dg-step-num'>2</div><h4>Analyze</h4>"
        "<p>DataGuard checks for duplicate images, suspicious labels, unusual styles, and blur.</p></div>"
        "<div class='dg-step-card'><div class='dg-step-num'>3</div><h4>Review & Clean</h4>"
        "<p>Approve safe repairs, keep rare images protected, and download your cleaned dataset.</p></div>"
        "</div>",
        unsafe_allow_html=True,
    )

    q1, q2 = st.columns(2)
    with q1:
        go("Audit My Dataset", "dataset", key="home_start")
    with q2:
        go("Explore Demo & Research Results", "research", key="home_research")
    st.caption("Your original images and labels always remain untouched and can be restored anytime.")


def _normalized_labels(data: bytes) -> bytes:
    text = data.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("The label CSV is empty. Download the example and add an image file and label on each row.")
    fieldnames = [str(name).strip() for name in reader.fieldnames]
    aliases = {"Image file": "relative_path", "Label": "observed_label",
               "relative_path": "relative_path", "observed_label": "observed_label"}
    if len(set(fieldnames)) != len(fieldnames) or not {"relative_path", "observed_label"}.issubset(
            {aliases.get(name) for name in fieldnames}):
        raise ValueError("The label CSV needs Image file and Label columns. Download the example CSV to see the format.")
    converted = io.StringIO(newline="")
    writer = csv.writer(converted)
    writer.writerow(["relative_path", "observed_label"])
    for row in reader:
        mapped = {aliases.get(str(name).strip()): value for name, value in row.items()
                  if str(name).strip() in aliases}
        writer.writerow([mapped.get("relative_path", ""), mapped.get("observed_label", "")])
    return converted.getvalue().encode("utf-8")


def _upload_panel() -> None:
    st.subheader("Upload a New Dataset")
    st.markdown(
        "<div class='dg-upload-box'>"
        "<strong>Supported formats:</strong> Upload a <code>.zip</code> file containing <code>PNG</code>, <code>JPG</code>, <code>JPEG</code>, <code>WebP</code>, or <code>BMP</code> images.<br>"
        "<span style='color:#475569;font-size:.9rem'>Organize images into class folders (like <code>cat/photo1.jpg</code>) or include a CSV file with image filenames and labels.</span>"
        "</div>",
        unsafe_allow_html=True,
    )
    archive = st.file_uploader("Dataset ZIP", type=["zip"])
    with st.expander("Optional labels CSV (Advanced)", expanded=False):
        st.caption("Usually not needed: DataGuard automatically detects folders and label files inside your ZIP. Upload a CSV here only if labels are separate.")
        external = st.file_uploader("Optional labels CSV file", type=["csv", "tsv"])
        st.download_button("Download Example CSV", b"Image file,Label\nimages/cat_01.jpg,cat\nimages/dog_01.png,dog\n",
                           file_name="dataguard_labels_example.csv", mime="text/csv")
    with st.expander("Advanced Details · Supported Folder Layouts & Size Limits"):
        a, b, c, d = st.columns(4)
        a.code("cat/a.jpg\ndog/b.jpg")
        b.code("train/cat/a.jpg\nval/dog/b.jpg")
        c.code("images/a.jpg\nlabels.csv")
        d.code("001.jpg\n002.jpg")
        st.caption("ZIP limit: up to 200 MB, 25,000 files, 512 MiB unpacked, 32 MiB per image. Image-classification datasets only.")
    if archive is None:
        st.info("Select a `.zip` file above to inspect your images and labels.")
        return
    data = archive.getvalue()
    signature = hashlib.sha256(data).hexdigest()
    try:
        if st.session_state.get("smart_zip_signature") != signature:
            inspection = inspect_archive(data, archive.name)
            st.session_state["smart_zip_signature"] = signature
            st.session_state["smart_inspection"] = inspection
            _, prev_draft_slug = normalize_dataset_name(st.session_state.get("smart_title_draft", ""))
            if not st.session_state.get("smart_title_manually_edited") or not prev_draft_slug:
                st.session_state["smart_title_manually_edited"] = False
                st.session_state["smart_title_draft"] = inspection["suggested_title"]
                st.session_state["smart_title"] = inspection["suggested_title"]
                st.session_state["smart_title_source"] = signature
        inspection = st.session_state["smart_inspection"]
    except (ValueError, OSError, zipfile.BadZipFile) as error:
        st.error("Could not read this ZIP file. Make sure it is a valid `.zip` containing supported image files (PNG, JPG, WebP, BMP).")
        with st.expander("Advanced Details · Error Message"):
            st.code(str(error))
        return
    _, draft_slug = normalize_dataset_name(st.session_state.get("smart_title_draft", ""))
    if (
        st.session_state.get("smart_title_manually_edited")
        and st.session_state.get("smart_title_source") != signature
        and draft_slug
    ):
        if st.radio("You chose a new ZIP. Which title should DataGuard use?",
                    ["Keep my edited title", "Use the new ZIP name"], horizontal=True) == "Use the new ZIP name":
            st.session_state["smart_title"] = inspection["suggested_title"]
            st.session_state["smart_title_draft"] = inspection["suggested_title"]
            st.session_state["smart_title_manually_edited"] = False
            st.session_state["smart_title_source"] = signature
    elif "smart_title_source" not in st.session_state:
        st.session_state["smart_title_source"] = signature
    if "smart_title" not in st.session_state:
        if st.session_state.get("smart_title_manually_edited") and draft_slug:
            st.session_state["smart_title"] = st.session_state["smart_title_draft"]
        else:
            st.session_state["smart_title"] = inspection["suggested_title"]
            st.session_state["smart_title_draft"] = inspection["suggested_title"]
            st.session_state["smart_title_manually_edited"] = False
    entered_title = st.text_input(
        "Dataset name",
        key="smart_title",
        on_change=lambda: st.session_state.update({
            "smart_title_draft": st.session_state.get("smart_title", ""),
            "smart_title_manually_edited": True,
            "smart_title_source": signature,
        }),
    )
    st.session_state["smart_title_draft"] = entered_title
    m1, m2, m3 = st.columns(3)
    m1.metric("Uploaded File", archive.name)
    m2.metric("Images Found", f"{inspection['image_count']:,}")
    m3.metric("Detected Classes", f"{len(inspection.get('class_folders', [])):,}" if inspection.get("class_folders") else "Check below")
    if inspection["splits"]:
        st.info("DataGuard checks the training split by default. Validation and test files are kept separate and are never used in its training-split label check.")
        st.dataframe(pd.DataFrame([{"Split": name.title(), "Images": count}
                                   for name, count in inspection["splits"].items()]), hide_index=True)
        options = [name for name in ("train", "validation", "test") if name in inspection["splits"]]
        split = st.radio("Which part do you want to check?", options, index=options.index("train") if "train" in options else 0,
                         format_func=lambda value: "Training — recommended" if value == "train" else value.title())
    else:
        split = None
    if inspection["cross_split_check_ran"] and inspection["cross_split_copy_groups"]:
        st.warning(f"WARNING · {inspection['cross_split_copy_groups']} exact-content group(s) cross split boundaries. This may indicate leakage; DataGuard will not change validation or test files.")
    if inspection["unsupported_task"]:
        st.error(f"ERROR · {inspection['unsupported_task']}. DataGuard currently audits image-classification data, not masks or detection boxes.")
        if not st.checkbox("I have a separate image-classification label mapping for these images"):
            return
    elif inspection["ambiguous"] and not inspection.get("folder_confident_by_split", {}).get(split, False):
        st.warning("WARNING · Multiple image folders were found, but they do not clearly represent classes. Choose how DataGuard should read this dataset.")
    elif inspection["folder_confident"] or inspection.get("folder_confident_by_split", {}).get(split, False):
        names = inspection.get("class_folders_by_split", {}).get(split, inspection["class_folders"])
        st.success("INFO · Class folders detected: " + ", ".join(names))
    embedded = [row for row in inspection["csv_candidates"] if row["matched_preview"] and row["image_column"] and row["label_column"]]
    if embedded:
        st.success("Labels found inside dataset ✓ " + ", ".join(row["path"] for row in embedded[:3]))
    choices = ["Automatic detection", "Folders represent classes", "Images are unlabeled"]
    if inspection["csv_candidates"]:
        choices.insert(1, "Labels inside ZIP")
    if external is not None:
        choices.insert(1, "External CSV labels")
    if external is not None and embedded:
        st.warning("WARNING · Both embedded and external label files are present. Choose which source to use.")
    default_choice = "External CSV labels" if external is not None else "Automatic detection"
    label_choice = st.selectbox("How should labels be read?", choices, index=choices.index(default_choice))
    source = {"Automatic detection": "auto", "Folders represent classes": "folders",
              "Labels inside ZIP": "embedded", "External CSV labels": "external",
              "Images are unlabeled": "unlabeled"}[label_choice]
    selected_csv = None
    csv_meta = None
    if source == "embedded":
        selected_csv = st.selectbox("Label file inside ZIP", [row["path"] for row in inspection["csv_candidates"]],
                                    format_func=lambda path: path)
        csv_meta = next(row for row in inspection["csv_candidates"] if row["path"] == selected_csv)
    elif source == "external" and external is not None:
        try:
            csv_meta = inspect_label_file(external.getvalue(), external.name)
        except ValueError as error:
            st.error(f"ERROR · External CSV: {error}")
            return
    image_col = label_col = None
    if csv_meta is not None and (not csv_meta.get("image_column") or not csv_meta.get("label_column")):
        st.write("### Match Your CSV Columns")
        st.dataframe(pd.DataFrame(csv_meta.get("preview", [])), hide_index=True)
        headers = csv_meta["headers"]
        image_col = st.selectbox("Image file column", headers)
        label_col = st.selectbox("Label column", headers, index=min(1, len(headers)-1))
    try:
        plan = build_plan(data, inspection, split=split, label_source=source, csv_path=selected_csv,
                          external_csv=external.getvalue() if source == "external" and external else None,
                          image_column=image_col, label_column=label_col)
    except (ValueError, zipfile.BadZipFile) as error:
        st.warning(f"Choose a label source or CSV mapping to continue: {error}")
        return
    if plan["unlabeled_count"] and plan["labeled_count"]:
        st.warning(f"WARNING · {plan['labeled_count']:,} labeled and {plan['unlabeled_count']:,} unlabeled images. Label checking can use only labeled images.")
        mode = st.radio("Which images should be audited?", ["All images", "Labeled images only"], horizontal=True)
        if mode == "Labeled images only":
            plan = build_plan(data, inspection, split=split, label_source=source, csv_path=selected_csv,
                              external_csv=external.getvalue() if source == "external" and external else None,
                              image_column=image_col, label_column=label_col, partial_mode="labeled_only")
    if inspection["unsupported_task"] and (not plan["labeled_count"] or plan["unlabeled_count"]):
        st.error("ERROR · This archive looks like a detection or segmentation dataset. Select a classification label file and audit labeled classification images only; masks and detection annotations cannot be audited as classes.")
        return
    if plan["label_name_variants"]:
        st.warning("WARNING · Potential label-name inconsistency: " + "; ".join(" / ".join(group) for group in plan["label_name_variants"]))
    if plan["class_count"] and min(plan["class_distribution"].values()) < 3:
        st.warning("WARNING · A class has fewer than three images. Label consistency may be unavailable.")
    st.subheader("Ready to Check")
    preview_title, _ = normalize_dataset_name(entered_title)
    st.write(f"**{preview_title or inspection['suggested_title']}** · {plan['image_count']:,} images · "
             f"{plan['class_count']} classes · labels from {plan['label_source']} · "
             f"audit split: {plan['selected_split'].title()}")
    st.caption(f"Detected format: {plan['format']} · {plan['labeled_count']:,} labeled · "
               f"{plan['unlabeled_count']:,} unlabeled. Exact copies and image quality can run after validation; "
               "visual similarity and unusualness depend on feature extraction. "
               + ("Label consistency will be attempted on the labeled subset if grouped cross-validation is feasible."
                  if plan["labeled_count"] else "Label consistency is unavailable without class labels."))
    if plan["unlabeled_count"]:
        st.info(f"{plan['unlabeled_count']:,} images have no class label. Exact copies, similarity, unusualness and quality can still be checked. Label consistency will be unavailable for those images.")
    with st.expander("View class distribution and sample preview"):
        if plan["class_distribution"]:
            st.dataframe(pd.DataFrame([{"Class": name, "Images": count} for name, count in plan["class_distribution"].items()]), hide_index=True)
        st.dataframe(pd.DataFrame([{"File": row["path"], "Detected label": row["label"] or "Unlabeled",
                                   "Split": row["split"]} for row in plan["rows"][:20]]), hide_index=True)
        with zipfile.ZipFile(io.BytesIO(data)) as source_zip:
            for row in plan["rows"][:5]:
                col_image, col_text = st.columns([1, 4])
                try:
                    thumbnail = source_zip.read(inspection["archive_names"][row["path"]])
                    with Image.open(io.BytesIO(thumbnail)) as preview:
                        preview.verify()
                    col_image.image(thumbnail, width=90)
                except (OSError, ValueError, RuntimeError):
                    col_image.warning("Preview unavailable")
                col_text.write(f"{row['path']} · {row['label'] or 'Unlabeled'} · {row['split']}")
    st.caption("Review this interpretation before saving. You can change the split, label source or CSV columns above; the ML audit starts only after you open Data Check.")
    preview_title_norm, preview_slug = normalize_dataset_name(entered_title)
    existing_id = f"{preview_slug}_{signature[:8]}" if preview_slug else None
    existing_ready = bool(existing_id and (IMPORTED / existing_id / "dataset_manifest.json").is_file())
    if existing_ready:
        st.info(
            f"A validated dataset named **{preview_title_norm}** already exists for this ZIP (`{existing_id}`). "
            "Open it directly below, or change **Dataset name** above to save a new copy."
        )
        if st.button("Open Existing Dataset", type="primary", key=f"open_existing_{existing_id}"):
            choose_dataset(f"custom:{existing_id}", "findings")
    if st.button("Validate Dataset", type="primary", key="smart_validate_dataset"):
        title, slug = normalize_dataset_name(entered_title)
        if not slug:
            st.error("ERROR · Enter a dataset name with at least one letter or number.")
            return
        dataset_id = f"{slug}_{signature[:8]}"
        if (IMPORTED / dataset_id).exists():
            st.warning(
                f"Dataset **{title}** already exists (`{dataset_id}`). "
                "Click **Open Existing Dataset** above or enter a different **Dataset name** to save a separate copy."
            )
            return
        try:
            with st.spinner("Validating every selected image and saving an immutable copy…"):
                import_plan(data, inspection, plan, IMPORTED, dataset_id, title)
            for k in ("smart_title", "smart_title_draft", "smart_title_manually_edited", "smart_title_source"):
                st.session_state.pop(k, None)
            st.session_state["workflow_dataset"] = f"custom:{dataset_id}"
            st.session_state[f"workflow_version_custom:{dataset_id}"] = "observed_v0"
            st.query_params.update({"dataset": f"custom:{dataset_id}", "version": "observed_v0"})
            st.session_state["upload_success"] = dataset_id
            st.rerun()
        except FileExistsError:
            st.warning(
                f"Dataset **{title}** already exists (`{dataset_id}`). "
                "Open the existing dataset or enter a different **Dataset name**."
            )
        except (ValueError, OSError, zipfile.BadZipFile) as error:
            st.error(
                f"ERROR · The dataset could not be saved: {error}. "
                "Your ZIP is unchanged; correct the setup or files and try again."
            )
            with st.expander("Why validation stopped"):
                st.code(str(error))


def my_dataset() -> None:
    current = setup("Upload Dataset")
    st.title("Upload Dataset")
    st.write("Upload a `.zip` image dataset or continue with a dataset you already added.")
    added = st.session_state.pop("upload_success", None)
    if added:
        st.success(f"Dataset ready: **{current.name if current else added}**. Click **Continue to Analyze Dataset** below.")
    if current:
        samples = samples_for(current)
        labels = labels_for(current)
        source_record = {} if current.demo else json_file(current.root / "dataset_manifest.json")
        imported = source_record.get("interpretation", {})
        class_list = [name for idx, name in sorted(labels.items()) if idx != unlabeled_id(current)]
        st.markdown(
            f"<div class='dg-status-card dg-status-green'>"
            f"<div class='dg-status-title'>Active Dataset: {escape(current.name)} "
            f"<span class='dg-pill dg-pill-green'>{'Sample Demo' if current.demo else 'Validated'}</span></div>"
            f"<p><strong>Images:</strong> {len(samples):,} &nbsp;|&nbsp; "
            f"<strong>Classes ({len(class_list)}):</strong> {escape(', '.join(class_list[:10]))}{'…' if len(class_list) > 10 else ''} &nbsp;|&nbsp; "
            f"<strong>Status:</strong> {'Analysis Complete' if current.audit_root else 'Ready to Analyze'}</p>"
            f"</div>",
            unsafe_allow_html=True,
        )
        if not current.demo and source_record.get("unlabeled_count"):
            st.info(f"{source_record['unlabeled_count']:,} images have no label; DataGuard will still check them for duplicates and image quality.")
        go("Continue to Analyze Dataset", "findings", primary=True, key="dataset_next")
        with st.expander("Advanced Details · Class Breakdown & Import Metadata"):
            counts = samples.observed_label.value_counts().sort_index()
            distribution = pd.DataFrame({"Class": [labels.get(int(i), str(i)) for i in counts.index], "Images": counts.values})
            st.plotly_chart(px.bar(distribution, x="Class", y="Images", color_discrete_sequence=["#0f766e"]),
                            width="stretch")
            if not current.demo:
                st.caption(f"Detected: {imported.get('detected_structure', 'CSV labels')} · Split: {imported.get('audited_split', 'unspecified').title()} · Label source: {imported.get('label_source', 'CSV')}.")
                if imported.get("cross_split_copy_groups"):
                    st.warning(f"{imported['cross_split_copy_groups']} exact-content group(s) crossed split boundaries in the original ZIP.")
        st.divider()
    _upload_panel()
    available = {key: value for key, value in datasets().items() if key.startswith("custom:") and
                 (current is None or key != current.dataset_id)}
    if available:
        st.subheader("Your Previous Datasets")
        for key, title in available.items():
            col1, col2 = st.columns([3, 1])
            col1.write(title)
            if col2.button("Open", key=f"open_{key}"):
                choose_dataset(key)
    if "demo" in datasets() and (current is None or not current.demo):
        st.divider()
        st.caption("Want to try DataGuard without uploading your own files?")
        if st.button("Try Demo Dataset"):
            choose_dataset("demo", "findings")


def safe_duplicate_decisions(samples: pd.DataFrame, state: pd.DataFrame,
                             max_exclusion_fraction: float = .1) -> list[dict]:
    """UI policy: only same-label exact-byte groups, subject to the saved class cap.

    The version store remains the authority and rechecks every proposed event.
    """
    active = samples[["sample_id", "content_hash", "observed_label"]].merge(
        state[["sample_id", "selected", "effective_label"]], on="sample_id", validate="one_to_one")
    source_counts = active.observed_label.value_counts().to_dict()
    excluded = active.loc[~active.selected].observed_label.value_counts().to_dict()
    allowance = {label: max(0, math.floor(count * max_exclusion_fraction) - int(excluded.get(label, 0)))
                 for label, count in source_counts.items()}
    decisions = []
    for _, group in active.loc[active.selected].groupby("content_hash", sort=True):
        if len(group) < 2 or group.effective_label.nunique() != 1:
            continue
        ordered = group.sort_values("sample_id")
        for row in ordered.iloc[1:].itertuples():
            label = int(row.observed_label)
            if allowance[label] <= 0:
                continue
            decisions.append({"sample_id": row.sample_id, "action": "DEDUPLICATE",
                              "actor": "DataGuard automatic copy policy",
                              "reason": "Identical image and label; matching copy retained"})
            allowance[label] -= 1
    return decisions


def _joined(current: Workspace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    samples = samples_for(current)
    result = evidence_for(current)
    if result is None:
        raise ValueError("No saved audit is available")
    scores, evidence = result
    columns = ["sample_id", "priority_score"] + (["suggested_action"] if "suggested_action" in scores else [])
    joined = evidence.merge(scores[columns],
                            on="sample_id", validate="one_to_one")
    return samples, scores, evidence, joined


def _counts(current: Workspace, evidence: pd.DataFrame, samples: pd.DataFrame) -> dict[str, int | None]:
    original = load_effective_state(samples, current.state_root, "observed_v0")
    removable = len(safe_duplicate_decisions(samples, original)) if not current.demo else int(
        (~load_effective_state(samples, current.state_root, "midsem_v1").selected).sum())
    label_ready = check_state(current, "label_consistency")[0] == "AVAILABLE"
    anomaly_ready = check_state(current, "unusual_images")[0] == "AVAILABLE"
    return {"Safe exact-copy removals": removable,
            "Possible label disagreements": int(evidence.label_issue_flag.sum()) if label_ready else None,
            "Unusual images": int((evidence.anomaly_severity >= .8).sum()) if anomaly_ready else None,
            "Image-quality warnings": int((evidence.quality_severity >= .8).sum())}


def _sample_details(current: Workspace, row: pd.Series, samples: pd.DataFrame,
                    evidence: pd.DataFrame, labels: dict[int, str]) -> None:
    sid = str(row.sample_id)
    left, right = st.columns([1, 2])
    with left:
        image(current, str(row.relative_path_or_source_ref))
        if int(row.observed_label) != unlabeled_id(current):
            st.write(f"**Current label:** {labels.get(int(row.observed_label), str(row.observed_label))}")
        else:
            st.caption("No class label was supplied for this image")
        st.caption(Path(str(row.relative_path_or_source_ref)).name)
    with right:
        score = float(row.priority_score)
        st.markdown(f"### {priority_label(score)} inspection priority")
        st.caption("Priority ranks what to inspect first. It is not the probability that this image is wrong.")
        st.write(f"**Why it was flagged:** {describe_issue(row, custom=not current.demo)}")
        if int(row.observed_label) != unlabeled_id(current) and "top_probable_label" in row and pd.notna(row.top_probable_label):
            st.write(f"**Model suggestion:** {labels.get(int(row.top_probable_label), str(row.top_probable_label))}")
            st.caption("Suggestion only — a person must verify it.")
        if int(row.group_size) > 1:
            st.write(f"**Exact copies:** {int(row.group_size) - 1} matching image(s).")
        if pd.notna(row.get("quality_severity")) and row.quality_severity >= .8:
            brightness = row.get("brightness")
            variance = row.get("laplacian_variance")
            concern = ("very dark" if pd.notna(brightness) and brightness < .1 else
                       "very bright" if pd.notna(brightness) and brightness > .9 else
                       "possibly blurred" if pd.notna(variance) and variance < 20 else
                       "low image quality")
            st.write(f"**Image quality:** {concern}. This is a warning to inspect.")
        if pd.notna(row.get("anomaly_severity")) and row.anomaly_severity >= .8:
            st.write("**Unusualness:** this image differs from common visual patterns; it may still be valid.")
    if int(row.group_size) > 1:
        siblings = samples[(samples.content_hash == row.content_hash) & (samples.sample_id != sid)]
        if not siblings.empty:
            match = siblings.iloc[0]
            with st.expander("See an exact matching image", expanded=True):
                a, b = st.columns(2)
                with a:
                    st.caption("Current image")
                    image(current, str(row.relative_path_or_source_ref))
                    st.write(labels.get(int(row.observed_label), str(row.observed_label)))
                with b:
                    st.caption("Matching image · retained unless changed in a saved version")
                    image(current, str(match.relative_path_or_source_ref))
                    st.write(labels.get(int(match.observed_label), str(match.observed_label)))
                st.caption("Identical image content is stronger evidence than visual similarity. Conflicting labels prevent an automatic removal.")
    neighbors = row.get("nearest_neighbor_ids")
    if neighbors is not None and not isinstance(neighbors, float) and len(neighbors):
        ids = [str(value) for value in list(neighbors)[:3]]
        similarities = list(row.get("nearest_neighbor_similarities", []))[:3]
        selected = samples.set_index("sample_id")
        with st.expander("Visually Similar Images"):
            st.caption("Similarity does not prove that two images are duplicates.")
            for col, neighbor, similarity in zip(st.columns(len(ids)), ids, similarities):
                if neighbor not in selected.index:
                    continue
                match = selected.loc[neighbor]
                with col:
                    image(current, str(match.relative_path_or_source_ref))
                    st.caption(f"{labels.get(int(match.observed_label), str(match.observed_label))} · {float(similarity):.0%} similar · {Path(str(match.relative_path_or_source_ref)).name}")
    with st.expander("Technical evidence"):
        st.write(f"Sample ID: `{sid}` · priority score: {score:.1f}/100")
        if "label_quality" in row and pd.notna(row.label_quality):
            st.write(f"Current-label support: {float(row.label_quality):.1%}")
        st.write(f"Exact-content group size: {int(row.group_size)}")


def data_check() -> None:
    current = require_workspace(setup("Analyze Dataset"))
    st.title("Analyze Dataset")
    st.write(f"Scan **{current.name}** to detect duplicate photos, possible label errors, unusual images, and blur.")
    if current.audit_root is None:
        st.info("Your dataset is uploaded and ready. Click the button below to begin analysis.")
        st.markdown(
            "<div class='dg-status-card'>"
            "<strong>What happens during analysis:</strong><br>"
            "1. Finds exact duplicate photos &nbsp;→&nbsp; 2. Checks sharpness & brightness &nbsp;→&nbsp; "
            "3. Looks for unusual styles &nbsp;→&nbsp; 4. Checks whether labels match similar images."
            "</div>",
            unsafe_allow_html=True,
        )
        if st.button("Start Dataset Analysis", type="primary"):
            try:
                with st.status("Analyzing your dataset…", expanded=True) as status:
                    started = datetime.now(timezone.utc)
                    audit_custom_dataset(
                        current.root,
                        CUSTOM_AUDITS,
                        load_config(),
                        progress=lambda message: st.write(
                            f"{message} · {int((datetime.now(timezone.utc)-started).total_seconds())}s elapsed"
                        ),
                    )
                    status.update(label="Dataset analysis complete", state="complete")
                st.session_state["audit_success"] = current.dataset_id
                st.rerun()
            except (ValueError, OSError, FileExistsError) as error:
                st.error("Analysis could not finish. Your original files are safe and unchanged.")
                with st.expander("Advanced Details · Why analysis stopped"):
                    st.code(str(error))
        return
    if st.session_state.pop("audit_success", None) == current.dataset_id:
        st.success("Analysis complete! Review the summary cards below, then continue to Review & Clean.")
    if not current.demo and audit_manifest(current).get("schema_version", 1) < 2:
        st.warning("This dataset was checked with an earlier version. Run the full analysis for complete checks.")
        if st.button("Start Dataset Analysis", type="primary", key="rerun_full_analysis"):
            try:
                with st.status("Analyzing your dataset…", expanded=True) as status:
                    started = datetime.now(timezone.utc)
                    audit_custom_dataset(
                        current.root,
                        CUSTOM_AUDITS,
                        load_config(),
                        progress=lambda message: st.write(
                            f"{message} · {int((datetime.now(timezone.utc)-started).total_seconds())}s elapsed"
                        ),
                    )
                    status.update(label="Dataset analysis complete", state="complete")
                st.session_state["audit_success"] = current.dataset_id
                st.rerun()
            except (ValueError, OSError, FileExistsError) as error:
                st.error(f"Could not finish full analysis: {error}")
    samples, _, evidence, joined = _joined(current)
    counts = _counts(current, evidence, samples)
    st.subheader("Analysis Findings")

    dup_cnt = counts["Safe exact-copy removals"]
    lbl_cnt = counts["Possible label disagreements"]
    un_cnt = counts["Unusual images"]
    qual_cnt = counts["Image-quality warnings"]

    r1c1, r1c2 = st.columns(2)
    with r1c1:
        st.markdown(
            f"<div class='dg-finding-card'><h4>📄 Duplicate Images</h4>"
            f"<div class='dg-finding-num'>{dup_cnt:,}</div>"
            f"<p style='color:#475569;margin:0'>Redundant identical copies that can be safely removed while keeping one copy.</p></div>",
            unsafe_allow_html=True,
        )
        with st.expander("Technical details · Duplicate Images"):
            st.write(f"Total occurrences in exact-copy groups: `{(evidence.group_size > 1).sum():,}`")
            st.write(f"Conflicting-label duplicate occurrences: `{int(evidence.duplicate_conflict.sum()):,}`")
    with r1c2:
        lbl_str = f"{lbl_cnt:,}" if lbl_cnt is not None else "Unavailable"
        st.markdown(
            f"<div class='dg-finding-card'><h4>🏷️ Suspicious Labels</h4>"
            f"<div class='dg-finding-num'>{lbl_str}</div>"
            f"<p style='color:#475569;margin:0'>Images whose label differs from visually similar examples (needs human check).</p></div>",
            unsafe_allow_html=True,
        )
        with st.expander("Technical details · Suspicious Labels"):
            st_lbl, reason_lbl = check_state(current, "label_consistency")
            st.write(f"Check status: `{st_lbl}` — {reason_lbl}")

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        un_str = f"{un_cnt:,}" if un_cnt is not None else "Unavailable"
        st.markdown(
            f"<div class='dg-finding-card'><h4>✨ Unusual Images</h4>"
            f"<div class='dg-finding-num'>{un_str}</div>"
            f"<p style='color:#475569;margin:0'>Visually rare or distinct photos. Unusual images are often valid and protected.</p></div>",
            unsafe_allow_html=True,
        )
        with st.expander("Technical details · Unusual Images"):
            st_un, reason_un = check_state(current, "unusual_images")
            st.write(f"Check status: `{st_un}` — {reason_un}")
    with r2c2:
        st.markdown(
            f"<div class='dg-finding-card'><h4>📷 Dataset Quality</h4>"
            f"<div class='dg-finding-num'>{qual_cnt:,}</div>"
            f"<p style='color:#475569;margin:0'>Images flagged for blur, extreme darkness/brightness, or unreadable bytes.</p></div>",
            unsafe_allow_html=True,
        )
        with st.expander("Technical details · Dataset Quality"):
            st.write(f"Decode failures: `{int(evidence.decode_failure.sum()):,}`")
            st.write(f"Quality warning threshold: `severity >= 0.80`")

    st.caption("These findings are suggestions to review, not confirmed mistakes.")
    go("Continue to Review & Clean", "clean", primary=True, key="findings_clean")

    with st.expander("Advanced Details · Check Availability & Individual Sample Explorer"):
        if not current.demo:
            names = {"exact_copies": "Exact copies", "image_quality": "Image quality",
                     "resnet_features": "Image features", "visual_similarity": "Visual similarity",
                     "unusual_images": "Unusual images", "cluster_context": "Visual context",
                     "label_consistency": "Label consistency"}
            for key, label in names.items():
                status, reason = check_state(current, key)
                st.write(f"**{label}:** {status.replace('_', ' ').title()}" + (f" — {reason}" if reason else ""))
        choices = ["All findings", "Exact copies", "Image quality"]
        if check_state(current, "label_consistency")[0] == "AVAILABLE":
            choices.insert(2, "Label disagreements")
        if check_state(current, "unusual_images")[0] == "AVAILABLE":
            choices.append("Unusual images")
        finding = st.selectbox("Show", choices)
        filtered = joined
        if finding == "Exact copies": filtered = joined[joined.group_size > 1]
        elif finding == "Label disagreements": filtered = joined[joined.label_issue_flag] if "label_issue_flag" in joined else joined.iloc[:0]
        elif finding == "Image quality": filtered = joined[joined.quality_severity >= .8]
        elif finding == "Unusual images": filtered = joined[joined.anomaly_severity >= .8] if check_state(current, "unusual_images")[0] == "AVAILABLE" else joined.iloc[:0]
        filtered = filtered.sort_values("priority_score", ascending=False)
        if filtered.empty:
            st.info("No images match this finding.")
        else:
            labels = labels_for(current)
            rows = filtered.head(250).reset_index(drop=True)
            choice = st.selectbox("Image to inspect", range(len(rows)),
                                  format_func=lambda i: f"Image {i + 1} · {labels.get(int(rows.iloc[i].observed_label))} · {describe_issue(rows.iloc[i], custom=not current.demo)}")
            _sample_details(current, rows.iloc[choice], samples, evidence, labels)
            if st.button("Review this image"):
                st.session_state[f"review_focus_{current.dataset_id}"] = str(rows.iloc[choice].sample_id)
                st.switch_page(PAGES["clean"])


def _automatic_clean(current: Workspace, samples: pd.DataFrame, evidence: pd.DataFrame) -> None:
    st.subheader("Quick Safe Cleanup (Exact Copies Only)")
    st.write("Remove identical duplicate images automatically while keeping one copy of each. Want to inspect label suggestions and rare-pattern protections too? Open the **Smart Repair Assistant** below.")
    st.button(
        "Open Smart Repair Assistant (Predictive Safe-Repair)",
        type="primary",
        key=f"jump_psr_{current.dataset_id}",
        on_click=lambda: st.session_state.update({f"clean_view_{current.dataset_id}": "Predictive Safe-Repair Intelligence"}),
    )
    if current.version_id != "observed_v0":
        state = current_state(current, samples)
        st.success(f"You are viewing {versions_for(current.state_root, current.demo)[current.version_id]}. {int(state.selected.sum()):,} images are retained.")
        a, b = st.columns(2)
        with a: go("Download This Version", "downloads", primary=True, key="clean_download_existing")
        with b:
            st.button("Review More Samples", width="stretch",
                      on_click=lambda: st.session_state.update(
                          {f"clean_view_{current.dataset_id}": "Optional review"}))
        return
    original = load_effective_state(samples, current.state_root, "observed_v0")
    if current.demo:
        target = load_effective_state(samples, current.state_root, "midsem_v1")
        decisions = None
    else:
        decisions = safe_duplicate_decisions(samples, original)
        try:
            target, balance = preview_version(samples, current.state_root, "observed_v0", decisions)
        except ValueError as error:
            st.warning("No automatic version can be created under the saved safety rules. Review images individually or use the original dataset.")
            with st.expander("Technical reason"):
                st.code(str(error))
            return
    removed = int(original.selected.sum() - target.selected.sum())
    a, b, c = st.columns(3)
    a.metric("Before", f"{int(original.selected.sum()):,} images")
    b.metric("After safe fixes", f"{int(target.selected.sum()):,} images")
    c.metric("Redundant copies removed", f"{removed:,}")
    st.caption("Automatic label changes: 0. Original files remain unchanged. Protect class balance ✓")
    if removed == 0:
        st.info("No exact copies can be removed under the current safety rules. You can review uncertain images or download the original selection; no clean version is needed.")
    if st.button("Preview Changes", key="auto_preview"):
        st.session_state[f"show_auto_preview_{current.dataset_id}"] = True
    if st.session_state.get(f"show_auto_preview_{current.dataset_id}"):
        labels = labels_for(current)
        before = samples.observed_label.value_counts().sort_index()
        kept_ids = set(target.loc[target.selected, "sample_id"])
        after = samples.loc[samples.sample_id.isin(kept_ids)].observed_label.value_counts().reindex(before.index, fill_value=0)
        frame = pd.DataFrame({"Class": [labels[int(i)] for i in before.index],
                              "Before": before.values, "After": after.values})
        st.subheader("Before and after by class")
        st.dataframe(frame, hide_index=True, width="stretch")
        removed_ids = set(target.loc[~target.selected, "sample_id"])
        if removed_ids:
            st.write("**Example proposed removal**")
            candidate = samples.loc[samples.sample_id.isin(removed_ids)].iloc[0]
            match = samples[(samples.content_hash == candidate.content_hash) &
                            (samples.sample_id != candidate.sample_id) &
                            (samples.sample_id.isin(target.loc[target.selected, "sample_id"]))].iloc[0]
            left, right = st.columns(2)
            with left:
                st.caption("Redundant copy to exclude from the new version")
                image(current, str(candidate.relative_path_or_source_ref))
                st.write(f"{labels[int(candidate.observed_label)]} · {Path(str(candidate.relative_path_or_source_ref)).name}")
            with right:
                st.caption("Matching copy retained")
                image(current, str(match.relative_path_or_source_ref))
                st.write(f"{labels[int(match.observed_label)]} · {Path(str(match.relative_path_or_source_ref)).name}")
            with st.expander("View all proposed changes"):
                excluded = samples.loc[samples.sample_id.isin(removed_ids)]
                st.dataframe(pd.DataFrame({"File": [Path(str(ref)).name for ref in excluded.relative_path_or_source_ref],
                                           "Label": [labels[int(cls)] for cls in excluded.observed_label],
                                           "Action": "Exclude identical same-label copy"}),
                             hide_index=True, width="stretch")
        st.info("The new version stores selections and labels separately; source images and original labels are unchanged.")
    st.subheader("Create clean dataset")
    if current.demo:
        st.caption("The saved demo automatic version already contains these measured safe copy exclusions. Selecting it does not rerun the benchmark.")
        if st.button("Open Demo Clean Version", type="primary"):
            choose_version(current, "midsem_v1")
            st.session_state["clean_success"] = (current.dataset_id, "midsem_v1")
            st.switch_page(PAGES["downloads"])
    else:
        if removed == 0:
            go("Download Original Dataset", "downloads", key="auto_no_change_download")
            return
        default_name = f"Cleaned_Dataset_{datetime.now():%Y%m%d}"
        name = st.text_input("Name this clean version", value=default_name)
        with st.expander("Advanced protection settings"):
            st.caption("The class-retention safeguard stays at the backend's 10% default. This product flow does not change its scientific threshold.")
        if st.button("Create Safe Clean Version", type="primary", key="commit_automatic"):
            slug = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_-")[:18]
            if not slug:
                st.error("Enter a version name with at least one letter or number.")
            else:
                new_id = version_id(f"automatic_clean_{slug}")[:64]
                try:
                    saved = commit_version(samples, current.state_root, new_id, "observed_v0", decisions or [],
                                           config={"run_name": "custom_image_audit", "policy": "exact_byte_same_label_copy"})
                    choose_version(current, saved["version_id"])
                    st.session_state["clean_success"] = (current.dataset_id, saved["version_id"])
                    st.switch_page(PAGES["downloads"])
                except (ValueError, FileExistsError, OSError) as error:
                    st.error("The clean version could not be saved. No source files were changed. Review the safety condition below and try again.")
                    with st.expander("Technical reason"):
                        st.code(str(error))


def _review(current: Workspace, samples: pd.DataFrame, evidence: pd.DataFrame,
            joined: pd.DataFrame) -> None:
    st.subheader("Review uncertain images · optional")
    st.write("You choose how many images to inspect. Suggestions are evidence; your decisions are applied only when you create a reviewed version.")
    state = current_state(current, samples)
    candidates = joined.loc[joined.sample_id.isin(state.loc[state.selected, "sample_id"])].copy()
    if candidates.empty:
        st.info("No selected images are available for review.")
        return
    choices = [n for n in (25, 50, 100, 250, 500) if n <= len(candidates)]
    if not choices:
        choices = [len(candidates)]
    labels = {25: "25 · Quick review", 100: "100 · More thorough"}
    selected_budget = st.selectbox("How many uncertain images would you like to check?", choices + ["Custom"],
                                   index=choices.index(100) if 100 in choices else 0,
                                   format_func=lambda n: labels.get(n, str(n)))
    budget = int(st.number_input("Number of images", min_value=1, max_value=len(candidates),
                                 value=min(100, len(candidates)))) if selected_budget == "Custom" else int(selected_budget)
    queue, _ = build_review_queue(candidates, budget)
    queue_ids = queue.sample_id.tolist()
    focus = st.session_state.pop(f"review_focus_{current.dataset_id}", None)
    if focus in set(candidates.sample_id) and focus not in queue_ids:
        queue_ids.insert(0, focus)
        st.info("The selected image is outside this review list. You can still decide on it.")
    draft_key = f"product_decisions_{current.dataset_id}_{current.version_id}"
    source_hash = file_hash(current.root / ("manifests/samples.parquet" if current.demo else "samples.parquet"))
    draft: dict[str, dict] = load_draft(current.dataset_id.replace(":", "_"), current.version_id, source_hash)
    st.session_state[draft_key] = draft
    reviewed = sum(sid in set(queue.sample_id) for sid in draft)
    st.progress(reviewed / max(1, len(queue)), text=f"{reviewed} of {len(queue)} reviewed · {len(queue)-reviewed} remaining")
    st.caption("Decisions are saved locally as a draft and survive refresh. Create a reviewed version to apply them; you may skip review and download now.")
    key = f"review_image_{current.dataset_id}_{current.version_id}"
    if focus in queue_ids:
        st.session_state[key] = focus
    elif st.session_state.get(key) not in queue_ids:
        st.session_state[key] = queue_ids[0]
    labels_map = labels_for(current)
    by_id = candidates.set_index("sample_id")
    chosen = st.selectbox("Image to review", queue_ids, key=key,
                          format_func=lambda sid: f"Image {queue_ids.index(sid)+1} of {len(queue_ids)} · {labels_map.get(int(by_id.loc[sid].observed_label))} · {describe_issue(by_id.loc[sid], custom=not current.demo)}")
    position = queue_ids.index(chosen)
    a, b, c = st.columns(3)
    a.button("Previous", disabled=position == 0,
             on_click=lambda: st.session_state.update({key: queue_ids[position - 1]}))
    b.button("Next", disabled=position == len(queue_ids)-1,
             on_click=lambda: st.session_state.update({key: queue_ids[position + 1]}))
    if c.button("Skip Review & Download"):
        if current.version_id == "observed_v0":
            st.session_state["skip_original_notice"] = True
        st.switch_page(PAGES["downloads"])
    row = by_id.loc[chosen].copy()
    row["sample_id"] = chosen
    _sample_details(current, row, samples, evidence, labels_map)
    prior = draft.get(chosen)
    if prior:
        st.success(f"Your saved decision for this image: {DECISIONS[prior['action']]}.")
    st.markdown("### Your decision")
    actions = [action for action in DECISIONS
               if action != "RESTORE" and
               (action != "RELABEL" or int(row.observed_label) != unlabeled_id(current)) and
               (action != "DEDUPLICATE" or (int(row.group_size) > 1 and not bool(row.duplicate_conflict)))]
    action_key = f"review_action_{current.dataset_id}_{current.version_id}_{chosen}"
    action = st.selectbox("What should happen to this image?", actions, format_func=DECISIONS.get,
                          index=actions.index(prior["action"]) if prior and prior["action"] in actions else 0,
                          key=action_key)
    with st.form(f"review_form_{chosen}"):
        new_label = None
        if action == "RELABEL":
            classes = sorted(value for value in labels_map if value != unlabeled_id(current))
            new_label = st.selectbox("New label", classes, format_func=labels_map.get,
                                     index=classes.index(prior["new_label"]) if prior and prior.get("new_label") in classes else 0)
        if action == "DEDUPLICATE":
            st.caption("Only an exact matching copy may be removed; the version store verifies that a same-label copy remains.")
        default_reason = {"KEEP": "Other" if int(row.observed_label) == unlabeled_id(current) else "Label looks correct", "RELABEL": "Label appears incorrect",
                          "DEDUPLICATE": "Exact redundant copy", "QUARANTINE": "Poor image quality",
                          "DEFER": "Ambiguous / unsure"}.get(action, "Other")
        reason_choice = st.selectbox("Reason", REASONS,
                                     index=REASONS.index(prior["reason_choice"]) if prior and prior.get("action") == action and prior.get("reason_choice") in REASONS else REASONS.index(default_reason),
                                     key=f"reason_{current.dataset_id}_{current.version_id}_{chosen}_{action}")
        note = st.text_input("Optional note", value=prior.get("note", "") if prior else "")
        actor = st.text_input("Reviewer name", value=prior.get("actor", "You") if prior else "You",
                              help="The version history records who made each decision.")
        submitted = st.form_submit_button("Save Decision", type="primary")
    if submitted:
        if not actor.strip():
            st.error("Enter a reviewer name so this decision has an audit trail.")
        elif action == "RELABEL" and int(new_label) == int(state.set_index("sample_id").loc[chosen].effective_label):
            st.error("Choose a different label, or keep this image as it is.")
        else:
            reason = reason_choice + (f": {note.strip()}" if note.strip() else "")
            event = {"sample_id": chosen, "action": action, "actor": actor.strip(), "reason": reason,
                     "reason_choice": reason_choice, "note": note.strip()}
            if action == "RELABEL": event["new_label"] = int(new_label)
            updated = {**draft, chosen: event}
            try:
                save_draft(current.dataset_id.replace(":", "_"), current.version_id, source_hash, updated)
                draft = updated
                st.session_state[draft_key] = draft
                st.toast("Decision saved locally as a draft")
                st.rerun()
            except OSError as error:
                st.error(f"Decision could not be saved: {error}")
    with st.expander("Review list"):
        rows = []
        for index, candidate in enumerate(queue.itertuples(), 1):
            rows.append({"#": index, "Current label": labels_map.get(int(candidate.observed_label)),
                         "Main concern": describe_issue(by_id.loc[candidate.sample_id], custom=not current.demo),
                         "Priority": priority_label(float(candidate.priority_score)),
                         "Status": "Reviewed" if candidate.sample_id in draft else "Not reviewed"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if not draft:
        st.info("No decisions recorded yet. Review is optional; you can download the current version now.")
        go("Download Current Version", "downloads", key="review_skip_bottom")
        return
    events = [{key: value for key, value in event.items() if key not in {"reason_choice", "note"}}
              for event in draft.values()]
    st.subheader("Create reviewed version")
    try:
        proposed, balance = preview_version(samples, current.state_root, current.version_id, events)
    except ValueError as error:
        st.warning("These decisions cannot be saved together under the exact-copy or class-balance safety rules.")
        with st.expander("Technical reason"):
            st.code(str(error))
        return
    a, b, c = st.columns(3)
    a.metric("Images kept", f"{int(proposed.selected.sum()):,}")
    b.metric("Images excluded", f"{int((~proposed.selected).sum()):,}")
    aligned_proposed = proposed.set_index("sample_id").loc[samples.sample_id]
    c.metric("Labels changed", f"{int((aligned_proposed.effective_label.to_numpy() != samples.observed_label.to_numpy()).sum()):,}")
    st.caption("Original images and labels remain unchanged. Protect class balance is on.")
    with st.expander("Class balance and decisions"):
        st.dataframe(balance, hide_index=True, width="stretch")
        st.dataframe(pd.DataFrame(events), hide_index=True, width="stretch")
    name = st.text_input("Name this reviewed version", value=f"Reviewed_Dataset_{datetime.now():%Y%m%d}")
    if st.button("Create Reviewed Version", type="primary", disabled=bool(balance.warning.any())):
        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_-")[:18]
        if not slug:
            st.error("Enter a version name with at least one letter or number.")
        else:
            try:
                record = commit_version(samples, current.state_root, version_id(f"reviewed_clean_{slug}")[:64],
                                        current.version_id, events,
                                        config={"run_name": "demo_review" if current.demo else "custom_image_audit"})
                clear_draft(current.dataset_id.replace(":", "_"), current.version_id)
                draft.clear()
                choose_version(current, record["version_id"])
                st.session_state["clean_success"] = (current.dataset_id, record["version_id"])
                st.switch_page(PAGES["downloads"])
            except (ValueError, OSError, FileExistsError) as error:
                st.error("The reviewed version could not be saved. Your originals and earlier versions are unchanged.")
                with st.expander("Technical reason"):
                    st.code(str(error))


def clean_and_review() -> None:
    current = require_workspace(setup("Clean & Review"))
    st.title("Clean & Review")
    st.write("Preview safe automatic changes, then decide whether you want to review uncertain images.")
    if current.audit_root is None:
        st.info("Run the data check before cleaning or reviewing this dataset.")
        go("Run Data Check", "findings", primary=True)
        return
    samples, scores, evidence, joined = _joined(current)
    view_key = f"clean_view_{current.dataset_id}"
    if view_key not in st.session_state:
        st.session_state[view_key] = "Safe fixes"
    view = st.radio(
        "Choose a step",
        ["Safe fixes", "Predictive Safe-Repair Intelligence", "Optional review"],
        horizontal=True,
        key=view_key,
    )
    if view == "Safe fixes":
        _automatic_clean(current, samples, evidence)
    elif view == "Predictive Safe-Repair Intelligence":
        render_predictive_repair_section(
            current,
            samples,
            scores,
            evidence,
            labels_for(current),
            show_image_fn=image,
            version_id_fn=version_id,
            choose_version_fn=choose_version,
            unlabeled_label_id=unlabeled_id(current),
        )
    else:
        has_safe_fixes = current.demo or bool(safe_duplicate_decisions(
            samples, load_effective_state(samples, current.state_root, "observed_v0")))
        if current.version_id == "observed_v0" and has_safe_fixes:
            st.info("Apply the safe exact-copy changes first, then review the remaining images. This keeps review decisions attached to the right version.")
            st.button("Start With Safe Fixes", type="primary",
                      on_click=lambda: st.session_state.update({view_key: "Safe fixes"}))
        else:
            _review(current, samples, evidence, joined)


def _events(current: Workspace) -> list[dict]:
    if current.version_id in {"observed_v0", "midsem_v1"}:
        return []
    file = current.state_root / "endsem_versions" / current.version_id / "review_events.jsonl"
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()] if file.is_file() else []


def _lineage_events(current: Workspace) -> list[dict]:
    events = []
    version = current.version_id
    seen = set()
    while version not in {"observed_v0", "midsem_v1"} and version not in seen:
        seen.add(version)
        root = current.state_root / "endsem_versions" / version
        manifest = json_file(root / "dataset_version.json")
        file = root / "review_events.jsonl"
        events[:0] = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
        version = manifest["parent_id"]
    return events


def _download_package(current: Workspace, samples: pd.DataFrame, state: pd.DataFrame,
                      evidence: pd.DataFrame) -> bytes:
    missing = unlabeled_id(current)
    base = export_selected_zip(samples, state, image_root(current), current.version_id,
                               unlabeled_label_id=missing)
    output = io.BytesIO(base)
    labels = labels_for(current)
    source = samples.set_index("sample_id")
    readable = io.StringIO(newline="")
    writer = csv.writer(readable)
    writer.writerow(["Image file", "Label"])
    for row in state.loc[state.selected].itertuples():
        extension = Path(str(source.loc[row.sample_id, "relative_path_or_source_ref"])).suffix.lower()
        writer.writerow([f"images/{row.sample_id}{extension}", "" if missing is not None and
                         int(row.effective_label) == missing else labels.get(int(row.effective_label), str(row.effective_label))])
    with zipfile.ZipFile(output, "a", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("labels_readable.csv", readable.getvalue())
        archive.writestr("audit_report.json", json.dumps(report_payload(current, samples, state, evidence,
                                                                         _lineage_events(current)), indent=2))
        archive.writestr("review_events.jsonl", "".join(json.dumps(event, sort_keys=True) + "\n"
                                                       for event in _lineage_events(current)))
    return output.getvalue()


def downloads() -> None:
    current = require_workspace(setup("Results & Export"))
    samples = samples_for(current)
    original = current.version_id == "observed_v0"
    version_name = versions_for(current.state_root, current.demo)[current.version_id]
    st.title("Results & Export")
    if current.audit_root is None:
        st.info("Run dataset analysis before viewing results or exporting.")
        go("Analyze Dataset", "findings", primary=True)
        return
    _, evidence = evidence_for(current)
    state = current_state(current, samples)
    confirmed = st.session_state.pop("clean_success", None)
    if confirmed == (current.dataset_id, current.version_id):
        st.success("Your clean dataset version has been created! Original files remain untouched.")

    # Compute engine summary & certificates for comparison and certificate export
    labels_map = labels_for(current)
    _, _, psr_decisions, psr_scenarios, psr_certs, psr_summary = load_engine_for_workspace(current, labels_map)

    orig_count = len(samples)
    retained_count = int(state.selected.sum())
    excluded_count = int((~state.selected).sum())
    aligned_state = state.set_index("sample_id").loc[samples.sample_id]
    approved_relabels = int((aligned_state.effective_label.to_numpy() != samples.observed_label.to_numpy()).sum())
    human_review_count = int((state.status == "DEFER").sum()) if not original else int(psr_summary["requires_human_review"])

    st.markdown(f"**Current Version:** {version_name} · **Dataset:** {current.name}")

    # Side-by-side Original vs Cleaned Statistics Cards
    c_orig, c_clean = st.columns(2)
    with c_orig:
        st.markdown(
            f"<div class='dg-finding-card'><h4>Original Dataset</h4>"
            f"<div class='dg-finding-num'>{orig_count:,} images</div>"
            f"<p style='color:#475569;margin:0'>Flagged for review: {psr_summary['total_suspicious_images']:,} · "
            f"Exact copies in groups: {int((evidence.group_size > 1).sum()):,}</p></div>",
            unsafe_allow_html=True,
        )
    with c_clean:
        status_cls = "dg-status-green" if not original else ""
        st.markdown(
            f"<div class='dg-status-card {status_cls}'><h4>Cleaned / Current Version</h4>"
            f"<div class='dg-finding-num'>{retained_count:,} images</div>"
            f"<p style='margin:0'>Excluded: {excluded_count:,} · Approved label updates: {approved_relabels:,} · "
            f"Sent to human review: {human_review_count:,}</p></div>",
            unsafe_allow_html=True,
        )

    # Dataset Quality Comparison (Measured counts vs Simulated estimates)
    st.subheader("Dataset Quality Comparison")
    dup_before = int(samples.duplicated("content_hash", keep=False).sum())
    selected_ids = set(state.loc[state.selected, "sample_id"].astype(str))
    dup_after = int(samples.loc[samples.sample_id.isin(selected_ids)].duplicated("content_hash", keep=False).sum())
    q1, q2, q3 = st.columns(3)
    q1.metric("Images Retained", f"{retained_count:,} / {orig_count:,}")
    q2.metric("Redundant Duplicate Entries Remaining", f"{dup_after:,} (was {dup_before:,})")
    q3.metric("Rare Patterns Protected", f"{psr_summary['protected_rare_pattern']:,}")
    st.caption(
        "**Measured vs. Simulated:** The image, duplicate, and label-change counts above are **measured** on your saved dataset version. "
        "Pre-repair diversity and accuracy forecasts shown under Advanced Details are **simulated estimates**, not measured classifier scores."
    )

    # Downloads: Dataset ZIP + Repair Evidence Certificates
    st.subheader("Download Cleaned Dataset & Evidence Certificates")
    prepared_key = f"product_package_{current.dataset_id}_{current.version_id}"
    if st.button("Prepare Original Dataset Download" if original else "Prepare Clean Dataset Download",
                 type="secondary" if original else "primary"):
        try:
            with st.spinner("Packaging images, labels, and audit report…"):
                st.session_state[prepared_key] = _download_package(current, samples, state, evidence)
            st.success("Dataset ZIP package is ready to download.")
        except (ValueError, OSError, zipfile.BadZipFile) as error:
            st.error("Could not prepare download package. Your original files are untouched.")
            with st.expander("Advanced Details · Packaging error"):
                st.code(str(error))
    package = st.session_state.get(prepared_key)
    if package:
        filename = re.sub(r"[^a-z0-9-]+", "-", current.name.lower()).strip("-")[:40]
        suffix = "original" if original else "restored" if "Restored" in version_name else "cleaned"
        st.download_button(
            "Download Original Dataset" if original else "Download Cleaned Dataset",
            package,
            file_name=f"{filename}_{suffix}_{datetime.now():%Y-%m-%d}.zip",
            mime="application/zip",
            type="primary",
        )

    cert_c1, cert_c2 = st.columns(2)
    cert_c1.download_button(
        "Download Repair Evidence Certificate (JSON)",
        data=certificates_to_json(psr_certs).encode("utf-8"),
        file_name=f"repair_certificate_{current.dataset_id.replace(':', '_')}_{current.version_id}.json",
        mime="application/json",
        width="stretch",
    )
    cert_c2.download_button(
        "Download Repair Evidence Certificate (CSV)",
        data=certificates_to_csv(psr_certs).encode("utf-8"),
        file_name=f"repair_certificate_{current.dataset_id.replace(':', '_')}_{current.version_id}.csv",
        mime="text/csv",
        width="stretch",
    )

    # Quick Rollback Option
    if not original:
        st.divider()
        st.subheader("Restore Original Dataset (Rollback)")
        st.write("Need to undo changes? Restore the original selection as a new version without losing history.")
        confirm_rb = st.checkbox("Confirm restoring original selection and labels", value=False, key="results_confirm_rollback")
        if st.button("Restore Original Version", disabled=not confirm_rb, key="results_rollback_btn"):
            try:
                new_ver = rollback_version(
                    samples,
                    current.state_root,
                    version_id("restored_selection"),
                    current.version_id,
                    "observed_v0",
                    actor="User (Results page rollback)",
                    reason="Restored original dataset from Results & Export",
                    config={"run_name": "demo" if current.demo else "custom_image_audit"},
                )
                choose_version(current, new_ver["version_id"])
                st.success(f"Restored original selection in `{new_ver['version_id']}`.")
                st.rerun()
            except (ValueError, OSError, FileExistsError) as error:
                st.error(f"Could not restore original version: {error}")

    with st.expander("Advanced Details · Audit Report & Simulated Pre-Repair Forecast"):
        report = report_payload(current, samples, state, evidence, _lineage_events(current))
        st.download_button("Download Audit Report", json.dumps(report, indent=2).encode("utf-8"),
                           file_name=f"dataguard_audit_{current.version_id}.json", mime="application/json")
        st.markdown("**Simulated Counterfactual Forecast (Not Measured Model Accuracy)**")
        st.dataframe(
            psr_scenarios[["scenario", "retained_samples", "image_diversity_score", "rare_pattern_retention_rate", "predicted_accuracy_delta", "result_type"]],
            hide_index=True,
            width="stretch",
        )
    a, b = st.columns(2)
    with a: go("Back to Review & Clean", "clean", key="download_review")
    with b: go("View Version History", "history", key="download_history")


def _history_rows(current: Workspace, samples: pd.DataFrame) -> pd.DataFrame:
    versions = versions_for(current.state_root, current.demo)
    rows = []
    for version, name in versions.items():
        if version == "observed_v0":
            rows.append({"Version": name, "Created from": "—", "Images": len(samples),
                         "Changes": "Original data", "Created": "Original", "version_id": version})
            continue
        if version == "midsem_v1":
            manifest = json_file(FINAL / "versions/v1/dataset_version.json")
            rows.append({"Version": name, "Created from": "Original Dataset",
                         "Images": len(manifest["selected_sample_ids"]),
                         "Changes": f"{len(manifest['excluded_sample_ids']):,} redundant copies excluded",
                         "Created": "Saved demo", "version_id": version})
            continue
        record = json_file(current.state_root / "endsem_versions" / version / "dataset_version.json")
        parent = versions.get(record["parent_id"], "Original Dataset")
        rows.append({"Version": name, "Created from": parent, "Images": record["selected_count"],
                     "Changes": f"{record['event_count']:,} recorded change(s)",
                     "Created": human_date(record["created_at"]), "version_id": version})
    return pd.DataFrame(rows)


def history_and_help() -> None:
    current = setup("History & Help")
    st.title("History & Help")
    st.write("See saved dataset versions, restore an earlier selection, or learn how DataGuard works.")
    if current:
        samples = samples_for(current)
        st.subheader("My Dataset Versions" if not current.demo else "Demo Dataset Versions")
        rows = _history_rows(current, samples)
        st.dataframe(rows.drop(columns="version_id"), hide_index=True, width="stretch")
        selected = st.selectbox("Version to inspect", rows.version_id.tolist(),
                                index=rows.version_id.tolist().index(current.version_id),
                                format_func=versions_for(current.state_root, current.demo).get)
        if selected != current.version_id:
            if st.button("Open This Version"):
                choose_version(current, selected)
                st.rerun()
        else:
            go("Download This Version", "downloads", primary=True, key="history_download")
        if current.version_id not in {"observed_v0", "midsem_v1"}:
            with st.expander("What changed in this version"):
                events = _events(current)
                if events:
                    labels = labels_for(current)
                    st.dataframe(pd.DataFrame([{
                        "Decision": DECISIONS.get(event.get("action"), "Restore prior selection"),
                        "Previous label": labels.get(int(event["old_label"])) if event.get("old_label") is not None else "—",
                        "New label": labels.get(int(event["new_label"])) if event.get("new_label") is not None else "—",
                        "Reason": event["reason"], "Reviewer": event["actor"]}
                        for event in events]), hide_index=True, width="stretch")
                else:
                    st.write("No individual review decisions were needed for this version.")
                with st.expander("Technical record"):
                    st.json(json_file(current.state_root / "endsem_versions" / current.version_id / "dataset_version.json"))
        if len(rows) > 1:
            with st.expander("Before-and-after version comparison"):
                ver_options = rows.version_id.tolist()
                v_before = st.selectbox("Before version", ver_options, index=0,
                                        format_func=versions_for(current.state_root, current.demo).get,
                                        key="compare_before_version")
                v_after = st.selectbox("After version", ver_options,
                                       index=ver_options.index(current.version_id),
                                       format_func=versions_for(current.state_root, current.demo).get,
                                       key="compare_after_version")
                diff = compare_versions(samples, current.state_root, v_before, v_after)
                d1, d2, d3, d4 = st.columns(4)
                d1.metric("Before Selected", f"{diff['before_selected_count']:,}")
                d2.metric("After Selected", f"{diff['after_selected_count']:,}")
                d3.metric("Relabeled", f"{diff['relabeled_count']:,}")
                d4.metric("Total Sample Diffs", f"{diff['total_changed_samples']:,}")
                cls_cmp = diff["class_comparison"].copy()
                labels_map = labels_for(current)
                cls_cmp["Class"] = cls_cmp["class_id"].map(lambda c: labels_map.get(int(c), str(c)))
                st.dataframe(cls_cmp[["Class", "before_count", "after_count", "delta"]], hide_index=True, width="stretch")
                if not diff["sample_diffs"].empty:
                    st.dataframe(diff["sample_diffs"].head(100), hide_index=True, width="stretch")
            with st.expander("Restore an earlier selection"):
                st.write("Restore creates a new version based on an earlier selection. It never erases history or source images.")
                options = [value for value in rows.version_id if value != current.version_id]
                restore = st.selectbox("Selection to restore", options,
                                       format_func=versions_for(current.state_root, current.demo).get)
                reviewer = st.text_input("Your name", value="You", key="restore_name")
                reason = st.text_input("Reason for restoring", value="Return to an earlier selection")
                confirm_restore = st.checkbox("Confirm creating a new restored dataset version", value=False, key="confirm_restore_version")
                if st.button("Create Restored Version", disabled=not confirm_restore):
                    try:
                        new = rollback_version(samples, current.state_root, version_id("restored_selection"),
                                               current.version_id, restore, actor=reviewer, reason=reason,
                                               config={"run_name": "demo" if current.demo else "custom_image_audit"})
                        choose_version(current, new["version_id"])
                        st.session_state["restore_success"] = new["version_id"]
                        st.rerun()
                    except (ValueError, OSError, FileExistsError) as error:
                        st.error("Restore could not be saved. Your existing versions remain unchanged.")
                        with st.expander("Technical reason"):
                            st.code(str(error))
        if st.session_state.pop("restore_success", None) == current.version_id:
            st.success("Earlier selection restored as a new version. It is now active.")
    else:
        st.info("No dataset is selected yet. Add one to see its version history.")
    st.divider()
    st.subheader("How DataGuard Works")
    st.markdown("""1. **Add a dataset ZIP.** DataGuard looks for class folders or CSV labels inside it; a separate CSV is optional. Validation checks every selected image before accepting the dataset.
2. **Run Data Check.** Available checks look for exact copies, image-quality concerns, visual similarity, unusualness and possible label disagreement.
3. **Preview safe changes.** DataGuard proposes removal only for identical, same-label copies when another copy remains and class balance is protected.
4. **Review if you want.** You decide uncertain labels or exclusions; an inspection priority is not proof of an error.
5. **Save and download.** Each version stores selections and label overlays without editing original images.""")
    st.markdown("### Why human review exists")
    st.write("A model suggestion, an unusual image or a quality warning can be valid. A person decides whether to relabel or exclude these samples.")
    st.markdown("### What DataGuard never changes automatically")
    st.write("It does not automatically relabel images or remove visually similar images. Conflicting labels on identical files require review.")
    st.markdown("### What reversible means")
    st.write("Source images and observed labels stay intact. Saving or restoring creates another version; earlier selections remain available.")
    st.markdown("### What the research experiments mean")
    st.write("Research results come from controlled CIFAR-10 and CIFAR-10N runs. They are not accuracy measurements for an uploaded dataset.")
    st.markdown("### Current limitations")
    st.write("Small or difficult datasets may lack reliable label-consistency or unusualness checks. Uploaded data has no known correct answers, so benchmark precision, recall and accuracy cannot be calculated. This local app does not provide user accounts or server-scale job management.")
    with st.expander("Plain-language glossary"):
        st.markdown("**Current label:** the label supplied with the image.  \n**Model suggestion:** a held-out model's likely class; it needs human verification.  \n**Exact copy:** byte-identical image file.  \n**Similar image:** visually close in feature space, not proof of duplication.  \n**Unusual image:** different from common patterns; it may still be valid.  \n**Review priority:** order to inspect, not error probability.  \n**Safe fix:** a conservative, validated automatic change.  \n**Dataset version:** a saved selection and label overlay, separate from originals.")
    with st.expander("Methods and safeguards"):
        st.write("Exact-byte SHA-256 hashes group uploaded copies. When feasible, custom and benchmark audits use frozen ResNet-18 image features, grouped out-of-fold logistic regression, Cleanlab label evidence, PCA and Isolation Forest, and cosine similarity. Missing score components are omitted and available weights are renormalized. The version store verifies same-label copy retention and per-class exclusion limits.")
    go("Explore Research & Validation", "research", key="history_research")


def research_and_validation() -> None:
    setup("Research & Validation")
    st.title("Research & Validation")
    st.info("These controlled experiments evaluate DataGuard. They are not results for your uploaded dataset.")
    st.write("Explore the final benchmark, human-label noise, review efficiency, evidence sources and an earlier experiment.")
    tabs = st.tabs(["Final Benchmark", "Human Label Noise", "How Much Review?",
                    "What Each Signal Contributes", "Previous Experiment",
                    "Predictive Safe-Repair", "Technical Method"])
    aggregate_file = FINAL / "downstream/metrics/aggregate.json"
    aggregate = {row["condition"]: row for row in json_file(aggregate_file)} if aggregate_file.is_file() else {}
    with tabs[0]:
        st.subheader("Controlled benchmark result")
        st.markdown("**What this experiment shows:** Under this controlled benchmark, the automatically cleaned DataGuard training version achieved higher mean test accuracy than the observed noisy-data condition across three paired runs.")
        st.write("Known problems were intentionally added to CIFAR-10 training data. The same classifier was trained on each saved condition and evaluated on the untouched test set.")
        if not aggregate:
            st.info("The saved final benchmark is not available in this installation.")
        else:
            observed = aggregate["observed"]["mean_accuracy"]
            automatic = aggregate["dataguard_automatic"]["mean_accuracy"]
            a, b = st.columns(2)
            a.metric("Before automatic cleaning", f"{observed:.2%}")
            b.metric("After safe copy removal", f"{automatic:.2%}")
            st.write(f"**Observed difference:** {100*(automatic-observed):+.2f} percentage points.")
            st.caption("This is the mean difference under the current three-seed controlled protocol with matched optimizer-update budgets. It is descriptive and does not by itself establish statistical significance.")
            names = {"observed": "Observed noisy data", "random_matched": "Random matched removal",
                     "cleanlab_only": "Cleanlab-only", "dataguard_automatic": "DataGuard automatic"}
            frame = pd.DataFrame([{"Condition": names[key], "Mean accuracy": aggregate[key]["mean_accuracy"],
                                   "Accuracy SD": aggregate[key]["std_accuracy"],
                                   "Mean macro F1": aggregate[key]["mean_macro_f1"]}
                                  for key in names])
            st.dataframe(frame.style.format({"Mean accuracy": "{:.2%}", "Accuracy SD": "{:.2%}",
                                             "Mean macro F1": "{:.2%}"}), hide_index=True, width="stretch")
            st.write(f"**Clean reference:** {aggregate['clean_reference']['mean_accuracy']:.2%} mean accuracy. Its small difference from DataGuard automatic is within run variation; this is not evidence that DataGuard beats clean data.")
            with st.expander("Research-only oracle-assisted simulation"):
                st.warning("RESEARCH ONLY · Benchmark Oracle Simulation uses evaluator-only correct answers to estimate an idealized review outcome. It is not a real human-reviewed dataset or a normal product version.")
                st.metric("Saved mean test accuracy", f"{aggregate['oracle_assisted_reviewed']['mean_accuracy']:.2%}")
                st.caption("The saved simulation starts from the final benchmark's automatic selection. Its internal parent ID is historical and does not refer to the separate archived Mid-Sem experiment.")
    with tabs[1]:
        st.subheader("Human label noise")
        st.write("**What this test asks:** Can DataGuard find human-provided labels that disagree with CIFAR-10 reference labels?")
        st.write("CIFAR-10N provides several label sets from human annotators. These results measure detection of disagreement with CIFAR-10 reference labels, not model test accuracy.")
        st.caption("Aggregate combines annotations; Worst is a more error-prone annotator; Random 1–3 are three separate annotators. Disagreement is an evaluation target, not proof that a human label is objectively wrong.")
        cifar_root = ROOT / "artifacts/endsem/cifar10n/final"
        rows = []
        for variant in ("aggregate", "worst", "random1", "random2", "random3"):
            file = cifar_root / variant / "metrics/cifar10n_detector.json"
            if file.is_file():
                result = json_file(file)["detector_label_metrics"]
                rows.append({"Variant": variant.title().replace("Random", "Random "),
                             "Reference disagreements": result["known_label_issues"],
                             "Flagged": result["flagged"], "Precision": result["precision"],
                             "Recall": result["recall"], "F1": result["f1"]})
        if rows:
            st.dataframe(pd.DataFrame(rows).style.format({"Precision": "{:.1%}", "Recall": "{:.1%}",
                                                          "F1": "{:.1%}"}), hide_index=True, width="stretch")
            st.write("**What we observed:** Detection results differ across the five label sets. They measure reference-label disagreement, not a model's test accuracy or proof that an annotator is wrong.")
            st.caption("The five variants have different label-noise levels, so their metrics should be read separately.")
        else:
            st.info("Saved CIFAR-10N results are unavailable locally.")
    with tabs[2]:
        st.subheader("How much review is useful?")
        st.write("This is a controlled research experiment. It does not mean every user should review exactly this many images.")
        st.write("In a controlled study, known issues found among the top 25, 50, 100, 250 and 500 ranked images were compared with a class-matched random queue. This does not prescribe a universal review size.")
        file = ROOT / "artifacts/endsem/review_budget/final/mixed_issues_v1/report.json"
        if file.is_file():
            frame = pd.DataFrame(json_file(file)["budgets"])
            view = frame[["budget", "condition", "found_issues", "precision_at_budget"]].copy()
            view.columns = ["Images inspected", "Queue", "Known issues found", "Issue yield"]
            st.dataframe(view.style.format({"Issue yield": "{:.1%}"}), hide_index=True, width="stretch")
            st.plotly_chart(px.line(frame, x="budget", y="found_issues", color="condition", markers=True,
                                    labels={"budget": "Images inspected", "found_issues": "Known issues found",
                                            "condition": "Queue"}), width="stretch")
            downstream = file.parent / "budget_downstream.json"
            if downstream.is_file():
                st.caption("A separate one-seed exploratory retraining used evaluator-assisted corrections at each budget. Its non-monotonic result is not human review or a three-seed conclusion.")
        else:
            st.info("Saved review-efficiency results are unavailable locally.")
    with tabs[3]:
        st.subheader("What each signal contributes")
        st.write("This experiment ranks the review queue using one evidence type at a time. It measures review usefulness, not full CNN performance for each component.")
        st.write("Ablation study: each saved evidence signal ranked the top 100 images alone, then the combined ranking was compared. This is a review-queue study, not separate classifier training per signal.")
        file = ROOT / "artifacts/endsem/final/report/ablation_results.json"
        if file.is_file():
            names = {"label_only": "Label check only", "duplicate_only": "Duplicate check only",
                     "anomaly_only": "Unusualness only", "quality_only": "Image quality only",
                     "full": "All signals combined"}
            rows = [{"Evidence": names.get(row["condition"], row["condition"]),
                     "Known issues found": int(row["found_issues"]),
                     "Valid images at risk if all excluded": int(row["known_valid_excluded"]),
                     "Queue issue yield": row["precision_at_budget"]}
                    for row in json_file(file)["component_study"]]
            st.dataframe(pd.DataFrame(rows).style.format({"Queue issue yield": "{:.1%}"}),
                         hide_index=True, width="stretch")
            st.caption("A signal can be useful for finding candidates while still being unsafe as an automatic deletion rule. Exclusion counts here are hypothetical.")
        else:
            st.info("Saved component-study results are unavailable locally.")
    with tabs[4]:
        st.subheader("Earlier Mid-Sem experiment")
        st.warning("ARCHIVED · separate preliminary project milestone, not the current final benchmark")
        file = ROOT / "artifacts/midsem/demo_run/metrics/comparison.json"
        if file.is_file():
            saved = {row["condition"]: row for row in json_file(file)}
            st.write("A smaller 5,250-entry setup used one seed and five training epochs. Its duplicate-focused selection did not improve classifier accuracy.")
            a, b, c = st.columns(3)
            a.metric("Original reference", f"{saved['original']['accuracy']:.2%}")
            b.metric("Observed issue data", f"{saved['corrupted']['accuracy']:.2%}")
            c.metric("Archived DataGuard selection", f"{saved['cleaned']['accuracy']:.2%}")
            st.write("The archived selection performed worse than the observed-data condition. It is retained for transparency. The later final benchmark uses a larger sample, matched updates, three paired seeds and stronger comparisons; the two runs are not directly interchangeable.")
        else:
            st.info("Frozen Mid-Sem metrics are unavailable locally.")
    with tabs[5]:
        st.subheader("Predictive Safe-Repair Intelligence Experiments")
        psr_report = ROOT / "artifacts/predictive_repair/experiment_results.json"
        if not psr_report.is_file():
            st.info("Run `python scripts/run_predictive_repair_experiments.py` to generate reproducible Predictive Safe-Repair experimental comparisons.")
        else:
            exp = json_file(psr_report)
            st.success(f"Measured experimental run: `{exp['benchmark_name']}` · Seeds: {exp['seeds']} · Training budget: {exp['training_budget_description']}")
            st.caption("REAL MEASURED RESULTS (SmallCNN on untouched 10,000-image CIFAR-10 test set) vs. SIMULATED counterfactual estimates.")
            cond_rows = exp.get("downstream_summary", [])
            if cond_rows:
                st.markdown("**1. Measured Downstream Classifier Comparison (Mean ± SD)**")
                ds_df = pd.DataFrame(cond_rows)
                st.dataframe(ds_df, hide_index=True, width="stretch")
            safety_rows = exp.get("safety_and_calibration_metrics", [])
            if safety_rows:
                st.markdown("**2. Repair Safety, Rare-Pattern Retention & Human Workload Metrics**")
                st.dataframe(pd.DataFrame(safety_rows), hide_index=True, width="stretch")
            cal = exp.get("confidence_calibration", {})
            if cal:
                st.markdown("**3. Decision Confidence Calibration**")
                c1, c2, c3 = st.columns(3)
                c1.metric("Decision Accuracy (Suspicious)", f"{cal.get('overall_decision_accuracy', 0):.2%}")
                c2.metric("Expected Calibration Error (ECE)", f"{cal.get('ece', 0):.4f}")
                c3.metric("Brier Score", f"{cal.get('brier_score', 0):.4f}")
                if cal.get("bins"):
                    st.dataframe(pd.DataFrame(cal["bins"]), hide_index=True, width="stretch")
            sim_rows = exp.get("simulated_counterfactual_scenarios", [])
            if sim_rows:
                st.markdown("**4. Pre-Repair Simulated Counterfactual Forecast (Not Measured CNN)**")
                st.dataframe(pd.DataFrame(sim_rows), hide_index=True, width="stretch")
            plots_dir = ROOT / "artifacts/predictive_repair/plots"
            plot_files = [plots_dir / name for name in ("downstream_accuracy_f1.png", "safety_and_rare_retention.png", "confidence_calibration.png") if (plots_dir / name).is_file()]
            if plot_files:
                st.markdown("**5. Experimental Figures**")
                for pcol, pfile in zip(st.columns(len(plot_files)), plot_files):
                    pcol.image(str(pfile), caption=pfile.stem.replace("_", " ").title())
            rest = exp.get("restoration_verification", {})
            st.caption(f"Dataset restoration round-trip check: {rest.get('status', 'not run')} (exact_state_restored={rest.get('exact_state_restored')})")
    with tabs[6]:
        st.subheader("Technical method")
        st.write("DataGuard combines SHA-256 exact-file hashes, frozen ResNet-18 features, grouped out-of-fold logistic regression and Cleanlab label evidence, PCA/Isolation Forest unusualness, cosine neighbors and image-quality checks. A weighted score ranks review; it is not an error probability.")
        scoring = load_config()["scoring"]
        st.caption("Review-priority weights from the saved configuration: " + ", ".join(
            f"{name} {scoring[f'{name}_weight']:.0%}" for name in
            ("label", "anomaly", "duplicate", "quality")) +
            f". Review threshold: {scoring['review_threshold']}. Missing signals are excluded and available weights are renormalized.")
        st.write("The final benchmark uses 40,000 source images plus 2,000 added exact copies, separate detector-development and model-validation images, and the untouched 10,000-image CIFAR-10 test set. All primary model conditions use the same SmallCNN and 800 optimizer updates across paired seeds 42, 123 and 777.")
        st.write("Custom uploads also attempt frozen features, visual neighbors, unusualness, visual context and grouped OOF/Cleanlab label evidence where the dataset supports them. Check availability is recorded for each run. New reviewer versions have no classifier result unless evaluated separately.")
        report = ROOT / "artifacts/endsem/final/report/final_results.json"
        if report.is_file():
            st.download_button("Download Technical Report", report.read_bytes(), file_name="dataguard_final_results.json",
                               mime="application/json")
