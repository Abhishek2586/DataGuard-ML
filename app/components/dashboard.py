"""Artifact-driven review interface; never fits models or reads benchmark truth."""
import json
import os
from pathlib import Path
import sys

import pandas as pd
import plotly.express as px
from PIL import Image
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from dataguard.contracts.schemas import CLASS_NAMES
from dataguard.utils.paths import image_path
from dataguard.utils.run_info import saved_run_details
from components.training_curves import read_training_curves, curve_series, COLORS
DISPLAY_CLASSES = [name.title() for name in CLASS_NAMES]

TEAL = "#087f8c"
CONDITIONS = {"original": "Original Data", "corrupted": "Test-Issue Dataset", "cleaned": "DataGuard Version"}
ACTIONS = {"KEEP": "Keep in Dataset", "REVIEW": "Needs Review", "DEDUPLICATE": "Remove Redundant Copy", "QUARANTINE": "Exclude From This Version"}
EXPLANATIONS = {
    "LABEL_MODEL_DISAGREEMENT": "The independent model check suggests a different label. Its suggestion may be wrong.",
    "EXACT_DUPLICATE": "An identical image appears more than once in the dataset.",
    "HIGH_ANOMALY": "This image differs from common visual patterns. Unusual images can still be valid.",
    "LOW_IMAGE_QUALITY": "This image crossed the current quality-warning threshold.",
    "POSSIBLE_NEAR_DUPLICATE": "A nearby image has high feature similarity; inspect it visually.",
    "LABEL_CONFLICT_IN_DUPLICATE_GROUP": "Identical images have different current labels.",
    "DECODE_FAILURE": "The image could not be decoded.",
}
CSS = """
<style>
.block-container{max-width:1440px;padding-top:1.8rem;padding-bottom:2.5rem}
h1{letter-spacing:-.045em;font-weight:750} h2,h3{letter-spacing:-.025em}
[data-testid="stSidebar"]{border-right:1px solid #dde5ec}
[data-testid="stMetric"]{border:1px solid #dde5ec;border-radius:14px;padding:18px;background:var(--secondary-background-color)}
[data-testid="stMetricLabel"]{font-weight:600}
[data-testid="stMetricLabel"]{min-height:2.6rem;align-items:flex-start}
[data-testid="stMetricLabel"] p{white-space:normal!important;overflow:visible!important;text-overflow:clip!important}
[data-testid="stMetricValue"]{font-variant-numeric:tabular-nums}
[data-testid="stExpander"]{border-radius:12px}
.dg-eyebrow{color:#087f8c;font-size:.78rem;font-weight:750;letter-spacing:.14em;text-transform:uppercase;margin-bottom:.5rem}
.dg-lead{font-size:1.1rem;line-height:1.65;max-width:850px;margin-bottom:1.5rem}
.dg-step{border-left:3px solid #087f8c;padding:.3rem 0 .3rem 1rem;margin:.5rem 0 1rem}
.dg-step strong{display:block;margin-bottom:.3rem}
.dg-stepgrid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:.65rem;margin:1rem 0 1.4rem}
.dg-stepcard{border:1px solid #dde5ec;border-radius:12px;padding:.8rem;font-size:.88rem;line-height:1.35;background:var(--secondary-background-color)}
.dg-stepcard b{color:#087f8c;margin-right:.3rem}
.dg-cardgrid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.65rem;margin:.7rem 0 1rem}
.dg-card{border:1px solid #dde5ec;border-radius:12px;padding:.7rem .85rem;background:var(--secondary-background-color);min-width:0}
.dg-card small{display:block;color:#587181;font-size:.76rem;margin-bottom:.35rem}
.dg-card strong{display:block;font-size:1.02rem;line-height:1.3;overflow-wrap:anywhere}
[data-testid="stAppDeployButton"]{display:none}
@media(max-width:1200px){
 .block-container{padding-left:1.25rem;padding-right:1.25rem}
 [data-testid="stHorizontalBlock"]{flex-wrap:wrap}
 [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{flex:1 1 220px;min-width:220px}
 [data-testid="stMetricValue"]{font-size:1.8rem}
}
@media(max-width:600px){
 [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{flex-basis:100%;min-width:0}
 h1{font-size:2rem}
 .dg-stepgrid,.dg-cardgrid{grid-template-columns:repeat(2,minmax(0,1fr))}
}
</style>
"""


@st.cache_data
def table(path: str, modified: int) -> pd.DataFrame:
    return pd.read_parquet(path)


def read_table(run: Path, relative: str) -> pd.DataFrame:
    path = run / relative
    return table(str(path), path.stat().st_mtime_ns)


def read_json(run: Path, relative: str):
    return json.loads((run / relative).read_text())


def require(run, *files):
    missing = [name for name in files if not (run / name).exists()]
    if missing:
        st.info("Some analysis results are not available for this dataset yet. This view cannot be shown until they are saved.")
        with st.expander("Technical Details · missing analysis files"):
            st.code("\n".join(missing))
        st.stop()


def run_directory() -> Path:
    configured = os.environ.get("DATAGUARD_RUN")
    if configured:
        path = Path(configured)
        run = path if path.is_absolute() else ROOT / path
    else:
        frozen = ROOT / "artifacts/midsem/demo_run"
        run = frozen if frozen.exists() else ROOT / "artifacts/midsem"
    if not (run / "run_manifest.json").exists():
        st.info("No saved analysis is available yet. Analyze a dataset before opening these results.")
        with st.expander("Technical Details · analysis setup"):
            st.code("python scripts/run_midsem_all.py", language="bash")
        st.stop()
    return run


def setup(title: str, step: int, description: str):
    st.set_page_config(page_title="DataGuard ML" if title == "DataGuard ML" else f"{title} · DataGuard ML", page_icon="🛡️", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    run = run_directory()
    manifest = read_json(run, "run_manifest.json")
    with st.sidebar:
        st.title("🛡️ DataGuard ML")
        st.caption("Understand and improve your image data")
        st.divider()
        st.markdown("**Current Dataset**")
        st.write(manifest["config"]["dataset"]["name"].upper().replace("CIFAR10", "CIFAR-10"))
        st.markdown("**Analysis**")
        st.write("Analysis Complete" if manifest["state"] == "complete" else manifest["state"].replace("_", " ").title())
        st.caption("Saved Analysis Run")
        st.markdown("**Dataset Version**")
        st.write("Dataset Version 1" if (run / "versions/v1/dataset_version.json").exists() else "Not saved yet")
        st.divider()
        st.caption("DataGuard ML keeps original data unchanged and stores dataset decisions separately.")
        with st.expander("Terms in plain language"):
            st.markdown("**Training entry:** one row used for training. Repeated copies count separately.\n\n**Review Priority:** which images to inspect sooner, not the probability of an error.\n\n**Independent Model Check:** a suggestion from a model that did not train on this image or its exact copies.\n\n**Dataset Version:** a saved selection of images and decisions; original data stays unchanged.")
    st.markdown('<div class="dg-eyebrow">DataGuard ML / Image dataset auditing</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="dg-lead">{description}</div>', unsafe_allow_html=True)
    return run, manifest


def chart(figure):
    figure.update_layout(template="plotly_white", font=dict(family="Arial", size=13), margin=dict(l=12, r=12, t=30, b=12), legend_title_text="", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(figure, width="stretch", config={"displaylogo": False})


def show_image(reference, width=240):
    try:
        with Image.open(image_path(reference)) as image:
            st.image(image, width=width)
    except (OSError, ValueError) as error:
        st.warning("This image cannot be displayed. Its saved analysis is still available.")
        with st.expander("Technical Details · image file"):
            st.code(str(error))


def evidence_messages(row):
    codes = list(row.explanation_codes)
    if not codes:
        st.caption("No warning crossed its current threshold. Low Review Priority does not guarantee a correct image or label.")
    for code in codes:
        st.markdown("• " + EXPLANATIONS.get(code, code.replace("_", " ").capitalize()))


def ranked_samples(run):
    require(run, "evidence/evidence.parquet", "scores/scores.parquet")
    evidence = read_table(run, "evidence/evidence.parquet")
    scores = read_table(run, "scores/scores.parquet")
    ranked = evidence.merge(scores[["sample_id", "priority_score", "suggested_action"]], on="sample_id", validate="one_to_one").sort_values("priority_score", ascending=False)
    return evidence, scores, ranked


def sample_label(frame, sid):
    row = frame.loc[sid]
    return f"Image {sid.rsplit('_', 1)[-1]} · {DISPLAY_CLASSES[int(row.observed_label)]} · Review Priority {row.priority_score:.1f}"


def how_it_works():
    st.subheader("How DataGuard ML works")
    stages = [
        ("Analyze images", "Start with the saved analysis of your training data."),
        ("Find candidates", "Look for label disagreements, repeated images and unusual patterns."),
        ("Review evidence", "See the image and the reasons it deserves attention."),
        ("Choose what to keep", "Keep uncertain examples or safely remove redundant copies."),
        ("Save a dataset version", "Record a selection without changing the original data."),
        ("Compare model results", "Check how the same classifier performed with each dataset."),
    ]
    for start in (0, 3):
        for col, (title, explanation) in zip(st.columns(3), stages[start:start+3]):
            with col:
                st.markdown(f"<div class='dg-step'><strong>{title}</strong>{explanation}</div>", unsafe_allow_html=True)


def overview():
    run, _ = setup("DataGuard ML", 1, "Understand your training data before your model learns from it.")
    st.write("DataGuard ML examines image datasets for suspicious labels, repeated images, unusual samples and image-quality problems. It explains why a sample needs attention and helps create a traceable dataset version without modifying the original data.")
    require(run, "scores/audit_summary.json", "versions/v1/dataset_version.json")
    summary = read_json(run, "scores/audit_summary.json")
    version = read_json(run, "versions/v1/dataset_version.json")
    decisions = version["decision_summary"]
    st.subheader(f"Your current dataset · {summary['dataset']}")
    st.caption("Saved analysis results are loaded. Each repeated copy is counted as a separate training entry.")
    cards = [
        ("Images Analyzed", f"{summary['observed_occurrences']:,}", "Training entries checked, including repeated copies."),
        ("Need Attention", f"{decisions.get('REVIEW', 0):,}", "Kept in the dataset but recommended for review."),
        ("Redundant Copies Removed", f"{decisions.get('DEDUPLICATE', 0):,}", "Exact copies excluded while keeping a matching image."),
        ("Images in Current Version", f"{len(version['selected_sample_ids']):,}", "Training entries selected for Dataset Version 1."),
    ]
    for col, (title, value, explanation) in zip(st.columns(4), cards):
        col.metric(title, value, help=explanation)
        col.caption(explanation)
    health, meaning = st.columns([1, 2])
    health.metric("Dataset Health / 100", f"{summary['heuristic_trust_index']:.2f}", help="A summary of the current audit signals, not a probability of correctness.")
    with meaning:
        st.markdown("**An audit indicator, not a guarantee**")
        st.write("Dataset Health summarizes the current analysis signals. It cannot certify that every image or label is correct.")
        with st.expander("How was Dataset Health calculated?"):
            st.write("100 minus the mean heuristic review-priority score. The original saved value is displayed without changing its formula.")
    st.subheader("What did DataGuard notice?")
    signals = [
        ("Possible label issues", "cleanlab_label_flags", "Label-review candidates, not confirmed label errors."),
        ("Images with exact copies", "exact_duplicate_occurrences", "Counts both representatives and copies; this is not the number removed."),
        ("Unusual samples", "high_anomaly", "Unusual visual patterns can still be valid examples."),
        ("Image quality warnings", "low_quality", "Images crossing the current quality-warning threshold."),
    ]
    st.dataframe(pd.DataFrame([(name, summary["signal_counts"].get(key, "Unavailable"), meaning) for name, key, meaning in signals], columns=["Finding", "Training entries", "What it means"]), hide_index=True, width="stretch")
    st.caption("One image can have several warnings. Adding these counts would count some images more than once.")
    st.subheader("What actions were taken?")
    st.write(f"Dataset Version 1 leaves out {len(version['excluded_sample_ids']):,} training entries. Images marked Needs Review stay selected with their current labels. Automatic label correction is not enabled.")
    st.dataframe(pd.DataFrame([(ACTIONS.get(key, key), value) for key, value in decisions.items()], columns=["Decision", "Training entries"]), hide_index=True, width="stretch")
    if (run / "metrics/comparison.json").exists():
        results = read_json(run, "metrics/comparison.json")
        baseline = next((r for r in results if r["condition"] == "corrupted"), None)
        selected = next((r for r in results if r["condition"] == "cleaned"), None)
        st.subheader("What happened to the model?")
        if baseline and selected:
            delta = (selected["accuracy"] - baseline["accuracy"]) * 100
            st.write(f"The saved DataGuard version reached {selected['accuracy']:.2%} test accuracy, compared with {baseline['accuracy']:.2%} for the test-issue dataset.")
            st.caption("Removing repeated copies did not improve accuracy in this run." if delta < 0 else "This single experiment does not establish a guaranteed improvement.")
    how_it_works()
    st.subheader("What would you like to do next?")
    next_steps = st.columns(3)
    for col, path, label, icon in [
        (next_steps[0], "pages/5_Dataset.py", "Understand the dataset", "🗂️"),
        (next_steps[1], "pages/2_Evidence_Explorer.py", "Inspect a sample", "🔎"),
        (next_steps[2], "pages/3_Review_and_Repair.py", "Review & clean", "📋"),
    ]:
        with col:
            st.page_link(path, label=label, icon=icon)
    st.page_link("pages/4_Experiment_Comparison.py", label="Explore model results", icon="📊")


def dataset():
    run, _ = setup("Dataset", 2, "See what data were analyzed and how Dataset Version 1 was created.")
    require(run, "scores/audit_summary.json", "manifests/data_protocol.json", "manifests/samples.parquet", "versions/v1/dataset_version.json")
    summary = read_json(run, "scores/audit_summary.json")
    protocol = read_json(run, "manifests/data_protocol.json")
    samples = read_table(run, "manifests/samples.parquet")
    version = read_json(run, "versions/v1/dataset_version.json")
    st.subheader("Original Dataset")
    st.markdown(f"**{summary['dataset']}**")
    st.write("CIFAR-10 contains small colour images from ten categories, including Airplane, Automobile, Bird, Cat and Truck. Each source image is 32 × 32 pixels.")
    st.subheader("Data Used in This Analysis")
    base = summary["audit_base_size"]
    total = summary["observed_occurrences"]
    st.markdown(f"**{base:,} source images + {total-base:,} repeated entries = {total:,} images analyzed**")
    st.caption("A repeated copy counts as another training occurrence even when its image content is identical.")
    st.subheader("Test Issues Added for Evaluation")
    st.write("Problems were intentionally added to this experiment so detection could be evaluated. These are test conditions, not confirmed findings from the analysis.")
    settings = [("Changed Labels", "label_flip_rate", "Labels intentionally changed to test whether the system could notice them."),
                ("Blurred Images", "degraded_image_rate", "Images intentionally blurred to test image-quality analysis."),
                ("Repeated Images", "exact_duplicate_rate", "Exact copies added to test duplicate detection.")]
    for col, (label, key, explanation) in zip(st.columns(3), settings):
        value = round(base * protocol["corruption"][key])
        col.metric(label, f"{value:,}", help="Base-image count from the saved test protocol.")
        col.caption(explanation)
    st.caption("Changed-label and blur counts refer to source images. A repeated copy can inherit a changed label or blur, so affected training-entry counts differ.")
    st.subheader("How are the categories balanced?")
    counts = samples.observed_label.value_counts().reindex(range(len(DISPLAY_CLASSES)), fill_value=0).rename_axis("Class").reset_index(name="Training entries")
    counts["Class"] = counts.Class.map(dict(enumerate(DISPLAY_CLASSES)))
    chart(px.bar(counts, x="Class", y="Training entries", color_discrete_sequence=[TEAL], text_auto=True))
    st.caption("The chart uses current labels and includes repeated copies. It does not assume that every current label is correct.")
    st.subheader("Separate data for checking the classifier")
    st.write(f"{protocol['validation_size']:,} clean images outside the analysis pool were reserved for validation. The same {protocol['test_size']:,} untouched test images were used to compare the trained classifiers.")
    st.subheader("Dataset Version 1")
    st.write(f"{len(version['selected_sample_ids']):,} training entries remain selected; {len(version['excluded_sample_ids']):,} are left out. Original images and labels are preserved.")
    with st.expander("Technical Details · dataset protocol"):
        st.caption("Synthetic benchmark corruptions are defined in the saved protocol. Benchmark truth remains separate from detector input and is not read by this page.")
        st.json(protocol)
    st.page_link("pages/2_Evidence_Explorer.py", label="Inspect samples and available evidence", icon="🔎")


def sample_checks(row):
    st.subheader("Why does this sample deserve attention?")
    items = [
        ("Label Check", f"{row.label_quality:.0%} confidence", "How strongly the independent model check supports the current label."),
        ("Duplicate Check", "Exact Copy Found" if row.group_size > 1 else "Similar Image Found" if "POSSIBLE_NEAR_DUPLICATE" in row.explanation_codes else "No Exact Match", "Identical image content appears elsewhere." if row.group_size > 1 else "Similar images need visual inspection; similarity is not proof of a copy."),
        ("Unusualness", f"{row.anomaly_severity*100:.0f} / 100", "How different the image looks from common visual patterns. Unusual images may still be useful."),
        ("Image Quality", f"{row.quality_severity*100:.0f} / 100", "Strength of blur or extreme-brightness concern; a larger value deserves closer inspection."),
    ]
    for col, (title, value, explanation) in zip(st.columns(4), items):
        with col:
            st.markdown(f"**{title}**")
            st.markdown(f"### {value}")
            st.caption(explanation)
    st.caption("These checks guide attention. They do not confirm a wrong label or an unusable image.")


def explorer():
    run, manifest = setup("Inspect a Sample", 3, "Select an image to understand why it needs attention. Look at the evidence before deciding what to keep.")
    evidence, _, ranked = ranked_samples(run)
    c1, c2 = st.columns(2)
    choice = c1.selectbox("Class", ["All classes"] + CLASS_NAMES, format_func=lambda x: x.title() if x != "All classes" else x)
    action = c2.selectbox("Recommended action", ["All actions"] + list(ACTIONS), format_func=lambda x: ACTIONS.get(x, x))
    if choice != "All classes":
        ranked = ranked[ranked.observed_label == CLASS_NAMES.index(choice)]
    if action != "All actions":
        ranked = ranked[ranked.suggested_action == action]
    st.caption(f"{len(ranked):,} matching training entries · highest Review Priority first")
    if ranked.empty:
        st.info("No images match these filters. Try another class or action.")
        return
    indexed = ranked.set_index("sample_id")
    sid = st.selectbox("Image to inspect", ranked.sample_id.tolist(), format_func=lambda x: sample_label(indexed, x))
    st.session_state["inspected_sample"] = sid
    row = indexed.loc[sid]
    left, right = st.columns([1, 2])
    with left:
        with st.container(border=True):
            show_image(row.relative_path_or_source_ref, 260)
            st.caption("Source image: 32 × 32 pixels, enlarged for inspection.")
    with right:
        st.markdown(f"**Current Label:** {DISPLAY_CLASSES[int(row.observed_label)]}")
        st.caption("The label currently assigned to this image.")
        st.markdown(f"**Model Suggestion:** {DISPLAY_CLASSES[int(row.top_probable_label)]}")
        st.caption("The class the independent model check considers most likely. Its suggestion may be incorrect.")
        st.markdown(f"**Recommended Action:** {ACTIONS.get(row.suggested_action, row.suggested_action)}")
        st.metric("Review Priority / 100", f"{row.priority_score:.2f}", help="Higher values mean this sample deserves attention sooner, not that it is probably wrong.")
        st.caption("This is not the probability that the sample is wrong.")
        evidence_messages(row)
    sample_checks(row)
    st.subheader("Compare with similar images")
    st.caption("Visual similarity compares image features, not the probability of an identical image. Inspect the content and current labels together.")
    lookup = evidence.set_index("sample_id")
    for start in range(0, len(row.nearest_neighbor_ids), 5):
        columns = st.columns(5)
        for column, neighbor_id, sim in zip(columns, row.nearest_neighbor_ids[start:start+5], row.nearest_neighbor_similarities[start:start+5]):
            neighbor = lookup.loc[neighbor_id]
            with column:
                show_image(neighbor.relative_path_or_source_ref, 130)
                st.markdown(f"**{DISPLAY_CLASSES[int(neighbor.observed_label)]}**")
                st.caption(f"Visual Similarity: {float(sim)*100:.1f}%")
    st.page_link("pages/3_Review_and_Repair.py", label="Review this sample and record a decision", icon="📋")
    with st.expander("How was this calculated? · Technical Details"):
        weights = manifest["config"]["scoring"]
        st.write(f"Review Priority = 100 × ({weights['label_weight']} × L + {weights['anomaly_weight']} × A + {weights['duplicate_weight']} × D + {weights['quality_weight']} × Q)")
        st.caption("L: label inconsistency; A: anomaly severity; D: duplicate evidence; Q: quality severity. Available weights are renormalized for missing components. This is a heuristic priority, not calibrated risk.")
        st.markdown("**Image Features:** frozen ResNet-18 produces 512-dimensional features. **Unusualness:** PCA reduces features to 64 dimensions, then Isolation Forest scores are normalized. **Similar Image Group:** MiniBatchKMeans gives context, not a semantic class.")
        st.markdown("**Independent Model Check:** out-of-fold predictions using StratifiedGroupKFold; StandardScaler and Logistic Regression are fitted separately per fold. Exact-copy families stay together. **Label Confidence:** Cleanlab self-confidence from out-of-fold predicted probabilities.")
        st.caption("Image Quality uses Laplacian variance for blur, grayscale brightness for exposure, and a decode-failure check. Visual Similarity is cosine similarity between normalized image features, multiplied by 100 for display; it is not calibrated likeness.")
        st.write(f"Similar Image Group: {int(row.cluster_id)} (cluster ID). Exact-copy representative: {row.representative_id}.")
        st.code(sid, language=None)
    with st.expander("View Raw Evidence · independent model probabilities"):
        require(run, "evidence/oof_predictions.parquet")
        oof = read_table(run, "evidence/oof_predictions.parquet").set_index("sample_id").loc[sid]
        chart(px.bar(pd.DataFrame({"Class": DISPLAY_CLASSES, "Probability": [oof[f"p_class_{i}"] for i in range(len(DISPLAY_CLASSES))]}), x="Class", y="Probability", range_y=[0, 1], color_discrete_sequence=[TEAL]))
        st.caption(f"OOF held-out fold {int(oof.fold_id)} excludes this image and its exact copies from training. Current Label is stored as observed_label.")
        st.dataframe(pd.DataFrame({"Field": row.index.astype(str), "Value": [str(x) for x in row.values]}), hide_index=True, width="stretch")


def review():
    from dataguard.repair.preview import preview_version
    from dataguard.repair.export_version import export_version
    run, manifest = setup("Review & Clean", 4, "Choose what to keep, explain your decision, and save a new dataset version without changing original images.")
    evidence, scores, queue = ranked_samples(run)
    require(run, "manifests/samples.parquet")
    samples = read_table(run, "manifests/samples.parquet")
    if st.session_state.get("review_run") != str(run):
        st.session_state["review_overrides"] = {}
        st.session_state["review_run"] = str(run)
    st.session_state.setdefault("review_overrides", {})
    st.info("Keep in Dataset and Needs Review both keep the image selected. Remove a redundant copy only when an identical image with the same current label remains. Original data is never deleted.")
    with st.expander("What does each decision mean?"):
        st.markdown("**Keep in Dataset:** no change required.\n\n**Needs Review:** keep the image and current label while someone inspects it.\n\n**Remove Redundant Copy:** leave this training entry out only when an identical matching-label copy remains.\n\n**Exclude From This Version:** leave the image out of the saved selection, without deleting it.\n\nSaving a selection does not correct labels or retrain the classifier.")
    st.subheader("1. Inspect & record a decision")
    indexed = queue.set_index("sample_id")
    sample_ids = queue.sample_id.tolist()
    inspected = st.session_state.get("inspected_sample")
    initial = sample_ids.index(inspected) if inspected in sample_ids else 0
    sid = st.selectbox("Sample to review", sample_ids, index=initial, format_func=lambda x: sample_label(indexed, x))
    row = indexed.loc[sid]
    left, right = st.columns([1, 2])
    with left:
        show_image(row.relative_path_or_source_ref, 240)
        st.markdown(f"**Current Label: {DISPLAY_CLASSES[int(row.observed_label)]}**")
        st.caption(f"Model Suggestion: {DISPLAY_CLASSES[int(row.top_probable_label)]} · may be incorrect")
        st.caption("Independent Model Check: this image and its exact copies were not used to train the model making this suggestion.")
    with right:
        st.markdown(f"**Review Priority: {row.priority_score:.2f} / 100 · Recommended Action: {ACTIONS[row.suggested_action]}**")
        evidence_messages(row)
        st.caption(f"Duplicate Check: {int(row.group_size)} matching training entries, including this image.")
        if row.group_size > 1:
            with st.expander("Compare the exact copies"):
                family = evidence[evidence.content_hash == row.content_hash]
                for member in family.head(5).itertuples():
                    st.caption(f"Current Label: {DISPLAY_CLASSES[int(member.observed_label)]}")
                    show_image(member.relative_path_or_source_ref, 130)
                st.caption("Identical images with different labels need inspection. Saving a version checks that a matching-label copy remains.")
        saved = st.session_state.review_overrides.get(sid)
        if saved:
            st.caption(f"Your saved session decision: {ACTIONS[saved['action']]} — {saved['reason']}")
        with st.form("review_decision"):
            options = list(ACTIONS)
            action = st.selectbox("Decision", options, index=options.index(saved["action"] if saved else row.suggested_action), format_func=lambda x: ACTIONS[x], key=f"review_action_{sid}")
            reason = st.text_input("Reason (required)", help="Record what you inspected and why this selection is appropriate.", key=f"review_reason_{sid}")
            if st.form_submit_button("Save session decision", type="primary"):
                if not reason.strip():
                    st.error("Please enter a reason explaining your decision.")
                else:
                    st.session_state.review_overrides[sid] = {"action": action, "reason": reason.strip()}
                    st.success("Your decision is recorded for this session. Save a new dataset version below to keep it.")
    with st.expander("Browse the ranked queue"):
        page = int(st.number_input("Queue page", min_value=1, max_value=max(1, (len(queue)+49)//50), value=1))
        display = queue.iloc[(page-1)*50:page*50][["sample_id", "observed_label", "priority_score", "suggested_action"]].copy()
        display.observed_label = display.observed_label.map(dict(enumerate(DISPLAY_CLASSES)))
        display.suggested_action = display.suggested_action.map(ACTIONS)
        st.dataframe(display.rename(columns={"sample_id": "Sample", "observed_label": "Current Label", "priority_score": "Review Priority / 100", "suggested_action": "Recommended Action"}), hide_index=True, width="stretch")
    decisions = scores[["sample_id", "suggested_action"]].rename(columns={"suggested_action": "action"}).copy()
    for sample, event in st.session_state.review_overrides.items():
        decisions.loc[decisions.sample_id == sample, "action"] = event["action"]
    cap = manifest["config"]["review"]["max_auto_exclusion_fraction_per_class"]
    preview = preview_version(samples, decisions, cap)
    st.divider()
    st.subheader("2. Preview the proposed selection")
    cols = st.columns(3)
    cols[0].metric("Images to Keep", f"{int(preview.retained.sum()):,}")
    cols[1].metric("Images Left Out", f"{int(preview.excluded.sum()):,}")
    cols[2].metric("Your session decisions", len(st.session_state.review_overrides))
    st.caption(f"Class Balance Protection: leave out no more than {cap:.0%} of any current category. Exact-copy safety is checked again when saving.")
    view = preview.copy()
    view["Class"] = view.observed_label.map(dict(enumerate(DISPLAY_CLASSES)))
    display_view = view.rename(columns={"retained": "Images to Keep", "excluded": "Images Left Out"})
    chart(px.bar(display_view.melt(id_vars="Class", value_vars=["Images to Keep", "Images Left Out"], var_name="Selection", value_name="Training entries"), x="Class", y="Training entries", color="Selection", color_discrete_map={"Images to Keep": TEAL, "Images Left Out": "#d69e36"}, barmode="stack"))
    if preview.warning.any():
        st.warning("Too many images from one category would be left out. Change your decisions before saving this version.")
    with st.expander("Class-by-class counts"):
        st.dataframe(view[["Class", "original", "retained", "excluded", "excluded_fraction", "warning"]].rename(columns={"original": "Before", "retained": "Images to Keep", "excluded": "Images Left Out", "excluded_fraction": "Fraction Left Out", "warning": "Balance Warning"}), hide_index=True, width="stretch")
    st.subheader("3. Save a new dataset version")
    st.caption("Dataset Version 1 and its measured results stay unchanged. A new version needs a separate classifier evaluation before it has model results.")
    live = ROOT / manifest["config"]["artifact_root"]
    versions = live / "versions"
    existing = sorted(p.name for p in versions.iterdir() if p.is_dir()) if versions.exists() else []
    version_id = st.text_input("New version name", value="review_v2", help="Use letters, digits, underscores or hyphens. Existing versions cannot be overwritten.")
    if version_id in existing:
        st.caption(f"A dataset version named {version_id} already exists. Choose another version name.")
    if st.button("Save New Dataset Version", type="primary", disabled=bool(preview.warning.any()) or version_id in existing):
        try:
            result = export_version(samples, scores, live, manifest["config"], version_id, st.session_state.review_overrides)
            st.success(f"Saved {result['version_id']}: {len(result['selected_sample_ids']):,} training entries selected. Original images and existing model results are unchanged.")
            with st.expander("Technical Details · saved Dataset Record"):
                st.json(result)
        except (ValueError, FileExistsError, OSError) as error:
            message = str(error)
            if isinstance(error, FileExistsError):
                st.error("A dataset version with this name already exists. Choose another version name.")
            elif "Unsafe version ID" in message:
                st.error("Use a version name containing only letters, digits, underscores or hyphens.")
            elif "deduplication" in message:
                st.error("This copy cannot be removed safely. Keep an identical image with the same label, and check any label conflicts.")
            elif "retention" in message:
                st.error("Too many images from one category would be left out. Revise your decisions before saving.")
            else:
                st.error("This dataset version could not be saved. Check your decisions and the technical details below.")
            with st.expander("Technical Details · save error"):
                st.code(message)
    with st.expander("Technical Details · session decisions and saved files"):
        st.caption("Session decisions are temporary until you save a dataset version. Shared multi-user review is not available.")
        st.json(st.session_state.review_overrides)
        st.code(str(versions), language=None)
    st.page_link("pages/4_Experiment_Comparison.py", label="See Model Results for Dataset Version 1", icon="📊")


def comparison():
    run, manifest = setup("Model Results", 5, "See how the same image classifier performed with different versions of the training data.")
    final_aggregate = ROOT / "artifacts/endsem/final/mixed_issues_v1/downstream/metrics/aggregate.json"
    if final_aggregate.is_file():
        st.info("The three-seed comparison is available in Benchmark Evaluation. The results below are from the earlier saved experiment.")
        st.page_link("pages/8_Final_Evaluation.py", label="Open three-seed benchmark results", icon="📈")
    require(run, "metrics/comparison.json")
    results = read_json(run, "metrics/comparison.json")
    if not results:
        st.info("Model results are not available yet for this dataset.")
        return
    st.subheader("What is being compared?")
    descriptions = [
        ("Original Data", "Source CIFAR-10 images and labels before controlled test issues were added."),
        ("Test-Issue Dataset", "Training data with intentionally changed labels, blurred images and repeated copies."),
        ("DataGuard Version", "Dataset Version 1 after the current selection policy removed verified redundant copies."),
    ]
    for col, (title, meaning) in zip(st.columns(3), descriptions):
        with col:
            st.markdown(f"**{title}**")
            st.caption(meaning)
    st.subheader("How many test images were classified correctly?")
    frame = pd.DataFrame(results)
    frame["Dataset"] = frame.condition.map(CONDITIONS).fillna(frame.condition)
    for col, result in zip(st.columns(len(results)), results):
        col.metric(CONDITIONS.get(result["condition"], result["condition"]), f"{result['accuracy']:.2%}", help=f"Correct predictions on {result['evaluation_size']:,} separate test images.")
    st.caption("Accuracy means the percentage of test images assigned the correct class. The original source labels are used for the reference experiment, never as detector evidence.")
    corrupted, cleaned = frame[frame.condition == "corrupted"], frame[frame.condition == "cleaned"]
    st.subheader("What happened?")
    if len(corrupted) == len(cleaned) == 1 and corrupted.iloc[0].seed == cleaned.iloc[0].seed:
        delta = (cleaned.iloc[0].accuracy - corrupted.iloc[0].accuracy) * 100
        if delta < 0:
            st.info(f"The current DataGuard version did not improve test accuracy in this experiment. It was {abs(delta):.2f} percentage points lower than the test-issue dataset.")
        elif delta > 0:
            st.info(f"The DataGuard version was {delta:.2f} percentage points higher in this experiment. A single run does not establish a guaranteed improvement.")
        else:
            st.info("The DataGuard version and the test-issue dataset had the same test accuracy in this experiment.")
    st.write("This version mainly removes repeated images. It does not correct suspicious labels, and blurred images are still retained. Removing duplicates alone did not establish a reliable performance benefit; this run does not tell us the cause of the accuracy difference.")
    st.caption(f"Earlier saved experiment: {len(set(frame.seed))} training seed(s), {manifest['config']['training']['epochs']} training epochs. The separate benchmark page shows the paired comparison when its saved artifacts are available.")
    fig = px.bar(frame, x="Dataset", y="accuracy", range_y=[0, 1], color_discrete_sequence=[TEAL], labels={"accuracy": "Test accuracy"}, text=frame.accuracy.map(lambda x: f"{x:.2%}"))
    fig.update_yaxes(tickformat=".0%")
    chart(fig)
    st.subheader("Training Progress")
    try:
        curves, missing_logs = read_training_curves(run, results)
    except (ValueError, OSError) as error:
        st.warning("The saved training logs could not be displayed. Model results above remain available.")
        with st.expander("Technical Details · training log error"):
            st.code(str(error))
    else:
        if missing_logs:
            st.info("Some training-progress logs are missing. Only available saved series are shown.")
            with st.expander("Technical Details · missing training logs"):
                st.code("\n".join(missing_logs))
        if not curves.empty:
            curves["Dataset"] = curve_series(curves)
            epochs = sorted(curves.epoch.unique())
            st.write(f"These curves show how the models changed during the {len(epochs)} recorded training epochs.")
            st.caption("Validation images were kept separate from training. These preliminary curves do not establish statistical significance.")
            st.markdown("**Validation Accuracy During Training**")
            accuracy_curve = px.line(curves, x="epoch", y="validation_accuracy", color="Dataset", markers=True, color_discrete_map=COLORS, labels={"epoch": "Epoch", "validation_accuracy": "Validation Accuracy"}, range_y=[0, 1])
            accuracy_curve.update_yaxes(tickformat=".0%")
            accuracy_curve.update_xaxes(dtick=1)
            chart(accuracy_curve)
            st.caption("Percentage of separate validation images recognized correctly after each epoch.")
            st.markdown("**Training Loss**")
            loss_curve = px.line(curves, x="epoch", y="training_loss", color="Dataset", markers=True, color_discrete_map=COLORS, labels={"epoch": "Epoch", "training_loss": "Training Loss"})
            loss_curve.update_yaxes(rangemode="tozero")
            loss_curve.update_xaxes(dtick=1)
            chart(loss_curve)
            st.caption("The error the model minimized on its training data. Lower training loss alone does not guarantee better test accuracy.")
            with st.expander("Technical Details · saved epoch logs"):
                st.dataframe(curves.drop(columns="Dataset"), hide_index=True, width="stretch")
    st.subheader("Which categories were easier to recognize?")
    chosen = st.selectbox("Training dataset", range(len(results)), format_func=lambda i: CONDITIONS.get(results[i]["condition"], results[i]["condition"]))
    metrics = results[chosen]
    st.caption("For each category, this chart shows how many of its test images were recognized correctly.")
    fig = px.bar(pd.DataFrame({"Class": DISPLAY_CLASSES, "Recognized correctly": metrics["per_class_recall"]}), x="Class", y="Recognized correctly", range_y=[0, 1], color_discrete_sequence=[TEAL])
    fig.update_yaxes(tickformat=".0%")
    chart(fig)
    with st.expander("Technical Details · confusion matrix and exact metrics"):
        st.caption("Actual classes are on rows, predicted classes on columns. Diagonal cells are correct predictions.")
        chart(px.imshow(metrics["confusion_matrix"], x=DISPLAY_CLASSES, y=DISPLAY_CLASSES, text_auto=True, color_continuous_scale="Teal", labels={"x": "Predicted class", "y": "Actual class", "color": "Test images"}, aspect="auto"))
        st.dataframe(frame[["Dataset", "seed", "training_size", "evaluation_size", "accuracy", "macro_precision", "macro_recall", "macro_f1"]], hide_index=True, width="stretch")
        st.caption("Macro F1 averages the class-wise balance of precision and recall, giving each class equal weight.")
    with st.expander("Method Details · comparison protocol and detector benchmarks"):
        st.markdown("All conditions use the same SmallCNN, Adam optimizer, normalization, epochs, initialization seed, validation set and official test membership. Final checkpoints are used without test-based selection. Training sizes differ, so fixed epochs do not mean identical optimizer-update counts. One seed and five epochs cannot establish statistical significance or a causal explanation for the accuracy difference.")
        st.json({k: v for k, v in metrics.items() if k != "confusion_matrix"})
        if (run / "metrics/detector_metrics.json").exists():
            st.caption("Detector benchmarks are separate from CNN accuracy. Duplicate flags cover all group members while truth marks appended copies, so duplicate precision has a target-definition mismatch.")
            st.json(read_json(run, "metrics/detector_metrics.json"))
    st.download_button("Download Saved Model Results", json.dumps(results, indent=2), file_name="comparison.json", mime="application/json")
    st.page_link("pages/8_Final_Evaluation.py", label="See final benchmark evaluation", icon="📊")
    st.page_link("pages/6_Versions_Details.py", label="View saved versions and current limitations", icon="🗃️")


def versions_details():
    run, manifest = setup("Versions & Details", 6, "See what each saved dataset selection contains, while the original images stay unchanged.")
    require(run, "versions/v1/dataset_version.json")
    current = run / "versions/v1/dataset_version.json"
    live = ROOT / manifest["config"]["artifact_root"] / "versions"
    records = {"Dataset Version 1": current}
    if live.exists():
        for path in sorted(live.glob("*/dataset_version.json")):
            if path.parent.name != "v1":
                records[f"Saved Version · {path.parent.name}"] = path
    chosen = st.selectbox("Saved dataset version", list(records))
    path = records[chosen]
    record = json.loads(path.read_text())
    st.subheader(chosen)
    st.caption("Dataset Version 1 is the selection linked to the current model comparison. Other saved versions do not automatically have model results.")
    cols = st.columns(3)
    cols[0].metric("Images in This Version", f"{len(record['selected_sample_ids']):,}")
    cols[1].metric("Images Left Out", f"{len(record['excluded_sample_ids']):,}")
    cols[2].metric("Label Changes", len(record["label_overrides"]))
    st.write("A dataset version records which training entries were selected, left out, and why. Original image files and labels are preserved. An existing version cannot be overwritten.")
    st.dataframe(pd.DataFrame([(ACTIONS.get(key, key), count) for key, count in record["decision_summary"].items()], columns=["Decision", "Training entries"]), hide_index=True, width="stretch")
    st.page_link("pages/3_Review_and_Repair.py", label="Review images and create another version", icon="📋")
    with st.expander("Reproducibility & Run Details"):
        details = saved_run_details(run, manifest)
        st.write("**Analysis status:**", details["status"].title())
        st.write("**Saved run:** Current saved analysis")
        st.write("**Random seed:**", details["random_seed"])
        st.write("**Dataset version:**", chosen)
        st.write("**Execution device:**", details["device"])
        st.write("**Run date/time (UTC):**", details["created_at"])
        st.write("**Completed (UTC):**", details["completed_at"])
        st.caption(details["reproducibility"])
        with st.expander("Technical Details · environment and provenance"):
            st.json(details)
            st.caption(f"{details['checksum_records']} artifact checksum records are present. The launcher verifies them before starting; the UI shows recorded validation status, not a new live checksum verification.")
            if details["last_execution"] is None:
                st.caption("Total execution and individual stage durations were not recorded in this historical manifest. Timestamp spans can include pauses and retries and are not presented as measured execution time.")
    st.subheader("Earlier Saved Run")
    st.markdown("- Inspect label suggestions, exact copies, unusual samples and image quality.\n- Protect category balance before saving a selection.\n- Compare the historical one-seed classifier results for Dataset Version 1.")
    st.subheader("Beyond This Historical Run")
    st.write("The Audit Workspace adds persistent decisions, custom dataset import and rollback. The separate Benchmark Evaluation page shows final-scale results when saved locally. Neither run establishes a general performance guarantee or a completed human-review pilot.")
    st.page_link("pages/7_Audit_Workspace.py", label="Open Audit Workspace", icon="🧭")
    with st.expander("Technical Details · Dataset Record and reproducibility"):
        st.caption("Stored internally as a version manifest. IDs, hashes and internal paths are retained here for reproducibility, not used as product branding.")
        detail = {k: v for k, v in record.items() if k not in ["selected_sample_ids", "excluded_sample_ids"]}
        st.json(detail)
        st.code(str(path.relative_to(ROOT)), language=None)
        st.json({"run_id": manifest["run_id"], "config_hash": manifest["config_hash"], "state": manifest["state"], "config": manifest["config"]})
        if (run / "metrics/validation_report.json").exists():
            st.json(read_json(run, "metrics/validation_report.json"))
    st.download_button("Download Dataset Record", json.dumps(record, indent=2), file_name=f"{record['version_id']}_dataset_record.json", mime="application/json")
