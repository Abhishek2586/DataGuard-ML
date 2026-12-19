"""Generate faculty review figures and reports from measured artifacts."""
import json
import shutil
import textwrap
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataguard.utils.config import ROOT
from dataguard.utils.paths import image_path
from dataguard.contracts.schemas import CLASS_NAMES

def generate_review_assets(root, config):
    destination = ROOT / "review_assets" / ("midsem" if config["dataset"]["subset_size"] == 5000 else config["run_name"])
    destination.mkdir(parents=True, exist_ok=True)
    samples = pd.read_parquet(root / "manifests/samples.parquet")
    evidence = pd.read_parquet(root / "evidence/evidence.parquet")
    scores = pd.read_parquet(root / "scores/scores.parquet")
    preview = pd.read_parquet(root / "versions/v1/class_retention.parquet")
    comparison = json.loads((root / "metrics/comparison.json").read_text())
    summary = json.loads((root / "scores/audit_summary.json").read_text())
    validation = json.loads((root / "metrics/validation_report.json").read_text())
    detector = json.loads((root / "metrics/detector_metrics.json").read_text())
    truth = pd.read_parquet(ROOT / "data/evaluator_only" / f"{config['run_name']}_truth.parquet")
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(destination / name, dpi=150, facecolor="white")
        plt.close(fig)
    def text_figure(name, title, lines):
        fig, ax = plt.subplots(figsize=(12, 7))
        ax.axis("off")
        ax.text(.02, .95, title, fontsize=22, fontweight="bold", va="top")
        ax.text(.02, .82, "\n\n".join(textwrap.fill(str(x), 95) for x in lines), fontsize=13, va="top", linespacing=1.5)
        save(fig, name)
    text_figure("01_architecture.png", "DataGuard ML — evidence-guided dataset auditing", ["CIFAR-10 → deterministic audit subset → controlled corruption → frozen ResNet-18 embeddings", "Decoded pixel hashes + cosine neighbors + Isolation Forest + cluster context + duplicate-aware OOF logistic regression / Cleanlab", "ID-keyed evidence → transparent priority score → class retention preview → reversible selection manifest", "Same CNN recipe: original reference / corrupted / cleaned → untouched official test predictions → measured dashboard", "Hidden benchmark truth is used only by evaluation. Original dataset bytes and observed labels are preserved."])
    fig, ax = plt.subplots(figsize=(12, 6))
    counts = samples.observed_label.value_counts().reindex(range(10), fill_value=0)
    ax.bar(CLASS_NAMES, counts, color="#0e7490")
    ax.set(title=f"Observed audit pool: {len(samples):,} occurrences / {config['dataset']['subset_size']:,} source images", ylabel="Observed occurrences")
    ax.tick_params(axis="x", rotation=35)
    save(fig, "02_dataset_summary.png")
    joined = truth.merge(samples, on="sample_id")
    fig, axes = plt.subplots(1, 3, figsize=(12, 5))
    for ax, family in zip(axes, ["label_flip", "exact_duplicate", "degradation"]):
        row = joined[joined.issue_types.map(lambda x: family in x)].iloc[0]
        with Image.open(image_path(row.relative_path_or_source_ref)) as image:
            ax.imshow(image)
        ax.set_title(f"{family}\nObserved: {CLASS_NAMES[row.observed_label]}\nBenchmark reference: {CLASS_NAMES[row.reference_label]}", fontsize=11)
        ax.axis("off")
    fig.suptitle("Evaluator-only controlled corruption examples", fontsize=16)
    save(fig, "03_corruption_examples.png")
    text_figure("04_truth_isolation.png", "Artifact validation", [f"{key}: {value}" for key, value in validation.items()])
    duplicate = evidence[evidence.group_size > 1].iloc[0]
    group = evidence[evidence.duplicate_group_id == duplicate.duplicate_group_id]
    fig, axes = plt.subplots(1, len(group), figsize=(4 * len(group), 4), squeeze=False)
    for ax, row in zip(axes.flat, group.itertuples()):
        with Image.open(image_path(row.relative_path_or_source_ref)) as image:
            ax.imshow(image)
        ax.set_title(f"{row.sample_id}\n{CLASS_NAMES[row.observed_label]}", fontsize=10)
        ax.axis("off")
    save(fig, "05_duplicate_example.png")
    candidate = evidence[evidence.model_disagreement].sort_values("label_quality").iloc[0]
    fig, ax = plt.subplots(figsize=(7, 5))
    with Image.open(image_path(candidate.relative_path_or_source_ref)) as image:
        ax.imshow(image)
    ax.axis("off")
    ax.set_title(f"OOF evidence: {candidate.sample_id}\nObserved {CLASS_NAMES[candidate.observed_label]} / suggested {CLASS_NAMES[candidate.top_probable_label]}\nLabel quality {candidate.label_quality:.4f}; suggestion requires review")
    save(fig, "06_label_issue_example.png")
    risk = scores.nlargest(1, "priority_score").iloc[0]
    fig, ax = plt.subplots(figsize=(9, 5))
    components = [risk[name] for name in "LADQ"]
    ax.bar(["Label", "Anomaly", "Duplicate", "Image quality"], components, color=["#0e7490", "#6366f1", "#f59e0b", "#e11d48"])
    ax.set(ylim=(0, 1), title=f"{risk.sample_id} — review priority {risk.priority_score:.2f} / 100", ylabel="Stored component severity")
    save(fig, "07_risk_breakdown.png")
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(preview))
    ax.bar(x - .2, preview.original, width=.4, label="Observed")
    ax.bar(x + .2, preview.retained, width=.4, label="Retained")
    ax.set(xticks=x, xticklabels=[CLASS_NAMES[i] for i in preview.observed_label], ylabel="Occurrences", title="Cleaning preview: REVIEW samples remain selected")
    ax.legend()
    ax.tick_params(axis="x", rotation=35)
    save(fig, "08_cleaning_preview.png")
    fig, ax = plt.subplots(figsize=(10, 6))
    names = [f"{m['condition']} / seed {m['seed']}" for m in comparison]
    x = np.arange(len(comparison))
    ax.bar(x - .18, [m["accuracy"] for m in comparison], width=.36, label="Accuracy")
    ax.bar(x + .18, [m["macro_f1"] for m in comparison], width=.36, label="Macro F1")
    ax.set(xticks=x, xticklabels=names, ylim=(0, 1), title="Measured preliminary subset results — same test split")
    ax.legend()
    save(fig, "09_model_comparison.png")
    shutil.copy2(root / f"plots/cleaned_seed{config['training']['seeds'][0]}_confusion_matrix.png", destination / "10_confusion_matrix.png")
    limitations = ["One seed and five epochs provide preliminary subset evidence, not a final scientific result.", "The heuristic trust index and priority score are not calibrated probabilities.", "Near-neighbor similarity, anomaly, blur and label disagreement are evidence requiring review.", "The automatic cleaned version removes redundant exact copies only; suspected label issues remain unchanged.", "No guaranteed accuracy improvement. No CIFAR-10N, matched random-removal baseline, multi-user review or full rollback history in this milestone."]
    text_figure("12_limitations_and_next_steps.png", "Limitations and End-Sem work", limitations)
    rows = ["| Condition | Train occurrences | Accuracy | Macro precision | Macro recall | Macro F1 |", "|---|---:|---:|---:|---:|---:|"]
    rows += [f"| {m['condition']} / seed {m['seed']} | {m['training_size']} | {m['accuracy']:.4f} | {m['macro_precision']:.4f} | {m['macro_recall']:.4f} | {m['macro_f1']:.4f} |" for m in comparison]
    report = "# Mid-Sem measured results\n\n" + f"Run `{config['run_name']}`. Base audit subset: {config['dataset']['subset_size']:,}; observed occurrences: {len(samples):,}; clean validation: {config['dataset']['validation_size']:,}; official test: {config['dataset']['test_size']:,}.\n\n" + "\n".join(rows) + f"\n\nHeuristic audit trust index: {summary['heuristic_trust_index']:.2f}/100. This is not a probability that the dataset is safe.\n\nActions: `{json.dumps(summary['action_counts'])}`.\n\nDetector benchmark (evaluator only):\n\n```json\n{json.dumps(detector, indent=2)}\n```\n\n" + "\n".join("- " + line for line in limitations) + "\n"
    (ROOT / "docs/MIDSEM_RESULTS.md").write_text(report, encoding="utf-8")
    (destination / "MSE_RESULTS_SUMMARY.md").write_text(report, encoding="utf-8")
    (destination / "MSE_KNOWN_LIMITATIONS.md").write_text("# Known limitations\n\n" + "\n".join("- " + line for line in limitations), encoding="utf-8")
    demo = "# Faculty demo — 8 minutes\n\n1. Explain noisy labels, duplicated images and degraded images using 03_corruption_examples.png (evaluator-only examples).\n2. Show the deterministic 5,000-image CIFAR-10 audit subset, stable IDs, separate clean validation and official test manifests.\n3. Show truth isolation and the artifact validation report.\n4. Open Evidence Explorer: trace one sample's image, observed label, OOF suggested label, exact group and neighbors.\n5. Explain R=100(0.45L+0.25A+0.15D+0.15Q). Priority is a review queue ranking, not proof of error.\n6. Show class retention and an exact copy excluded while its representative remains. REVIEW samples retain observed labels.\n7. Show three saved CNN metrics and confusion matrices. State that these are preliminary one-seed results.\n8. Explain remaining End-Sem work: CIFAR-10N, matched baselines, review/relabel/restore, rollback, custom imports and seeded experiments.\n\nBefore review: launch dashboard with Start-Demo.ps1. Use frozen artifacts; do not launch training live. If internet is unavailable, all demo artifacts and source images are already local.\n"
    (ROOT / "docs/MIDSEM_DEMO_SCRIPT.md").write_text(demo)
    (destination / "MSE_DEMO_SCRIPT.md").write_text(demo)
