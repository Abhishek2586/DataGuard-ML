"""Evaluator-only experiments for the Predictive Safe-Repair Intelligence Engine.

Compares original corrupted data, existing DataGuard ML cleaning, random removal,
the proposed Predictive Safe-Repair method, and oracle-assisted simulation.
Clearly distinguishes measured downstream CNN metrics from simulated estimates.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from dataguard.contracts.schemas import CLASS_NAMES
from dataguard.data.load_cifar10 import load_cifar10
from dataguard.evaluation.final_train import (
    TrainingBudget,
    aggregate_seed_metrics,
    dataset_from_state,
    train_condition_fixed_updates,
)
from dataguard.evaluation.metrics import classification_metrics
from dataguard.evaluation.train import tensors
from dataguard.repair.predictive_repair import (
    map_decisions_to_version_events,
    run_predictive_repair_engine,
    save_predictive_repair_artifacts,
)
from dataguard.utils.config import ROOT, load_predictive_repair_config
from dataguard.versioning.store import (
    commit_version,
    compare_versions,
    load_effective_state,
    rollback_version,
)


def _issue_set(value) -> set[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return set()
    return {str(v) for v in list(value)}


def compute_calibration_metrics(
    decisions: pd.DataFrame,
    samples: pd.DataFrame,
    truth: pd.DataFrame,
    *,
    n_bins: int = 5,
) -> dict:
    """Evaluate decision confidence calibration against evaluator reference truth."""
    merged = (
        decisions.merge(samples[["sample_id", "content_hash"]], on="sample_id", validate="one_to_one")
        .merge(truth[["sample_id", "reference_label", "issue_types"]], on="sample_id", validate="one_to_one")
    )
    # Only evaluate non-trivial repair/suspicious decisions where correctness is well-defined
    eval_df = merged[merged.is_suspicious].copy()
    if eval_df.empty:
        return {"ece": None, "brier_score": None, "evaluated_samples": 0, "bins": []}

    correctness = []
    for row in eval_df.itertuples():
        issues = _issue_set(row.issue_types)
        act = str(row.recommended_action)
        obs = int(row.observed_label)
        ref = int(row.reference_label)
        if act == "RELABEL":
            is_correct = pd.notna(row.suggested_label) and int(row.suggested_label) == ref
        elif act in {"REMOVE", "QUARANTINE"}:
            # Removing/quarantining an actual issue is correct; excluding clean non-duplicate sample is wrong
            is_correct = len(issues) > 0
        else:  # KEEP
            # Keeping a clean/non-flipped sample or protecting a valid image (not label_flip/decode_failure)
            is_correct = (obs == ref) and ("exact_duplicate" not in issues)
        correctness.append(float(is_correct))

    eval_df["is_correct"] = correctness
    confs = eval_df["confidence_score"].to_numpy(dtype=float)
    y_true = eval_df["is_correct"].to_numpy(dtype=float)
    brier = float(np.mean((confs - y_true) ** 2))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    total = len(eval_df)
    for idx in range(n_bins):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        mask = (confs >= lo) & (confs <= hi if idx == n_bins - 1 else confs < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins.append({"bin": f"[{lo:.1f}, {hi:.1f}]", "count": 0, "mean_confidence": None, "empirical_accuracy": None})
            continue
        mean_c = float(confs[mask].mean())
        emp_acc = float(y_true[mask].mean())
        ece += (cnt / total) * abs(mean_c - emp_acc)
        bins.append(
            {
                "bin": f"[{lo:.1f}, {hi:.1f}]",
                "count": cnt,
                "mean_confidence": round(mean_c, 4),
                "empirical_accuracy": round(emp_acc, 4),
            }
        )

    return {
        "evaluated_samples": total,
        "overall_decision_accuracy": round(float(y_true.mean()), 4),
        "ece": round(float(ece), 4),
        "brier_score": round(brier, 4),
        "bins": bins,
    }


def evaluate_policy_safety(
    policy_name: str,
    state: pd.DataFrame,
    samples: pd.DataFrame,
    rare_patterns: pd.DataFrame,
    decisions: pd.DataFrame,
    truth: pd.DataFrame,
    *,
    human_review_count: int = 0,
) -> dict:
    """Measure rare-pattern retention, safe repair rate, harmful repair rate, and review workload."""
    joined = (
        samples[["sample_id", "observed_label", "content_hash"]]
        .merge(state[["sample_id", "effective_label", "selected"]], on="sample_id", validate="one_to_one")
        .merge(rare_patterns[["sample_id", "rare_pattern_protected"]], on="sample_id", validate="one_to_one")
        .merge(truth[["sample_id", "reference_label", "issue_types"]], on="sample_id", validate="one_to_one")
    )

    rare_mask = joined["rare_pattern_protected"].to_numpy(dtype=bool)
    rare_retention = float(joined.loc[rare_mask, "selected"].mean()) if rare_mask.any() else 1.0

    # Rare valid retention: rare-pattern protected samples that actually have no label flip
    rare_valid_mask = rare_mask & (joined["observed_label"] == joined["reference_label"])
    rare_valid_retention = float(joined.loc[rare_valid_mask, "selected"].mean()) if rare_valid_mask.any() else 1.0

    excluded = ~joined["selected"].to_numpy(dtype=bool)
    relabeled = (joined["effective_label"] != joined["observed_label"]).to_numpy(dtype=bool) & joined["selected"].to_numpy(dtype=bool)
    modified = excluded | relabeled
    n_modified = int(modified.sum())

    safe_repairs = 0
    harmful_repairs = 0
    for row in joined.loc[modified].itertuples():
        issues = _issue_set(row.issue_types)
        if not bool(row.selected):
            # Exclusion is safe if sample had an injected issue (duplicate copy, degradation, or label flip);
            # removing a clean sample is harmful.
            if len(issues) > 0:
                safe_repairs += 1
            else:
                harmful_repairs += 1
        else:
            # Relabel is safe if it matches reference_label; harmful otherwise.
            if int(row.effective_label) == int(row.reference_label):
                safe_repairs += 1
            else:
                harmful_repairs += 1

    safe_rate = (safe_repairs / n_modified) if n_modified > 0 else 1.0
    harmful_rate = (harmful_repairs / n_modified) if n_modified > 0 else 0.0

    # Clean label accuracy inside the retained training pool
    retained = joined[joined["selected"]]
    retained_clean_label_rate = float((retained["effective_label"] == retained["reference_label"]).mean()) if len(retained) else 0.0

    return {
        "policy": policy_name,
        "total_samples": int(len(joined)),
        "retained_samples": int(len(retained)),
        "excluded_samples": int(excluded.sum()),
        "relabeled_samples": int(relabeled.sum()),
        "total_auto_repairs": n_modified,
        "safe_repairs": safe_repairs,
        "harmful_repairs": harmful_repairs,
        "safe_automatic_repair_rate": round(float(safe_rate), 4),
        "harmful_repair_rate": round(float(harmful_rate), 4),
        "rare_pattern_retention_rate": round(rare_retention, 4),
        "rare_valid_pattern_retention_rate": round(rare_valid_retention, 4),
        "retained_clean_label_rate": round(retained_clean_label_rate, 4),
        "human_review_workload_count": int(human_review_count),
        "human_review_workload_fraction": round(human_review_count / max(1, len(joined)), 4),
    }


def verify_restoration_roundtrip(
    samples: pd.DataFrame,
    evidence: pd.DataFrame,
    decisions: pd.DataFrame,
    work_dir: Path,
) -> dict:
    """Verify commit -> compare -> rollback restores original selection and labels 100%."""
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    events = map_decisions_to_version_events(samples, evidence, decisions, include_auto_decisions=True)
    committed = commit_version(
        samples,
        work_dir,
        "psr_verify_v1",
        "observed_v0",
        events,
        config={"run_name": "restoration_verification"},
    )
    diff_before = compare_versions(samples, work_dir, "observed_v0", "psr_verify_v1")
    restored = rollback_version(
        samples,
        work_dir,
        "psr_restored_v2",
        "psr_verify_v1",
        "observed_v0",
        actor="Verification harness",
        reason="Verify lossless dataset restoration",
        config={"run_name": "restoration_verification"},
    )
    orig_state = load_effective_state(samples, work_dir, "observed_v0")
    rest_state = load_effective_state(samples, work_dir, "psr_restored_v2")
    exact_match = bool(
        (orig_state["selected"].to_numpy() == rest_state["selected"].to_numpy()).all()
        and (orig_state["effective_label"].to_numpy() == rest_state["effective_label"].to_numpy()).all()
    )
    return {
        "status": "PASSED" if exact_match else "FAILED",
        "exact_state_restored": exact_match,
        "committed_version_id": committed["version_id"],
        "committed_events": committed["event_count"],
        "diff_changed_samples": diff_before["total_changed_samples"],
        "restored_version_id": restored["version_id"],
        "rollback_of": restored["rollback_of"],
    }


def run_mixed_issues_experiment(
    *,
    run_downstream: bool = True,
    seeds: tuple[int, ...] = (42, 123, 777),
    output_root: Path | None = None,
) -> dict:
    """Run full Predictive Safe-Repair evaluation on the 42,000-entry mixed_issues_v1 benchmark."""
    run = ROOT / "artifacts/endsem/final/mixed_issues_v1"
    truth_path = ROOT / "data/evaluator_only/endsem/mixed_issues_v1_truth.parquet"
    out = Path(output_root) if output_root else ROOT / "artifacts/predictive_repair"
    out.mkdir(parents=True, exist_ok=True)

    samples = pd.read_parquet(run / "manifests/samples.parquet")
    evidence = pd.read_parquet(run / "evidence/evidence.parquet")
    scores = pd.read_parquet(run / "scores/scores.parquet")
    embeddings = np.load(run / "embeddings/embeddings.npy")
    emb_index = pd.read_parquet(run / "embeddings/embedding_index.parquet")
    oof = pd.read_parquet(run / "evidence/oof_predictions.parquet")
    truth = pd.read_parquet(truth_path)

    cfg = load_predictive_repair_config()
    label_names = {i: name.title() for i, name in enumerate(CLASS_NAMES)}

    result = run_predictive_repair_engine(
        samples,
        evidence,
        scores,
        embeddings=embeddings,
        embedding_index=emb_index,
        oof=oof,
        config=cfg,
        dataset_version="observed_v0",
        parent_version_id="observed_v0",
        label_names=label_names,
        certificates_only_suspicious=True,
    )
    save_predictive_repair_artifacts(result, out / "engine")

    # Build states for all 5 policies
    observed_state = load_effective_state(samples, run, "observed_v0")
    existing_state = load_effective_state(samples, run, "midsem_v1")
    oracle_proto = json.loads((run / "oracle_assisted_review_protocol.json").read_text(encoding="utf-8"))
    oracle_state = load_effective_state(samples, run, oracle_proto["version_id"])

    # Predictive Safe-Repair state via version store events
    psr_events = map_decisions_to_version_events(samples, evidence, result.decisions, include_auto_decisions=True)
    psr_version_root = out / "version_store"
    if psr_version_root.exists():
        shutil.rmtree(psr_version_root)
    commit_version(
        samples,
        psr_version_root,
        "psr_auto_v1",
        "observed_v0",
        psr_events,
        config={"run_name": "predictive_safe_repair_mixed_issues"},
    )
    psr_state = load_effective_state(samples, psr_version_root, "psr_auto_v1")

    # Random removal matched to existing_dataguard (or psr) exclusion count per class
    rng = np.random.default_rng(42)
    random_state = observed_state.copy()
    aligned_psr = psr_state.set_index("sample_id").loc[samples.sample_id].reset_index()
    for cls in sorted(samples.observed_label.unique()):
        positions = np.flatnonzero(samples.observed_label.to_numpy() == cls)
        removed_n = int((~aligned_psr.loc[positions, "selected"].astype(bool)).sum())
        if removed_n > 0:
            chosen = rng.choice(positions, min(removed_n, len(positions)), replace=False)
            random_state.loc[chosen, "selected"] = False

    # Also load pre-saved endsem random_matched for downstream reference
    saved_random_state = pd.read_parquet(run / "baselines/random_matched.parquet")

    # Evaluate safety, rare-pattern retention, and workload across all 5 policies
    safety_metrics = [
        evaluate_policy_safety(
            "original_corrupted", observed_state, samples, result.rare_patterns, result.decisions, truth,
            human_review_count=0,
        ),
        evaluate_policy_safety(
            "existing_dataguard", existing_state, samples, result.rare_patterns, result.decisions, truth,
            human_review_count=int((scores.suggested_action == "REVIEW").sum()),
        ),
        evaluate_policy_safety(
            "random_removal", random_state, samples, result.rare_patterns, result.decisions, truth,
            human_review_count=0,
        ),
        evaluate_policy_safety(
            "predictive_safe_repair", psr_state, samples, result.rare_patterns, result.decisions, truth,
            human_review_count=int(result.summary["requires_human_review"]),
        ),
        evaluate_policy_safety(
            "oracle_assisted_top100", oracle_state, samples, result.rare_patterns, result.decisions, truth,
            human_review_count=int(oracle_proto["queue_count"]),
        ),
    ]

    calibration = compute_calibration_metrics(result.decisions, samples, truth)
    restoration = verify_restoration_roundtrip(samples, evidence, result.decisions, out / "restoration_test")

    downstream_per_run = []
    downstream_summary = []

    if run_downstream:
        with (ROOT / "configs/endsem_final.yaml").open("r", encoding="utf-8") as stream:
            settings = yaml.safe_load(stream)
        budget = TrainingBudget(
            optimizer_updates=int(settings["optimizer_updates"]),
            batch_size=int(settings["batch_size"]),
            learning_rate=float(settings["learning_rate"]),
            log_every=int(settings["log_every"]),
            threads=int(settings["threads"]),
        )
        print("[PSR-EXP] Loading CIFAR-10 splits and building Predictive Safe-Repair training tensors...", flush=True)
        train_cifar, test_cifar = load_cifar10(True), load_cifar10(False)
        val_indices = pd.read_parquet(run / "manifests/model_validation.parquet").source_index.to_numpy()
        validation = tensors(train_cifar.data[val_indices], pd.Series(train_cifar.targets).to_numpy()[val_indices])
        testing = tensors(test_cifar.data, test_cifar.targets)
        test_ids = [f"cifar10_test_{i:08d}" for i in range(len(test_cifar))]
        psr_dataset = dataset_from_state(samples, psr_state, ROOT)
        print(f"[PSR-EXP] Training tensors ready ({len(psr_dataset):,} samples). Starting {len(seeds)}-seed SmallCNN runs...", flush=True)

        downstream_out = out / "downstream"
        for seed in seeds:
            suffix = f"predictive_safe_repair_seed{seed}"
            metric_file = downstream_out / "metrics" / f"{suffix}.json"
            if metric_file.is_file():
                print(f"[PSR-EXP] Using cached {suffix}", flush=True)
                m = json.loads(metric_file.read_text(encoding="utf-8"))
            else:
                print(f"[PSR-EXP] Training {suffix} (800 optimizer updates)...", flush=True)
                m = train_condition_fixed_updates(
                    "predictive_safe_repair",
                    seed,
                    psr_dataset,
                    validation,
                    testing,
                    test_ids,
                    downstream_out,
                    budget,
                    status="predictive_safe_repair_experiment",
                )
                print(f"[PSR-EXP] Finished {suffix}: accuracy={m['accuracy']:.4f}, macro_f1={m['macro_f1']:.4f}", flush=True)
            downstream_per_run.append(m)

        # Load paired measured baselines from mixed_issues_v1 (same test_split_hash & training_config_hash)
        ref_test_hash = downstream_per_run[0]["test_split_hash"]
        ref_cfg_hash = downstream_per_run[0]["training_config_hash"]
        for cond in ("observed", "random_matched", "dataguard_automatic", "oracle_assisted_reviewed"):
            for seed in seeds:
                m_path = run / "downstream/metrics" / f"{cond}_seed{seed}.json"
                m = json.loads(m_path.read_text(encoding="utf-8"))
                if m["test_split_hash"] != ref_test_hash or m["training_config_hash"] != ref_cfg_hash:
                    raise ValueError(f"Hash mismatch between {cond}_seed{seed} and predictive_safe_repair")
                downstream_per_run.append(m)

        downstream_summary = aggregate_seed_metrics(downstream_per_run)

    # Mark simulated counterfactuals clearly
    sim_rows = result.scenarios.to_dict(orient="records")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "benchmark_name": "cifar10_mixed_issues_v1_42k",
        "seeds": list(seeds),
        "training_budget_description": "SmallCNN, 800 optimizer updates, batch_size=128, Adam lr=0.001, 5k validation, 10k untouched official test",
        "engine_summary": result.summary,
        "safety_and_calibration_metrics": safety_metrics,
        "confidence_calibration": calibration,
        "restoration_verification": restoration,
        "simulated_counterfactual_scenarios": sim_rows,
        "downstream_summary": downstream_summary,
        "downstream_per_run": [
            {
                "condition": r["condition"],
                "seed": r["seed"],
                "training_size": r["training_size"],
                "accuracy": r["accuracy"],
                "macro_precision": r["macro_precision"],
                "macro_recall": r["macro_recall"],
                "macro_f1": r["macro_f1"],
                "test_split_hash": r["test_split_hash"],
                "training_config_hash": r["training_config_hash"],
            }
            for r in downstream_per_run
        ],
        "notes": {
            "measured_results": "downstream_summary, downstream_per_run, safety_and_calibration_metrics, confidence_calibration, and restoration_verification are genuinely measured on saved artifacts and untouched CIFAR-10 test set.",
            "simulated_results": "simulated_counterfactual_scenarios are pre-repair heuristic forecasts and not measured CNN accuracy.",
            "oracle_disclaimer": "oracle_assisted_top100 / oracle_assisted_reviewed uses evaluator_only truth and is an upper-bound simulation, not human review.",
        },
    }
    (out / "experiment_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(safety_metrics).to_csv(out / "safety_metrics.csv", index=False)
    if downstream_summary:
        pd.DataFrame(downstream_summary).to_csv(out / "downstream_summary.csv", index=False)
    _generate_experiment_plots(out, safety_metrics, calibration, downstream_summary)
    return report


def _generate_experiment_plots(
    out: Path,
    safety_metrics: list[dict],
    calibration: dict,
    downstream_summary: list[dict],
) -> None:
    """Save publication-ready PNG figures for safety, calibration, and downstream comparisons."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir = out / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Safety & Rare-Pattern Retention comparison
    sf = pd.DataFrame(safety_metrics)
    labels_short = [p.replace("_", "\n") for p in sf["policy"]]
    x = np.arange(len(labels_short))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w, sf["safe_automatic_repair_rate"], width=w, label="Safe Auto-Repair Rate", color="#087f8c")
    ax.bar(x, sf["harmful_repair_rate"], width=w, label="Harmful Repair Rate", color="#d9534f")
    ax.bar(x + w, sf["rare_pattern_retention_rate"], width=w, label="Rare-Pattern Retention", color="#2c7fb8")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_short, fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Rate [0 - 1]")
    ax.set_title("Repair Safety, Harmful Repair Rate & Rare-Pattern Retention (42k Mixed Issues)")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(plots_dir / "safety_and_rare_retention.png", dpi=150)
    plt.close(fig)

    # 2. Confidence Calibration Reliability Diagram
    bins = [b for b in calibration.get("bins", []) if b["count"] > 0]
    if bins:
        confs = [b["mean_confidence"] for b in bins]
        accs = [b["empirical_accuracy"] for b in bins]
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
        ax.plot(confs, accs, "o-", color="#087f8c", linewidth=2, markersize=8,
                label=f"Predictive Safe-Repair (ECE={calibration['ece']:.3f}, Brier={calibration['brier_score']:.3f})")
        for b in bins:
            ax.annotate(f"n={b['count']}", (b["mean_confidence"], b["empirical_accuracy"]),
                        textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
        ax.set(xlim=(0, 1), ylim=(0, 1.05), xlabel="Mean Predicted Confidence",
               ylabel="Empirical Decision Accuracy", title="Decision Confidence Calibration")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(plots_dir / "confidence_calibration.png", dpi=150)
        plt.close(fig)

    # 3. Downstream Accuracy & Macro F1 (Mean +/- SD across paired seeds)
    if downstream_summary:
        order = ["observed", "random_matched", "dataguard_automatic", "predictive_safe_repair", "oracle_assisted_reviewed"]
        ds_map = {row["condition"]: row for row in downstream_summary}
        ordered_rows = [ds_map[c] for c in order if c in ds_map]
        if ordered_rows:
            df_ds = pd.DataFrame(ordered_rows)
            x2 = np.arange(len(df_ds))
            w2 = 0.35
            fig, ax = plt.subplots(figsize=(10, 5.2))
            acc_sd = [v if v is not None else 0.0 for v in df_ds["std_accuracy"]]
            f1_sd = [v if v is not None else 0.0 for v in df_ds["std_macro_f1"]]
            ax.bar(x2 - w2 / 2, df_ds["mean_accuracy"], yerr=acc_sd, capsize=4, width=w2,
                   label="Test Accuracy (mean ± SD)", color="#087f8c")
            ax.bar(x2 + w2 / 2, df_ds["mean_macro_f1"], yerr=f1_sd, capsize=4, width=w2,
                   label="Macro F1 (mean ± SD)", color="#41b6c4")
            ax.set_xticks(x2)
            ax.set_xticklabels([c.replace("_", "\n") for c in df_ds["condition"]], fontsize=9)
            ax.set_ylim(0.50, max(0.66, float(df_ds["mean_accuracy"].max()) + 0.04))
            ax.set_ylabel("Score (10k Official CIFAR-10 Test Set)")
            ax.set_title("Downstream SmallCNN Comparison (3 Paired Seeds, 800 Optimizer Updates)")
            ax.legend(loc="best")
            fig.tight_layout()
            fig.savefig(plots_dir / "downstream_accuracy_f1.png", dpi=150)
            plt.close(fig)
