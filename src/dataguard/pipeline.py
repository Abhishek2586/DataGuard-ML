"""Staged, cache-aware CLI orchestration. The dashboard never invokes this."""
import argparse
import json
import os
import shutil
import traceback
import time
import subprocess
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import torch
from dataguard.utils.config import ROOT, load_config
from dataguard.utils.paths import initialize
from dataguard.utils.hashing import config_hash, file_hash
from dataguard.utils.seed import seed_everything, execution_metadata
from dataguard.utils.logging import get_logger, stage_log
from dataguard.utils.run_info import run_summary
from dataguard.contracts.validators import validate_samples

def detect(root, config):
    from dataguard.features.embeddings import extract_features
    from dataguard.detection.exact_duplicates import infer_exact_duplicate_groups
    from dataguard.detection.similarity import retrieve_neighbors
    from dataguard.detection.anomaly import compute_anomaly_evidence
    from dataguard.detection.clustering import cluster_context
    from dataguard.detection.oof_predictions import generate_oof_predictions
    from dataguard.detection.label_issues import detect_label_issues
    from dataguard.evidence.build_evidence import compute_quality_evidence, consolidate_evidence
    from dataguard.scoring.priority_score import compute_priority
    from dataguard.scoring.trust_score import trust_score
    from dataguard.repair.policy import score_and_route
    samples = pd.read_parquet(root / "manifests/samples.parquet")
    validate_samples(samples)
    stage_log("FEATURES", "Loading or extracting cached ResNet-18 features")
    embeddings = extract_features(samples, root, config)
    groups = infer_exact_duplicate_groups(samples)
    groups.to_parquet(root / "evidence/duplicate_groups.parquet", index=False)
    stage_log("DETECTION", "Exact duplicate analysis complete")
    neighbors = retrieve_neighbors(embeddings, samples.sample_id, config["detection"]["top_k_neighbors"])
    neighbors.to_parquet(root / "evidence/neighbors.parquet", index=False)
    anomaly = compute_anomaly_evidence(embeddings, samples.sample_id, root, config["seed"])
    anomaly.to_parquet(root / "evidence/anomaly.parquet", index=False)
    clusters = cluster_context(embeddings, samples.sample_id, root, config["detection"]["clusters"], config["seed"])
    clusters.to_parquet(root / "evidence/clusters.parquet", index=False)
    oof = generate_oof_predictions(samples, embeddings, groups, root, config["detection"]["oof_folds"], config["seed"])
    oof.to_parquet(root / "evidence/oof_predictions.parquet", index=False)
    labels = detect_label_issues(oof)
    labels.to_parquet(root / "evidence/label_issues.parquet", index=False)
    stage_log("DETECTION", "OOF label analysis complete")
    quality = compute_quality_evidence(samples)
    quality.to_parquet(root / "evidence/quality.parquet", index=False)
    evidence = consolidate_evidence(samples, groups, neighbors, anomaly, clusters, labels, quality)
    evidence.to_parquet(root / "evidence/evidence.parquet", index=False)
    scores = score_and_route(evidence, compute_priority(evidence, config), config["scoring"]["review_threshold"])
    scores.to_parquet(root / "scores/scores.parquet", index=False)
    stage_log("SCORING", "Priority scores saved")
    summary = {"run_id": config["run_name"], "dataset": "CIFAR-10", "audit_base_size": config["dataset"]["subset_size"], "observed_occurrences": len(samples), "heuristic_trust_index": trust_score(scores), "action_counts": scores.suggested_action.value_counts().to_dict(), "signal_counts": {"cleanlab_label_flags": int(evidence.label_issue_flag.sum()), "exact_duplicate_occurrences": int((evidence.group_size > 1).sum()), "high_anomaly": int((evidence.anomaly_severity >= .8).sum()), "low_quality": int((evidence.quality_severity >= .8).sum())}}
    (root / "scores/audit_summary.json").write_text(json.dumps(summary, indent=2))

def main(stage: str | None = None):
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description="DataGuard ML mid-sem pipeline")
    parser.add_argument("--config", default="configs/midsem.yaml")
    parser.add_argument("--stage", choices=["prepare", "detect", "version", "train", "report", "all"], default=stage or "all")
    args = parser.parse_args()
    config = load_config(args.config)
    root = initialize(config)
    # Keep model downloads within this repository rather than the user's home.
    torch.hub.set_dir(str(ROOT / "data/raw/torch_hub"))
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "data/interim/matplotlib"))
    seed_everything(config["seed"], config["training"]["threads"])
    logger = get_logger()
    run_path = root / "run_manifest.json"
    fingerprint = config_hash(config)
    if run_path.exists():
        manifest = json.loads(run_path.read_text())
        if manifest["config_hash"] != fingerprint:
            raise ValueError("Config differs from saved run. Choose a new artifact_root and run_name.")
    else:
        manifest = {"run_id": config["run_name"], "config_hash": fingerprint, "config": config, "created_at": datetime.now(timezone.utc).isoformat(), "completed_stages": [], "state": "running", "environment": execution_metadata(config["seed"])}
        for key, command in [("git_commit", ["git", "rev-parse", "HEAD"]), ("git_tag", ["git", "describe", "--tags", "--exact-match"]), ("git_worktree_status", ["git", "status", "--porcelain"])]:
            try:
                result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=5)
                if result.returncode == 0:
                    manifest[key] = result.stdout.strip()
            except (OSError, subprocess.TimeoutExpired):
                pass
    stages = ["prepare", "detect", "version", "train", "report"] if args.stage == "all" else [args.stage]
    manifest["state"] = "running"
    manifest.pop("failure", None)
    run_path.write_text(json.dumps(manifest, indent=2))
    try:
        for current in stages:
            label = {"prepare": "DATA", "detect": "DETECTION", "version": "VERSION", "train": "TRAINING", "report": "EVALUATION"}[current]
            if current in manifest["completed_stages"]:
                stage_log(label, "Using cached completed stage: %s", current)
                continue
            stage_log(label, "Starting stage: %s", current)
            if current == "prepare":
                from dataguard.data.corrupt import prepare_dataset
                prepare_dataset(config)
                stage_log("DATA", "Audit subset ready: %s source images", len(pd.read_parquet(root / "manifests/subset_manifest.parquet")))
            elif current == "detect":
                detect(root, config)
            elif current == "version":
                from dataguard.repair.export_version import export_version
                export_version(pd.read_parquet(root / "manifests/samples.parquet"), pd.read_parquet(root / "scores/scores.parquet"), root, config)
            elif current == "train":
                from dataguard.evaluation.train import train_comparisons
                train_comparisons(root, config)
            elif current == "report":
                from dataguard.evaluation.metrics import evaluate_detector
                from dataguard.evaluation.compare import validate_artifacts
                from dataguard.evaluation.review_assets import generate_review_assets
                metrics = evaluate_detector(pd.read_parquet(root / "manifests/samples.parquet"), pd.read_parquet(root / "evidence/evidence.parquet"), pd.read_parquet(root / "scores/scores.parquet"), root, config)
                (root / "metrics/detector_metrics.json").write_text(json.dumps(metrics, indent=2))
                validate_artifacts(root)
                generate_review_assets(root, config)
            manifest["completed_stages"].append(current)
            stage_log(label, "Stage complete: %s", current)
            manifest["state"] = "partial"
            run_path.write_text(json.dumps(manifest, indent=2))
            with (ROOT / "BUILD_STATUS.md").open("a", encoding="utf-8") as stream:
                stream.write(f"\n- {datetime.now(timezone.utc).isoformat()} — `{config['run_name']}` stage `{current}` passed; artifacts in `{root.relative_to(ROOT).as_posix()}`.\n")
        if set(manifest["completed_stages"]) == {"prepare", "detect", "version", "train", "report"}:
            from dataguard.evaluation.compare import validate_artifacts
            validate_artifacts(root)
            manifest["state"] = "complete"
            manifest["last_execution"] = {"seconds": time.perf_counter() - started, "requested_stages": stages}
            manifest["split_hashes"] = {name: file_hash(root / f"manifests/{name}.parquet") for name in ["subset_manifest", "validation_manifest", "test_manifest"]}
            manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
            manifest["artifact_hashes"] = {p.relative_to(root).as_posix(): file_hash(p) for p in root.rglob("*") if p.is_file() and "demo_run" not in p.parts and p != run_path}
            run_path.write_text(json.dumps(manifest, indent=2))
            frozen = root / "demo_run"
            if not frozen.exists():
                frozen.mkdir()
                for p in root.iterdir():
                    if p == frozen:
                        continue
                    if p.is_dir():
                        shutil.copytree(p, frozen / p.name)
                    else:
                        shutil.copy2(p, frozen / p.name)
                (frozen / "FROZEN.md").write_text("Measured demo artifacts. Do not edit; use a new artifact_root for new experiments.\n")
            logger.info("Complete; frozen demo: %s", frozen)
        else:
            run_path.write_text(json.dumps(manifest, indent=2))
        print(run_summary(root, manifest, time.perf_counter() - started), flush=True)
    except Exception as error:
        manifest.update(state="failed", failure=str(error))
        run_path.write_text(json.dumps(manifest, indent=2))
        (root / "logs/failure.txt").write_text(traceback.format_exc())
        raise

