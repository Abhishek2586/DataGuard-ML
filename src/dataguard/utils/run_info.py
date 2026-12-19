"""Read-only summaries of recorded runs; no historical metadata is invented."""
import json
from pathlib import Path
import pandas as pd


def run_summary(root: Path, manifest: dict, elapsed_seconds: float) -> str:
    def count(name):
        path = root / f"manifests/{name}.parquet"
        return f"{len(pd.read_parquet(path)):,}" if path.exists() else "unavailable"
    generated = {"Embeddings": "embeddings/embeddings.npy",
                 "Evidence": "evidence/evidence.parquet", "Scores": "scores/scores.parquet",
                 "Dataset version": "versions/v1/dataset_version.json",
                 "Model comparison": "metrics/comparison.json"}
    lines = ["DataGuard ML run complete" if manifest["state"] == "complete" else "DataGuard ML requested stages finished",
             "", "Dataset:", f"  Base audit images: {count('subset_manifest')}",
             f"  Observed occurrences: {count('samples')}",
             f"  Validation: {count('validation_manifest')}", f"  Test: {count('test_manifest')}", "", "Generated:"]
    lines += [f"  {label}: {'yes' if (root / relative).exists() else 'no'}" for label, relative in generated.items()]
    lines += ["", f"Run ID: {manifest['run_id']}", f"Artifacts: {root}",
              f"Elapsed time (this invocation, including cache checks): {elapsed_seconds:.2f} seconds"]
    return "\n".join(lines)


def saved_run_details(run: Path, manifest: dict) -> dict:
    environment = manifest.get("environment", {})
    device = environment.get("device")
    if device is None and "+cpu" in environment.get("torch", ""):
        device = "CPU (recorded CPU-only PyTorch build)"
    comparisons = run / "metrics/comparison.json"
    splits = []
    if comparisons.exists():
        splits = sorted({row["split_hash"] for row in json.loads(comparisons.read_text()) if "split_hash" in row})
    validation = run / "metrics/validation_report.json"
    status = json.loads(validation.read_text()).get("status") if validation.exists() else None
    return {"status": manifest.get("state"), "saved_run": manifest.get("run_id"),
            "random_seed": environment.get("seed", manifest.get("config", {}).get("seed")),
            "device": device or "Not recorded", "created_at": manifest.get("created_at"),
            "completed_at": manifest.get("completed_at"), "python": environment.get("python"),
            "torch": environment.get("torch"), "platform": environment.get("platform"),
            "config_fingerprint": manifest.get("config_hash"),
            "git_commit": manifest.get("git_commit", manifest.get("verified_git_commit")),
            "git_tag": manifest.get("git_tag", manifest.get("verified_tag")),
            "split_fingerprints": splits, "artifact_validation": status or "Not recorded",
            "checksum_records": len(manifest.get("artifact_hashes", {})),
            "last_execution": manifest.get("last_execution"),
            "reproducibility": environment.get("reproducibility", "Configured for reproducible execution under the recorded environment. Cross-hardware or cross-version identity is not guaranteed.")}
