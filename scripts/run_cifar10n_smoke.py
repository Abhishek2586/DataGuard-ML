"""Run existing detectors on an isolated CIFAR-10N smoke subset, then evaluate."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_name")
    parser.add_argument("--group", choices=["final"])
    parser.add_argument("--reuse-embeddings-from")
    args = parser.parse_args()
    if not args.run_name.replace("_", "").replace("-", "").isalnum() or (args.reuse_embeddings_from and not args.reuse_embeddings_from.replace("_", "").replace("-", "").isalnum()):
        raise ValueError("Unsafe CIFAR-10N run name")
    run = ROOT / "artifacts/endsem/cifar10n" / (args.group or "") / args.run_name
    if not (run / "protocol.json").is_file():
        raise ValueError("Prepare this CIFAR-10N run first")
    saved_metrics = run / "metrics/cifar10n_detector.json"
    if saved_metrics.is_file():
        report = json.loads(saved_metrics.read_text())
        if report["audit_count"] != len(pd.read_parquet(run / "samples.parquet")):
            raise ValueError("Saved CIFAR-10N metrics failed resume validation")
        print(json.dumps({"run": args.run_name, "status": "cached_valid",
                          "metrics": str(saved_metrics)}, indent=2))
        return
    import torch
    from threadpoolctl import threadpool_limits
    from dataguard.pipeline import detect
    from dataguard.evaluation.cifar10n_metrics import evaluate_cifar10n_run
    from dataguard.utils.config import load_config
    torch.hub.set_dir(str(ROOT / "data/raw/torch_hub"))
    torch.set_num_threads(4)
    config = load_config()
    config["run_name"] = args.run_name
    config["dataset"]["subset_size"] = len(pd.read_parquet(run / "samples.parquet"))
    config["seed"] = json.loads((run / "protocol.json").read_text())["seed"]
    for folder in ("manifests", "embeddings", "evidence", "scores", "models", "metrics"):
        (run / folder).mkdir(exist_ok=True)
    pd.read_parquet(run / "samples.parquet").to_parquet(run / "manifests/samples.parquet", index=False)
    if args.reuse_embeddings_from and not (run / "embeddings/extractor.json").is_file():
        import shutil
        source = run.parent / args.reuse_embeddings_from
        source_samples = pd.read_parquet(source / "samples.parquet")
        target_samples = pd.read_parquet(run / "samples.parquet")
        columns = ["sample_id", "content_hash"]
        if not source_samples[columns].equals(target_samples[columns]):
            raise ValueError("Cannot reuse embeddings for different ordered image identities")
        for name in ("embeddings.npy", "embedding_index.parquet", "extractor.json"):
            shutil.copy2(source / "embeddings" / name, run / "embeddings" / name)
    if not (run / "scores/scores.parquet").exists():
        with threadpool_limits(limits=4):
            detect(run, config)
    truth = ROOT / "data/evaluator_only/endsem" / f"{args.group + '_' if args.group else ''}{args.run_name}_truth.parquet"
    report = evaluate_cifar10n_run(run, truth)
    report["status"] = "final_full_audit" if args.group == "final" and len(pd.read_parquet(run / "samples.parquet")) == 40_000 else "smoke_only"
    (run / "metrics/cifar10n_detector.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"run": args.run_name, "audit_count": report["audit_count"],
                      "metrics": str(run / 'metrics/cifar10n_detector.json')}, indent=2))


if __name__ == "__main__":
    main()
