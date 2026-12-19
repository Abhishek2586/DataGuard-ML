"""Build equal-removal observable baseline selections without reading truth."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataguard.evaluation.baselines import matched_baselines
from dataguard.utils.hashing import file_hash
from dataguard.versioning.store import load_effective_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "artifacts/midsem/demo_run")
    parser.add_argument("--automatic-version", default="midsem_v1")
    parser.add_argument("--version-root", type=Path)
    parser.add_argument("--reviewed-version")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "artifacts/endsem/baselines/midsem_saved_smoke")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Baseline output already exists")
    run = args.run
    sample_path = run / "manifests/samples.parquet"
    if not sample_path.exists():
        sample_path = run / "samples.parquet"
    samples = pd.read_parquet(sample_path)
    oof_path = run / "evidence/oof_predictions.parquet"
    oof = pd.read_parquet(oof_path)
    version_root = args.version_root or run
    automatic = load_effective_state(samples, version_root, args.automatic_version)
    reviewed = (load_effective_state(samples, version_root, args.reviewed_version)
                if args.reviewed_version else None)
    states = matched_baselines(samples, oof, automatic, seed=args.seed,
                               reviewed_state=reviewed)
    args.output.mkdir(parents=True)
    for name, state in states.items():
        state.to_parquet(args.output / f"{name}.parquet", index=False)
    report = {"source_samples_sha256": file_hash(sample_path),
              "oof_sha256": file_hash(oof_path), "seed": args.seed,
              "automatic_version": args.automatic_version,
              "reviewed_version": args.reviewed_version,
              "cleanlab_policy": "Lowest out-of-fold self-confidence within each observed class",
              "random_policy": "Uniform random within observed class",
              "matching_policy": "Same excluded count per observed class as DataGuard automatic",
              "conditions": {name: {"selected": int(state.selected.sum()),
                                    "excluded": int((~state.selected).sum())}
                             for name, state in states.items()},
              "truth_used": False}
    (args.output / "baseline_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "conditions": report["conditions"]}, indent=2))


if __name__ == "__main__":
    main()
