"""Run reproducible Predictive Safe-Repair Intelligence Engine experiments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataguard.evaluation.predictive_repair_experiments import run_mixed_issues_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-downstream", action="store_true", help="Run safety, calibration, and restoration only")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 777])
    args = parser.parse_args()

    report = run_mixed_issues_experiment(
        run_downstream=not args.skip_downstream,
        seeds=tuple(args.seeds),
    )
    print(
        json.dumps(
            {
                "benchmark": report["benchmark_name"],
                "engine_summary": report["engine_summary"],
                "safety": report["safety_and_calibration_metrics"],
                "calibration": report["confidence_calibration"],
                "restoration": report["restoration_verification"],
                "downstream_summary": report["downstream_summary"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

