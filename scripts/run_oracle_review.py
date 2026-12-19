"""Create a clearly labeled evaluator-assisted reviewed dataset version."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataguard.evaluation.oracle_review import simulate_oracle_review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="mixed_issues_v1")
    parser.add_argument("--budget", type=int, default=100)
    args = parser.parse_args()
    run = ROOT / "artifacts/endsem/final" / args.run_name
    truth = ROOT / "data/evaluator_only/endsem" / f"{args.run_name}_truth.parquet"
    print(json.dumps(simulate_oracle_review(run, truth, budget=args.budget,
                     version_id=f"oracle_assisted_top{args.budget}"), indent=2))


if __name__ == "__main__":
    main()
