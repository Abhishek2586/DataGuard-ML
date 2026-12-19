"""Small End-Sem review workflow over saved, observable artifacts.

All outputs default to artifacts/endsem/review_state. The Mid-Sem run is read
only, and this script never loads evaluator-only benchmark answers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataguard.data.import_custom import import_custom_dataset
from dataguard.review.queue import build_review_queue
from dataguard.versioning.store import commit_version, preview_version, rollback_version


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-root", type=Path, default=ROOT / "artifacts/endsem/review_state")
    parser.add_argument("--samples", type=Path, default=ROOT / "artifacts/midsem/demo_run/manifests/samples.parquet")
    commands = parser.add_subparsers(dest="command", required=True)
    queue = commands.add_parser("queue", help="Select review candidates from saved scores")
    queue.add_argument("--run", type=Path, default=ROOT / "artifacts/midsem/demo_run")
    queue.add_argument("--budget", type=int, required=True)
    importer = commands.add_parser("import-custom", help="Validate ZIP/folder plus label CSV")
    importer.add_argument("source", type=Path)
    importer.add_argument("labels_csv", type=Path)
    importer.add_argument("dataset_id")
    importer.add_argument("--destination", type=Path, default=ROOT / "data/imported")
    for name in ("preview", "commit"):
        command = commands.add_parser(name, help=f"{name.title()} explicit human decisions")
        command.add_argument("decisions_json", type=Path)
        command.add_argument("--parent", default="observed_v0")
        command.add_argument("--max-exclusion-fraction", type=float, default=.1)
        command.add_argument("--min-retained-per-class", type=int, default=1)
        if name == "commit":
            command.add_argument("--version-id", required=True)
    rollback = commands.add_parser("rollback", help="Create a new snapshot of a previous state")
    rollback.add_argument("--version-id", required=True)
    rollback.add_argument("--parent", required=True)
    rollback.add_argument("--restore", required=True)
    rollback.add_argument("--actor", required=True)
    rollback.add_argument("--reason", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "import-custom":
        print(json.dumps(import_custom_dataset(args.source, args.labels_csv,
                                               args.destination, args.dataset_id), indent=2))
        return 0
    samples = pd.read_parquet(args.samples)
    if args.command == "queue":
        run = args.run
        scores = pd.read_parquet(run / "scores/scores.parquet")
        groups = pd.read_parquet(run / "evidence/duplicate_groups.parquet")
        candidates = samples[["sample_id", "observed_label"]].merge(scores[["sample_id", "priority_score"]], on="sample_id", validate="one_to_one")
        candidates = candidates.merge(groups[["sample_id", "duplicate_group_id"]], on="sample_id", validate="one_to_one")
        chosen, skipped = build_review_queue(candidates, args.budget)
        queue_root = args.state_root / "queues"
        queue_root.mkdir(parents=True, exist_ok=True)
        selected_path = queue_root / f"budget_{args.budget}_selected.parquet"
        skipped_path = queue_root / f"budget_{args.budget}_skipped.parquet"
        if selected_path.exists() or skipped_path.exists():
            raise FileExistsError("Queue for this budget already exists; existing evidence was left unchanged")
        chosen.to_parquet(selected_path, index=False)
        skipped.to_parquet(skipped_path, index=False)
        print(json.dumps({"selected_count": len(chosen), "skipped_count": len(skipped),
                          "selected_ref": str(selected_path), "skipped_ref": str(skipped_path)}, indent=2))
        return 0
    if args.command == "rollback":
        result = rollback_version(samples, args.state_root, args.version_id, args.parent,
                                  args.restore, actor=args.actor, reason=args.reason)
        print(json.dumps(result, indent=2))
        return 0
    decisions = json.loads(args.decisions_json.read_text(encoding="utf-8"))
    if not isinstance(decisions, list):
        raise ValueError("Decision file must contain a JSON list")
    if args.command == "preview":
        _, summary = preview_version(samples, args.state_root, args.parent, decisions,
                                     args.max_exclusion_fraction, args.min_retained_per_class)
        print(summary.to_json(orient="records", indent=2))
        return 0
    result = commit_version(samples, args.state_root, args.version_id, args.parent, decisions,
                            max_exclusion_fraction=args.max_exclusion_fraction,
                            min_retained_per_class=args.min_retained_per_class)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
