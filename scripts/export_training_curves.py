"""Export PDF-ready curve images from existing logs, without retraining."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.components.training_curves import read_training_curves, save_curve_images


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=ROOT / "artifacts/midsem/demo_run")
    parser.add_argument("--output", type=Path, default=ROOT / "review_assets/final_ui")
    args = parser.parse_args()
    results = json.loads((args.run / "metrics/comparison.json").read_text())
    frame, missing = read_training_curves(args.run, results)
    if missing or frame.empty:
        raise ValueError("Cannot export a complete comparison: missing training logs " + ", ".join(missing))
    for path in save_curve_images(frame, args.output):
        print(path)
    print(f"Read {len(frame)} epoch records from {frame.source_log.nunique()} existing logs. No training was run.")


if __name__ == "__main__":
    main()
