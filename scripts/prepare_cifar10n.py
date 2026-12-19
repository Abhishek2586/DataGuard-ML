"""Prepare an isolated CIFAR-10N run after obtaining official human labels."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataguard.data.cifar10n import prepare_cifar10n, VARIANTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=ROOT / "data/raw/CIFAR-10_human.pt")
    parser.add_argument("--variant", choices=VARIANTS, default="aggregate")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--smoke-per-class", type=int)
    parser.add_argument("--group", choices=["final"])
    parser.add_argument("--reuse-images-from")
    args = parser.parse_args()
    print(json.dumps(prepare_cifar10n(args.labels, args.variant, args.run_name,
                                      seed=args.seed, smoke_per_class=args.smoke_per_class,
                                      group=args.group,
                                      reuse_images_from=args.reuse_images_from), indent=2))


if __name__ == "__main__":
    main()
