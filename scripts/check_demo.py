"""Launcher preflight: imports, saved checksums and local image references."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataguard.utils.demo import check_environment, check_saved_demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--optional-assets", action="store_true")
    args = parser.parse_args()
    try:
        environment = check_environment()
        print(f"[SETUP] Python {environment['python']} - required imports available", flush=True)
        try:
            saved = check_saved_demo(ROOT)
        except (ValueError, OSError, KeyError) as error:
            if not args.optional_assets:
                raise
            print(f"[APP] Saved analysis is not ready: {error}", flush=True)
        else:
            print(f"[APP] Saved analysis verified: {saved['checked_artifacts']} checksums, {saved['image_files']:,} local images, {saved['training_entries']:,} training entries", flush=True)
        return 0
    except Exception as error:
        print(f"[CHECK] {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
