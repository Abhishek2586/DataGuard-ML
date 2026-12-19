"""Build a complete, curated Windows handoff without user environments or private uploads."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRS = ("app", "src", "scripts", "configs", "tests", "docs", "review_assets", "tools")
RUNTIME_DIRS = (
    "artifacts/midsem/demo_run",
    "artifacts/endsem/final/mixed_issues_v1",
    "artifacts/endsem/final/report",
    "artifacts/endsem/cifar10n/final",
    "artifacts/endsem/review_budget/final",
    "artifacts/endsem/ablations/final",
    "artifacts/endsem/custom/custom_smoke_20261001",
    "artifacts/endsem/versions/custom_smoke_20261001",
    "data/processed/midsem_v1",
    "data/processed/endsem/mixed_issues_v1",
    "data/processed/endsem_cifar10n/final",
    "data/evaluator_only",
    "data/raw/cifar-10-batches-py",
    "data/raw/torch_hub/checkpoints",
    "data/imported/custom_smoke_20261001",
)
RUNTIME_FILES = ("data/raw/CIFAR-10_human.pt", ".streamlit/config.toml")
EXCLUDED = (
    ".git/", ".venv/", "__pycache__/", ".pytest_cache/", "browser caches/",
    ".env and secrets", "data/raw/cifar-10-python.tar.gz (duplicate of extracted batches)",
    "data/interim/", "data/processed/endsem/mixed_preflight_100/",
    "data/processed/endsem_cifar10n/aggregate_smoke_10/",
    "data/imported/Cats_Dogs_Light_02e70d2b/ (personal upload)",
    "artifacts/endsem/custom/Cats_Dogs_Light_02e70d2b/ (personal audit)",
    "artifacts/endsem/versions/Cats_Dogs_Light_02e70d2b/ (personal versions)",
    "artifacts/endsem/review_drafts/", "artifacts/endsem/*/smoke and preflight runs/",
    "artifacts/midsem/ outside the frozen demo_run/ (older duplicate run)",
    "previous ZIP packages and temporary files",
)
FORBIDDEN_NAMES = {"secrets.toml", ".env", "credentials.json", "id_rsa"}
FORBIDDEN_SUFFIXES = {".pyc", ".pyo", ".pem", ".key", ".p12", ".pfx", ".tmp", ".zip"}


def allowed(path: Path) -> bool:
    relative = path.relative_to(ROOT)
    parts = relative.parts
    if any(part in {".git", ".venv", "__pycache__", ".pytest_cache", ".mypy_cache",
                    ".ruff_cache", ".ipynb_checkpoints"} for part in parts):
        return False
    name = path.name.lower()
    if name in FORBIDDEN_NAMES or (name.startswith(".env") and name != ".env.example"):
        return False
    if name.startswith("credentials.") or name.startswith("secrets."):
        return False
    if path.suffix.lower() in FORBIDDEN_SUFFIXES or path.is_symlink():
        return False
    return True


def selected_files() -> list[Path]:
    selected = [path for path in ROOT.iterdir() if path.is_file() and allowed(path)]
    selected += [ROOT / name for name in RUNTIME_FILES]
    for name in SOURCE_DIRS + RUNTIME_DIRS:
        directory = ROOT / name
        if not directory.is_dir():
            raise FileNotFoundError(f"Required package directory is missing: {name}")
        selected.extend(path for path in directory.rglob("*") if path.is_file() and allowed(path))
    missing = [str(path.relative_to(ROOT)) for path in selected if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required package file is missing: " + ", ".join(missing))
    result = sorted(set(selected), key=lambda path: path.relative_to(ROOT).as_posix())
    if not result:
        raise ValueError("No files selected for the package")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT.parent / "DataGuard-ML-Final-Complete.zip")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(ROOT.resolve()):
        raise ValueError("Write the ZIP outside the project to avoid packaging itself")
    output.parent.mkdir(parents=True, exist_ok=True)
    files = selected_files()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    info = {"package": "DataGuard ML complete Windows handoff", "source_commit": commit,
            "file_count": len(files), "uncompressed_file_bytes": sum(path.stat().st_size for path in files),
            "public_datasets": "Extracted CIFAR-10 batches and CIFAR-10N human labels included; no dataset download needed",
            "excluded": EXCLUDED}
    temporary = output.with_suffix(output.suffix + ".partial")
    if temporary.exists():
        raise FileExistsError(f"Remove the incomplete prior build first: {temporary}")
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED,
                             compresslevel=3, allowZip64=True, strict_timestamps=False) as archive:
            for index, path in enumerate(files, 1):
                archive.write(path, arcname="DataGuard-ML/" + path.relative_to(ROOT).as_posix())
                if index % 10000 == 0:
                    print(f"[PACKAGE] {index:,}/{len(files):,} files", flush=True)
            archive.writestr("DataGuard-ML/PACKAGE_INFO.json", json.dumps(info, indent=2))
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()
    print(json.dumps({"zip": str(output), "zip_bytes": output.stat().st_size, **info}, indent=2))


if __name__ == "__main__":
    main()
