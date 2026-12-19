"""Read-only environment and saved-demo checks. Never regenerates results."""
import importlib
import json
import sys
from pathlib import Path
from .hashing import file_hash

KEY_IMPORTS = ("torch", "torchvision", "sklearn", "cleanlab", "numpy", "pandas",
               "pyarrow", "PIL", "cv2", "streamlit", "plotly", "matplotlib", "yaml")


def check_environment():
    if sys.version_info < (3, 11):
        raise ValueError("Python 3.11 or newer is required.")
    failed = []
    for module in KEY_IMPORTS:
        try:
            importlib.import_module(module)
        except Exception as error:
            failed.append(f"{module}: {error}")
    if failed:
        raise ValueError("Required imports failed. Run Setup.ps1.\n" + "\n".join(failed))
    return {"python": sys.version.split()[0], "executable": sys.executable}


def check_saved_demo(repository: Path):
    import pandas as pd
    run = repository / "artifacts/midsem/demo_run"
    if not (run / "run_manifest.json").is_file():
        raise ValueError("Saved analysis is missing. Transfer the measured assets or run Run-MidSem.ps1 explicitly to regenerate.")
    manifest = json.loads((run / "run_manifest.json").read_text())
    if manifest.get("state") != "complete":
        raise ValueError("The saved analysis is not marked complete.")
    required = ["manifests/samples.parquet", "evidence/evidence.parquet",
                "scores/scores.parquet", "scores/audit_summary.json",
                "versions/v1/dataset_version.json", "metrics/comparison.json"]
    hashes = manifest.get("artifact_hashes", {})
    if not hashes:
        raise ValueError("The saved analysis has no artifact checksum record.")
    missing = [name for name in required if not (run / name).is_file()]
    for relative, expected in hashes.items():
        path = (run / relative).resolve()
        if not path.is_relative_to(run.resolve()):
            raise ValueError("A saved result path escapes its analysis directory.")
        if not path.is_file():
            missing.append(relative)
        elif file_hash(path) != expected:
            raise ValueError(f"Saved result checksum mismatch: {relative}. Restore the measured asset; it was not repaired automatically.")
    if missing:
        raise ValueError("Saved analysis files are missing: " + ", ".join(sorted(set(missing))[:8]))
    samples = pd.read_parquet(run / "manifests/samples.parquet")
    references = samples.relative_path_or_source_ref.unique()
    missing_images = []
    for reference in references:
        path = (repository / reference).resolve()
        if not path.is_relative_to(repository.resolve()):
            raise ValueError("An image reference escapes the repository.")
        if not path.is_file():
            missing_images.append(reference)
    if missing_images:
        raise ValueError(f"{len(missing_images)} required image files are missing (first: {missing_images[0]}). Transfer data/processed with the saved results or regenerate explicitly.")
    return {"run_id": manifest["run_id"], "state": manifest["state"],
            "checked_artifacts": len(hashes), "image_files": len(references),
            "training_entries": len(samples)}
