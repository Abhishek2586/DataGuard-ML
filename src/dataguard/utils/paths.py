from pathlib import Path
from .config import ROOT

def artifact_root(config: dict) -> Path:
    return ROOT / config["artifact_root"]

def initialize(config: dict) -> Path:
    root = artifact_root(config)
    for name in ("manifests", "embeddings", "evidence", "scores", "versions", "models", "predictions", "metrics", "plots", "logs"):
        (root / name).mkdir(parents=True, exist_ok=True)
    for name in ("raw", "interim", "processed", "evaluator_only"):
        (ROOT / "data" / name).mkdir(parents=True, exist_ok=True)
    return root

def image_path(reference: str) -> Path:
    path = (ROOT / reference).resolve()
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError("Image reference escapes the repository")
    return path
