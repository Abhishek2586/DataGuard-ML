from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[3]

def load_config(path: str | Path = "configs/midsem.yaml") -> dict:
    path = Path(path)
    config = yaml.safe_load((path if path.is_absolute() else ROOT / path).read_text())
    for key in ("dataset", "corruption", "features", "detection", "scoring", "review", "training"):
        if key not in config:
            raise ValueError(f"Missing configuration section: {key}")
    if config["dataset"]["subset_size"] % 10:
        raise ValueError("Stratified CIFAR subset size must be divisible by 10")
    if any(not 0 <= rate <= 1 for rate in config["corruption"].values()):
        raise ValueError("Corruption rates must be in [0,1]")
    return config


def load_predictive_repair_config(path: str | Path = "configs/predictive_repair.yaml") -> dict:
    """Load Predictive Safe-Repair Intelligence Engine configuration."""
    target = Path(path)
    resolved = target if target.is_absolute() else ROOT / target
    if not resolved.is_file():
        raise FileNotFoundError(f"Predictive repair config not found: {resolved}")
    loaded = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict) or "predictive_repair" not in loaded:
        raise ValueError("Missing 'predictive_repair' section in configuration")
    return loaded["predictive_repair"]
