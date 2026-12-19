"""Parse and plot real saved epoch logs; no model fitting or inferred series."""
from pathlib import Path
import numpy as np
import pandas as pd

LABELS = {"original": "Original Data", "corrupted": "Test-Issue Dataset", "cleaned": "DataGuard Version"}
COLORS = {"Original Data": "#6875ad", "Test-Issue Dataset": "#d69e36", "DataGuard Version": "#087f8c"}


def read_training_curves(run: Path, results: list[dict]):
    frames, missing = [], []
    for result in results:
        condition, seed = result["condition"], result["seed"]
        relative = f"logs/{condition}_seed{seed}_training_log.csv"
        path = run / relative
        if not path.exists():
            missing.append(relative)
            continue
        frame = pd.read_csv(path)
        required = ["epoch", "training_loss", "validation_accuracy"]
        if not set(required).issubset(frame.columns) or frame.empty:
            raise ValueError(f"Training log has missing columns or no epochs: {relative}")
        frame = frame[required].apply(pd.to_numeric, errors="raise")
        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError(f"Training log contains non-finite values: {relative}")
        if (frame.epoch < 1).any() or (frame.epoch % 1 != 0).any() or frame.epoch.duplicated().any():
            raise ValueError(f"Training log has invalid epoch numbers: {relative}")
        if (frame.training_loss < 0).any() or not frame.validation_accuracy.between(0, 1).all():
            raise ValueError(f"Training log contains invalid loss or accuracy: {relative}")
        frame["condition"], frame["seed"] = condition, seed
        frame["source_log"] = relative
        frames.append(frame.sort_values("epoch"))
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), missing


def curve_series(frame):
    names = frame.condition.map(LABELS).fillna(frame.condition)
    return names + " · seed " + frame.seed.astype(str) if frame.seed.nunique() > 1 else names


def save_curve_images(frame: pd.DataFrame, destination: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter, MaxNLocator
    destination.mkdir(parents=True, exist_ok=True)
    images = []
    for field, title, ylabel, filename in [
        ("validation_accuracy", "Validation Accuracy During Training", "Validation Accuracy", "07_training_validation_accuracy.png"),
        ("training_loss", "Training Loss", "Training Loss", "08_training_loss.png"),
    ]:
        fig, ax = plt.subplots(figsize=(12, 6))
        for (condition, seed), group in frame.groupby(["condition", "seed"], sort=False):
            group = group.sort_values("epoch")
            label = LABELS.get(condition, condition)
            name = label + (f" · seed {seed}" if frame.seed.nunique() > 1 else "")
            ax.plot(group.epoch, group[field], marker="o", linewidth=2.5, markersize=6,
                    label=name, color=COLORS.get(label))
        ax.set(title=title, xlabel="Epoch", ylabel=ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if field == "validation_accuracy":
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        else:
            ax.set_ylim(bottom=0)
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="best")
        fig.text(.08, .02, "Source: saved per-epoch logs. Preliminary experiment; no statistical significance is established.", fontsize=10, color="#475569")
        fig.tight_layout(rect=(0, .05, 1, 1))
        output = destination / filename
        fig.savefig(output, dpi=300, facecolor="white")
        plt.close(fig)
        images.append(output)
    return images
