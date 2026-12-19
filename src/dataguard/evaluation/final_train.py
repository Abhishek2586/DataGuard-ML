"""Paired final-model experiments with an equal optimizer-update budget."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

from dataguard.evaluation.cnn import SmallCNN
from dataguard.evaluation.metrics import classification_metrics
from dataguard.evaluation.train import predict
from dataguard.evaluation.train import tensors
from dataguard.utils.hashing import config_hash
from dataguard.utils.seed import seed_everything


@dataclass(frozen=True)
class TrainingBudget:
    optimizer_updates: int
    batch_size: int = 128
    learning_rate: float = .001
    log_every: int = 100
    threads: int = 4

    def __post_init__(self):
        if min(self.optimizer_updates, self.batch_size, self.log_every, self.threads) <= 0 or self.learning_rate <= 0:
            raise ValueError("Training budget values must be positive")


def dataset_from_state(samples: pd.DataFrame, state: pd.DataFrame, image_root: Path):
    """Apply a saved membership/label overlay to immutable source images."""
    if samples.sample_id.duplicated().any() or state.sample_id.duplicated().any() or set(samples.sample_id) != set(state.sample_id):
        raise ValueError("State and source membership disagree")
    source = samples.set_index("sample_id")
    selected = state.loc[state.selected]
    if selected.empty:
        raise ValueError("Training selection is empty")
    root = Path(image_root).resolve()
    images = []
    for row in selected.itertuples():
        path = (root / str(source.loc[row.sample_id, "relative_path_or_source_ref"])).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Image reference escapes source root")
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
        if rgb.shape != (32, 32, 3):
            raise ValueError("SmallCNN requires 32x32 RGB images")
        images.append(rgb)
    return tensors(images, selected.effective_label.to_numpy(dtype=int))


def aggregate_seed_metrics(records: list[dict]) -> list[dict]:
    """Calculate descriptive mean and sample SD for paired seed conditions."""
    if not records:
        raise ValueError("No metrics to aggregate")
    frame = pd.DataFrame(records)
    required = {"condition", "seed", "accuracy", "macro_precision", "macro_recall", "macro_f1"}
    if required - set(frame) or frame.duplicated(["condition", "seed"]).any():
        raise ValueError("Missing metrics or duplicate condition/seed pair")
    seed_sets = [set(part.seed) for _, part in frame.groupby("condition")]
    if any(seeds != seed_sets[0] for seeds in seed_sets):
        raise ValueError("Conditions must use identical paired seeds")
    output = []
    for name, part in frame.groupby("condition", sort=True):
        item = {"condition": name, "seeds": sorted(int(seed) for seed in part.seed), "n_seeds": len(part)}
        for metric in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
            values = part[metric].astype(float)
            item[f"mean_{metric}"] = float(values.mean())
            item[f"std_{metric}"] = float(values.std(ddof=1)) if len(values) > 1 else None
        output.append(item)
    return output


def train_condition_fixed_updates(condition: str, seed: int, training, validation,
                                  testing, test_ids: list[str], output_root: Path,
                                  budget: TrainingBudget, *, status: str = "experiment") -> dict:
    """Train a SmallCNN for exactly the same number of optimizer steps."""
    if len(training) == 0 or len(validation) == 0 or len(testing) != len(test_ids):
        raise ValueError("Empty or mismatched training/evaluation data")
    output_root = Path(output_root)
    suffix = f"{condition}_seed{seed}"
    paths = {"models": output_root / "models" / f"{suffix}.pt",
             "predictions": output_root / "predictions" / f"{suffix}.parquet",
             "metrics": output_root / "metrics" / f"{suffix}.json",
             "plots": output_root / "plots" / f"{suffix}_confusion_matrix.png",
             "logs": output_root / "logs" / f"{suffix}_training_log.csv"}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError(f"Outputs already exist for {suffix}")
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    seed_everything(seed, budget.threads)
    model = SmallCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=budget.learning_rate)
    criterion = torch.nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(training, batch_size=budget.batch_size, shuffle=True,
                        generator=generator, num_workers=0, drop_last=False)
    validation_loader = DataLoader(validation, batch_size=budget.batch_size, shuffle=False)
    test_loader = DataLoader(testing, batch_size=budget.batch_size, shuffle=False)
    iterator = iter(loader)
    logs = []
    started = time.time()
    for step in range(1, budget.optimizer_updates + 1):
        try:
            x, y = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            x, y = next(iterator)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        if step % budget.log_every == 0 or step == budget.optimizer_updates:
            actual, predicted, _ = predict(model, validation_loader)
            logs.append({"optimizer_update": step, "training_loss": float(loss.item()),
                         "validation_accuracy": float((actual == predicted).mean())})
    actual, predicted, probs = predict(model, test_loader)
    metrics = classification_metrics(actual, predicted)
    metrics.update({"condition": condition, "seed": seed,
                    "training_size": len(training), "validation_size": len(validation),
                    "model_id": "small_cnn_v1", "preprocessing": "cifar10_normalization_v1",
                    "optimizer_updates": budget.optimizer_updates,
                    "training_budget": "exact_optimizer_updates_v1",
                    "training_config_hash": config_hash(asdict(budget)),
                    "test_split_hash": config_hash(test_ids),
                    "runtime_seconds": time.time() - started, "status": status})
    torch.save({"state_dict": model.state_dict(), "condition": condition,
                "seed": seed, "training_budget": asdict(budget)}, paths["models"])
    frame = pd.DataFrame({"sample_id": test_ids, "evaluation_label": actual,
                          "predicted_label": predicted})
    for cls in range(10):
        frame[f"p_class_{cls}"] = probs[:, cls]
    frame.to_parquet(paths["predictions"], index=False)
    pd.DataFrame(logs).to_csv(paths["logs"], index=False)
    paths["metrics"].write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(metrics["confusion_matrix"], cmap="Blues")
    ax.set(xlabel="Predicted class", ylabel="Reference class", title=f"{condition} · seed {seed}")
    fig.tight_layout()
    fig.savefig(paths["plots"], dpi=120)
    plt.close(fig)
    return metrics


def run_paired_conditions(conditions: dict[str, object], validation, testing,
                          test_ids: list[str], output_root: Path, budget: TrainingBudget,
                          seeds: tuple[int, ...] = (42, 123, 777),
                          *, status: str = "experiment") -> list[dict]:
    if len(set(seeds)) != len(seeds) or not conditions:
        raise ValueError("Use unique paired seeds and at least one condition")
    results = []
    for seed in seeds:
        for name, dataset in conditions.items():
            results.append(train_condition_fixed_updates(name, seed, dataset, validation,
                           testing, test_ids, output_root, budget, status=status))
    summary = aggregate_seed_metrics(results)
    path = Path(output_root) / "metrics/aggregate.json"
    if path.exists():
        raise FileExistsError("Aggregate already exists")
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
