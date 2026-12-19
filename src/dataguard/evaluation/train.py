import json
import time
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataguard.utils.paths import image_path
from dataguard.utils.seed import seed_everything
from dataguard.utils.logging import stage_log
from dataguard.utils.hashing import config_hash
from dataguard.data.load_cifar10 import load_cifar10
from dataguard.contracts.schemas import CLASS_NAMES
from .cnn import SmallCNN
from .metrics import classification_metrics

def tensors(images, labels):
    values = torch.from_numpy(np.asarray(images).copy()).permute(0, 3, 1, 2).float() / 255
    values = (values - torch.tensor([0.4914, 0.4822, 0.4465])[None, :, None, None]) / torch.tensor([0.2470, 0.2435, 0.2616])[None, :, None, None]
    return TensorDataset(values, torch.tensor(np.asarray(labels), dtype=torch.long))

def observed_dataset(samples):
    images = []
    for ref in samples.relative_path_or_source_ref:
        with Image.open(image_path(ref)) as image:
            images.append(np.asarray(image.convert("RGB")))
    return tensors(images, samples.observed_label.to_numpy())

def predict(model, loader):
    model.eval()
    predictions, labels, probs = [], [], []
    with torch.inference_mode():
        for x, y in loader:
            p = model(x).softmax(dim=1).numpy()
            probs.extend(p)
            predictions.extend(p.argmax(axis=1))
            labels.extend(y.numpy())
    return np.asarray(labels), np.asarray(predictions), np.asarray(probs)

def train_model_condition(condition, training, validation, testing, test_ids, root, config, seed):
    stage_log("TRAINING", "Training %s condition, seed=%s", condition, seed)
    seed_everything(seed, config["training"]["threads"])
    model = SmallCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
    criterion = torch.nn.CrossEntropyLoss()
    batch = config["training"]["batch_size"]
    train_loader = DataLoader(training, batch_size=batch, shuffle=True, generator=torch.Generator().manual_seed(seed), num_workers=0)
    validation_loader = DataLoader(validation, batch_size=batch, shuffle=False)
    test_loader = DataLoader(testing, batch_size=batch, shuffle=False)
    logs, started = [], time.time()
    for epoch in range(config["training"]["epochs"]):
        model.train()
        total = 0.0
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        actual, predicted, _ = predict(model, validation_loader)
        accuracy = float((actual == predicted).mean())
        logs.append({"epoch": epoch + 1, "training_loss": total / len(training), "validation_accuracy": accuracy})
        stage_log("TRAINING", "%s seed=%s epoch=%s loss=%.4f validation_accuracy=%.4f", condition, seed, epoch + 1, logs[-1]["training_loss"], accuracy)
    actual, predicted, probs = predict(model, test_loader)
    metrics = classification_metrics(actual, predicted)
    metrics.update(condition=condition, seed=seed, training_size=len(training), validation_size=len(validation), model_id="small_cnn_v1", config_hash=config_hash(config["training"]), split_hash=config_hash(list(test_ids)), runtime_seconds=time.time() - started, training_budget="Fixed epochs; final checkpoint, no test-based selection", status="preliminary subset results")
    suffix = f"{condition}_seed{seed}"
    torch.save({"state_dict": model.state_dict(), "model_id": "small_cnn_v1", "seed": seed}, root / f"models/{suffix}.pt")
    pd.DataFrame(logs).to_csv(root / f"logs/{suffix}_training_log.csv", index=False)
    prediction = pd.DataFrame({"sample_id": test_ids, "evaluation_label": actual, "predicted_label": predicted})
    for cls in range(10):
        prediction[f"p_class_{cls}"] = probs[:, cls]
    prediction.to_parquet(root / f"predictions/{suffix}.parquet", index=False)
    (root / f"metrics/{suffix}.json").write_text(json.dumps(metrics, indent=2))
    stage_log("EVALUATION", "Metrics saved for %s", suffix)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(metrics["confusion_matrix"], cmap="Blues")
    ax.set(xticks=range(10), yticks=range(10), xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, xlabel="Predicted class", ylabel="Evaluation class", title=f"{condition} — seed {seed}")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(root / f"plots/{suffix}_confusion_matrix.png", dpi=150)
    plt.close(fig)
    return metrics

def train_comparisons(root, config):
    train, test = load_cifar10(), load_cifar10(False)
    subset = pd.read_parquet(root / "manifests/subset_manifest.parquet")
    val_manifest = pd.read_parquet(root / "manifests/validation_manifest.parquet")
    test_manifest = pd.read_parquet(root / "manifests/test_manifest.parquet")
    original_indices = subset.source_index.to_numpy()
    val_indices = val_manifest.source_index.to_numpy()
    test_indices = test_manifest.source_index.to_numpy()
    original = tensors(train.data[original_indices], np.asarray(train.targets)[original_indices])
    validation = tensors(train.data[val_indices], np.asarray(train.targets)[val_indices])
    testing = tensors(test.data[test_indices], np.asarray(test.targets)[test_indices])
    samples = pd.read_parquet(root / "manifests/samples.parquet")
    cleaned = pd.read_parquet(root / "versions/v1/selected_samples.parquet")
    conditions = {"original": original, "corrupted": observed_dataset(samples), "cleaned": observed_dataset(cleaned)}
    results = []
    for seed in config["training"]["seeds"]:
        for name, dataset in conditions.items():
            path = root / f"metrics/{name}_seed{seed}.json"
            if path.exists():
                results.append(json.loads(path.read_text()))
            else:
                results.append(train_model_condition(name, dataset, validation, testing, test_manifest.sample_id.tolist(), root, config, seed))
    (root / "metrics/comparison.json").write_text(json.dumps(results, indent=2))
    return results
