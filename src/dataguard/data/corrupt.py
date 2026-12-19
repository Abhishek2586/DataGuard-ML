"""Benchmark generator. Hidden truth is written separately, never a detector input."""
import json
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from dataguard.contracts.validators import validate_samples
from dataguard.utils.config import ROOT
from dataguard.utils.paths import initialize
from dataguard.utils.hashing import pixel_hash, config_hash
from .sample_ids import sample_id
from .build_subset import stratified_indices
from .splits import reserve_validation
from .load_cifar10 import load_cifar10

def generate_corruption(images, labels, source_indices, config: dict, destination) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create immutable observed occurrences and a separate evaluator answer table."""
    rng = np.random.default_rng(config["seed"])
    n = len(images)
    rates = config["corruption"]
    flip = set(rng.choice(n, round(n * rates["label_flip_rate"]), replace=False).tolist())
    degrade = set(rng.choice(n, round(n * rates["degraded_image_rate"]), replace=False).tolist())
    rows, truth = [], []
    destination.mkdir(parents=True, exist_ok=True)
    for pos, (pixels, label, index) in enumerate(zip(images, labels, source_indices)):
        sid = sample_id(int(index))
        observed = int((label + rng.integers(1, 10)) % 10) if pos in flip else int(label)
        image = Image.fromarray(pixels)
        issues, params = [], {}
        if pos in flip:
            issues.append("label_flip")
        if pos in degrade:
            image = image.filter(ImageFilter.GaussianBlur(radius=2.0))
            issues.append("degradation")
            params["gaussian_blur_radius"] = 2.0
        path = destination / f"{sid}.png"
        image.save(path)
        try:
            ref = path.relative_to(ROOT).as_posix()
        except ValueError:
            ref = path.as_posix()
        rows.append(dict(sample_id=sid, source_index=int(index), observed_label=observed, split="train", relative_path_or_source_ref=ref, content_hash=pixel_hash(np.asarray(image))))
        truth.append(dict(sample_id=sid, reference_label=int(label), issue_types=issues, corruption_parameters=json.dumps(params), source_sample_id=sid))
    for occurrence, pos in enumerate(rng.choice(n, round(n * rates["exact_duplicate_rate"]), replace=False)):
        row = dict(rows[pos])
        row["sample_id"] = sample_id(50000 + occurrence)
        rows.append(row)
        answer = dict(truth[pos])
        answer["sample_id"] = row["sample_id"]
        answer["issue_types"] = list(answer["issue_types"]) + ["exact_duplicate"]
        truth.append(answer)
    visible = pd.DataFrame(rows)
    validate_samples(visible)
    return visible, pd.DataFrame(truth)

def prepare_dataset(config: dict) -> None:
    root = initialize(config)
    train, test = load_cifar10(), load_cifar10(False)
    indices = stratified_indices(train.targets, config["dataset"]["subset_size"], config["seed"])
    validation = reserve_validation(train.targets, indices, config["dataset"]["validation_size"], config["seed"])
    subset = pd.DataFrame({"sample_id": [sample_id(int(i)) for i in indices], "source_index": indices})
    subset.to_parquet(root / "manifests/subset_manifest.parquet", index=False)
    pd.DataFrame({"sample_id": [sample_id(int(i)) for i in validation], "source_index": validation, "split": "validation"}).to_parquet(root / "manifests/validation_manifest.parquet", index=False)
    test_indices = stratified_indices(test.targets, config["dataset"]["test_size"], config["seed"])
    pd.DataFrame({"sample_id": [sample_id(int(i), "test") for i in test_indices], "source_index": test_indices, "split": "test"}).to_parquet(root / "manifests/test_manifest.parquet", index=False)
    visible, truth = generate_corruption(train.data[indices], np.asarray(train.targets)[indices], indices, config, ROOT / "data/processed" / config["run_name"])
    visible.to_parquet(root / "manifests/samples.parquet", index=False)
    truth.to_parquet(ROOT / "data/evaluator_only" / f"{config['run_name']}_truth.parquet", index=False)
    (root / "manifests/data_protocol.json").write_text(json.dumps({"audit_size": len(indices), "validation_size": len(validation), "test_size": len(test_indices), "seed": config["seed"], "config_hash": config_hash(config), "corruption": config["corruption"], "class_order": list(range(10)), "validation_policy": "Reserved from remaining official training data; never corrupted or audited", "test_policy": "Official test set; never corrupted or used to tune thresholds"}, indent=2))
