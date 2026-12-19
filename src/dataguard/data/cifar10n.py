"""CIFAR-10N alignment and truth-isolated benchmark preparation.

The official PyTorch label file uses torchvision CIFAR-10 training order.
Clean labels are used only to validate alignment and write evaluator truth.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy._core.multiarray import _reconstruct
from PIL import Image

from dataguard.data.final_protocol import final_cifar10_splits
from dataguard.data.sample_ids import sample_id
from dataguard.utils.config import ROOT
from dataguard.utils.hashing import file_hash, pixel_hash

VARIANTS = {"aggregate": "aggre_label", "worst": "worse_label",
            "random1": "random_label1", "random2": "random_label2",
            "random3": "random_label3"}
SOURCE_URL = "https://github.com/UCSC-REAL/cifar-10-100n/raw/refs/heads/main/data/CIFAR-10_human.pt"


def load_human_labels(path: Path, clean_training_labels) -> dict[str, np.ndarray]:
    """Safely load official arrays and fail closed on image-order mismatch."""
    safe = [(_reconstruct, "numpy.core.multiarray._reconstruct"),
            (_reconstruct, "numpy._core.multiarray._reconstruct"),
            (np.ndarray, "numpy.ndarray"), (np.dtype, "numpy.dtype"),
            np.dtype("int64").__class__]
    with torch.serialization.safe_globals(safe):
        raw = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict) or set(raw) != {"clean_label", *VARIANTS.values()}:
        raise ValueError("Unexpected CIFAR-10N label keys")
    arrays = {}
    for name, values in raw.items():
        arr = np.asarray(values)
        if arr.shape != (50_000,) or not np.issubdtype(arr.dtype, np.integer) or not np.isin(arr, range(10)).all():
            raise ValueError(f"Invalid CIFAR-10N label array: {name}")
        arrays[name] = arr.astype(np.int64, copy=True)
    clean = np.asarray(clean_training_labels)
    if clean.shape != (50_000,) or not np.array_equal(arrays["clean_label"], clean):
        raise ValueError("CIFAR-10N clean labels do not align with torchvision CIFAR-10 training order")
    return arrays


def build_cifar10n_tables(training_data, clean_training_labels, arrays: dict,
                          indices, variant: str, image_ref_prefix: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return observable records and evaluator answers in separate tables."""
    if variant not in VARIANTS:
        raise ValueError("Unknown CIFAR-10N variant")
    indices = np.asarray(indices, dtype=np.int64)
    if len(indices) == 0 or len(set(indices)) != len(indices) or (indices < 0).any() or (indices >= 50_000).any():
        raise ValueError("Invalid or duplicate source indices")
    if not np.array_equal(np.asarray(clean_training_labels), arrays["clean_label"]):
        raise ValueError("CIFAR-10N alignment failed")
    if np.asarray(training_data).shape != (50_000, 32, 32, 3):
        raise ValueError("Expected CIFAR-10 training image array")
    observed = arrays[VARIANTS[variant]]
    rows, truth = [], []
    for index in indices:
        sid = sample_id(int(index))
        rows.append({"sample_id": sid, "source_index": int(index),
                     "observed_label": int(observed[index]), "split": "train",
                     "relative_path_or_source_ref": f"{image_ref_prefix}/{sid}.png",
                     "content_hash": pixel_hash(training_data[index])})
        truth.append({"sample_id": sid, "source_index": int(index),
                      "reference_label": int(arrays["clean_label"][index]),
                      "is_label_issue": bool(observed[index] != arrays["clean_label"][index])})
    return pd.DataFrame(rows), pd.DataFrame(truth)


def prepare_cifar10n(label_file: Path, variant: str, run_name: str,
                     *, seed: int = 2026, smoke_per_class: int | None = None,
                     group: str | None = None,
                     reuse_images_from: str | None = None) -> dict:
    """Write a new benchmark run; never overwrite an existing run or answer file."""
    from dataguard.data.load_cifar10 import load_cifar10
    if variant not in VARIANTS or not run_name.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Invalid variant or run name")
    if smoke_per_class is not None and not 1 <= smoke_per_class <= 4_000:
        raise ValueError("smoke_per_class must be between 1 and 4,000")
    if group not in (None, "final"):
        raise ValueError("Unsupported CIFAR-10N artifact group")
    if reuse_images_from and not reuse_images_from.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Unsafe reusable run name")
    run = ROOT / "artifacts/endsem/cifar10n" / (group or "") / run_name
    answer = ROOT / "data/evaluator_only/endsem" / f"{group + '_' if group else ''}{run_name}_truth.parquet"
    image_dir = ROOT / "data/processed/endsem_cifar10n" / (group or "") / run_name
    protocol_path = run / "protocol.json"
    if protocol_path.is_file():
        report = json.loads(protocol_path.read_text())
        if (report["variant"] != variant or report["seed"] != seed or
                report["smoke_per_class"] != smoke_per_class or report.get("group") != group or
                report.get("reused_images_from") != reuse_images_from or
                report["label_file_sha256"] != file_hash(label_file) or
                not answer.is_file() or file_hash(run / "samples.parquet") != report["samples_sha256"]):
            raise ValueError("Completed CIFAR-10N preparation failed resume validation")
        return {**report, "resume_status": "cached_valid"}
    if run.exists() or answer.exists() or image_dir.exists():
        raise FileExistsError("Incomplete CIFAR-10N preparation exists; preserve it for investigation")
    train = load_cifar10(True)
    arrays = load_human_labels(label_file, train.targets)
    splits = final_cifar10_splits(train.targets, seed)
    selected = splits["audit_train"]
    if smoke_per_class is not None:
        clean = np.asarray(train.targets)
        selected = np.sort(np.concatenate([selected[clean[selected] == cls][:smoke_per_class]
                                           for cls in range(10)]))
    reusable = None
    if reuse_images_from:
        reusable_run = ROOT / "artifacts/endsem/cifar10n" / (group or "") / reuse_images_from
        reusable = pd.read_parquet(reusable_run / "samples.parquet")
        reusable_protocol = json.loads((reusable_run / "protocol.json").read_text())
        if reusable_protocol["seed"] != seed or reusable_protocol["audit_count"] != len(selected):
            raise ValueError("Reusable CIFAR-10N run has a different split")
        image_prefix = None
    else:
        image_prefix = image_dir.relative_to(ROOT).as_posix()
    visible, truth = build_cifar10n_tables(train.data, train.targets, arrays, selected,
                                           variant, image_prefix or "shared")
    if reusable is not None:
        left = visible[["sample_id", "source_index", "content_hash"]].sort_values("sample_id").reset_index(drop=True)
        right = reusable[["sample_id", "source_index", "content_hash"]].sort_values("sample_id").reset_index(drop=True)
        if not left.equals(right):
            raise ValueError("Reusable CIFAR-10N image identities differ")
        visible["relative_path_or_source_ref"] = reusable.set_index("sample_id").loc[
            visible.sample_id, "relative_path_or_source_ref"].to_numpy()
        if not all((ROOT / ref).is_file() for ref in visible.relative_path_or_source_ref):
            raise FileNotFoundError("Reusable CIFAR-10N image is missing")
    run.mkdir(parents=True)
    if reusable is None:
        image_dir.mkdir(parents=True)
    answer.parent.mkdir(parents=True, exist_ok=True)
    try:
        if reusable is None:
            for row in visible.itertuples():
                Image.fromarray(train.data[row.source_index]).save(image_dir / f"{row.sample_id}.png")
        visible.to_parquet(run / "samples.parquet", index=False)
        pd.DataFrame({"source_index": splits["detector_development"],
                      "sample_id": [sample_id(int(i)) for i in splits["detector_development"]]}).to_parquet(
                          run / "detector_development.parquet", index=False)
        pd.DataFrame({"source_index": splits["model_validation"],
                      "sample_id": [sample_id(int(i)) for i in splits["model_validation"]]}).to_parquet(
                          run / "model_validation.parquet", index=False)
        truth.to_parquet(answer, index=False)
        report = {"run_name": run_name, "group": group, "variant": variant, "seed": seed,
                  "reused_images_from": reuse_images_from,
                  "audit_count": len(visible), "full_audit_count": len(splits["audit_train"]),
                  "detector_development_count": 5_000, "model_validation_count": 5_000,
                  "smoke_per_class": smoke_per_class, "label_file_sha256": file_hash(label_file),
                  "label_source": SOURCE_URL, "samples_sha256": file_hash(run / "samples.parquet"),
                  "truth_policy": "Evaluator-only file outside artifact run; detectors read samples only"}
        (run / "protocol.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    except Exception:
        import shutil
        shutil.rmtree(run, ignore_errors=True)
        if reusable is None:
            shutil.rmtree(image_dir, ignore_errors=True)
        answer.unlink(missing_ok=True)
        raise
