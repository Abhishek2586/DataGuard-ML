"""Truth-free, staged audit of an immutable imported image dataset.

The saved CIFAR experiments are never read or modified here. Every detector is
joined by stable sample_id; optional failures remain visible in the run record.
"""

from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd
import torch
from cleanlab.filter import find_label_issues
from cleanlab.rank import get_label_quality_scores
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision.models import ResNet18_Weights, resnet18

from dataguard.contracts.validators import validate_visible
from dataguard.detection.anomaly import compute_anomaly_evidence
from dataguard.detection.clustering import cluster_context
from dataguard.detection.similarity import retrieve_neighbors
from dataguard.evidence.build_evidence import compute_quality_evidence
from dataguard.repair.policy import score_and_route
from dataguard.scoring.priority_score import compute_priority
from dataguard.utils.config import ROOT
from dataguard.utils.hashing import config_hash, file_hash

CHECKS = ("exact_copies", "image_quality", "resnet_features", "visual_similarity",
          "unusual_images", "cluster_context", "label_consistency")


def _group_copies(samples: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for digest, group in samples.groupby("content_hash", sort=True):
        representative = min(group.sample_id)
        conflict = group.observed_label.nunique() > 1
        for sid in group.sample_id:
            rows.append({"sample_id": sid, "duplicate_group_id": digest,
                         "representative_id": representative, "group_size": len(group),
                         "duplicate_conflict": bool(conflict),
                         "duplicate_evidence": float(len(group) > 1)})
    return pd.DataFrame(rows)


def _features(samples: pd.DataFrame, stage: Path, config: dict,
              progress: Callable[[str], None]) -> np.ndarray:
    """Use the benchmark's frozen ResNet-18 weights and default preprocessing."""
    torch.hub.set_dir(str(ROOT / "data/raw/torch_hub"))
    weights = ResNet18_Weights.DEFAULT
    transform = weights.transforms()
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    torch.set_num_threads(max(1, min(4, int(config.get("training", {}).get("threads", 4)))))
    unique = samples.drop_duplicates("content_hash")
    vectors: dict[str, np.ndarray] = {}
    batch_size = max(1, int(config["features"]["batch_size"]))
    with torch.inference_mode():
        for start in range(0, len(unique), batch_size):
            batch = unique.iloc[start:start + batch_size]
            tensors = []
            for ref in batch.relative_path_or_source_ref:
                path = (ROOT / str(ref)).resolve()
                if not path.is_relative_to(ROOT.resolve()):
                    raise ValueError("Image reference escapes the repository")
                with Image.open(path) as image:
                    tensors.append(transform(image.convert("RGB")))
            values = model(torch.stack(tensors)).cpu().numpy()
            vectors.update(zip(batch.content_hash, values))
            progress(f"Features: {min(start + batch_size, len(unique)):,} of {len(unique):,} unique images")
    embeddings = np.stack([vectors[digest] for digest in samples.content_hash]).astype(np.float32)
    np.save(stage / "embeddings/embeddings.npy", embeddings)
    pd.DataFrame({"sample_id": samples.sample_id, "embedding_row": range(len(samples)),
                  "extractor_name": "resnet18", "extractor_version": str(weights)}).to_parquet(
                      stage / "embeddings/embedding_index.parquet", index=False)
    return embeddings


def _label_evidence(samples: pd.DataFrame, embeddings: np.ndarray, groups: pd.DataFrame,
                    stage: Path, config: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Grouped OOF logistic regression with dynamic class count, then Cleanlab."""
    labels = samples.observed_label.to_numpy(dtype=int)
    classes = np.sort(np.unique(labels))
    if len(classes) < 2:
        raise ValueError("Label consistency requires at least two classes")
    group_ids = groups.set_index("sample_id").loc[samples.sample_id, "duplicate_group_id"].to_numpy()
    distinct_per_class = [len(set(group_ids[labels == cls])) for cls in classes]
    folds = min(int(config["detection"]["oof_folds"]), min(distinct_per_class))
    if folds < 3:
        raise ValueError("Not enough independent examples per class for grouped cross-validation")
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=int(config["seed"]))
    probabilities = np.full((len(samples), len(classes)), np.nan, dtype=float)
    fold_id = np.full(len(samples), -1, dtype=int)
    provenance = []
    for fold, (train, held_out) in enumerate(splitter.split(embeddings, labels, group_ids)):
        if set(group_ids[train]) & set(group_ids[held_out]):
            raise ValueError("An exact-copy family crossed an OOF fold")
        if set(labels[train]) != set(classes) or not len(held_out):
            raise ValueError("Grouped folds cannot train every class without leakage")
        model = make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=1500, C=0.1, random_state=int(config["seed"])))
        model.fit(embeddings[train], labels[train])
        predicted = model.predict_proba(embeddings[held_out])
        for column, cls in enumerate(model.classes_):
            probabilities[held_out, np.where(classes == cls)[0][0]] = predicted[:, column]
        fold_id[held_out] = fold
        joblib.dump(model, stage / f"models/oof_fold_{fold}.joblib")
        provenance.append({"fold_id": fold, "training_ids": samples.sample_id.iloc[train].tolist(),
                           "held_out_ids": samples.sample_id.iloc[held_out].tolist()})
    if (fold_id < 0).any() or not np.isfinite(probabilities).all() or (probabilities < 0).any() or not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError("OOF probabilities are incomplete or invalid")
    oof = pd.DataFrame({"sample_id": samples.sample_id, "fold_id": fold_id,
                        "observed_label": labels})
    for column, cls in enumerate(classes):
        oof[f"p_class_{int(cls)}"] = probabilities[:, column]
    encoded = np.searchsorted(classes, labels)
    quality = get_label_quality_scores(labels=encoded, pred_probs=probabilities,
                                       method="self_confidence")
    flags = find_label_issues(labels=encoded, pred_probs=probabilities, n_jobs=1)
    if not np.isfinite(quality).all():
        raise ValueError("Cleanlab returned nonfinite label quality")
    labels_out = pd.DataFrame({"sample_id": samples.sample_id, "label_quality": quality,
                               "label_inconsistency": 1 - quality,
                               "label_issue_flag": flags.astype(bool),
                               "top_probable_label": classes[probabilities.argmax(axis=1)],
                               "model_disagreement": classes[probabilities.argmax(axis=1)] != labels})
    protocol = {"class_order": classes.astype(int).tolist(), "grouping": "SHA-256 file bytes",
                "folds": provenance, "method": "frozen ResNet-18 + scaled logistic regression + Cleanlab"}
    oof.to_parquet(stage / "evidence/oof_predictions.parquet", index=False)
    labels_out.to_parquet(stage / "evidence/label_issues.parquet", index=False)
    (stage / "evidence/oof_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    return oof, labels_out, protocol


def audit_custom_dataset(dataset_dir: Path, output_root: Path, config: dict,
                         progress: Callable[[str], None] | None = None) -> dict:
    """Run every feasible truth-free detector and save one immutable audit."""
    progress = progress or (lambda _message: None)
    dataset_dir, output_root = Path(dataset_dir).resolve(), Path(output_root)
    if not dataset_dir.is_relative_to((ROOT / "data/imported").resolve()):
        raise ValueError("Custom audit requires a validated imported dataset")
    manifest = json.loads((dataset_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    sample_path = dataset_dir / manifest["samples_ref"]
    if file_hash(sample_path) != manifest["samples_hash"]:
        raise ValueError("Imported sample manifest hash mismatch")
    samples = pd.read_parquet(sample_path)
    validate_visible(samples)
    if samples.empty or samples.content_hash.isna().any():
        raise ValueError("Invalid imported samples")
    target = output_root / manifest["dataset_id"]
    if target.exists():
        previous = target / "audit_manifest.json"
        if previous.is_file() and json.loads(previous.read_text(encoding="utf-8")).get("schema_version", 1) < 2:
            target = target / "full_v2"
        if target.exists():
            raise FileExistsError("Custom audit already exists; it was not overwritten")
    output_root.mkdir(parents=True, exist_ok=True)
    stage = output_root / f".{manifest['dataset_id']}-{uuid.uuid4().hex}.tmp"
    for folder in ("evidence", "embeddings", "models", "scores"):
        (stage / folder).mkdir(parents=True, exist_ok=True)
    checks = {name: {"status": "NOT_AVAILABLE", "reason": "Not run"} for name in CHECKS}

    def complete(name: str, frame: pd.DataFrame, relative: str):
        frame.to_parquet(stage / relative, index=False)
        checks[name] = {"status": "AVAILABLE", "artifact": relative}

    def unavailable(name: str, reason: str, failed: bool = False):
        checks[name] = {"status": "FAILED" if failed else "NOT_AVAILABLE", "reason": reason}

    try:
        referenced = samples.copy()
        referenced["relative_path_or_source_ref"] = [
            (dataset_dir / ref).resolve().relative_to(ROOT.resolve()).as_posix()
            for ref in samples.relative_path_or_source_ref]
        progress("Checking exact copies")
        duplicate = _group_copies(samples)
        complete("exact_copies", duplicate, "evidence/duplicate_groups.parquet")
        progress("Checking image quality")
        quality = compute_quality_evidence(referenced)
        complete("image_quality", quality, "evidence/quality.parquet")
        embeddings = None
        try:
            progress("Extracting frozen ResNet-18 image features")
            embeddings = _features(referenced, stage, config, progress)
            checks["resnet_features"] = {"status": "AVAILABLE", "artifact": "embeddings/embeddings.npy"}
        except Exception as error:
            unavailable("resnet_features", f"Feature extraction failed: {error}", failed=True)
        neighbors = anomaly = clusters = labels_out = None
        unlabeled_id = manifest.get("unlabeled_label_id")
        labeled_mask = samples.observed_label != unlabeled_id if unlabeled_id is not None else np.ones(len(samples), dtype=bool)
        labeled_samples = samples.loc[labeled_mask].reset_index(drop=True)
        if embeddings is not None:
            if len(samples) >= 2:
                try:
                    progress("Finding visually similar images")
                    neighbors = retrieve_neighbors(embeddings, samples.sample_id,
                                                   int(config["detection"]["top_k_neighbors"]))
                    complete("visual_similarity", neighbors, "evidence/neighbors.parquet")
                except Exception as error:
                    unavailable("visual_similarity", f"Similarity check failed: {error}", failed=True)
            else:
                unavailable("visual_similarity", "At least two images are needed")
            if len(samples) >= 5:
                try:
                    progress("Checking unusual image patterns")
                    anomaly = compute_anomaly_evidence(embeddings, samples.sample_id, stage, int(config["seed"]))
                    complete("unusual_images", anomaly, "evidence/anomaly.parquet")
                except Exception as error:
                    unavailable("unusual_images", f"Unusualness check failed: {error}", failed=True)
                try:
                    progress("Building visual context groups")
                    clusters = cluster_context(embeddings, samples.sample_id, stage,
                                               int(config["detection"]["clusters"]), int(config["seed"]))
                    complete("cluster_context", clusters, "evidence/clusters.parquet")
                except Exception as error:
                    unavailable("cluster_context", f"Visual grouping failed: {error}", failed=True)
            else:
                unavailable("unusual_images", "At least five images are needed")
                unavailable("cluster_context", "At least five images are needed")
            try:
                progress("Checking label consistency without training on held-out images")
                if labeled_samples.empty:
                    raise ValueError("No class labels were provided")
                _, labels_out, _ = _label_evidence(labeled_samples, embeddings[labeled_mask], duplicate,
                                                    stage, config)
                checks["label_consistency"] = {"status": "AVAILABLE", "artifact": "evidence/label_issues.parquet",
                                               "checked_images": len(labeled_samples), "total_images": len(samples)}
            except ValueError as error:
                unavailable("label_consistency", str(error))
            except Exception as error:
                unavailable("label_consistency", f"Label consistency check failed: {error}", failed=True)
        else:
            for name in ("visual_similarity", "unusual_images", "cluster_context", "label_consistency"):
                unavailable(name, "Frozen image features were unavailable")
        evidence = referenced.merge(duplicate, on="sample_id", validate="one_to_one").merge(
            quality, on="sample_id", validate="one_to_one")
        for optional in (neighbors, anomaly, clusters, labels_out):
            if optional is not None:
                evidence = evidence.merge(optional, on="sample_id", validate="one_to_one")
        for column in ("label_inconsistency", "anomaly_severity", "anomaly_raw",
                       "label_quality", "top_probable_label"):
            if column not in evidence:
                evidence[column] = np.nan
        for column in ("label_issue_flag", "model_disagreement"):
            if column not in evidence:
                evidence[column] = False
            else:
                evidence[column] = evidence[column].fillna(False).astype(bool)
        if "nearest_neighbor_ids" not in evidence:
            evidence["nearest_neighbor_ids"] = [[] for _ in range(len(evidence))]
            evidence["nearest_neighbor_similarities"] = [[] for _ in range(len(evidence))]
        reasons = []
        for row in evidence.itertuples():
            codes = []
            if row.model_disagreement:
                codes.append("LABEL_MODEL_DISAGREEMENT")
            if row.group_size > 1:
                codes.append("EXACT_DUPLICATE")
            if row.duplicate_conflict:
                codes.append("LABEL_CONFLICT_IN_DUPLICATE_GROUP")
            if row.anomaly_severity >= .8:
                codes.append("HIGH_ANOMALY")
            if row.quality_severity >= .8:
                codes.append("LOW_IMAGE_QUALITY")
            if row.nearest_neighbor_similarities and row.nearest_neighbor_similarities[0] >= .98 and row.group_size == 1:
                codes.append("POSSIBLE_NEAR_DUPLICATE")
            if row.decode_failure:
                codes.append("DECODE_FAILURE")
            reasons.append(codes)
        evidence["explanation_codes"] = reasons
        evidence["signals_available"] = [[name for name in CHECKS if checks[name]["status"] == "AVAILABLE"]
                                         for _ in range(len(evidence))]
        validate_visible(evidence)
        progress("Consolidating evidence and review priority")
        scores = score_and_route(evidence, compute_priority(evidence, config),
                                 float(config["scoring"]["review_threshold"]))
        evidence.to_parquet(stage / "evidence.parquet", index=False)
        scores.to_parquet(stage / "scores.parquet", index=False)
        artifacts = {p.relative_to(stage).as_posix(): file_hash(p) for p in stage.rglob("*") if p.is_file()}
        report = {"schema_version": 2, "dataset_id": manifest["dataset_id"],
                  "run_id": f"custom_{manifest['dataset_id']}",
                  "created_at": datetime.now(timezone.utc).isoformat(),
                  "source_version": "observed_v0", "sample_count": len(samples),
                  "class_count": len(manifest["label_map"]),
                  "labeled_count": int(labeled_mask.sum()), "unlabeled_count": int((~labeled_mask).sum()),
                  "checks": checks,
                  "signals": [name for name in CHECKS if checks[name]["status"] == "AVAILABLE"],
                  "unavailable_signals": [name for name in CHECKS if checks[name]["status"] != "AVAILABLE"],
                  "score_note": "Available L/A/D/Q weights renormalized; inspection rank, not error probability",
                  "source_samples_hash": manifest["samples_hash"],
                  "config_hash": config_hash(config),
                  "feature_model": "ResNet18_Weights.DEFAULT" if embeddings is not None else None,
                  "seed": int(config["seed"]), "artifacts": artifacts,
                  "evidence_hash": file_hash(stage / "evidence.parquet"),
                  "scores_hash": file_hash(stage / "scores.parquet")}
        (stage / "audit_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        stage.rename(target)
        progress("Audit complete")
        return report
    finally:
        if stage.exists():
            shutil.rmtree(stage)
