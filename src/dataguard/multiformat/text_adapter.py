"""Independent text dataset quality, anomaly, label, and Predictive Safe-Repair adapter.

Completely separate from the ResNet-18 image pipeline: uses UTF-8 byte validation,
lexical length checks, TF-IDF cosine similarity, TruncatedSVD embeddings,
Isolation Forest outliers, grouped OOF LogisticRegression + Cleanlab, and the
shared versioned Predictive Safe-Repair engine.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import shutil
import uuid
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Callable

import joblib
import numpy as np
import pandas as pd
from cleanlab.filter import find_label_issues
from cleanlab.rank import get_label_quality_scores
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize

from dataguard.contracts.validators import validate_visible
from dataguard.data import smart_import
from dataguard.detection.clustering import cluster_context
from dataguard.detection.similarity import retrieve_neighbors
from dataguard.multiformat.zip_inspector import (
    TEXT_FILE_PATH_COLUMNS,
    _decode_csv_rows,
    _norm_key,
    _parse_json_records,
)
from dataguard.repair.policy import score_and_route
from dataguard.scoring.priority_score import compute_priority
from dataguard.utils.config import ROOT
from dataguard.utils.hashing import config_hash, file_hash

TEXT_CHECKS = (
    "exact_copies",
    "text_quality",
    "text_features",
    "text_similarity",
    "unusual_texts",
    "cluster_context",
    "label_consistency",
)

_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")


def _decode_text_bytes(raw: bytes) -> tuple[str, str, bool]:
    """Validate raw document bytes without crashing on invalid encoding."""
    if b"\x00" in raw:
        preview = raw.decode("utf-8", errors="replace")
        return preview, "binary_or_null_bytes", False
    try:
        text = raw.decode("utf-8-sig")
        if "\ufffd" in text:
            return text, "utf-8_with_replacement", False
        return text, "utf-8", True
    except UnicodeDecodeError:
        preview = raw.decode("utf-8", errors="replace")
        return preview, "invalid_utf8", False


def _normalize_text_for_hash(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def import_text_dataset_from_zip(
    data: bytes,
    inspection: dict,
    destination_root: Path,
    dataset_id: str,
    title: str,
    *,
    split: str | None = None,
    text_column_override: str | None = None,
    label_column_override: str | None = None,
    selected_table_path: str | None = None,
    allow_unlabeled: bool = True,
) -> dict:
    """Import a text dataset (folder .txt/.md OR structured text CSV/TSV/JSONL) into an immutable directory."""
    destination_root = Path(destination_root)
    if not _ID_RE.fullmatch(dataset_id):
        raise ValueError("Unsafe dataset ID")
    target = destination_root / dataset_id
    if target.exists():
        raise FileExistsError("Dataset ID already exists")

    text_summary = inspection.get("text_summary")
    if not text_summary:
        raise ValueError("No text dataset detected in ZIP")

    destination_root.mkdir(parents=True, exist_ok=True)
    stage = destination_root / f".{dataset_id}-{uuid.uuid4().hex}.tmp"
    stage.mkdir()

    try:
        raw_dir = stage / "source_files"
        raw_dir.mkdir(parents=True, exist_ok=True)

        records: list[dict] = []
        wrapper = inspection.get("wrapper")
        folder_info = text_summary.get("folder_structure")
        tables = text_summary.get("tables", [])

        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if folder_info and (selected_table_path is None or not tables):
                doc_paths: list[str] = folder_info["text_files"]
                # Check optional matched metadata CSV
                csv_labels: dict[str, str] = {}
                csv_splits: dict[str, str] = {}
                meta_path = folder_info.get("matched_metadata_csv")
                if meta_path:
                    raw_csv = archive.read(inspection["archive_names"][meta_path])
                    (raw_dir / "__metadata.csv").write_bytes(raw_csv)
                    headers, rows, _, _ = _decode_csv_rows(raw_csv, meta_path)
                    path_col = smart_import._column(headers, TEXT_FILE_PATH_COLUMNS)
                    lbl_col = label_column_override or smart_import._column(headers, set(smart_import.LABEL_COLUMNS) | {"sentiment", "topic"})
                    sp_col = smart_import._column(headers, set(smart_import.SPLIT_COLUMNS))
                    doc_set = set(doc_paths)
                    if path_col:
                        for row in rows:
                            resolved = smart_import._resolve_reference(row.get(path_col, ""), meta_path, doc_set, wrapper)
                            if resolved:
                                if lbl_col:
                                    csv_labels[resolved] = str(row.get(lbl_col) or "").strip()
                                if sp_col and smart_import._split(str(row.get(sp_col) or "")):
                                    csv_splits[resolved] = str(smart_import._split(str(row.get(sp_col) or "")))

                for idx, rel in enumerate(doc_paths):
                    parts = smart_import._relative(rel, wrapper)
                    sp = csv_splits.get(rel) or (smart_import._split(parts[0]) if len(parts) > 1 else None) or "train"
                    if split and sp != split:
                        continue
                    rel_no_split = parts[1:] if smart_import._split(parts[0]) and len(parts) > 1 else parts
                    folder_lbl = (
                        rel_no_split[0]
                        if folder_info.get("folder_confident") and len(rel_no_split) > 1
                        else ""
                    )
                    label = csv_labels.get(rel, folder_lbl)
                    raw_bytes = archive.read(inspection["archive_names"][rel])
                    out_file = stage / "texts" / rel
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    out_file.write_bytes(raw_bytes)

                    decoded_text, enc_name, enc_ok = _decode_text_bytes(raw_bytes)
                    stripped = decoded_text.strip()
                    is_empty = not stripped
                    raw_hash = hashlib.sha256(raw_bytes).hexdigest()
                    norm_hash = (
                        hashlib.sha256(_normalize_text_for_hash(decoded_text).encode("utf-8", errors="replace")).hexdigest()
                        if (enc_ok and not is_empty)
                        else hashlib.sha256(f"invalid_or_empty:{idx}:{rel}:{raw_hash}".encode("utf-8")).hexdigest()
                    )
                    records.append(
                        {
                            "raw_index": idx,
                            "ref": f"texts/{rel}",
                            "original_path": rel,
                            "split": sp,
                            "label_str": label,
                            "text_content": decoded_text,
                            "text_preview": stripped[:180],
                            "char_length": len(stripped),
                            "word_count": len(stripped.split()) if stripped else 0,
                            "encoding_ok": bool(enc_ok),
                            "detected_encoding": enc_name,
                            "is_empty": bool(is_empty),
                            "content_hash": norm_hash,
                            "raw_bytes_hash": raw_hash,
                            "source_format": PurePosixPath(rel).suffix.lower().lstrip("."),
                        }
                    )
            else:
                table_meta = (
                    next((t for t in tables if t["path"] == selected_table_path), tables[0])
                    if selected_table_path
                    else max(tables, key=lambda t: t["row_count"])
                )
                src_path = table_meta["path"]
                raw_bytes = archive.read(inspection["archive_names"][src_path])
                preserved_source = raw_dir / PurePosixPath(src_path).name
                preserved_source.write_bytes(raw_bytes)

                if src_path.lower().endswith((".csv", ".tsv")):
                    headers, rows, enc_name, enc_clean = _decode_csv_rows(raw_bytes, src_path)
                else:
                    headers, rows, enc_name, enc_clean = _parse_json_records(raw_bytes, src_path)

                text_col = text_column_override or table_meta.get("text_column")
                if not text_col or text_col not in headers:
                    text_col = headers[0]
                lbl_col = label_column_override if label_column_override in headers else table_meta.get("label_column")
                sp_col = table_meta.get("split_column")

                for idx, row in enumerate(rows):
                    sp_raw = smart_import._split(str(row.get(sp_col) or "")) if sp_col else None
                    sp = sp_raw or "train"
                    if split and sp != split:
                        continue
                    raw_val = row.get(text_col)
                    text_val = "" if raw_val is None else str(raw_val)
                    stripped = text_val.strip()
                    null_marker = stripped.lower() in {"nan", "null", "none", "n/a", "na"}
                    is_empty = (not stripped) or null_marker
                    label = "" if not lbl_col or row.get(lbl_col) is None else str(row.get(lbl_col)).strip()
                    if label.lower() in {"nan", "null", "none"}:
                        label = ""
                    enc_ok = bool(enc_clean and ("\ufffd" not in text_val) and ("\x00" not in text_val))
                    row_enc = enc_name if enc_ok else "invalid_utf8_or_replacement"
                    raw_hash = hashlib.sha256(text_val.encode("utf-8", errors="replace")).hexdigest()
                    norm_hash = (
                        hashlib.sha256(_normalize_text_for_hash(text_val).encode("utf-8", errors="replace")).hexdigest()
                        if (enc_ok and not is_empty)
                        else hashlib.sha256(f"invalid_or_empty:{idx}:{src_path}:{raw_hash}".encode("utf-8")).hexdigest()
                    )
                    records.append(
                        {
                            "raw_index": idx,
                            "ref": f"source_files/{PurePosixPath(src_path).name}#row={idx}",
                            "original_path": src_path,
                            "split": sp,
                            "label_str": label,
                            "text_content": text_val,
                            "text_preview": stripped[:180],
                            "char_length": 0 if is_empty else len(stripped),
                            "word_count": 0 if is_empty else len(stripped.split()),
                            "encoding_ok": enc_ok,
                            "detected_encoding": row_enc,
                            "is_empty": bool(is_empty),
                            "content_hash": norm_hash,
                            "raw_bytes_hash": raw_hash,
                            "source_format": PurePosixPath(src_path).suffix.lower().lstrip("."),
                        }
                    )

        if not records:
            raise ValueError("No text records remained after import filtering")
        if not allow_unlabeled and any(not r["label_str"] for r in records):
            raise ValueError("Missing labels encountered while allow_unlabeled=False")

        names = sorted({r["label_str"] for r in records if r["label_str"]})
        label_map = {name: i for i, name in enumerate(names)}
        has_unlabeled = any(not r["label_str"] for r in records)
        unlabeled_id = len(label_map) if has_unlabeled else None

        sample_rows = []
        for idx, rec in enumerate(records):
            stable = hashlib.sha256(f"{idx}:{rec['original_path']}\0{rec['raw_bytes_hash']}".encode("utf-8")).hexdigest()[:20]
            lbl_str = rec["label_str"]
            sample_rows.append(
                {
                    "sample_id": f"txt_{dataset_id}_{stable}",
                    "source_index": idx,
                    "observed_label": label_map[lbl_str] if lbl_str else unlabeled_id,
                    "split": rec["split"],
                    "relative_path_or_source_ref": rec["ref"],
                    "content_hash": rec["content_hash"],
                    "raw_bytes_hash": rec["raw_bytes_hash"],
                    "text_content": rec["text_content"],
                    "text_preview": rec["text_preview"],
                    "char_length": int(rec["char_length"]),
                    "word_count": int(rec["word_count"]),
                    "encoding_ok": bool(rec["encoding_ok"]),
                    "detected_encoding": rec["detected_encoding"],
                    "is_empty": bool(rec["is_empty"]),
                    "source_format": rec["source_format"],
                    "observed_label_text": lbl_str,
                }
            )

        samples_df = pd.DataFrame(sample_rows)
        samples_df.to_parquet(stage / "samples.parquet", index=False)

        manifest = {
            "dataset_id": dataset_id,
            "modality": "text",
            "sample_count": len(samples_df),
            "label_map": label_map,
            "unlabeled_label_id": unlabeled_id,
            "labeled_count": int(sum(bool(r["label_str"]) for r in records)),
            "unlabeled_count": int(sum(not r["label_str"] for r in records)),
            "unsupported_files": inspection.get("unsupported_files", []),
            "interpretation": {
                "title": title,
                "original_zip_name": inspection["filename"],
                "modality": "text",
                "detected_structure": text_summary.get("source_type", "text_corpus"),
                "audited_split": split or "all",
                "class_count": len(label_map),
                "labeled_count": int(sum(bool(r["label_str"]) for r in records)),
                "unlabeled_count": int(sum(not r["label_str"] for r in records)),
            },
            "samples_ref": "samples.parquet",
            "samples_hash": file_hash(stage / "samples.parquet"),
        }
        (stage / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        stage.rename(target)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def _text_duplicates(samples: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for digest, group in samples.groupby("content_hash", sort=True):
        rep = min(group.sample_id)
        conflict = group.observed_label.nunique() > 1
        for sid in group.sample_id:
            rows.append(
                {
                    "sample_id": sid,
                    "duplicate_group_id": digest,
                    "representative_id": rep,
                    "group_size": int(len(group)),
                    "duplicate_conflict": bool(conflict),
                    "duplicate_evidence": float(len(group) > 1),
                }
            )
    return pd.DataFrame(rows)


def _text_quality_and_length(samples: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compute text quality evidence: encoding errors, empty text, extremely short/long bounds."""
    lengths = samples["char_length"].to_numpy(dtype=float)
    words = samples["word_count"].to_numpy(dtype=float)
    valid_mask = (~samples["is_empty"].to_numpy(dtype=bool)) & samples["encoding_ok"].to_numpy(dtype=bool)

    if valid_mask.sum() >= 3:
        valid_len = lengths[valid_mask]
        mean_len = float(np.mean(valid_len))
        std_len = float(np.std(valid_len))
        long_threshold = max(2000.0, mean_len + 3.0 * std_len, float(np.percentile(valid_len, 99)) * 1.25)
    else:
        mean_len, std_len, long_threshold = float(np.mean(lengths)) if len(lengths) else 0.0, 0.0, 4000.0

    rows = []
    short_count = 0
    long_count = 0
    for row in samples.itertuples():
        enc_ok = bool(row.encoding_ok)
        empty = bool(row.is_empty)
        c_len = int(row.char_length)
        w_cnt = int(row.word_count)

        too_short = bool((not empty) and enc_ok and (c_len < 10 or w_cnt < 3))
        too_long = bool((not empty) and enc_ok and c_len > long_threshold and c_len > 200)
        if too_short:
            short_count += 1
        if too_long:
            long_count += 1

        decode_fail = bool((not enc_ok) or empty)
        if decode_fail:
            q_sev = 1.0
        elif too_short or too_long:
            q_sev = 0.85
        else:
            q_sev = 0.05

        rows.append(
            {
                "sample_id": row.sample_id,
                "decode_failure": decode_fail,
                "encoding_failure": not enc_ok,
                "empty_text": empty,
                "too_short_text": too_short,
                "too_long_text": too_long,
                "quality_severity": float(q_sev),
            }
        )

    summary = {
        "mean_char_length": round(mean_len, 2),
        "std_char_length": round(std_len, 2),
        "long_text_threshold": round(long_threshold, 1),
        "invalid_encoding_count": int((~samples["encoding_ok"]).sum()),
        "empty_text_count": int(samples["is_empty"].sum()),
        "too_short_count": int(short_count),
        "too_long_count": int(long_count),
    }
    return pd.DataFrame(rows), summary


def _text_features(samples: pd.DataFrame, stage: Path, seed: int) -> tuple[np.ndarray, object, np.ndarray]:
    """Compute TF-IDF matrix + TruncatedSVD embeddings (never uses ResNet-18)."""
    texts = [
        str(t) if (bool(ok) and not bool(emp)) else ""
        for t, ok, emp in zip(samples.text_content, samples.encoding_ok, samples.is_empty)
    ]
    non_empty = [t for t in texts if t.strip()]
    if not non_empty:
        raise ValueError("All text entries are empty or invalid; cannot extract TF-IDF features")

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=2048, min_df=1, lowercase=True)
    tfidf = vec.fit_transform(texts)
    n_samples, n_features = tfidf.shape

    if n_samples >= 2 and n_features >= 2:
        n_comp = max(1, min(32, n_samples - 1, n_features - 1))
        svd = TruncatedSVD(n_components=n_comp, random_state=seed)
        dense = svd.fit_transform(tfidf).astype(np.float32)
    else:
        dense = tfidf.toarray().astype(np.float32)

    # Zero vectors for completely empty/invalid docs avoid division instability
    norms = np.linalg.norm(dense, axis=1, keepdims=True)
    dense_safe = np.where(norms > 1e-12, dense, 0.0).astype(np.float32)

    np.save(stage / "embeddings/embeddings.npy", dense_safe)
    pd.DataFrame(
        {
            "sample_id": samples.sample_id,
            "embedding_row": range(len(samples)),
            "extractor_name": "tfidf_svd",
            "extractor_version": f"tfidf_svd_{dense_safe.shape[1]}d",
        }
    ).to_parquet(stage / "embeddings/embedding_index.parquet", index=False)
    joblib.dump(vec, stage / "models/tfidf_vectorizer.joblib")
    return dense_safe, tfidf, np.asarray(norms.ravel() > 1e-12, dtype=bool)


def _text_anomaly(embeddings: np.ndarray, sample_ids: pd.Series, stage: Path, seed: int) -> pd.DataFrame:
    n = len(embeddings)
    unit = normalize(embeddings)
    iso = IsolationForest(n_estimators=100, contamination="auto", random_state=seed)
    iso.fit(unit)
    raw_scores = -iso.score_samples(unit)
    # Min-max rank normalization across samples into [0, 1]
    ranks = pd.Series(raw_scores).rank(method="average", pct=True).to_numpy(dtype=float)
    joblib.dump(iso, stage / "models/text_isolation_forest.joblib")
    return pd.DataFrame(
        {
            "sample_id": sample_ids.values,
            "anomaly_raw": raw_scores.astype(float),
            "anomaly_severity": np.clip(ranks, 0.0, 1.0),
        }
    )


def _text_label_evidence(
    samples: pd.DataFrame,
    tfidf_mat,
    groups: pd.DataFrame,
    stage: Path,
    config: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    labels = samples.observed_label.to_numpy(dtype=int)
    classes = np.sort(np.unique(labels))
    if len(classes) < 2:
        raise ValueError("Label consistency requires at least two classes")

    group_ids = groups.set_index("sample_id").loc[samples.sample_id, "duplicate_group_id"].to_numpy()
    distinct_per_class = [len(set(group_ids[labels == cls])) for cls in classes]
    folds = min(int(config.get("detection", {}).get("oof_folds", 5)), min(distinct_per_class))
    if folds < 3:
        raise ValueError("Not enough independent text examples per class (minimum 3 per class)")

    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=int(config.get("seed", 42)))
    probs = np.full((len(samples), len(classes)), np.nan, dtype=float)
    fold_id = np.full(len(samples), -1, dtype=int)
    provenance = []

    for fold, (train_idx, val_idx) in enumerate(splitter.split(np.zeros(len(samples)), labels, group_ids)):
        if set(group_ids[train_idx]) & set(group_ids[val_idx]):
            raise ValueError("Duplicate text group crossed an OOF fold")
        if set(labels[train_idx]) != set(classes) or not len(val_idx):
            raise ValueError("Grouped folds cannot train every class")

        clf = make_pipeline(
            StandardScaler(with_mean=False),
            LogisticRegression(max_iter=1500, C=1.0, random_state=int(config.get("seed", 42))),
        )
        clf.fit(tfidf_mat[train_idx], labels[train_idx])
        pred = clf.predict_proba(tfidf_mat[val_idx])
        for col_i, cls in enumerate(clf.classes_):
            probs[val_idx, np.where(classes == cls)[0][0]] = pred[:, col_i]
        fold_id[val_idx] = fold
        joblib.dump(clf, stage / f"models/oof_fold_{fold}.joblib")
        provenance.append(
            {
                "fold_id": fold,
                "training_ids": samples.sample_id.iloc[train_idx].tolist(),
                "held_out_ids": samples.sample_id.iloc[val_idx].tolist(),
            }
        )

    encoded = np.searchsorted(classes, labels)
    quality = get_label_quality_scores(labels=encoded, pred_probs=probs, method="self_confidence")
    flags = find_label_issues(labels=encoded, pred_probs=probs, n_jobs=1)

    oof = pd.DataFrame({"sample_id": samples.sample_id, "fold_id": fold_id, "observed_label": labels})
    for col_i, cls in enumerate(classes):
        oof[f"p_class_{int(cls)}"] = probs[:, col_i]

    labels_out = pd.DataFrame(
        {
            "sample_id": samples.sample_id,
            "label_quality": quality,
            "label_inconsistency": 1.0 - quality,
            "label_issue_flag": flags.astype(bool),
            "top_probable_label": classes[probs.argmax(axis=1)],
            "model_disagreement": classes[probs.argmax(axis=1)] != labels,
        }
    )
    protocol = {
        "class_order": classes.astype(int).tolist(),
        "grouping": "Normalized text SHA-256",
        "folds": provenance,
        "method": "TF-IDF + LogisticRegression + Cleanlab (text adapter)",
    }
    oof.to_parquet(stage / "evidence/oof_predictions.parquet", index=False)
    labels_out.to_parquet(stage / "evidence/label_issues.parquet", index=False)
    (stage / "evidence/oof_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    return oof, labels_out, protocol


def audit_text_dataset(
    dataset_dir: Path,
    output_root: Path,
    config: dict,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Run truth-free quality, similarity, anomaly, and label checks on an imported text dataset."""
    progress = progress or (lambda _msg: None)
    dataset_dir = Path(dataset_dir).resolve()
    output_root = Path(output_root)
    manifest = json.loads((dataset_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("modality") != "text":
        raise ValueError("audit_text_dataset requires a text dataset manifest")

    sample_path = dataset_dir / manifest["samples_ref"]
    if file_hash(sample_path) != manifest["samples_hash"]:
        raise ValueError("Imported text samples manifest hash mismatch")
    samples = pd.read_parquet(sample_path)
    validate_visible(samples)

    target = output_root / manifest["dataset_id"]
    if target.exists():
        raise FileExistsError("Custom text audit already exists; it was not overwritten")

    output_root.mkdir(parents=True, exist_ok=True)
    stage = output_root / f".{manifest['dataset_id']}-{uuid.uuid4().hex}.tmp"
    for folder in ("evidence", "embeddings", "models", "scores"):
        (stage / folder).mkdir(parents=True, exist_ok=True)

    checks = {name: {"status": "NOT_AVAILABLE", "reason": "Not run"} for name in TEXT_CHECKS}

    def complete(name: str, frame: pd.DataFrame, relative: str) -> None:
        frame.to_parquet(stage / relative, index=False)
        checks[name] = {"status": "AVAILABLE", "artifact": relative}

    def unavailable(name: str, reason: str, failed: bool = False) -> None:
        checks[name] = {"status": "FAILED" if failed else "NOT_AVAILABLE", "reason": reason}

    seed = int(config.get("seed", 42))
    try:
        progress("Checking exact duplicate texts")
        duplicate = _text_duplicates(samples)
        complete("exact_copies", duplicate, "evidence/duplicate_groups.parquet")

        progress("Checking encoding, empty texts, and extreme lengths")
        quality, length_summary = _text_quality_and_length(samples)
        complete("text_quality", quality, "evidence/quality.parquet")

        embeddings = None
        tfidf_mat = None
        try:
            progress("Extracting TF-IDF + SVD text representations")
            embeddings, tfidf_mat, _ = _text_features(samples, stage, seed)
            checks["text_features"] = {"status": "AVAILABLE", "artifact": "embeddings/embeddings.npy"}
        except Exception as exc:
            unavailable("text_features", f"Text feature extraction failed: {exc}", failed=True)

        neighbors = anomaly = clusters = labels_out = None
        unlabeled_id = manifest.get("unlabeled_label_id")
        labeled_mask = (
            samples.observed_label != unlabeled_id
            if unlabeled_id is not None
            else np.ones(len(samples), dtype=bool)
        )
        labeled_samples = samples.loc[labeled_mask].reset_index(drop=True)

        if embeddings is not None:
            if len(samples) >= 2:
                try:
                    progress("Finding near-duplicate texts via cosine similarity")
                    neighbors = retrieve_neighbors(
                        embeddings, samples.sample_id, int(config.get("detection", {}).get("top_k_neighbors", 5))
                    )
                    complete("text_similarity", neighbors, "evidence/neighbors.parquet")
                except Exception as exc:
                    unavailable("text_similarity", f"Similarity failed: {exc}", failed=True)
            else:
                unavailable("text_similarity", "At least two texts are needed")

            if len(samples) >= 5:
                try:
                    progress("Checking unusual text patterns")
                    anomaly = _text_anomaly(embeddings, samples.sample_id, stage, seed)
                    complete("unusual_texts", anomaly, "evidence/anomaly.parquet")
                except Exception as exc:
                    unavailable("unusual_texts", f"Outlier detection failed: {exc}", failed=True)

                try:
                    progress("Building topic context clusters")
                    n_clusters = min(int(config.get("detection", {}).get("clusters", 10)), max(2, len(samples) // 3))
                    clusters = cluster_context(embeddings, samples.sample_id, stage, n_clusters, seed)
                    complete("cluster_context", clusters, "evidence/clusters.parquet")
                except Exception as exc:
                    unavailable("cluster_context", f"Text clustering failed: {exc}", failed=True)
            else:
                unavailable("unusual_texts", "At least five texts are needed")
                unavailable("cluster_context", "At least five texts are needed")

            try:
                progress("Checking text label consistency")
                if labeled_samples.empty:
                    raise ValueError("No class labels were provided")
                _, labels_out, _ = _text_label_evidence(labeled_samples, tfidf_mat[labeled_mask], duplicate, stage, config)
                checks["label_consistency"] = {
                    "status": "AVAILABLE",
                    "artifact": "evidence/label_issues.parquet",
                    "checked_items": int(len(labeled_samples)),
                    "total_items": int(len(samples)),
                }
            except ValueError as exc:
                unavailable("label_consistency", str(exc))
            except Exception as exc:
                unavailable("label_consistency", f"Label check failed: {exc}", failed=True)
        else:
            for name in ("text_similarity", "unusual_texts", "cluster_context", "label_consistency"):
                unavailable(name, "Text features were unavailable")

        evidence = samples.merge(duplicate, on="sample_id", validate="one_to_one").merge(
            quality, on="sample_id", validate="one_to_one"
        )
        for opt in (neighbors, anomaly, clusters, labels_out):
            if opt is not None:
                evidence = evidence.merge(opt, on="sample_id", validate="one_to_one")

        for col in ("label_inconsistency", "anomaly_severity", "anomaly_raw", "label_quality", "top_probable_label"):
            if col not in evidence:
                evidence[col] = np.nan
        for col in ("label_issue_flag", "model_disagreement"):
            if col not in evidence:
                evidence[col] = False
            else:
                evidence[col] = evidence[col].fillna(False).astype(bool)
        if "nearest_neighbor_ids" not in evidence:
            evidence["nearest_neighbor_ids"] = [[] for _ in range(len(evidence))]
            evidence["nearest_neighbor_similarities"] = [[] for _ in range(len(evidence))]

        reasons = []
        near_dup_count = 0
        for row in evidence.itertuples():
            codes = []
            if row.encoding_failure:
                codes.append("INVALID_ENCODING")
            if row.empty_text:
                codes.append("EMPTY_TEXT")
            if row.too_short_text:
                codes.append("EXTREMELY_SHORT_TEXT")
            if row.too_long_text:
                codes.append("EXTREMELY_LONG_TEXT")
            if row.decode_failure and not row.encoding_failure and not row.empty_text:
                codes.append("DECODE_FAILURE")
            if row.model_disagreement:
                codes.append("LABEL_MODEL_DISAGREEMENT")
            if row.group_size > 1:
                codes.append("EXACT_DUPLICATE")
            if row.duplicate_conflict:
                codes.append("LABEL_CONFLICT_IN_DUPLICATE_GROUP")
            if pd.notna(row.anomaly_severity) and row.anomaly_severity >= 0.8:
                codes.append("HIGH_ANOMALY")
            if row.nearest_neighbor_similarities and row.nearest_neighbor_similarities[0] >= 0.90 and row.group_size == 1:
                codes.append("POSSIBLE_NEAR_DUPLICATE")
                near_dup_count += 1
            reasons.append(codes)

        evidence["explanation_codes"] = reasons
        available_sigs = [name for name in TEXT_CHECKS if checks[name]["status"] == "AVAILABLE"]
        evidence["signals_available"] = [available_sigs for _ in range(len(evidence))]
        validate_visible(evidence)

        progress("Consolidating text evidence and priority scores")
        scores = score_and_route(
            evidence,
            compute_priority(evidence, config),
            float(config["scoring"]["review_threshold"]),
        )
        evidence.to_parquet(stage / "evidence.parquet", index=False)
        scores.to_parquet(stage / "scores.parquet", index=False)

        # Class imbalance metrics
        class_dist_named: dict[str, int] = {}
        imbalance_ratio = None
        if manifest["label_map"]:
            rev = {v: k for k, v in manifest["label_map"].items()}
            counts = Counter(int(v) for v in labeled_samples.observed_label) if not labeled_samples.empty else {}
            class_dist_named = {rev.get(k, str(k)): int(c) for k, c in sorted(counts.items())}
            if len(counts) >= 2 and min(counts.values()) > 0:
                imbalance_ratio = round(max(counts.values()) / min(counts.values()), 2)

        artifacts = {p.relative_to(stage).as_posix(): file_hash(p) for p in stage.rglob("*") if p.is_file()}
        report = {
            "schema_version": 2,
            "modality": "text",
            "dataset_id": manifest["dataset_id"],
            "run_id": f"text_{manifest['dataset_id']}",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_version": "observed_v0",
            "sample_count": int(len(samples)),
            "class_count": len(manifest["label_map"]),
            "labeled_count": int(labeled_mask.sum()),
            "unlabeled_count": int((~labeled_mask).sum()),
            "class_distribution": class_dist_named,
            "imbalance_ratio": imbalance_ratio,
            "near_duplicate_count": int(near_dup_count),
            "length_and_encoding_summary": length_summary,
            "checks": checks,
            "signals": available_sigs,
            "unavailable_signals": [name for name in TEXT_CHECKS if checks[name]["status"] != "AVAILABLE"],
            "feature_model": "TfidfVectorizer + TruncatedSVD",
            "seed": seed,
            "artifacts": artifacts,
            "evidence_hash": file_hash(stage / "evidence.parquet"),
            "scores_hash": file_hash(stage / "scores.parquet"),
        }
        (stage / "audit_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        stage.rename(target)
        progress("Text audit complete")
        return report
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def export_text_zip(
    samples: pd.DataFrame,
    state: pd.DataFrame,
    dataset_root: Path,
    version_id: str,
    label_names: dict[int, str],
    *,
    unlabeled_label_id: int | None = None,
) -> bytes:
    """Export cleaned text dataset version without modifying source files."""
    if samples.sample_id.duplicated().any() or state.sample_id.duplicated().any():
        raise ValueError("Duplicate sample IDs")
    if set(samples.sample_id) != set(state.sample_id):
        raise ValueError("Version and source membership differ")

    merged = samples.merge(state[["sample_id", "effective_label", "selected", "status"]], on="sample_id", validate="one_to_one")
    kept = merged.loc[merged["selected"]].copy()

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        csv_io = io.StringIO(newline="")
        writer = csv.writer(csv_io)
        writer.writerow(["sample_id", "text", "label", "split", "source_ref"])

        jsonl_lines = []
        for row in kept.itertuples():
            eff_lbl_id = int(row.effective_label)
            eff_lbl_name = (
                ""
                if (unlabeled_label_id is not None and eff_lbl_id == unlabeled_label_id)
                else label_names.get(eff_lbl_id, str(eff_lbl_id))
            )
            writer.writerow([row.sample_id, row.text_content, eff_lbl_name, row.split, row.relative_path_or_source_ref])
            jsonl_lines.append(
                json.dumps(
                    {
                        "sample_id": row.sample_id,
                        "text": row.text_content,
                        "label": eff_lbl_name,
                        "split": row.split,
                    },
                    ensure_ascii=False,
                )
            )
            # If the source came from a raw .txt/.md file inside texts/, also copy clean text file into texts/
            ref_str = str(row.relative_path_or_source_ref)
            if ref_str.startswith("texts/"):
                src_file = (Path(dataset_root) / ref_str).resolve()
                if src_file.is_file() and src_file.is_relative_to(Path(dataset_root).resolve()):
                    folder = eff_lbl_name or "unlabeled"
                    archive.write(src_file, arcname=f"texts/{folder}/{src_file.name}")

        archive.writestr("cleaned_texts.csv", csv_io.getvalue())
        archive.writestr("cleaned_texts.jsonl", "\n".join(jsonl_lines))
        archive.writestr(
            "export_manifest.json",
            json.dumps(
                {
                    "modality": "text",
                    "version_id": version_id,
                    "selected_count": int(kept.shape[0]),
                    "excluded_count": int((~merged["selected"]).sum()),
                    "relabeled_count": int((kept["effective_label"] != kept["observed_label"]).sum()),
                    "unlabeled_label_id": unlabeled_label_id,
                },
                indent=2,
            ),
        )
    return buf.getvalue()

