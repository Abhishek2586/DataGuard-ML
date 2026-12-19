"""Independent tabular (CSV/TSV/JSON/JSONL) quality and Predictive Safe-Repair adapter.

Detects missing values, duplicate rows (and feature-identical conflicting labels),
invalid data types, numeric/multivariate outliers, inconsistent categories, class
imbalance, and grouped OOF/Cleanlab suspicious target labels without touching ResNet-18.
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
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from cleanlab.filter import find_label_issues
from cleanlab.rank import get_label_quality_scores
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from dataguard.contracts.validators import validate_visible
from dataguard.data import smart_import
from dataguard.detection.clustering import cluster_context
from dataguard.detection.similarity import retrieve_neighbors
from dataguard.multiformat.zip_inspector import (
    _decode_csv_rows,
    _is_numeric_scalar,
    _parse_json_records,
)
from dataguard.repair.policy import score_and_route
from dataguard.scoring.priority_score import compute_priority
from dataguard.utils.hashing import file_hash

TABULAR_CHECKS = (
    "exact_copies",
    "tabular_quality",
    "tabular_features",
    "tabular_similarity",
    "unusual_rows",
    "cluster_context",
    "label_consistency",
)

_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
_NULL_TOKENS = {"", "na", "n/a", "nan", "none", "null", "nil", "-"}
_BOOL_TOKENS = {"true", "false", "yes", "no", "0", "1"}


def _is_missing_cell(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and not np.isfinite(val):
        return True
    s = str(val).strip()
    return s.lower() in _NULL_TOKENS


def _canonical_cell(val: Any) -> str:
    if _is_missing_cell(val):
        return ""
    if isinstance(val, float) and np.isfinite(val):
        return f"{val:g}"
    return str(val).strip()


def import_tabular_dataset_from_zip(
    data: bytes,
    inspection: dict,
    destination_root: Path,
    dataset_id: str,
    title: str,
    *,
    split: str | None = None,
    selected_table_path: str | None = None,
    label_column_override: str | None = None,
    allow_unlabeled: bool = True,
) -> dict:
    """Import a CSV/TSV/JSON tabular dataset from ZIP into an immutable dataset folder."""
    destination_root = Path(destination_root)
    if not _ID_RE.fullmatch(dataset_id):
        raise ValueError("Unsafe dataset ID")
    target = destination_root / dataset_id
    if target.exists():
        raise FileExistsError("Dataset ID already exists")

    tabular_summary = inspection.get("tabular_summary")
    if not tabular_summary or not tabular_summary.get("tables"):
        raise ValueError("No tabular dataset detected in ZIP")

    tables = tabular_summary["tables"]
    table_meta = (
        next((t for t in tables if t["path"] == selected_table_path), None)
        if selected_table_path
        else tabular_summary["primary_table"]
    )
    if table_meta is None:
        raise ValueError(f"Selected tabular file not found: {selected_table_path}")

    src_path = table_meta["path"]
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        raw_bytes = archive.read(inspection["archive_names"][src_path])

    if src_path.lower().endswith((".csv", ".tsv")):
        headers, rows, enc_name, enc_clean = _decode_csv_rows(raw_bytes, src_path)
    else:
        headers, rows, enc_name, enc_clean = _parse_json_records(raw_bytes, src_path)

    if label_column_override == "__NONE__":
        lbl_col = None
    elif label_column_override and label_column_override in headers:
        lbl_col = label_column_override
    else:
        lbl_col = table_meta.get("label_column")
    sp_col = table_meta.get("split_column")
    feature_cols = [c for c in headers if c not in {lbl_col, sp_col} and c.strip().lower() != "sample_id"]
    if not feature_cols:
        raise ValueError("Tabular dataset must have at least one feature column")

    destination_root.mkdir(parents=True, exist_ok=True)
    stage = destination_root / f".{dataset_id}-{uuid.uuid4().hex}.tmp"
    stage.mkdir()

    try:
        raw_dir = stage / "source_files"
        raw_dir.mkdir(parents=True, exist_ok=True)
        src_name = PurePosixPath(src_path).name
        (raw_dir / src_name).write_bytes(raw_bytes)

        filtered_records = []
        for idx, row in enumerate(rows):
            sp_raw = smart_import._split(str(row.get(sp_col) or "")) if sp_col else None
            sp = sp_raw or "train"
            if split and sp != split:
                continue
            label_str = "" if not lbl_col or _is_missing_cell(row.get(lbl_col)) else str(row.get(lbl_col)).strip()
            feat_map = {col: ("" if row.get(col) is None else str(row.get(col))) for col in feature_cols}
            all_missing = all(_is_missing_cell(v) for v in feat_map.values())
            feat_canon = "|".join(f"{col}={_canonical_cell(feat_map[col])}" for col in feature_cols)
            full_canon = f"{feat_canon}||label={label_str}"
            feature_hash = hashlib.sha256(feat_canon.encode("utf-8", errors="replace")).hexdigest()
            content_hash = (
                hashlib.sha256(full_canon.encode("utf-8", errors="replace")).hexdigest()
                if not all_missing
                else hashlib.sha256(f"all_missing:{idx}:{src_path}".encode("utf-8")).hexdigest()
            )
            preview_pairs = [f"{col}={_canonical_cell(feat_map[col]) or 'NULL'}" for col in feature_cols[:4]]
            filtered_records.append(
                {
                    "raw_index": idx,
                    "split": sp,
                    "label_str": label_str,
                    "feat_map": feat_map,
                    "full_row": {col: ("" if row.get(col) is None else str(row.get(col))) for col in headers},
                    "feature_hash": feature_hash,
                    "content_hash": content_hash,
                    "row_summary": ", ".join(preview_pairs),
                    "all_missing": all_missing,
                }
            )

        if not filtered_records:
            raise ValueError("No rows remained after split filtering")
        if not allow_unlabeled and any(not r["label_str"] for r in filtered_records):
            raise ValueError("Missing labels encountered while allow_unlabeled=False")

        names = sorted({r["label_str"] for r in filtered_records if r["label_str"]})
        label_map = {name: i for i, name in enumerate(names)}
        has_unlabeled = any(not r["label_str"] for r in filtered_records)
        unlabeled_id = len(label_map) if has_unlabeled else None

        sample_rows = []
        raw_table_rows = []
        for idx, rec in enumerate(filtered_records):
            stable = hashlib.sha256(f"{idx}:{src_path}\0{rec['content_hash']}".encode("utf-8")).hexdigest()[:20]
            sid = f"tab_{dataset_id}_{stable}"
            lbl = rec["label_str"]
            sample_rows.append(
                {
                    "sample_id": sid,
                    "source_index": idx,
                    "observed_label": label_map[lbl] if lbl else unlabeled_id,
                    "split": rec["split"],
                    "relative_path_or_source_ref": f"source_files/{src_name}#row={rec['raw_index']}",
                    "content_hash": rec["content_hash"],
                    "feature_hash": rec["feature_hash"],
                    "row_summary": rec["row_summary"],
                    "observed_label_text": lbl,
                    "all_features_missing": bool(rec["all_missing"]),
                    "source_format": PurePosixPath(src_path).suffix.lower().lstrip("."),
                }
            )
            raw_row = dict(rec["full_row"])
            if "sample_id" in raw_row:
                raw_row["source_record_id"] = raw_row.pop("sample_id")
            raw_row["sample_id"] = sid
            raw_table_rows.append(raw_row)

        samples_df = pd.DataFrame(sample_rows)
        raw_df = pd.DataFrame(raw_table_rows)
        samples_df.to_parquet(stage / "samples.parquet", index=False)
        raw_df.to_parquet(stage / "raw_table.parquet", index=False)

        manifest = {
            "dataset_id": dataset_id,
            "modality": "tabular",
            "sample_count": len(samples_df),
            "label_map": label_map,
            "unlabeled_label_id": unlabeled_id,
            "labeled_count": int(sum(bool(r["label_str"]) for r in filtered_records)),
            "unlabeled_count": int(sum(not r["label_str"] for r in filtered_records)),
            "source_table": src_path,
            "source_filename": src_name,
            "headers": headers,
            "feature_columns": feature_cols,
            "label_column": lbl_col,
            "split_column": sp_col,
            "encoding_used": enc_name,
            "encoding_clean": enc_clean,
            "unsupported_files": inspection.get("unsupported_files", []),
            "interpretation": {
                "title": title,
                "original_zip_name": inspection["filename"],
                "modality": "tabular",
                "detected_structure": f"{PurePosixPath(src_path).suffix.lower().lstrip('.').upper()} table ({len(feature_cols)} features)",
                "audited_split": split or "all",
                "class_count": len(label_map),
                "labeled_count": int(sum(bool(r["label_str"]) for r in filtered_records)),
                "unlabeled_count": int(sum(not r["label_str"] for r in filtered_records)),
            },
            "samples_ref": "samples.parquet",
            "samples_hash": file_hash(stage / "samples.parquet"),
            "raw_table_ref": "raw_table.parquet",
        }
        (stage / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        stage.rename(target)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def _tabular_duplicates(samples: pd.DataFrame) -> pd.DataFrame:
    """Detect both exact row copies (content_hash) and feature-identical label conflicts (feature_hash)."""
    feat_label_nunique = samples.groupby("feature_hash")["observed_label"].nunique().to_dict()
    rows = []
    for digest, group in samples.groupby("content_hash", sort=True):
        rep = min(group.sample_id)
        for row in group.itertuples():
            f_conflict = feat_label_nunique.get(row.feature_hash, 1) > 1
            rows.append(
                {
                    "sample_id": row.sample_id,
                    "duplicate_group_id": digest,
                    "feature_group_id": row.feature_hash,
                    "representative_id": rep,
                    "group_size": int(len(group)),
                    "duplicate_conflict": bool(f_conflict),
                    "duplicate_evidence": float(len(group) > 1 or f_conflict),
                }
            )
    return pd.DataFrame(rows)


def _profile_and_validate_table(
    samples: pd.DataFrame,
    raw_df: pd.DataFrame,
    feature_cols: list[str],
    label_col: str | None,
) -> tuple[pd.DataFrame, dict, dict[str, str]]:
    """Infer column schemas, detect missing cells, invalid data types, and inconsistent categories."""
    raw_idx = raw_df.set_index("sample_id").loc[samples.sample_id]
    n = len(samples)

    col_types: dict[str, str] = {}
    inconsistent_categories: dict[str, list[list[str]]] = {}
    minority_variant_tokens: dict[str, set[str]] = {}
    column_missing_counts: dict[str, int] = {}
    column_type_errors: dict[str, int] = {}

    for col in feature_cols:
        series = raw_idx[col].tolist()
        non_null = [str(v).strip() for v in series if not _is_missing_cell(v)]
        column_missing_counts[col] = int(n - len(non_null))
        if not non_null:
            col_types[col] = "empty"
            column_type_errors[col] = 0
            continue
        num_hits = sum(_is_numeric_scalar(v) for v in non_null)
        bool_hits = sum(v.lower() in _BOOL_TOKENS for v in non_null)
        if num_hits / len(non_null) >= 0.65:
            col_types[col] = "numeric"
            column_type_errors[col] = int(len(non_null) - num_hits)
        elif bool_hits / len(non_null) >= 0.85:
            col_types[col] = "boolean"
            column_type_errors[col] = int(len(non_null) - bool_hits)
        else:
            col_types[col] = "categorical"
            column_type_errors[col] = 0
            # Detect inconsistent casing/whitespace/punctuation variants in categorical values
            buckets: dict[str, Counter] = defaultdict(Counter)
            for raw_val in series:
                if _is_missing_cell(raw_val):
                    continue
                exact = str(raw_val)
                norm = re.sub(r"[^a-z0-9]+", " ", exact.strip().lower()).strip()
                if norm:
                    buckets[norm][exact] += 1
            variants = [sorted(cnt.keys()) for cnt in buckets.values() if len(cnt) > 1]
            if variants:
                inconsistent_categories[col] = variants
                bad_tokens: set[str] = set()
                for cnt in buckets.values():
                    if len(cnt) > 1:
                        canonical = cnt.most_common(1)[0][0]
                        for tok in cnt:
                            if tok != canonical:
                                bad_tokens.add(tok)
                minority_variant_tokens[col] = bad_tokens

    # Also check label column for inconsistent surface variants (e.g. "Cat" vs "cat")
    label_variants: list[list[str]] = []
    minority_label_tokens: set[str] = set()
    if label_col and label_col in raw_idx.columns:
        lbl_series = [str(v) for v in raw_idx[label_col].tolist() if not _is_missing_cell(v)]
        lbl_buckets: dict[str, Counter] = defaultdict(Counter)
        for v in lbl_series:
            norm = re.sub(r"[^a-z0-9]+", " ", v.strip().lower()).strip()
            if norm:
                lbl_buckets[norm][v] += 1
        label_variants = [sorted(cnt.keys()) for cnt in lbl_buckets.values() if len(cnt) > 1]
        if label_variants:
            inconsistent_categories[label_col] = label_variants
            for cnt in lbl_buckets.values():
                if len(cnt) > 1:
                    canonical = cnt.most_common(1)[0][0]
                    for tok in cnt:
                        if tok != canonical:
                            minority_label_tokens.add(tok)

    rows = []
    n_feat = max(1, len(feature_cols))
    for i, sid in enumerate(samples.sample_id):
        row_data = raw_idx.loc[sid]
        miss_cnt = 0
        type_err_cnt = 0
        inconsist_cat = False

        for col in feature_cols:
            val = row_data[col]
            if _is_missing_cell(val):
                miss_cnt += 1
                continue
            ctype = col_types[col]
            sval = str(val).strip()
            if ctype == "numeric" and not _is_numeric_scalar(sval):
                type_err_cnt += 1
            elif ctype == "boolean" and sval.lower() not in _BOOL_TOKENS:
                type_err_cnt += 1
            elif ctype == "categorical" and str(val) in minority_variant_tokens.get(col, ()):
                inconsist_cat = True

        if label_col and label_col in raw_idx.columns:
            lval = row_data[label_col]
            if not _is_missing_cell(lval) and str(lval) in minority_label_tokens:
                inconsist_cat = True

        miss_frac = miss_cnt / n_feat
        decode_fail = bool(miss_frac >= 0.75 or type_err_cnt >= 2)
        if decode_fail:
            q_sev = 1.0
        elif type_err_cnt > 0 or miss_frac >= 0.50:
            q_sev = 0.85
        elif miss_cnt > 0 or inconsist_cat:
            q_sev = 0.55
        else:
            q_sev = 0.05

        rows.append(
            {
                "sample_id": sid,
                "missing_cell_count": int(miss_cnt),
                "missing_fraction": round(float(miss_frac), 4),
                "type_error_count": int(type_err_cnt),
                "inconsistent_category": bool(inconsist_cat),
                "decode_failure": bool(decode_fail),
                "quality_severity": float(q_sev),
            }
        )

    profile = {
        "column_types": col_types,
        "column_missing_counts": column_missing_counts,
        "column_type_errors": column_type_errors,
        "inconsistent_categories": inconsistent_categories,
        "rows_with_missing": int(sum(r["missing_cell_count"] > 0 for r in rows)),
        "rows_with_type_errors": int(sum(r["type_error_count"] > 0 for r in rows)),
        "rows_with_inconsistent_categories": int(sum(r["inconsistent_category"] for r in rows)),
    }
    return pd.DataFrame(rows), profile, col_types


def _tabular_features_and_outliers(
    samples: pd.DataFrame,
    raw_df: pd.DataFrame,
    feature_cols: list[str],
    col_types: dict[str, str],
    stage: Path,
    seed: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Encode clean numeric & categorical tabular columns into dense matrix + detect numeric/multivariate outliers."""
    raw_idx = raw_df.set_index("sample_id").loc[samples.sample_id]
    n = len(samples)

    blocks: list[np.ndarray] = []
    robust_z_scores = np.zeros(n, dtype=float)

    numeric_cols = [c for c in feature_cols if col_types.get(c) == "numeric"]
    cat_cols = [c for c in feature_cols if col_types.get(c) in {"categorical", "boolean"}]

    for col in numeric_cols:
        parsed = np.full(n, np.nan, dtype=float)
        for i, val in enumerate(raw_idx[col].tolist()):
            if not _is_missing_cell(val) and _is_numeric_scalar(val):
                parsed[i] = float(str(val).strip())
        valid = np.isfinite(parsed)
        med = float(np.median(parsed[valid])) if valid.any() else 0.0
        filled = np.where(valid, parsed, med)
        mad = float(np.median(np.abs(filled - med)))
        scale = 1.4826 * mad if mad > 1e-9 else float(np.std(filled))
        z = np.abs(filled - med) / max(scale, 1e-6)
        robust_z_scores = np.maximum(robust_z_scores, np.where(valid, z, 0.0))

        std = float(np.std(filled))
        mean = float(np.mean(filled))
        col_scaled = (filled - mean) / max(std, 1e-6)
        blocks.append(col_scaled.reshape(-1, 1))

    if cat_cols:
        cat_frame = []
        for col in cat_cols:
            vals = [
                "__MISSING__" if _is_missing_cell(v) else str(v).strip().lower()
                for v in raw_idx[col].tolist()
            ]
            cat_frame.append(vals)
        cat_mat = np.array(cat_frame, dtype=object).T
        enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore", max_categories=16)
        encoded = enc.fit_transform(cat_mat)
        if encoded.shape[1] > 0:
            blocks.append(encoded.astype(float))

    if blocks:
        matrix = np.hstack(blocks).astype(np.float32)
    else:
        matrix = np.zeros((n, 2), dtype=np.float32)

    if matrix.shape[1] == 1:
        matrix = np.hstack([matrix, np.zeros_like(matrix)]).astype(np.float32)

    np.save(stage / "embeddings/embeddings.npy", matrix)
    pd.DataFrame(
        {
            "sample_id": samples.sample_id,
            "embedding_row": range(n),
            "extractor_name": "tabular_encoded",
            "extractor_version": f"tabular_v1_{matrix.shape[1]}d",
        }
    ).to_parquet(stage / "embeddings/embedding_index.parquet", index=False)

    # Outlier scoring combining IsolationForest + robust MAD z-score
    if n >= 5:
        iso = IsolationForest(n_estimators=100, contamination="auto", random_state=seed)
        iso.fit(matrix)
        iso_raw = -iso.score_samples(matrix)
        iso_pct = pd.Series(iso_raw).rank(method="average", pct=True).to_numpy(dtype=float)
        z_scaled = np.clip(robust_z_scores / 4.5, 0.0, 1.0)
        combined = np.clip(0.55 * iso_pct + 0.45 * z_scaled, 0.0, 1.0)
        joblib.dump(iso, stage / "models/tabular_isolation_forest.joblib")
        anomaly_df = pd.DataFrame(
            {
                "sample_id": samples.sample_id.values,
                "anomaly_raw": iso_raw.astype(float),
                "anomaly_severity": combined.astype(float),
                "max_robust_z": robust_z_scores.astype(float),
            }
        )
    else:
        anomaly_df = pd.DataFrame(
            {
                "sample_id": samples.sample_id.values,
                "anomaly_raw": robust_z_scores.astype(float),
                "anomaly_severity": np.clip(robust_z_scores / 4.5, 0.0, 1.0),
                "max_robust_z": robust_z_scores.astype(float),
            }
        )
    return matrix, anomaly_df


def _tabular_label_evidence(
    samples: pd.DataFrame,
    matrix: np.ndarray,
    groups: pd.DataFrame,
    stage: Path,
    config: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    labels = samples.observed_label.to_numpy(dtype=int)
    classes = np.sort(np.unique(labels))
    if len(classes) < 2:
        raise ValueError("Label consistency requires at least two classes")

    group_ids = groups.set_index("sample_id").loc[samples.sample_id, "feature_group_id"].to_numpy()
    distinct_per_class = [len(set(group_ids[labels == cls])) for cls in classes]
    folds = min(int(config.get("detection", {}).get("oof_folds", 5)), min(distinct_per_class))
    if folds < 3:
        raise ValueError("Not enough distinct rows per class for grouped cross-validation")

    seed = int(config.get("seed", 42))
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    probs = np.full((len(samples), len(classes)), np.nan, dtype=float)
    fold_id = np.full(len(samples), -1, dtype=int)
    provenance = []

    for fold, (train_idx, val_idx) in enumerate(splitter.split(matrix, labels, group_ids)):
        if set(group_ids[train_idx]) & set(group_ids[val_idx]):
            raise ValueError("Identical feature rows crossed an OOF fold")
        if set(labels[train_idx]) != set(classes) or not len(val_idx):
            raise ValueError("Grouped folds cannot cover every class")
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500, C=0.5, random_state=seed))
        clf.fit(matrix[train_idx], labels[train_idx])
        pred = clf.predict_proba(matrix[val_idx])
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
        "grouping": "Feature-vector SHA-256",
        "folds": provenance,
        "method": "Tabular feature encoder + scaled LogisticRegression + Cleanlab",
    }
    oof.to_parquet(stage / "evidence/oof_predictions.parquet", index=False)
    labels_out.to_parquet(stage / "evidence/label_issues.parquet", index=False)
    (stage / "evidence/oof_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    return oof, labels_out, protocol


def audit_tabular_dataset(
    dataset_dir: Path,
    output_root: Path,
    config: dict,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Run truth-free tabular quality checks and save immutable audit artifacts."""
    progress = progress or (lambda _msg: None)
    dataset_dir = Path(dataset_dir).resolve()
    output_root = Path(output_root)
    manifest = json.loads((dataset_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("modality") != "tabular":
        raise ValueError("audit_tabular_dataset requires a tabular dataset manifest")

    sample_path = dataset_dir / manifest["samples_ref"]
    if file_hash(sample_path) != manifest["samples_hash"]:
        raise ValueError("Imported tabular samples hash mismatch")
    samples = pd.read_parquet(sample_path)
    raw_df = pd.read_parquet(dataset_dir / manifest["raw_table_ref"])
    validate_visible(samples)

    target = output_root / manifest["dataset_id"]
    if target.exists():
        raise FileExistsError("Custom tabular audit already exists; it was not overwritten")

    output_root.mkdir(parents=True, exist_ok=True)
    stage = output_root / f".{manifest['dataset_id']}-{uuid.uuid4().hex}.tmp"
    for folder in ("evidence", "embeddings", "models", "scores"):
        (stage / folder).mkdir(parents=True, exist_ok=True)

    checks = {name: {"status": "NOT_AVAILABLE", "reason": "Not run"} for name in TABULAR_CHECKS}

    def complete(name: str, frame: pd.DataFrame, relative: str) -> None:
        frame.to_parquet(stage / relative, index=False)
        checks[name] = {"status": "AVAILABLE", "artifact": relative}

    def unavailable(name: str, reason: str, failed: bool = False) -> None:
        checks[name] = {"status": "FAILED" if failed else "NOT_AVAILABLE", "reason": reason}

    seed = int(config.get("seed", 42))
    try:
        progress("Checking duplicate tabular rows")
        duplicate = _tabular_duplicates(samples)
        complete("exact_copies", duplicate, "evidence/duplicate_groups.parquet")

        progress("Checking missing values, data types, and category consistency")
        quality, profile, col_types = _profile_and_validate_table(
            samples, raw_df, manifest["feature_columns"], manifest.get("label_column")
        )
        complete("tabular_quality", quality, "evidence/quality.parquet")

        progress("Encoding tabular features and scoring numeric outliers")
        matrix, anomaly = _tabular_features_and_outliers(
            samples, raw_df, manifest["feature_columns"], col_types, stage, seed
        )
        checks["tabular_features"] = {"status": "AVAILABLE", "artifact": "embeddings/embeddings.npy"}
        if len(samples) >= 5:
            complete("unusual_rows", anomaly, "evidence/anomaly.parquet")
        else:
            unavailable("unusual_rows", "At least five rows are needed for multivariate outlier scoring")

        neighbors = clusters = labels_out = None
        if len(samples) >= 2:
            try:
                neighbors = retrieve_neighbors(
                    matrix, samples.sample_id, int(config.get("detection", {}).get("top_k_neighbors", 5))
                )
                complete("tabular_similarity", neighbors, "evidence/neighbors.parquet")
            except Exception as exc:
                unavailable("tabular_similarity", f"Neighbor search failed: {exc}", failed=True)
        else:
            unavailable("tabular_similarity", "At least two rows are needed")

        if len(samples) >= 5:
            try:
                n_clusters = min(int(config.get("detection", {}).get("clusters", 8)), max(2, len(samples) // 3))
                clusters = cluster_context(matrix, samples.sample_id, stage, n_clusters, seed)
                complete("cluster_context", clusters, "evidence/clusters.parquet")
            except Exception as exc:
                unavailable("cluster_context", f"Row clustering failed: {exc}", failed=True)
        else:
            unavailable("cluster_context", "At least five rows are needed")

        unlabeled_id = manifest.get("unlabeled_label_id")
        labeled_mask = (
            samples.observed_label != unlabeled_id
            if unlabeled_id is not None
            else np.ones(len(samples), dtype=bool)
        )
        labeled_samples = samples.loc[labeled_mask].reset_index(drop=True)

        try:
            progress("Checking tabular label consistency")
            if labeled_samples.empty:
                raise ValueError("No target class labels were provided")
            _, labels_out, _ = _tabular_label_evidence(labeled_samples, matrix[labeled_mask], duplicate, stage, config)
            checks["label_consistency"] = {
                "status": "AVAILABLE",
                "artifact": "evidence/label_issues.parquet",
                "checked_rows": int(len(labeled_samples)),
                "total_rows": int(len(samples)),
            }
        except ValueError as exc:
            unavailable("label_consistency", str(exc))
        except Exception as exc:
            unavailable("label_consistency", f"Label check failed: {exc}", failed=True)

        evidence = samples.merge(duplicate, on="sample_id", validate="one_to_one").merge(
            quality, on="sample_id", validate="one_to_one"
        )
        evidence = evidence.merge(anomaly, on="sample_id", validate="one_to_one")
        for opt in (neighbors, clusters, labels_out):
            if opt is not None:
                evidence = evidence.merge(opt, on="sample_id", validate="one_to_one")

        for col in ("label_inconsistency", "label_quality", "top_probable_label"):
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
        for row in evidence.itertuples():
            codes = []
            if row.type_error_count > 0:
                codes.append("INVALID_DATA_TYPE")
            if row.missing_cell_count > 0:
                codes.append("MISSING_VALUES")
            if row.inconsistent_category:
                codes.append("INCONSISTENT_CATEGORY")
            if row.decode_failure:
                codes.append("DECODE_FAILURE")
            if row.model_disagreement:
                codes.append("LABEL_MODEL_DISAGREEMENT")
            if row.group_size > 1:
                codes.append("EXACT_DUPLICATE")
            if row.duplicate_conflict:
                codes.append("LABEL_CONFLICT_INPLICATE_GROUP" if False else "LABEL_CONFLICT_IN_DUPLICATE_GROUP")
            if pd.notna(row.anomaly_severity) and row.anomaly_severity >= 0.8:
                codes.append("OUTLIER_ROW")
            reasons.append(codes)

        evidence["explanation_codes"] = reasons
        available_sigs = [name for name in TABULAR_CHECKS if checks[name]["status"] == "AVAILABLE"]
        evidence["signals_available"] = [available_sigs for _ in range(len(evidence))]
        validate_visible(evidence)

        progress("Consolidating tabular priority scores")
        scores = score_and_route(
            evidence,
            compute_priority(evidence, config),
            float(config["scoring"]["review_threshold"]),
        )
        evidence.to_parquet(stage / "evidence.parquet", index=False)
        scores.to_parquet(stage / "scores.parquet", index=False)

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
            "modality": "tabular",
            "dataset_id": manifest["dataset_id"],
            "run_id": f"tabular_{manifest['dataset_id']}",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_version": "observed_v0",
            "sample_count": int(len(samples)),
            "class_count": len(manifest["label_map"]),
            "labeled_count": int(labeled_mask.sum()),
            "unlabeled_count": int((~labeled_mask).sum()),
            "class_distribution": class_dist_named,
            "imbalance_ratio": imbalance_ratio,
            "tabular_profile": profile,
            "checks": checks,
            "signals": available_sigs,
            "unavailable_signals": [name for name in TABULAR_CHECKS if checks[name]["status"] != "AVAILABLE"],
            "feature_model": "Tabular Numeric Scaler + OneHotEncoder",
            "seed": seed,
            "artifacts": artifacts,
            "evidence_hash": file_hash(stage / "evidence.parquet"),
            "scores_hash": file_hash(stage / "scores.parquet"),
        }
        (stage / "audit_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        stage.rename(target)
        progress("Tabular audit complete")
        return report
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def export_tabular_zip(
    samples: pd.DataFrame,
    state: pd.DataFrame,
    dataset_root: Path,
    version_id: str,
    label_names: dict[int, str],
    *,
    unlabeled_label_id: int | None = None,
) -> bytes:
    """Export cleaned tabular dataset (CSV + JSON) reflecting selected rows and updated target labels."""
    if samples.sample_id.duplicated().any() or state.sample_id.duplicated().any():
        raise ValueError("Duplicate sample IDs")
    if set(samples.sample_id) != set(state.sample_id):
        raise ValueError("Version and source membership differ")

    dataset_root = Path(dataset_root)
    manifest = json.loads((dataset_root / "dataset_manifest.json").read_text(encoding="utf-8"))
    raw_df = pd.read_parquet(dataset_root / manifest["raw_table_ref"])
    label_col = manifest.get("label_column")
    headers = list(manifest["headers"])

    merged = (
        samples[["sample_id", "observed_label"]]
        .merge(state[["sample_id", "effective_label", "selected", "status"]], on="sample_id", validate="one_to_one")
        .merge(raw_df, on="sample_id", validate="one_to_one")
    )
    kept = merged.loc[merged["selected"]].copy()

    if label_col and label_col in kept.columns:
        updated_labels = []
        for row in kept.itertuples():
            eff_id = int(row.effective_label)
            if unlabeled_label_id is not None and eff_id == unlabeled_label_id:
                updated_labels.append("")
            else:
                updated_labels.append(label_names.get(eff_id, str(eff_id)))
        kept[label_col] = updated_labels

    export_df = kept[headers]

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("cleaned_data.csv", export_df.to_csv(index=False))
        archive.writestr(
            "cleaned_data.json",
            export_df.to_json(orient="records", indent=2),
        )
        archive.writestr(
            "export_manifest.json",
            json.dumps(
                {
                    "modality": "tabular",
                    "version_id": version_id,
                    "source_file": manifest.get("source_table"),
                    "selected_rows": int(len(kept)),
                    "excluded_rows": int((~merged["selected"]).sum()),
                    "relabeled_rows": int((kept["effective_label"] != kept["observed_label"]).sum()),
                    "unlabeled_label_id": unlabeled_label_id,
                },
                indent=2,
            ),
        )
    return buf.getvalue()

