"""Safe, bounded multi-format ZIP inspection before dataset import.

Reads archive directory entries and small metadata/preview headers without unsafe
extraction or arbitrary code execution. Identifies image, text, tabular, or mixed
modalities while preserving the existing ``smart_import`` contract for images.
"""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from PIL import Image, UnidentifiedImageError

from dataguard.data import smart_import

IMAGE_EXTENSIONS = set(smart_import.IMAGES)
TEXT_DOC_EXTENSIONS = {".txt", ".md"}
TABULAR_EXTENSIONS = {".csv", ".tsv", ".json", ".jsonl"}
SUPPORTED_EXTENSIONS = IMAGE_EXTENSIONS | TEXT_DOC_EXTENSIONS | TABULAR_EXTENSIONS

ANCILLARY_DOC_NAMES = {
    "readme.txt",
    "readme.md",
    "license.txt",
    "license.md",
    "license",
    "notice.txt",
    "changelog.txt",
    "changelog.md",
    "credits.txt",
}

TEXT_COLUMN_ALIASES = {
    "text",
    "document",
    "doc",
    "review",
    "comment",
    "content",
    "sentence",
    "body",
    "message",
    "article",
    "tweet",
    "abstract",
    "description",
    "feedback",
    "narrative",
    "post",
    "utterance",
    "headline",
    "question",
    "prompt",
    "response",
}
TEXT_FILE_PATH_COLUMNS = {
    "file",
    "filename",
    "file_name",
    "filepath",
    "file_path",
    "path",
    "relative_path",
    "doc_path",
    "text_file",
}
ID_COLUMN_ALIASES = {"id", "row_id", "sample_id", "doc_id", "index", "idx", "record_id"}
LABEL_COLUMN_ALIASES = set(smart_import.LABEL_COLUMNS) | {"sentiment", "topic", "intent", "outcome", "churn", "y"}
SPLIT_COLUMN_ALIASES = set(smart_import.SPLIT_COLUMNS)

STRUCTURAL_FOLDERS = set(smart_import.STRUCTURAL) | {
    "text",
    "texts",
    "documents",
    "docs",
    "corpus",
    "tabular",
    "tables",
    "csv",
    "json",
}


@dataclass(frozen=True)
class ZipInspectionLimits:
    """Configurable security and memory safeguards for untrusted ZIP uploads."""

    max_zip_bytes: int = 200 * 1024 * 1024
    max_members: int = 25_000
    max_uncompressed_bytes: int = 512 * 1024 * 1024
    max_file_bytes: int = 32 * 1024 * 1024
    max_metadata_bytes: int = 16 * 1024 * 1024
    ratio_trigger_bytes: int = 10 * 1024 * 1024
    max_compression_ratio: float = 1000.0
    max_corrupt_image_scan: int = 500
    max_corrupt_image_scan_bytes: int = 64 * 1024 * 1024


def _norm_key(value: str) -> str:
    return smart_import._key(value)


def _safe_zip_path(value: str) -> str:
    return smart_import._path(value)


def _read_entry_bounded(archive: zipfile.ZipFile, entry: zipfile.ZipInfo, max_bytes: int) -> bytes:
    if entry.file_size > max_bytes:
        raise ValueError(f"File '{entry.filename}' exceeds single-file size limit ({max_bytes:,} bytes)")
    with archive.open(entry) as stream:
        raw = stream.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f"Expanded file '{entry.filename}' exceeds single-file size limit ({max_bytes:,} bytes)")
    return raw


def _is_numeric_scalar(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    text = str(value).strip()
    if not text:
        return False
    try:
        float(text)
        return True
    except ValueError:
        return False


def _looks_like_path_or_url(text: str) -> bool:
    s = text.strip()
    if not s or " " in s:
        if s.startswith(("http://", "https://")):
            return True
        return False
    return "/" in s or "\\" in s or bool(re.search(r"\.(png|jpg|jpeg|webp|bmp|txt|csv|json)$", s, re.I))


def _decode_csv_rows(raw: bytes, path: str, max_rows: int = 25_000) -> tuple[list[str], list[dict[str, str]], str, bool]:
    """Decode CSV/TSV bytes, returning (headers, rows, encoding_used, encoding_clean)."""
    encoding_clean = True
    try:
        content = raw.decode("utf-8-sig")
        encoding_used = "utf-8"
    except UnicodeDecodeError:
        try:
            content = raw.decode("cp1252")
            encoding_used = "cp1252"
        except UnicodeDecodeError as exc:
            raise ValueError(f"Cannot decode CSV/TSV file '{path}' with UTF-8 or CP1252") from exc

    if "\ufffd" in content:
        encoding_clean = False

    delimiter = "\t" if path.lower().endswith(".tsv") else ","
    reader = csv.DictReader(io.StringIO(content), delimiter=delimiter)
    headers = [str(h).strip() for h in (reader.fieldnames or [])]
    if not headers or any(not h for h in headers) or len(set(headers)) != len(headers):
        raise ValueError(f"Invalid, empty, or duplicate headers in '{path}'")

    rows: list[dict[str, str]] = []
    for idx, row in enumerate(reader):
        if None in row:
            raise ValueError(f"Malformed delimiter/column count in '{path}' at row {idx + 1}")
        rows.append({str(k).strip(): "" if v is None else str(v) for k, v in row.items()})
        if len(rows) > max_rows:
            raise ValueError(f"Row count exceeds limit ({max_rows:,}) in '{path}'")
    return headers, rows, encoding_used, encoding_clean


def _parse_json_records(raw: bytes, path: str, max_rows: int = 25_000) -> tuple[list[str], list[dict[str, Any]], str, bool]:
    """Parse JSON array of dicts, wrapped records dict, columnar dict, or JSONL."""
    encoding_clean = True
    try:
        content = raw.decode("utf-8-sig")
        encoding_used = "utf-8"
    except UnicodeDecodeError as exc:
        raise ValueError(f"Cannot decode JSON file '{path}' as UTF-8") from exc
    if "\ufffd" in content:
        encoding_clean = False

    records: list[dict[str, Any]] = []
    if path.lower().endswith(".jsonl"):
        for line_no, line in enumerate(content.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSONL object in '{path}' line {line_no}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"JSONL lines must be JSON objects in '{path}' line {line_no}")
            records.append(obj)
            if len(records) > max_rows:
                raise ValueError(f"Record count exceeds limit ({max_rows:,}) in '{path}'")
    else:
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON syntax in '{path}'") from exc

        if isinstance(parsed, list):
            if parsed and not all(isinstance(item, dict) for item in parsed):
                raise ValueError(f"JSON list in '{path}' must contain record objects")
            records = parsed[: max_rows + 1]
            if len(records) > max_rows:
                raise ValueError(f"Record count exceeds limit ({max_rows:,}) in '{path}'")
        elif isinstance(parsed, dict):
            list_key = next(
                (k for k in ("data", "records", "rows", "items", "samples", "examples") if isinstance(parsed.get(k), list)),
                None,
            )
            if list_key and all(isinstance(item, dict) for item in parsed[list_key]):
                records = parsed[list_key][: max_rows + 1]
                if len(records) > max_rows:
                    raise ValueError(f"Record count exceeds limit ({max_rows:,}) in '{path}'")
            elif parsed and all(isinstance(v, list) for v in parsed.values()):
                lengths = {len(v) for v in parsed.values()}
                if len(lengths) != 1:
                    raise ValueError(f"Columnar JSON lists in '{path}' must have equal lengths")
                n_rows = next(iter(lengths))
                if n_rows > max_rows:
                    raise ValueError(f"Record count exceeds limit ({max_rows:,}) in '{path}'")
                keys = list(parsed.keys())
                records = [{k: parsed[k][i] for k in keys} for i in range(n_rows)]
            else:
                raise ValueError(f"Unsupported JSON structure in '{path}' (expected record list or data/records wrapper)")
        else:
            raise ValueError(f"Unsupported JSON root type in '{path}'")

    if not records:
        raise ValueError(f"JSON file '{path}' contains zero records")

    headers: list[str] = []
    seen_headers: set[str] = set()
    for row in records:
        for key in row.keys():
            s_key = str(key).strip()
            if s_key and s_key not in seen_headers:
                seen_headers.add(s_key)
                headers.append(s_key)
    if not headers:
        raise ValueError(f"No columns found in '{path}'")
    return headers, records, encoding_used, encoding_clean


def _classify_structured_table(headers: list[str], rows: list[dict[str, Any]], path: str) -> dict:
    """Decide whether a structured CSV/TSV/JSON table represents text-corpus or tabular data."""
    lower_headers = {_norm_key(h): h for h in headers}
    label_col = next((h for h in headers if _norm_key(h) in LABEL_COLUMN_ALIASES), None)
    split_col = next((h for h in headers if _norm_key(h) in SPLIT_COLUMN_ALIASES), None)
    id_col = next((h for h in headers if _norm_key(h) in ID_COLUMN_ALIASES), None)

    feature_cols = [h for h in headers if h not in {label_col, split_col, id_col}]
    sample = rows[:300]
    numeric_cols: list[str] = []
    text_candidates: list[tuple[str, float, float]] = []

    for col in feature_cols:
        vals = [r.get(col) for r in sample if r.get(col) not in (None, "", "nan", "NaN", "null", "None")]
        if not vals:
            continue
        num_frac = sum(_is_numeric_scalar(v) for v in vals) / len(vals)
        if num_frac >= 0.80:
            numeric_cols.append(col)
            continue
        str_vals = [str(v).strip() for v in vals]
        avg_len = sum(len(s) for s in str_vals) / len(str_vals)
        avg_words = sum(len(s.split()) for s in str_vals) / len(str_vals)
        path_frac = sum(_looks_like_path_or_url(s) for s in str_vals) / len(str_vals)
        is_text_alias = _norm_key(col) in TEXT_COLUMN_ALIASES
        if path_frac < 0.70 and ((is_text_alias and (avg_words >= 2.0 or avg_len >= 12.0)) or (avg_words >= 4.5 and avg_len >= 28.0)):
            score = avg_words + (20.0 if is_text_alias else 0.0)
            text_candidates.append((col, score, avg_words))

    text_candidates.sort(key=lambda item: -item[1])
    text_col = text_candidates[0][0] if text_candidates else None

    # Text corpus table if primary text payload exists and at most 1 numeric feature column (like optional score/id)
    # unless explicitly structured tabular with >= 2 numeric features
    is_jsonl = path.lower().endswith(".jsonl")
    kind = "text_table" if (text_col is not None and (len(numeric_cols) <= 1 or (is_jsonl and len(numeric_cols) == 0))) else "tabular_table"

    labels_present = sorted({str(r.get(label_col)).strip() for r in rows if label_col and str(r.get(label_col) or "").strip()})
    return {
        "path": path,
        "format": PurePosixPath(path).suffix.lower().lstrip("."),
        "kind": kind,
        "headers": headers,
        "row_count": len(rows),
        "text_column": text_col,
        "label_column": label_col,
        "split_column": split_col,
        "id_column": id_col,
        "numeric_columns": numeric_cols,
        "classes": labels_present[:100],
        "class_count": len(labels_present),
        "preview": [{k: r.get(k) for k in headers[:10]} for r in rows[:5]],
        "label_alias_found": bool(label_col or lower_headers),
    }


def _inspect_text_folder_structure(
    text_paths: list[str],
    wrapper: str | None,
    archive: zipfile.ZipFile,
    entries: dict[str, zipfile.ZipInfo],
    matched_txt_csv: dict | None,
) -> dict:
    """Analyze folder-organized .txt/.md files and detect splits, classes, and invalid encodings."""
    split_by_path: dict[str, str | None] = {}
    group: dict[str, list[str]] = defaultdict(list)

    for path in text_paths:
        parts = smart_import._relative(path, wrapper)
        sp = smart_import._split(parts[0]) if len(parts) > 1 else None
        split_by_path[path] = sp
        rel = parts[1:] if sp and len(parts) > 1 else parts
        if len(rel) > 1:
            group[rel[0]].append(path)

    class_folders = sorted(name for name in group if _norm_key(name) not in STRUCTURAL_FOLDERS)
    coverage = sum(len(group[name]) for name in class_folders) / max(1, len(text_paths))
    folder_confident = len(class_folders) >= 2 and coverage >= 0.85

    invalid_encoding_files: list[str] = []
    empty_files: list[str] = []
    for path in text_paths[:1000]:
        entry = entries[path]
        if entry.file_size > 2 * 1024 * 1024:
            continue
        raw = archive.read(entry)
        try:
            decoded = raw.decode("utf-8-sig")
            if "\x00" in decoded or "\ufffd" in decoded:
                invalid_encoding_files.append(path)
            elif not decoded.strip():
                empty_files.append(path)
        except UnicodeDecodeError:
            invalid_encoding_files.append(path)

    return {
        "text_files": text_paths,
        "file_count": len(text_paths),
        "splits": dict(Counter(v for v in split_by_path.values() if v)),
        "class_folders": class_folders if folder_confident else [],
        "folder_confident": folder_confident,
        "matched_metadata_csv": matched_txt_csv["path"] if matched_txt_csv else None,
        "invalid_encoding_files": invalid_encoding_files,
        "empty_files": empty_files,
    }


def _scan_corrupt_images(
    archive: zipfile.ZipFile,
    entries: dict[str, zipfile.ZipInfo],
    image_paths: list[str],
    limits: ZipInspectionLimits,
) -> list[dict]:
    """Quick bounded PIL verification pass so broken images are surfaced immediately on Upload."""
    corrupt: list[dict] = []
    scanned_bytes = 0
    for path in image_paths[: limits.max_corrupt_image_scan]:
        entry = entries[path]
        if scanned_bytes + entry.file_size > limits.max_corrupt_image_scan_bytes:
            break
        scanned_bytes += entry.file_size
        try:
            raw = _read_entry_bounded(archive, entry, limits.max_file_bytes)
            with Image.open(io.BytesIO(raw)) as img:
                img.verify()
            with Image.open(io.BytesIO(raw)) as img:
                img.convert("RGB").load()
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
            corrupt.append({"path": path, "modality": "image", "reason": str(exc) or "Unreadable image bytes"})
    return corrupt


def inspect_multiformat_archive(
    data: bytes,
    filename: str,
    *,
    limits: ZipInspectionLimits | None = None,
) -> dict:
    """Safely inspect any uploaded dataset ZIP and detect its structure and modality."""
    cfg = limits or ZipInspectionLimits()
    if not data:
        raise ValueError("Empty upload: ZIP file has 0 bytes.")
    if len(data) > cfg.max_zip_bytes:
        raise ValueError(f"ZIP exceeds upload size limit ({cfg.max_zip_bytes // (1024 * 1024)} MB).")

    try:
        archive_ctx = zipfile.ZipFile(io.BytesIO(data))
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError("Corrupt or invalid ZIP archive.") from exc

    with archive_ctx as archive:
        entries: dict[str, zipfile.ZipInfo] = {}
        total_uncompressed = 0
        for entry in archive.infolist():
            norm_path = _safe_zip_path(entry.filename)
            if entry.is_dir():
                continue
            if norm_path in entries:
                raise ValueError(f"Duplicate path in ZIP: {norm_path}")
            if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Symbolic link detected in ZIP (blocked for safety): {norm_path}")
            if entry.file_size > cfg.max_file_bytes:
                raise ValueError(
                    f"File '{norm_path}' exceeds per-file limit ({cfg.max_file_bytes // (1024 * 1024)} MB)."
                )
            entries[norm_path] = entry
            total_uncompressed += entry.file_size
            if len(entries) > cfg.max_members or total_uncompressed > cfg.max_uncompressed_bytes:
                raise ValueError("ZIP exceeds file-count or expanded-size resource limits.")
            if entry.file_size > cfg.ratio_trigger_bytes and (
                entry.file_size / max(1, entry.compress_size) > cfg.max_compression_ratio
            ):
                raise ValueError(f"ZIP entry '{norm_path}' has a suspicious compression ratio (possible ZIP bomb).")

        non_junk_paths = sorted(p for p in entries if not smart_import._junk(p))
        ignored_count = len(entries) - len(non_junk_paths)
        if not non_junk_paths:
            raise ValueError("Empty ZIP archive: no dataset files found.")

        roots = {PurePosixPath(p).parts[0] for p in non_junk_paths}
        wrapper = (
            next(iter(roots))
            if len(roots) == 1 and all(len(PurePosixPath(p).parts) > 1 for p in non_junk_paths)
            else None
        )

        image_paths = [p for p in non_junk_paths if PurePosixPath(p).suffix.lower() in IMAGE_EXTENSIONS]
        text_doc_paths_all = [p for p in non_junk_paths if PurePosixPath(p).suffix.lower() in TEXT_DOC_EXTENSIONS]
        structured_paths = [p for p in non_junk_paths if PurePosixPath(p).suffix.lower() in TABULAR_EXTENSIONS]

        validation_warnings: list[str] = []
        corrupt_files: list[dict] = []
        consumed_structured: set[str] = set()
        consumed_text_docs: set[str] = set()
        image_inspection: dict | None = None

        # 1. Image modality inspection (reuses existing smart_import contract untouched)
        if image_paths:
            image_inspection = smart_import.inspect_archive(data, filename)
            for cand in image_inspection.get("csv_candidates", []):
                if cand.get("matched_preview", 0) > 0:
                    consumed_structured.add(cand["path"])
            if image_inspection.get("unsupported_task") == "Possible YOLO/object-detection dataset":
                for p in text_doc_paths_all:
                    parts = PurePosixPath(p).parts
                    if p.lower().endswith(".txt") and len(parts) >= 2 and _norm_key(parts[-2]) == "labels":
                        consumed_text_docs.add(p)
            elif image_inspection.get("unsupported_task") == "Possible COCO object-detection or segmentation dataset":
                for p in structured_paths:
                    if p.lower().endswith(".json"):
                        consumed_structured.add(p)

            corrupt_images = _scan_corrupt_images(archive, entries, image_paths, cfg)
            corrupt_files.extend(corrupt_images)
            if corrupt_images:
                validation_warnings.append(
                    f"Detected {len(corrupt_images)} unreadable/corrupt image file(s) (e.g. {corrupt_images[0]['path']})."
                )
            if image_inspection.get("unsupported_task"):
                validation_warnings.append(str(image_inspection["unsupported_task"]))
            if image_inspection.get("cross_split_copy_groups"):
                validation_warnings.append(
                    f"{image_inspection['cross_split_copy_groups']} exact-copy image group(s) cross split boundaries."
                )

        # 2. Remaining text document paths (filtering housekeeping README/LICENSE when images/tables exist)
        remaining_text_docs = [p for p in text_doc_paths_all if p not in consumed_text_docs]
        ancillary_files: list[str] = []

        # 3. Inspect remaining structured CSV/TSV/JSON/JSONL files
        text_tables: list[dict] = []
        tabular_tables: list[dict] = []
        unreadable_structured: list[dict] = []

        remaining_txt_set = set(remaining_text_docs)
        for path in structured_paths:
            if path in consumed_structured:
                continue
            entry = entries[path]
            try:
                raw = _read_entry_bounded(archive, entry, min(cfg.max_file_bytes, cfg.max_metadata_bytes))
                if path.lower().endswith((".csv", ".tsv")):
                    headers, rows, enc_used, enc_clean = _decode_csv_rows(raw, path, max_rows=cfg.max_members)
                else:
                    headers, rows, enc_used, enc_clean = _parse_json_records(raw, path, max_rows=cfg.max_members)
            except ValueError as exc:
                unreadable_structured.append({"path": path, "modality": "tabular/structured", "reason": str(exc)})
                corrupt_files.append({"path": path, "modality": "tabular/structured", "reason": str(exc)})
                validation_warnings.append(f"Could not parse '{path}': {exc}")
                continue

            if not enc_clean:
                validation_warnings.append(f"File '{path}' contains replacement characters indicating encoding issues.")

            # If this archive has images and ANY column in the CSV resolves image files in the ZIP,
            # treat it as image-label metadata rather than a separate tabular dataset.
            if image_paths and path.lower().endswith((".csv", ".tsv")) and rows:
                image_set = set(image_paths)
                sample_rows = rows[:200]
                matched_img_col = False
                for col in headers:
                    hits = sum(
                        1
                        for r in sample_rows
                        if smart_import._resolve_reference(
                            str(r.get(col) or "").strip(),
                            path,
                            image_set,
                            wrapper,
                            split_hint=smart_import._split(PurePosixPath(path).stem),
                        )
                    )
                    if hits > 0:
                        matched_img_col = True
                        break
                if matched_img_col:
                    consumed_structured.add(path)
                    continue

            # Check if CSV maps .txt/.md document filenames in the ZIP
            path_col = next((h for h in headers if _norm_key(h) in TEXT_FILE_PATH_COLUMNS), None)
            matched_txt = 0
            if path_col and remaining_txt_set:
                for row in rows[:500]:
                    ref = str(row.get(path_col) or "").strip()
                    if smart_import._resolve_reference(ref, path, remaining_txt_set, wrapper):
                        matched_txt += 1
            if matched_txt > 0:
                info = _classify_structured_table(headers, rows, path)
                info["matched_text_files"] = matched_txt
                info["path_column"] = path_col
                info["encoding"] = enc_used
                info["encoding_clean"] = enc_clean
                text_tables.append({"meta": info, "is_doc_index": True})
                continue

            info = _classify_structured_table(headers, rows, path)
            info["encoding"] = enc_used
            info["encoding_clean"] = enc_clean
            info["is_doc_index"] = False
            if info["kind"] == "text_table":
                text_tables.append({"meta": info, "is_doc_index": False})
            else:
                tabular_tables.append(info)

        # Decide ancillary docs (README.md, LICENSE.txt, etc.) so normal image/tabular ZIPs with a README aren't mislabeled "mixed"
        corpus_docs: list[str] = []
        non_ancillary_docs = [
            p for p in remaining_text_docs if PurePosixPath(p).name.lower() not in ANCILLARY_DOC_NAMES
        ]
        ancillary_candidates = [
            p for p in remaining_text_docs if PurePosixPath(p).name.lower() in ANCILLARY_DOC_NAMES
        ]
        # Only treat ancillary docs as ancillary if there are images, tables, or other non-ancillary text files
        if image_paths or tabular_tables or text_tables or non_ancillary_docs:
            ancillary_files.extend(ancillary_candidates)
            corpus_docs = non_ancillary_docs
        else:
            corpus_docs = remaining_text_docs

        text_folder_info: dict | None = None
        if corpus_docs:
            matched_doc_index = next((item["meta"] for item in text_tables if item["is_doc_index"]), None)
            text_folder_info = _inspect_text_folder_structure(corpus_docs, wrapper, archive, entries, matched_doc_index)
            if text_folder_info["invalid_encoding_files"]:
                validation_warnings.append(
                    f"{len(text_folder_info['invalid_encoding_files'])} text file(s) have invalid UTF-8 / control-byte encoding."
                )
            if text_folder_info["empty_files"]:
                validation_warnings.append(
                    f"{len(text_folder_info['empty_files'])} empty text file(s) detected."
                )

        # 4. Unsupported files tracking (strict allowlist enforcement)
        accounted = (
            set(image_paths)
            | set(consumed_structured)
            | set(consumed_text_docs)
            | set(ancillary_files)
            | set(corpus_docs)
            | {item["meta"]["path"] for item in text_tables}
            | {item["path"] for item in tabular_tables}
            | {item["path"] for item in unreadable_structured}
        )
        unsupported_files: list[dict] = []
        for path in non_junk_paths:
            if path in accounted:
                continue
            ext = PurePosixPath(path).suffix.lower() or "(no extension)"
            unsupported_files.append(
                {
                    "path": path,
                    "extension": ext,
                    "size_bytes": int(entries[path].file_size),
                    "reason": f"Unsupported file format '{ext}'",
                }
            )
        if unsupported_files:
            exts = sorted({item["extension"] for item in unsupported_files})
            validation_warnings.append(
                f"Found {len(unsupported_files)} unsupported file(s) ({', '.join(exts[:6])}); they will not be analyzed."
            )

        # 5. Active modalities
        has_image = bool(image_paths)
        non_index_text_tables = [item["meta"] for item in text_tables if not item["is_doc_index"]]
        has_text = bool(corpus_docs or non_index_text_tables)
        has_tabular = bool(tabular_tables)

        modalities_present = [
            mod
            for mod, active in (("image", has_image), ("text", has_text), ("tabular", has_tabular))
            if active
        ]
        if not modalities_present:
            detail = (
                f" Unsupported files inside: {', '.join(u['path'] for u in unsupported_files[:5])}."
                if unsupported_files
                else ""
            )
            if unreadable_structured:
                detail += f" Unreadable file error: {unreadable_structured[0]['reason']}."
            raise ValueError(
                "No valid supported dataset files found in ZIP. Supported formats: "
                "Images (PNG/JPG/WebP/BMP), Text (TXT/MD folders or text CSV/JSONL), Tabular (CSV/TSV/JSON)." + detail
            )

        detected_modality = "mixed" if len(modalities_present) > 1 else modalities_present[0]
        supported_file_count = len(image_paths) + len(corpus_docs) + len(non_index_text_tables) + len(tabular_tables)

        text_summary: dict | None = None
        if has_text:
            total_text_items = (text_folder_info["file_count"] if text_folder_info else 0) + sum(
                t["row_count"] for t in non_index_text_tables
            )
            detected_classes: list[str] = []
            if text_folder_info and text_folder_info["class_folders"]:
                detected_classes = list(text_folder_info["class_folders"])
            elif non_index_text_tables:
                detected_classes = sorted({c for t in non_index_text_tables for c in t.get("classes", [])})
            text_summary = {
                "record_count": total_text_items,
                "doc_files_count": len(corpus_docs),
                "table_files": [t["path"] for t in non_index_text_tables],
                "tables": non_index_text_tables,
                "folder_structure": text_folder_info,
                "detected_classes": detected_classes,
                "class_count": len(detected_classes),
                "source_type": "text_files" if corpus_docs else "structured_text_table",
            }

        tabular_summary: dict | None = None
        if has_tabular:
            total_rows = sum(t["row_count"] for t in tabular_tables)
            detected_classes_tab = sorted({c for t in tabular_tables for c in t.get("classes", [])})
            tabular_summary = {
                "table_count": len(tabular_tables),
                "row_count": total_rows,
                "tables": tabular_tables,
                "primary_table": max(tabular_tables, key=lambda t: t["row_count"]),
                "detected_classes": detected_classes_tab,
                "class_count": len(detected_classes_tab),
            }

        structure_parts = []
        if has_image and image_inspection:
            structure_parts.append(
                f"Images ({image_inspection['image_count']:,} files"
                + (
                    f", {len(image_inspection['class_folders'])} class folders"
                    if image_inspection.get("folder_confident")
                    else ", CSV/flat layout"
                )
                + ")"
            )
        if has_text and text_summary:
            structure_parts.append(
                f"Text ({text_summary['record_count']:,} entries, {text_summary['source_type'].replace('_', ' ')})"
            )
        if has_tabular and tabular_summary:
            structure_parts.append(
                f"Tabular ({tabular_summary['row_count']:,} rows across {tabular_summary['table_count']} file(s))"
            )

        return {
            "filename": filename,
            "suggested_title": smart_import.suggested_title(filename, wrapper),
            "wrapper": wrapper,
            "detected_modality": detected_modality,
            "modalities_present": modalities_present,
            "structure_description": " + ".join(structure_parts),
            "supported_file_count": supported_file_count,
            "unsupported_file_count": len(unsupported_files),
            "ignored_file_count": ignored_count,
            "ancillary_files": ancillary_files,
            "unsupported_files": unsupported_files,
            "corrupt_files": corrupt_files,
            "validation_warnings": validation_warnings,
            "archive_names": {p: entries[p].filename for p in entries},
            "image_inspection": image_inspection,
            "text_summary": text_summary,
            "tabular_summary": tabular_summary,
        }
