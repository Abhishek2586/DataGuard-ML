"""Conservative discovery of image-classification ZIPs before an immutable import.

Discovery reads ZIP metadata and small annotation files. It never extracts an
archive or invents class labels. `build_plan` turns a confirmed interpretation
into the existing canonical image/label import contract.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from dataguard.data.import_custom import import_custom_dataset

IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
SPLITS = {
    "train": {"train", "training", "train_set", "training_set"},
    "validation": {"val", "valid", "validation", "validation_set", "dev"},
    "test": {"test", "testing", "test_set", "evaluation", "eval"},
}
STRUCTURAL = {"images", "imgs", "photos", "data", "dataset", "raw", "processed",
              "originals", "augmented", "resized", "annotations", "masks", "labels",
              "image", "photo", "files", "train", "training", "val", "validation", "test"}
PATH_COLUMNS = {"image", "image_file", "filename", "file_name", "filepath", "file_path",
                "path", "relative_path", "img", "image_path"}
LABEL_COLUMNS = {"label", "class", "category", "target", "class_name", "category_name",
                 "observed_label", "classification"}
SPLIT_COLUMNS = {"split", "subset", "partition", "set"}
CSV_NAMES = {"labels.csv", "label.csv", "metadata.csv", "annotations.csv", "annotation.csv",
             "train.csv", "training.csv", "val.csv", "validation.csv", "test.csv", "classes.csv"}
MAX_MEMBERS = 25_000
MAX_UNCOMPRESSED = 512 * 1024 * 1024
MAX_METADATA = 8 * 1024 * 1024
MAX_SCAN_IMAGE = 32 * 1024 * 1024


def _read_bounded(archive: zipfile.ZipFile, entry_or_name: zipfile.ZipInfo | str, max_bytes: int) -> bytes:
    info = entry_or_name if isinstance(entry_or_name, zipfile.ZipInfo) else archive.getinfo(entry_or_name)
    if info.file_size > max_bytes:
        raise ValueError(f"ZIP entry exceeds size limit ({max_bytes:,} bytes): {info.filename[:80]}")
    with archive.open(info) as stream:
        raw = stream.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f"ZIP entry exceeds actual uncompressed size limit ({max_bytes:,} bytes): {info.filename[:80]}")
    return raw


def _key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def _split(value: str) -> str | None:
    value = _key(value)
    return next((name for name, aliases in SPLITS.items() if value in aliases), None)


def _path(value: str) -> str:
    if not value or "\\" in value or "\x00" in value or value.startswith("/") or re.match(r"^[A-Za-z]:", value):
        raise ValueError(f"Unsafe ZIP path: {value[:80]}")
    while value.startswith("./"):
        value = value[2:]
    parts = PurePosixPath(value).parts
    if not parts or any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"Unsafe ZIP path: {value[:80]}")
    return PurePosixPath(*parts).as_posix()


def _junk(path: str) -> bool:
    parts = PurePosixPath(path).parts
    lower = [part.lower() for part in parts]
    return ("__macosx" in lower or ".ipynb_checkpoints" in lower or
            any(part.startswith(".") for part in parts) or
            lower[-1] in {"thumbs.db", "desktop.ini", ".ds_store"})


def normalize_dataset_name(raw_name: str) -> tuple[str, str]:
    """Normalize a user-supplied dataset name into ``(display_title, safe_slug)``.

    Strips leading/trailing whitespace and maps unsupported characters to underscores.
    Returns an empty slug when no ASCII letters or digits are present.
    """
    title = (raw_name or "").strip()
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", title).strip("_-")[:48].strip("_-")
    return title, slug


def suggested_title(filename: str, wrapper: str | None = None) -> str:
    stem = Path(filename).stem
    stem = re.sub(r"\s*\(\d+\)$", "", stem)
    stem = re.sub(r"(?:[_-](?:final|copy|download))+$", "", stem, flags=re.I)
    if _key(stem) in {"dataset", "data", "images", "archive"} and wrapper:
        stem = wrapper
    words = re.sub(r"[_-]+", " ", stem).strip()
    return " ".join(word.lower() if index and word.lower() in {"and", "or", "vs", "of", "the"}
                    else word if word.isupper() or re.fullmatch(r"v\d+", word, re.I)
                    else word.capitalize() for index, word in enumerate(words.split())) or "Image Dataset"


def _decode_csv(raw: bytes, path: str) -> tuple[list[str], list[dict[str, str]]]:
    if len(raw) > MAX_METADATA:
        raise ValueError(f"Metadata file is too large: {path}")
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            content = raw.decode("cp1252")
        except UnicodeDecodeError as error:
            raise ValueError(f"Cannot decode label file: {path}") from error
    delimiter = "\t" if path.lower().endswith(".tsv") else ","
    reader = csv.DictReader(io.StringIO(content), delimiter=delimiter)
    headers = [str(value).strip() for value in (reader.fieldnames or [])]
    if not headers or len(set(headers)) != len(headers):
        raise ValueError(f"Invalid or duplicate CSV headers: {path}")
    rows = []
    for row in reader:
        if None in row:
            raise ValueError(f"Malformed annotation row in {path}")
        rows.append({str(key).strip(): str(value or "").strip() for key, value in row.items()})
        if len(rows) > MAX_MEMBERS:
            raise ValueError("Too many annotation rows")
    return headers, rows


def _column(headers: list[str], aliases: set[str]) -> str | None:
    found = [name for name in headers if _key(name) in aliases]
    return found[0] if len(found) == 1 else None


def inspect_label_file(data: bytes, filename: str) -> dict:
    headers, rows = _decode_csv(data, filename)
    return {"headers": headers, "preview": rows[:5],
            "image_column": _column(headers, PATH_COLUMNS),
            "label_column": _column(headers, LABEL_COLUMNS),
            "split_column": _column(headers, SPLIT_COLUMNS)}


def _relative(path: str, wrapper: str | None) -> tuple[str, ...]:
    parts = PurePosixPath(path).parts
    return parts[1:] if wrapper and parts[0] == wrapper else parts


def _resolve_reference(reference: str, csv_path: str, image_paths: set[str],
                       wrapper: str | None, split_hint: str | None = None) -> str | None:
    try:
        ref = _path(reference)
    except ValueError:
        return None
    csv_parent = PurePosixPath(csv_path).parent
    candidates = {ref, (csv_parent / ref).as_posix()}
    if wrapper:
        candidates.add((PurePosixPath(wrapper) / ref).as_posix())
    if split_hint:
        for alias in SPLITS.get(split_hint, {split_hint}):
            candidates.add((PurePosixPath(alias) / ref).as_posix())
            if wrapper:
                candidates.add((PurePosixPath(wrapper) / alias / ref).as_posix())
    found = candidates & image_paths
    if len(found) > 1:
        raise ValueError(f"Ambiguous image reference in {csv_path}: {reference}")
    return next(iter(found), None)


def inspect_archive(data: bytes, filename: str) -> dict:
    """Inspect bounded ZIP structure without extraction or ML execution."""
    if len(data) > 200 * 1024 * 1024:
        raise ValueError("ZIP exceeds this app's 200 MB upload limit")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries = {}
        total = 0
        for entry in archive.infolist():
            path = _path(entry.filename)
            if entry.is_dir():
                continue
            if path in entries or (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Duplicate path or symbolic link in ZIP: {path}")
            entries[path] = entry
            total += entry.file_size
            if len(entries) > MAX_MEMBERS or total > MAX_UNCOMPRESSED:
                raise ValueError("ZIP exceeds the file-count or expanded-size limit")
            if entry.file_size > 10 * 1024 * 1024 and entry.file_size / max(1, entry.compress_size) > 1000:
                raise ValueError("ZIP has a suspicious compression ratio")
        paths = [path for path in entries if not _junk(path)]
        images = sorted(path for path in paths if PurePosixPath(path).suffix.lower() in IMAGES)
        if not images:
            raise ValueError("No supported images found in the ZIP")
        roots = {PurePosixPath(path).parts[0] for path in paths}
        wrapper = next(iter(roots)) if len(roots) == 1 and all(len(PurePosixPath(p).parts) > 1 for p in paths) else None
        split_by_path = {}
        for path in images:
            parts = _relative(path, wrapper)
            split_by_path[path] = _split(parts[0]) if len(parts) > 1 else None
        metadata = []
        for path in paths:
            if PurePosixPath(path).suffix.lower() not in {".csv", ".tsv"}:
                continue
            entry = entries[path]
            if entry.file_size > MAX_METADATA:
                continue
            try:
                headers, rows = _decode_csv(_read_bounded(archive, entry, MAX_METADATA), path)
            except ValueError:
                continue
            image_col, label_col = _column(headers, PATH_COLUMNS), _column(headers, LABEL_COLUMNS)
            split_col = _column(headers, SPLIT_COLUMNS)
            matched = 0
            if image_col:
                for row in rows[:1000]:
                    if _resolve_reference(row[image_col], path, set(images), wrapper,
                                          split_hint=_split(PurePosixPath(path).stem)):
                        matched += 1
            score = matched * 3 + int(bool(image_col)) + int(bool(label_col)) * 2 + int(PurePosixPath(path).name.lower() in CSV_NAMES)
            metadata.append({"path": path, "headers": headers, "image_column": image_col,
                             "label_column": label_col, "split_column": split_col,
                             "preview": rows[:5],
                             "rows": len(rows), "matched_preview": matched, "score": score})
        metadata.sort(key=lambda row: (-row["score"], row["path"]))
        # A trustworthy CSV split column may define splits even in a flat archive.
        for candidate in metadata:
            if (not candidate["image_column"] or not candidate["label_column"] or
                    not candidate["split_column"] or not candidate["matched_preview"]):
                continue
            _, rows = _decode_csv(_read_bounded(archive, entries[candidate["path"]], MAX_METADATA), candidate["path"])
            for row in rows:
                path = _resolve_reference(row[candidate["image_column"]], candidate["path"], set(images), wrapper,
                                          split_hint=_split(PurePosixPath(candidate["path"]).stem))
                if path and _split(row[candidate["split_column"]]):
                    declared = _split(row[candidate["split_column"]])
                    if split_by_path[path] and split_by_path[path] != declared:
                        raise ValueError(f"Conflicting split for {path}")
                    split_by_path[path] = declared
        split_counts = dict(Counter(value for value in split_by_path.values() if value))
        unsupported = None
        names = {_key(part) for path in paths for part in _relative(path, wrapper)[:1]}
        if {"images", "masks"} <= names:
            unsupported = "Possible image/mask segmentation dataset"
        elif {"images", "labels"} <= names and any(path.lower().endswith(".txt") and
                                                    _key(PurePosixPath(path).parts[-2]) == "labels" for path in paths):
            unsupported = "Possible YOLO/object-detection dataset"
        for path in paths:
            if not path.lower().endswith(".json") or entries[path].file_size > MAX_METADATA:
                continue
            try:
                parsed = json.loads(_read_bounded(archive, entries[path], MAX_METADATA))
                if isinstance(parsed, dict) and {"images", "annotations", "categories"} <= parsed.keys():
                    unsupported = "Possible COCO object-detection or segmentation dataset"
            except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
                pass
        group = defaultdict(list)
        for path in images:
            parts = _relative(path, wrapper)
            if split_by_path[path] and len(parts) > 1:
                parts = parts[1:]
            if len(parts) > 1:
                group[parts[0]].append(path)
        class_folders = sorted(name for name in group if _key(name) not in STRUCTURAL)
        coverage = sum(len(group[name]) for name in class_folders) / len(images)
        depths = [len(_relative(path, wrapper)) for path in images]
        folder_confident = (len(class_folders) >= 2 and coverage >= .9 and
                            max(depths) - min(depths) <= 1 and not unsupported)
        confidence_by_split = {}
        classes_by_split = {}
        for split_name in split_counts:
            bucket = [path for path in images if split_by_path[path] == split_name]
            candidates = defaultdict(list)
            for path in bucket:
                parts = _relative(path, wrapper)
                if len(parts) > 2 and _key(parts[1]) not in STRUCTURAL:
                    candidates[parts[1]].append(path)
            names_for_split = sorted(candidates)
            classes_by_split[split_name] = names_for_split
            confidence_by_split[split_name] = (len(names_for_split) >= 2 and
                                               sum(map(len, candidates.values())) / len(bucket) >= .9 and
                                               not unsupported)
        ambiguous = bool(group) and not folder_confident and len(group) >= 2 and not unsupported
        if split_counts and not all(split_by_path.values()):
            ambiguous = True
        cross_split = []
        leakage_checked = len(images) <= 2000 and sum(entries[path].file_size for path in images) <= 64 * 1024 * 1024
        if leakage_checked and split_counts:
            digest_split = defaultdict(set)
            for path in images:
                if split_by_path[path]:
                    digest_split[hashlib.sha256(_read_bounded(archive, entries[path], MAX_SCAN_IMAGE)).hexdigest()].add(split_by_path[path])
            cross_split = [sorted(value) for value in digest_split.values() if len(value) > 1]
        return {"filename": filename, "suggested_title": suggested_title(filename, wrapper),
                "archive_names": {path: entry.filename for path, entry in entries.items()},
                "wrapper": wrapper, "images": images, "image_count": len(images),
                "splits": split_counts, "split_by_path": split_by_path,
                "class_folders": class_folders, "folder_confident": folder_confident,
                "class_folders_by_split": classes_by_split,
                "folder_confident_by_split": confidence_by_split,
                "ambiguous": ambiguous, "csv_candidates": metadata,
                "unsupported_task": unsupported,
                "cross_split_copy_groups": len(cross_split),
                "cross_split_check_ran": leakage_checked and bool(split_counts),
                "ignored_file_count": len(entries) - len(paths),
                "other_file_count": len(paths) - len(images) - len(metadata)}


def build_plan(data: bytes, inspection: dict, *, split: str | None = None,
               label_source: str = "auto", csv_path: str | None = None,
               external_csv: bytes | None = None, image_column: str | None = None,
               label_column: str | None = None, partial_mode: str = "all") -> dict:
    """Return a previewable plan; reject unresolved conflicts before writing."""
    images = inspection["images"]
    split_by_path = inspection["split_by_path"]
    if split and split not in inspection["splits"]:
        raise ValueError("Choose a detected split")
    selected = [path for path in images if split is None or split_by_path[path] == split]
    if not selected:
        raise ValueError("The selected split has no supported images")
    wrapper = inspection["wrapper"]
    folder_labels = {}
    selected_confident = (inspection.get("folder_confident_by_split", {}).get(split, False)
                          if split else inspection["folder_confident"])
    if selected_confident or label_source == "folders":
        for path in selected:
            parts = _relative(path, wrapper)
            if split_by_path[path] and len(parts) > 1:
                parts = parts[1:]
            if len(parts) > 1 and (label_source == "folders" or _key(parts[0]) not in STRUCTURAL):
                folder_labels[path] = parts[0]
    candidates = inspection["csv_candidates"]
    embedded = [candidate for candidate in candidates if candidate["image_column"] and
                candidate["label_column"] and candidate["matched_preview"]]
    csv_labels = {}
    source_names = []
    if label_source in {"auto", "embedded", "external"} and (external_csv or embedded or csv_path):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            chosen = []
            if label_source == "external":
                if external_csv is None:
                    raise ValueError("Upload the external CSV or choose another label source")
                chosen = [("External CSV", external_csv, None)]
            elif csv_path:
                chosen = [(csv_path, _read_bounded(archive, inspection["archive_names"][csv_path], MAX_METADATA),
                           next((c for c in candidates if c["path"] == csv_path), None))]
            else:
                chosen = [(c["path"], _read_bounded(archive, inspection["archive_names"][c["path"]], MAX_METADATA), c) for c in embedded]
            for name, raw, candidate in chosen:
                headers, rows = _decode_csv(raw, name)
                path_col = image_column or (candidate or {}).get("image_column") or _column(headers, PATH_COLUMNS)
                class_col = label_column or (candidate or {}).get("label_column") or _column(headers, LABEL_COLUMNS)
                if not path_col or not class_col or path_col == class_col or path_col not in headers or class_col not in headers:
                    raise ValueError(f"Match the image-file and label columns for {name}")
                split_col = (candidate or {}).get("split_column") or _column(headers, SPLIT_COLUMNS)
                seen = set()
                for row in rows:
                    declared = _split(row[split_col]) if split_col else None
                    if split and declared and declared != split:
                        continue
                    ref = _resolve_reference(row[path_col], name if name != "External CSV" else "labels.csv",
                                             set(images), wrapper,
                                             split_hint=_split(PurePosixPath(name).stem) or split)
                    if ref is None:
                        raise ValueError(f"CSV references a missing or ambiguous image: {row[path_col]}")
                    if ref in seen:
                        raise ValueError(f"Duplicate image reference in {name}: {row[path_col]}")
                    seen.add(ref)
                    if ref not in selected:
                        continue
                    label = row[class_col].strip()
                    if ref in csv_labels and csv_labels[ref] != label:
                        raise ValueError(f"Conflicting CSV labels for {ref}")
                    csv_labels[ref] = label
                source_names.append(name)
    if label_source == "folders" and not folder_labels:
        raise ValueError("No usable class folders were found; choose CSV labels or unlabeled images")
    if label_source in {"embedded", "external"} and not csv_labels:
        raise ValueError("The selected CSV did not match images in this split")
    conflicts = [(path, folder_labels[path], csv_labels[path]) for path in selected
                 if path in folder_labels and path in csv_labels and folder_labels[path].casefold() != csv_labels[path].casefold()]
    if label_source == "auto" and conflicts:
        raise ValueError(f"Label conflict detected: folder '{conflicts[0][1]}' vs CSV '{conflicts[0][2]}' for {conflicts[0][0]}. Choose the authoritative source.")
    if label_source == "auto" and inspection["ambiguous"] and not csv_labels and not selected_confident:
        nested = []
        for path in selected:
            parts = _relative(path, wrapper)
            if split_by_path[path] and len(parts) > 1:
                parts = parts[1:]
            if len(parts) > 1:
                nested.append(parts[0])
        if len(set(nested)) > 1:
            raise ValueError("Multiple image folders are ambiguous. Choose how DataGuard should read them.")
    if label_source == "unlabeled":
        labels = {}
        used = "unlabeled"
    elif label_source == "folders":
        labels, used = folder_labels, "class folders"
    elif label_source in {"embedded", "external"}:
        labels, used = csv_labels, ", ".join(source_names)
    elif csv_labels:
        labels = {**folder_labels, **csv_labels}
        used = "class folders + " + ", ".join(source_names) if folder_labels else ", ".join(source_names)
    else:
        labels, used = folder_labels, "class folders" if folder_labels else "unlabeled"
    rows = [{"path": path, "label": labels.get(path, ""), "split": split_by_path[path] or "unspecified"}
            for path in selected]
    unlabeled = sum(not row["label"] for row in rows)
    if partial_mode == "labeled_only":
        rows = [row for row in rows if row["label"]]
        if not rows:
            raise ValueError("No labeled images remain in the selected split")
    elif partial_mode != "all":
        raise ValueError("Unknown partial-label choice")
    labels_present = sorted({row["label"] for row in rows if row["label"]})
    folded = defaultdict(set)
    for label in labels_present:
        folded[label.casefold()].add(label)
    variants = [sorted(values) for values in folded.values() if len(values) > 1]
    return {"rows": rows, "selected_split": split or "all", "label_source": used,
            "partial_mode": partial_mode,
            "format": "class folders" if used == "class folders" else "CSV annotations" if labels else "unlabeled image collection",
            "image_count": len(rows), "labeled_count": sum(bool(row["label"]) for row in rows),
            "unlabeled_count": sum(not row["label"] for row in rows),
            "class_count": len(labels_present), "class_distribution": dict(Counter(row["label"] for row in rows if row["label"])),
            "label_name_variants": variants, "orphan_images": unlabeled if csv_labels else 0,
            "conflicts": conflicts, "csv_sources": source_names}


def import_plan(data: bytes, inspection: dict, plan: dict, destination_root: Path,
                dataset_id: str, title: str) -> dict:
    """Commit a confirmed plan through the existing atomic importer."""
    with tempfile.TemporaryDirectory(prefix="dataguard-smart-import-") as temporary:
        folder = Path(temporary)
        archive = folder / "source.zip"
        labels = folder / "normalized.csv"
        archive.write_bytes(data)
        with labels.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["relative_path", "observed_label"])
            writer.writerows((row["path"], row["label"]) for row in plan["rows"])
        interpretation = {"title": title, "original_zip_name": inspection["filename"],
                          "detected_structure": plan["format"], "wrapper": inspection["wrapper"],
                          "detected_splits": inspection["splits"], "audited_split": plan["selected_split"],
                          "label_source": plan["label_source"], "image_count": plan["image_count"],
                          "class_count": plan["class_count"], "labeled_count": plan["labeled_count"],
                          "unlabeled_count": plan["unlabeled_count"],
                          "cross_split_copy_groups": inspection["cross_split_copy_groups"],
                          "validation_decisions": {"partial_mode": plan["partial_mode"]}}
        return import_custom_dataset(archive, labels, destination_root, dataset_id,
                                     allow_unlabeled=True, interpretation=interpretation,
                                     sample_split=plan["selected_split"] if plan["selected_split"] in SPLITS else "train")
