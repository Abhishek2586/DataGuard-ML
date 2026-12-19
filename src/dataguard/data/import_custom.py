"""Validated, atomic custom image imports for End-Sem audit mode.

Only images named in the CSV are retained. The importer never deserializes code,
reads benchmark answers, or changes the frozen CIFAR run.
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
from pathlib import Path, PurePosixPath

import pandas as pd
from PIL import Image, UnidentifiedImageError

from dataguard.utils.hashing import file_hash

_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")


def _safe_path(value: str, *, require_image: bool = True) -> str:
    if not value or "\\" in value or "\x00" in value:
        raise ValueError("Invalid image path")
    while value.startswith("./"):
        value = value[2:]
    path = PurePosixPath(value)
    if not value or path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts) or ":" in value:
        raise ValueError("Unsafe image path")
    if require_image and path.suffix.lower() not in _EXTENSIONS:
        raise ValueError("Unsupported image extension")
    return path.as_posix()


def _read_labels(csv_path: Path, *, allow_unlabeled: bool = False) -> list[tuple[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"relative_path", "observed_label"}.issubset(reader.fieldnames):
            raise ValueError("CSV needs relative_path and observed_label")
        rows, paths = [], set()
        for row in reader:
            path = _safe_path((row.get("relative_path") or "").strip())
            label = (row.get("observed_label") or "").strip()
            if (not label and not allow_unlabeled) or label in {".", ".."}:
                raise ValueError("Invalid observed label")
            if path in paths:
                raise ValueError("Duplicate image path in CSV")
            paths.add(path)
            rows.append((path, label))
    if not rows:
        raise ValueError("CSV contains no images")
    return rows


def _read_image(data: bytes, max_pixels: int) -> None:
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.width * image.height > max_pixels:
                raise ValueError("Image pixel limit exceeded")
            image.verify()
        with Image.open(io.BytesIO(data)) as image:
            image.convert("RGB").load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Unreadable image") from exc


def import_custom_dataset(source: Path, labels_csv: Path, destination_root: Path,
                          dataset_id: str, *, max_total_bytes: int = 512 * 1024 * 1024,
                          max_image_bytes: int = 32 * 1024 * 1024,
                          max_pixels: int = 40_000_000,
                          max_members: int = 25_000,
                          allow_unlabeled: bool = False,
                          interpretation: dict | None = None,
                          sample_split: str = "train") -> dict:
    """Import a directory or ZIP and return a manifest for the immutable copy."""
    source, labels_csv, destination_root = Path(source), Path(labels_csv), Path(destination_root)
    if not _ID.fullmatch(dataset_id):
        raise ValueError("Unsafe dataset ID")
    if sample_split not in {"train", "validation", "test"}:
        raise ValueError("Unknown selected split")
    rows = _read_labels(labels_csv, allow_unlabeled=allow_unlabeled)
    target = destination_root / dataset_id
    if target.exists():
        raise FileExistsError("Dataset ID already exists")
    if max_total_bytes <= 0 or max_image_bytes <= 0 or max_pixels <= 0:
        raise ValueError("Import limits must be positive")
    archive = zipfile.ZipFile(source) if source.is_file() and zipfile.is_zipfile(source) else None
    if archive is None and not source.is_dir():
        raise ValueError("Source must be an image directory or ZIP")
    destination_root.mkdir(parents=True, exist_ok=True)
    stage = destination_root / f".{dataset_id}-{uuid.uuid4().hex}.tmp"
    stage.mkdir()
    try:
        members = {}
        if archive:
            infolist = archive.infolist()
            if len(infolist) > max_members:
                raise ValueError("ZIP exceeds the maximum entry limit")
            for entry in infolist:
                if entry.is_dir():
                    continue
                path = _safe_path(entry.filename, require_image=False)
                if path in members or (entry.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("Duplicate or symbolic-link ZIP entry")
                members[path] = entry
        names = sorted({label for _, label in rows if label})
        label_map = {name: i for i, name in enumerate(names)}
        unlabeled_id = len(label_map) if any(not label for _, label in rows) else None
        total = 0
        seen_casefold: set[str] = set()
        sample_rows = []
        for index, (relative, label) in enumerate(rows):
            folded = relative.casefold()
            if folded in seen_casefold:
                raise ValueError(f"Case-insensitive duplicate image path: {relative}")
            seen_casefold.add(folded)
            if archive:
                if relative not in members:
                    raise ValueError(f"Missing image: {relative}")
                entry = members[relative]
                if entry.file_size > max_image_bytes:
                    raise ValueError("Image byte limit exceeded")
                with archive.open(entry) as stream:
                    data = stream.read(max_image_bytes + 1)
            else:
                image_path = source.joinpath(*PurePosixPath(relative).parts)
                if not image_path.is_file() or image_path.is_symlink() or not image_path.resolve().is_relative_to(source.resolve()):
                    raise ValueError(f"Missing or unsafe image: {relative}")
                if image_path.stat().st_size > max_image_bytes:
                    raise ValueError("Image byte limit exceeded")
                data = image_path.read_bytes()
            if len(data) > max_image_bytes:
                raise ValueError("Image byte limit exceeded")
            total += len(data)
            if total > max_total_bytes:
                raise ValueError("Dataset byte limit exceeded")
            _read_image(data, max_pixels)
            digest = hashlib.sha256(data).hexdigest()
            output = stage / "images" / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(data)
            stable = hashlib.sha256(f"{relative}\0{digest}".encode("utf-8")).hexdigest()[:20]
            sample_rows.append({"sample_id": f"custom_{dataset_id}_{stable}",
                                "source_index": index, "observed_label": label_map[label] if label else unlabeled_id,
                                "split": sample_split, "relative_path_or_source_ref": f"images/{relative}",
                                "content_hash": digest})
        pd.DataFrame(sample_rows).to_parquet(stage / "samples.parquet", index=False)
        manifest = {"dataset_id": dataset_id, "sample_count": len(rows), "label_map": label_map,
                    "unlabeled_label_id": unlabeled_id,
                    "labeled_count": sum(bool(label) for _, label in rows),
                    "unlabeled_count": sum(not label for _, label in rows),
                    "interpretation": interpretation or {},
                    "image_bytes": total, "samples_ref": "samples.parquet",
                    "samples_hash": file_hash(stage / "samples.parquet"),
                    "labels_csv_hash": file_hash(labels_csv)}
        (stage / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        stage.rename(target)
        return manifest
    finally:
        if archive:
            archive.close()
        if stage.exists():
            shutil.rmtree(stage)
