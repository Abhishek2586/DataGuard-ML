"""Multi-format dataset import, audit orchestration, Predictive Safe-Repair, and export.

Routes pure image ZIPs cleanly through the existing verified pipeline while executing
independent text, tabular, and mixed-modality adapters without ever combining
incompatible feature spaces.
"""

from __future__ import annotations

import json
import shutil
import uuid
import zipfile
import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from dataguard.data import custom_audit, smart_import
from dataguard.multiformat.tabular_adapter import (
    audit_tabular_dataset,
    export_tabular_zip,
    import_tabular_dataset_from_zip,
)
from dataguard.multiformat.text_adapter import (
    audit_text_dataset,
    export_text_zip,
    import_text_dataset_from_zip,
)
from dataguard.repair.predictive_repair import PredictiveRepairResult, run_predictive_repair_engine
from dataguard.utils.config import load_predictive_repair_config
from dataguard.utils.hashing import file_hash
from dataguard.versioning.export import export_selected_zip
from dataguard.versioning.store import load_effective_state


def _write_unsupported_report(dataset_dir: Path, unsupported: list[dict], validation_warnings: list[str]) -> None:
    payload = {
        "unsupported_file_count": len(unsupported),
        "unsupported_files": unsupported,
        "validation_warnings": validation_warnings,
    }
    (dataset_dir / "unsupported_files_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def import_multiformat_archive(
    data: bytes,
    inspection: dict,
    destination_root: Path,
    dataset_id: str,
    title: str,
    *,
    image_plan: dict | None = None,
    split: str | None = None,
    text_options: dict | None = None,
    tabular_options: dict | None = None,
) -> dict:
    """Import an inspected ZIP (image, text, tabular, or mixed) into an immutable dataset folder."""
    destination_root = Path(destination_root)
    modality = inspection["detected_modality"]
    unsupported = inspection.get("unsupported_files", [])
    warnings = inspection.get("validation_warnings", [])

    if modality == "image":
        plan = image_plan or smart_import.build_plan(data, inspection["image_inspection"], split=split)
        manifest = smart_import.import_plan(
            data, inspection["image_inspection"], plan, destination_root, dataset_id, title
        )
        # Annotate existing image manifest with multi-format metadata without changing core keys
        manifest_path = destination_root / dataset_id / "dataset_manifest.json"
        updated = json.loads(manifest_path.read_text(encoding="utf-8"))
        updated["modality"] = "image"
        updated["unsupported_files"] = unsupported
        manifest_path.write_text(json.dumps(updated, indent=2), encoding="utf-8")
        _write_unsupported_report(destination_root / dataset_id, unsupported, warnings)
        return updated

    if modality == "text":
        opts = text_options or {}
        manifest = import_text_dataset_from_zip(
            data,
            inspection,
            destination_root,
            dataset_id,
            title,
            split=opts.get("split", split),
            text_column_override=opts.get("text_column"),
            label_column_override=opts.get("label_column"),
            selected_table_path=opts.get("selected_table_path"),
        )
        _write_unsupported_report(destination_root / dataset_id, unsupported, warnings)
        return manifest

    if modality == "tabular":
        opts = tabular_options or {}
        manifest = import_tabular_dataset_from_zip(
            data,
            inspection,
            destination_root,
            dataset_id,
            title,
            split=opts.get("split", split),
            selected_table_path=opts.get("selected_table_path"),
            label_column_override=opts.get("label_column"),
        )
        _write_unsupported_report(destination_root / dataset_id, unsupported, warnings)
        return manifest

    if modality == "mixed":
        target = destination_root / dataset_id
        if target.exists():
            raise FileExistsError("Dataset ID already exists")
        destination_root.mkdir(parents=True, exist_ok=True)
        stage = destination_root / f".{dataset_id}-{uuid.uuid4().hex}.tmp"
        stage.mkdir()
        sub_root = stage / "sub_datasets"
        sub_root.mkdir(parents=True, exist_ok=True)

        modalities = list(inspection["modalities_present"])
        sub_manifests: dict[str, dict] = {}
        try:
            for mod in modalities:
                if mod == "image":
                    plan = image_plan or smart_import.build_plan(
                        data, inspection["image_inspection"], split=split
                    )
                    sub_manifests["image"] = smart_import.import_plan(
                        data,
                        inspection["image_inspection"],
                        plan,
                        sub_root,
                        "image",
                        f"{title} (Images)",
                    )
                elif mod == "text":
                    opts = text_options or {}
                    sub_manifests["text"] = import_text_dataset_from_zip(
                        data,
                        inspection,
                        sub_root,
                        "text",
                        f"{title} (Text)",
                        split=opts.get("split", split),
                        text_column_override=opts.get("text_column"),
                        label_column_override=opts.get("label_column"),
                        selected_table_path=opts.get("selected_table_path"),
                    )
                elif mod == "tabular":
                    opts = tabular_options or {}
                    sub_manifests["tabular"] = import_tabular_dataset_from_zip(
                        data,
                        inspection,
                        sub_root,
                        "tabular",
                        f"{title} (Tabular)",
                        split=opts.get("split", split),
                        selected_table_path=opts.get("selected_table_path"),
                        label_column_override=opts.get("label_column"),
                    )

            total_samples = sum(int(m.get("sample_count", 0)) for m in sub_manifests.values())
            manifest = {
                "dataset_id": dataset_id,
                "modality": "mixed",
                "modalities_present": modalities,
                "sample_count": total_samples,
                "modality_manifests": sub_manifests,
                "sub_dataset_dirs": {mod: f"sub_datasets/{mod}" for mod in modalities},
                "unsupported_files": unsupported,
                "validation_warnings": warnings,
                "interpretation": {
                    "title": title,
                    "original_zip_name": inspection["filename"],
                    "modality": "mixed",
                    "modalities_present": modalities,
                    "detected_structure": inspection["structure_description"],
                    "sample_count": total_samples,
                },
            }
            (stage / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            _write_unsupported_report(stage, unsupported, warnings)
            stage.rename(target)
            return manifest
        finally:
            if stage.exists():
                shutil.rmtree(stage)

    raise ValueError(f"Unsupported modality: {modality}")


def audit_multiformat_dataset(
    dataset_dir: Path,
    output_root: Path,
    config: dict,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Dispatch truth-free dataset auditing by modality without cross-modality feature mixing."""
    progress = progress or (lambda _msg: None)
    dataset_dir = Path(dataset_dir).resolve()
    output_root = Path(output_root)
    manifest = json.loads((dataset_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    modality = manifest.get("modality", "image")

    if modality == "image":
        return custom_audit.audit_custom_dataset(dataset_dir, output_root, config, progress=progress)
    if modality == "text":
        return audit_text_dataset(dataset_dir, output_root, config, progress=progress)
    if modality == "tabular":
        return audit_tabular_dataset(dataset_dir, output_root, config, progress=progress)

    if modality == "mixed":
        target = output_root / manifest["dataset_id"]
        if target.exists():
            raise FileExistsError("Mixed-modality audit already exists; it was not overwritten")
        output_root.mkdir(parents=True, exist_ok=True)
        stage = output_root / f".{manifest['dataset_id']}-{uuid.uuid4().hex}.tmp"
        modalities_out = stage / "modalities"
        modalities_out.mkdir(parents=True, exist_ok=True)

        per_modality_reports: dict[str, dict] = {}
        try:
            for mod in manifest["modalities_present"]:
                sub_dir = (dataset_dir / manifest["sub_dataset_dirs"][mod]).resolve()
                progress(f"Auditing {mod} sub-dataset independently")
                if mod == "image":
                    rep = custom_audit.audit_custom_dataset(
                        sub_dir,
                        modalities_out,
                        config,
                        progress=lambda m, prefix=mod: progress(f"[{prefix}] {m}"),
                    )
                elif mod == "text":
                    rep = audit_text_dataset(
                        sub_dir,
                        modalities_out,
                        config,
                        progress=lambda m, prefix=mod: progress(f"[{prefix}] {m}"),
                    )
                elif mod == "tabular":
                    rep = audit_tabular_dataset(
                        sub_dir,
                        modalities_out,
                        config,
                        progress=lambda m, prefix=mod: progress(f"[{prefix}] {m}"),
                    )
                else:
                    raise ValueError(f"Unknown sub-modality: {mod}")
                per_modality_reports[mod] = rep

            unified = {
                "schema_version": 2,
                "modality": "mixed",
                "dataset_id": manifest["dataset_id"],
                "run_id": f"mixed_{manifest['dataset_id']}",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "source_version": "observed_v0",
                "modalities_present": manifest["modalities_present"],
                "feature_isolation": "separate_per_modality_never_combined",
                "sample_count": sum(int(r.get("sample_count", 0)) for r in per_modality_reports.values()),
                "per_modality_reports": per_modality_reports,
                "modality_audit_dirs": {mod: f"modalities/{mod}" for mod in manifest["modalities_present"]},
                "unsupported_files": manifest.get("unsupported_files", []),
            }
            (stage / "audit_manifest.json").write_text(json.dumps(unified, indent=2), encoding="utf-8")
            stage.rename(target)
            progress("Unified mixed-modality audit complete")
            return unified
        finally:
            if stage.exists():
                shutil.rmtree(stage)

    raise ValueError(f"Unsupported modality: {modality}")


def run_modality_predictive_repair(
    dataset_dir: Path,
    audit_dir: Path,
    *,
    dataset_version: str = "observed_v0",
    config: dict | None = None,
    user_overrides: dict[str, dict] | None = None,
) -> PredictiveRepairResult:
    """Run Predictive Safe-Repair for a single imported modality directory + audit directory."""
    dataset_dir = Path(dataset_dir)
    audit_dir = Path(audit_dir)
    manifest = json.loads((dataset_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    samples = pd.read_parquet(dataset_dir / manifest["samples_ref"])
    evidence = pd.read_parquet(audit_dir / "evidence.parquet")
    scores = pd.read_parquet(audit_dir / "scores.parquet")

    emb_path = audit_dir / "embeddings/embeddings.npy"
    idx_path = audit_dir / "embeddings/embedding_index.parquet"
    oof_path = audit_dir / "evidence/oof_predictions.parquet"
    embeddings = np.load(emb_path) if emb_path.is_file() else None
    emb_index = pd.read_parquet(idx_path) if idx_path.is_file() else None
    oof = pd.read_parquet(oof_path) if oof_path.is_file() else None

    label_names = {int(v): str(k) for k, v in manifest.get("label_map", {}).items()}
    if manifest.get("unlabeled_label_id") is not None:
        label_names[int(manifest["unlabeled_label_id"])] = "Unlabeled"

    cfg = config if config is not None else load_predictive_repair_config()
    return run_predictive_repair_engine(
        samples,
        evidence,
        scores,
        embeddings=embeddings,
        embedding_index=emb_index,
        oof=oof,
        config=cfg,
        dataset_version=dataset_version,
        parent_version_id=dataset_version,
        label_names=label_names,
        user_overrides=user_overrides,
        certificates_only_suspicious=True,
    )


def export_mixed_dataset_zip(
    dataset_dir: Path,
    audit_dir: Path,
    version_root: Path,
    version_by_modality: dict[str, str],
) -> bytes:
    """Package independent cleaned exports for every modality inside a mixed dataset ZIP."""
    dataset_dir = Path(dataset_dir)
    audit_dir = Path(audit_dir)
    version_root = Path(version_root)
    manifest = json.loads((dataset_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    audit_rep = json.loads((audit_dir / "audit_manifest.json").read_text(encoding="utf-8"))

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as outer:
        for mod in manifest["modalities_present"]:
            sub_dir = dataset_dir / manifest["sub_dataset_dirs"][mod]
            sub_manifest = json.loads((sub_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
            sub_samples = pd.read_parquet(sub_dir / sub_manifest["samples_ref"])
            sub_ver_id = version_by_modality.get(mod, "observed_v0")
            sub_state = load_effective_state(sub_samples, version_root / mod, sub_ver_id)
            sub_labels = {int(v): str(k) for k, v in sub_manifest.get("label_map", {}).items()}
            unlabeled = sub_manifest.get("unlabeled_label_id")
            if unlabeled is not None:
                sub_labels[int(unlabeled)] = "Unlabeled"

            if mod == "image":
                inner_bytes = export_selected_zip(
                    sub_samples, sub_state, sub_dir, sub_ver_id, unlabeled_label_id=unlabeled
                )
            elif mod == "text":
                inner_bytes = export_text_zip(
                    sub_samples, sub_state, sub_dir, sub_ver_id, sub_labels, unlabeled_label_id=unlabeled
                )
            elif mod == "tabular":
                inner_bytes = export_tabular_zip(
                    sub_samples, sub_state, sub_dir, sub_ver_id, sub_labels, unlabeled_label_id=unlabeled
                )
            else:
                continue

            with zipfile.ZipFile(io.BytesIO(inner_bytes), "r") as inner:
                for info in inner.infolist():
                    if not info.is_dir():
                        outer.writestr(f"{mod}/{info.filename}", inner.read(info.filename))

        outer.writestr("unified_audit_report.json", json.dumps(audit_rep, indent=2))
        outer.writestr(
            "unsupported_files_report.json",
            json.dumps({"unsupported_files": manifest.get("unsupported_files", [])}, indent=2),
        )
    return buf.getvalue()

