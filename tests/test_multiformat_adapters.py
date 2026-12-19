"""Focused tests for experimental backend multiformat inspection & adapters."""

import io
import zipfile

import pandas as pd

from dataguard.multiformat import (
    audit_tabular_dataset,
    audit_text_dataset,
    import_multiformat_archive,
    inspect_multiformat_archive,
)
from dataguard.utils.config import load_config


def _zip_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, raw in files.items():
            zf.writestr(name, raw)
    return buf.getvalue()


def test_tabular_adapter_preserves_sample_id_column_collision(tmp_path):
    csv_data = (
        "sample_id,age,city,label\n"
        "row_1,25,Pune,yes\n"
        "row_2,30,Mumbai,no\n"
        "row_3,25,Pune,yes\n"
        "row_4,41,Delhi,no\n"
        "row_5,35,Pune,yes\n"
        "row_6,29,Delhi,no\n"
    ).encode("utf-8")
    data = _zip_bytes({"records.csv": csv_data})
    inspection = inspect_multiformat_archive(data, "tab.zip")
    assert inspection["detected_modality"] == "tabular"

    imported_root = tmp_path / "imported"
    manifest = import_multiformat_archive(data, inspection, imported_root, "tab_collision", "Tab Collision")
    assert manifest["modality"] == "tabular"
    samples = pd.read_parquet(imported_root / "tab_collision/samples.parquet")
    assert samples.sample_id.str.startswith("tab_tab_collision_").all()

    report = audit_tabular_dataset(imported_root / "tab_collision", tmp_path / "audits", load_config())
    assert report["sample_count"] == 6
    assert report["checks"]["exact_copies"]["status"] == "AVAILABLE"


def test_text_adapter_reads_doc_path_metadata_column(tmp_path):
    data = _zip_bytes(
        {
            "docs/a.txt": b"This is a clean positive review with enough words for analysis.",
            "docs/b.txt": b"Terrible broken product experience, completely dissatisfied.",
            "docs/c.txt": b"Another great item that arrived on time and works well.",
            "docs/d.txt": b"Poor quality and disappointing performance overall.",
            "metadata.csv": (
                "doc_path,label\n"
                "docs/a.txt,pos\n"
                "docs/b.txt,neg\n"
                "docs/c.txt,pos\n"
                "docs/d.txt,neg\n"
            ).encode("utf-8"),
        }
    )
    inspection = inspect_multiformat_archive(data, "texts.zip")
    assert inspection["detected_modality"] == "text"
    imported_root = tmp_path / "imported"
    manifest = import_multiformat_archive(data, inspection, imported_root, "text_meta", "Text Meta")
    assert manifest["labeled_count"] == 4
    report = audit_text_dataset(imported_root / "text_meta", tmp_path / "audits", load_config())
    assert report["checks"]["text_quality"]["status"] == "AVAILABLE"

