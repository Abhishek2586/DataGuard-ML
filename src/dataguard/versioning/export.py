"""Export a selected dataset version without modifying source images."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

import pandas as pd


def export_selected_zip(samples: pd.DataFrame, state: pd.DataFrame, image_root: Path,
                        version_id: str, *, unlabeled_label_id: int | None = None) -> bytes:
    if samples.sample_id.duplicated().any() or state.sample_id.duplicated().any():
        raise ValueError("Duplicate sample IDs")
    if set(samples.sample_id) != set(state.sample_id):
        raise ValueError("Version and source membership differ")
    source = samples.set_index("sample_id")
    root = Path(image_root).resolve()
    labels = io.StringIO(newline="")
    writer = csv.writer(labels)
    writer.writerow(["relative_path", "observed_label"])
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for row in state.loc[state.selected].itertuples():
            ref = source.loc[row.sample_id, "relative_path_or_source_ref"]
            image = (root / str(ref)).resolve()
            if not image.is_relative_to(root) or not image.is_file():
                raise ValueError("Unsafe or missing source image")
            name = f"images/{row.sample_id}{image.suffix.lower()}"
            archive.write(image, arcname=name)
            writer.writerow([name, "" if unlabeled_label_id is not None and
                             int(row.effective_label) == unlabeled_label_id else int(row.effective_label)])
        archive.writestr("labels.csv", labels.getvalue())
        archive.writestr("export_manifest.json", json.dumps({"version_id": version_id,
                     "selected_count": int(state.selected.sum()),
                     "excluded_count": int((~state.selected).sum()),
                     "label_policy": "effective_labels_from_saved_version",
                     "unlabeled_label_id": unlabeled_label_id}, indent=2))
    return data.getvalue()
