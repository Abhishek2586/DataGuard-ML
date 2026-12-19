"""Truth-free custom audit and durable draft contracts."""

import csv
import io
import json
import zipfile

import numpy as np
import pandas as pd
from PIL import Image
import pytest

from dataguard.data.import_custom import import_custom_dataset
from dataguard.data import custom_audit
from dataguard.review.drafts import clear_draft, load_draft, save_draft
from dataguard.utils.config import ROOT, load_config
from dataguard.versioning.store import commit_version, load_effective_state, rollback_version


def _dataset(tmp_path, monkeypatch, name, per_class=(8, 8, 8), conflict=True):
    monkeypatch.setattr(custom_audit, "ROOT", tmp_path)
    monkeypatch.setattr("dataguard.utils.paths.ROOT", tmp_path)
    source = tmp_path / f"source_{name}"
    source.mkdir()
    rows = []
    first = None
    for cls, count in enumerate(per_class):
        for index in range(count):
            path = source / f"class_{cls}_{index}.png"
            pixels = np.random.default_rng(cls * 100 + index).integers(0, 256, (18, 18, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(path)
            if first is None:
                first = path.read_bytes()
            rows.append((path.name, f"class {cls}"))
    if conflict and len(per_class) > 1:
        copy = source / "conflicting_copy.png"
        copy.write_bytes(first)
        rows.append((copy.name, "class 1"))
    csv_path = tmp_path / f"{name}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["relative_path", "observed_label"])
        writer.writerows(rows)
    imported = tmp_path / "data/imported"
    import_custom_dataset(source, csv_path, imported, name)
    return imported / name


def _fake_features(samples, stage, config, progress):
    # Deterministic image-derived stand-in avoids network/model weights in CI.
    values = []
    for ref in samples.relative_path_or_source_ref:
        with Image.open(custom_audit.ROOT / ref) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=float)
        values.append(np.r_[rgb.mean(axis=(0, 1)) / 255,
                            rgb.std(axis=(0, 1)) / 255, rgb[0, 0] / 255])
    result = np.asarray(values, dtype=np.float32)
    np.save(stage / "embeddings/embeddings.npy", result)
    return result


def test_custom_full_audit_keeps_families_out_of_oof_training(tmp_path, monkeypatch):
    dataset = _dataset(tmp_path, monkeypatch, "three_classes")
    monkeypatch.setattr(custom_audit, "_features", _fake_features)
    report = custom_audit.audit_custom_dataset(dataset, tmp_path / "artifacts/custom", load_config())
    assert all(item["status"] == "AVAILABLE" for item in report["checks"].values())
    assert "truth" not in json.dumps(report).lower()
    root = tmp_path / "artifacts/custom/three_classes"
    samples = pd.read_parquet(dataset / "samples.parquet")
    evidence = pd.read_parquet(root / "evidence.parquet")
    scores = pd.read_parquet(root / "scores.parquet")
    oof = pd.read_parquet(root / "evidence/oof_predictions.parquet")
    protocol = json.loads((root / "evidence/oof_protocol.json").read_text())
    assert set(samples.sample_id) == set(evidence.sample_id) == set(scores.sample_id) == set(oof.sample_id)
    assert evidence.duplicate_conflict.any()
    assert not any("reference_label" in frame for frame in (evidence, scores, oof))
    assert np.isfinite(scores.priority_score).all()
    assert np.allclose(oof[[f"p_class_{i}" for i in range(3)]].sum(axis=1), 1)
    groups = evidence.set_index("sample_id").duplicate_group_id
    for fold in protocol["folds"]:
        assert not set(fold["training_ids"]) & set(fold["held_out_ids"])
        assert not set(groups.loc[fold["training_ids"]]) & set(groups.loc[fold["held_out_ids"]])
    for row in evidence.itertuples():
        assert row.sample_id not in row.nearest_neighbor_ids


def test_small_single_class_audit_records_unavailable_signals(tmp_path, monkeypatch):
    dataset = _dataset(tmp_path, monkeypatch, "one_class", (3,), conflict=False)
    monkeypatch.setattr(custom_audit, "_features", _fake_features)
    report = custom_audit.audit_custom_dataset(dataset, tmp_path / "artifacts/custom", load_config())
    assert report["checks"]["label_consistency"]["status"] == "NOT_AVAILABLE"
    assert report["checks"]["unusual_images"]["status"] == "NOT_AVAILABLE"
    scores = pd.read_parquet(tmp_path / "artifacts/custom/one_class/scores.parquet")
    assert scores.L.isna().all() and scores.A.isna().all()
    assert np.isfinite(scores.priority_score).all()


def test_feature_failure_keeps_exact_copy_and_quality_findings(tmp_path, monkeypatch):
    dataset = _dataset(tmp_path, monkeypatch, "feature_failure", (4, 4), conflict=False)
    def fail_features(*_args):
        raise RuntimeError("weights unavailable")
    monkeypatch.setattr(custom_audit, "_features", fail_features)
    report = custom_audit.audit_custom_dataset(dataset, tmp_path / "artifacts/custom", load_config())
    assert report["checks"]["exact_copies"]["status"] == "AVAILABLE"
    assert report["checks"]["image_quality"]["status"] == "AVAILABLE"
    assert report["checks"]["resnet_features"]["status"] == "FAILED"
    assert all(report["checks"][name]["status"] == "NOT_AVAILABLE" for name in
               ("visual_similarity", "unusual_images", "cluster_context", "label_consistency"))
    scores = pd.read_parquet(tmp_path / "artifacts/custom/feature_failure/scores.parquet")
    assert scores.L.isna().all() and scores.A.isna().all()
    assert np.isfinite(scores.priority_score).all()


def test_review_draft_is_atomic_and_source_scoped(tmp_path, monkeypatch):
    monkeypatch.setattr("dataguard.review.drafts.ROOT", tmp_path)
    payload = {"sample-1": {"sample_id": "sample-1", "action": "KEEP", "actor": "A", "reason": "Checked"}}
    save_draft("custom_dataset", "observed_v0", "hash-a", payload)
    assert load_draft("custom_dataset", "observed_v0", "hash-a") == payload
    assert load_draft("custom_other", "observed_v0", "hash-a") == {}
    try:
        load_draft("custom_dataset", "observed_v0", "hash-b")
    except ValueError as error:
        assert "does not match" in str(error)
    else:
        raise AssertionError("Stale review decisions must not load")
    clear_draft("custom_dataset", "observed_v0")
    assert load_draft("custom_dataset", "observed_v0", "hash-a") == {}


@pytest.mark.parametrize("contents, message", [
    ("wrong,columns\na.png,cat\n", "CSV needs"),
    ("relative_path,observed_label\nmissing.png,cat\n", "Missing image"),
    ("relative_path,observed_label\na.png,\n", "Invalid observed label"),
    ("relative_path,observed_label\na.png,cat\na.png,dog\n", "Duplicate image path"),
    ("relative_path,observed_label\nnotes.txt,cat\n", "Unsupported image extension"),
])
def test_import_rejects_bad_labels_or_missing_images(tmp_path, contents, message):
    archive = tmp_path / "images.zip"
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (30, 40, 50)).save(buffer, format="PNG")
    with zipfile.ZipFile(archive, "w") as out:
        out.writestr("a.png", buffer.getvalue())
    csv_path = tmp_path / "labels.csv"
    csv_path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        import_custom_dataset(archive, csv_path, tmp_path / "imported", "invalid")
    assert not (tmp_path / "imported/invalid").exists()


def test_import_ignores_unlisted_metadata_but_rejects_corrupt_listed_image(tmp_path):
    archive = tmp_path / "images.zip"
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (30, 40, 50)).save(buffer, format="PNG")
    with zipfile.ZipFile(archive, "w") as out:
        out.writestr("nested/a.png", buffer.getvalue())
        out.writestr("README.txt", "not part of the image dataset")
        out.writestr("broken.png", b"not a PNG")
    csv_path = tmp_path / "labels.csv"
    csv_path.write_text("relative_path,observed_label\nnested/a.png,class with spaces\n", encoding="utf-8")
    result = import_custom_dataset(archive, csv_path, tmp_path / "imported", "valid")
    assert result["sample_count"] == 1
    assert not (tmp_path / "imported/valid/images/README.txt").exists()
    csv_path.write_text("relative_path,observed_label\nbroken.png,cat\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unreadable image"):
        import_custom_dataset(archive, csv_path, tmp_path / "imported", "corrupt")


def test_import_unicode_nested_filename_and_duplicate_zip_guard(tmp_path):
    image = io.BytesIO()
    Image.new("RGB", (8, 8), (30, 40, 50)).save(image, format="PNG")
    archive = tmp_path / "images.zip"
    with zipfile.ZipFile(archive, "w") as out:
        out.writestr("nested/猫.png", image.getvalue())
    csv_path = tmp_path / "labels.csv"
    csv_path.write_text("relative_path,observed_label\nnested/猫.png,small cat\n", encoding="utf-8")
    result = import_custom_dataset(archive, csv_path, tmp_path / "imported", "unicode")
    assert result["sample_count"] == 1
    assert (tmp_path / "imported/unicode/images/nested/猫.png").is_file()
    duplicate = tmp_path / "duplicate.zip"
    with zipfile.ZipFile(duplicate, "w") as out:
        out.writestr("nested/猫.png", image.getvalue())
        with pytest.warns(UserWarning, match="Duplicate name"):
            out.writestr("nested/猫.png", image.getvalue())
    with pytest.raises(ValueError, match="Duplicate or symbolic-link ZIP entry"):
        import_custom_dataset(duplicate, csv_path, tmp_path / "imported", "duplicate")
    assert not (tmp_path / "imported/duplicate").exists()


def test_reviewed_export_and_restored_lineage_preserve_source(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "app"))
    from app.components.product_app import Workspace, _download_package

    dataset = _dataset(tmp_path, monkeypatch, "export_case")
    monkeypatch.setattr(custom_audit, "_features", _fake_features)
    audit = tmp_path / "artifacts/custom/export_case"
    custom_audit.audit_custom_dataset(dataset, audit.parent, load_config())
    samples = pd.read_parquet(dataset / "samples.parquet")
    versions = tmp_path / "artifacts/versions/export_case"
    original_hashes = samples.content_hash.tolist()
    event = {"sample_id": samples.iloc[0].sample_id, "action": "RELABEL", "new_label": 1,
             "actor": "Reviewer", "reason": "Inspected the image"}
    commit_version(samples, versions, "reviewed_clean_test", "observed_v0", [event])
    workspace = Workspace("custom:export_case", "Export Case", False, dataset,
                          audit, versions, "reviewed_clean_test")
    state = load_effective_state(samples, versions, "reviewed_clean_test")
    evidence = pd.read_parquet(audit / "evidence.parquet")
    package = _download_package(workspace, samples, state, evidence)
    with zipfile.ZipFile(io.BytesIO(package)) as archive:
        names = archive.namelist()
        readable = list(csv.DictReader(io.StringIO(archive.read("labels_readable.csv").decode())))
        numeric = list(csv.DictReader(io.StringIO(archive.read("labels.csv").decode())))
        report = json.loads(archive.read("audit_report.json"))
        manifest = json.loads(archive.read("export_manifest.json"))
        assert len([name for name in names if name.startswith("images/")]) == len(samples)
        assert len(readable) == len(numeric) == report["retained_images"] == manifest["selected_count"]
        changed = f"images/{event['sample_id']}.png"
        assert next(row["Label"] for row in readable if row["Image file"] == changed) == "class 1"
        assert len(archive.read("review_events.jsonl").splitlines()) == 1
        assert report["label_changes"] == 1 and len(report["human_decisions"]) == 1
        assert "reference_label" not in archive.read("audit_report.json").decode()
    restored = rollback_version(samples, versions, "restored_test", "reviewed_clean_test",
                                "observed_v0", actor="Reviewer", reason="Undo relabel")
    assert restored["rollback_of"] == "observed_v0"
    assert load_effective_state(samples, versions, "restored_test").effective_label.tolist() == samples.observed_label.tolist()
    assert pd.read_parquet(dataset / "samples.parquet").content_hash.tolist() == original_hashes
