"""Representative single-ZIP image-classification import contracts."""

from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from dataguard.data import custom_audit
from dataguard.data.smart_import import (build_plan, import_plan, inspect_archive,
                                         inspect_label_file, suggested_title)
from dataguard.utils.config import load_config
from dataguard.versioning.export import export_selected_zip
from dataguard.versioning.store import load_effective_state


def png(color=0):
    output = io.BytesIO()
    Image.new("RGB", (12, 12), (color, 80, 120)).save(output, format="PNG")
    return output.getvalue()


def zipped(files):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return output.getvalue()


@pytest.mark.parametrize("name,wrapper,expected", [
    ("cats_and_dogs.zip", None, "Cats and Dogs"),
    ("plant-disease-dataset.zip", None, "Plant Disease Dataset"),
    ("wildlife_photos_final.zip", None, "Wildlife Photos"),
    ("dataset.zip", "Brain_Tumor", "Brain Tumor"),
])
def test_title_is_inferred_without_over_normalizing(name, wrapper, expected):
    assert suggested_title(name, wrapper) == expected


def test_zip_only_class_folders_and_stable_ids(tmp_path):
    data = zipped({"cat/a.png": png(1), "cat/b.png": png(2),
                   "dog/c.png": png(3), "dog/d.png": png(4),
                   "README.txt": b"instructions", "__MACOSX/._junk": b"x"})
    found = inspect_archive(data, "cats-and-dogs.zip")
    assert found["folder_confident"] and found["ignored_file_count"] == 1
    plan = build_plan(data, found)
    assert plan["class_distribution"] == {"cat": 2, "dog": 2}
    first = import_plan(data, found, plan, tmp_path / "one", "cats", "Cats and Dogs")
    second = import_plan(data, found, plan, tmp_path / "two", "cats", "Cats and Dogs")
    a = pd.read_parquet(tmp_path / "one/cats/samples.parquet")
    b = pd.read_parquet(tmp_path / "two/cats/samples.parquet")
    assert a.sample_id.tolist() == b.sample_id.tolist()
    assert first["interpretation"]["label_source"] == "class folders"
    assert first["interpretation"]["title"] == "Cats and Dogs"
    assert first["unlabeled_count"] == 0


def test_wrapped_split_aliases_train_default_and_unlabeled_test():
    data = zipped({"animals/training_set/cat/a.png": png(1),
                   "animals/training_set/dog/b.png": png(2),
                   "animals/validation_set/cat/c.png": png(3),
                   "animals/validation_set/dog/d.png": png(4),
                   "animals/testing/z.png": png(5)})
    found = inspect_archive(data, "animals.zip")
    assert found["wrapper"] == "animals"
    assert found["splits"] == {"train": 2, "validation": 2, "test": 1}
    train = build_plan(data, found, split="train")
    assert train["class_distribution"] == {"cat": 1, "dog": 1}
    test = build_plan(data, found, split="test")
    assert test["unlabeled_count"] == 1 and test["class_count"] == 0
    assert all(row["split"] == "train" for row in train["rows"])


def test_selected_split_identity_survives_import(tmp_path):
    data = zipped({"train/cat/a.png": png(1), "train/dog/b.png": png(2),
                   "val/cat/c.png": png(3), "val/dog/d.png": png(4)})
    found = inspect_archive(data, "animals.zip")
    plan = build_plan(data, found, split="validation")
    manifest = import_plan(data, found, plan, tmp_path, "animals_val", "Animals validation")
    assert manifest["interpretation"]["audited_split"] == "validation"
    assert set(pd.read_parquet(tmp_path / "animals_val/samples.parquet").split) == {"validation"}


def test_csv_split_column_and_cross_split_copies_are_evidence_only():
    same = png(1)
    data = zipped({"images/a.png": same, "images/b.png": png(2),
                   "images/c.png": same, "labels.csv":
                   b"filename,label,split\nimages/a.png,cat,train\nimages/b.png,dog,train\nimages/c.png,cat,val\n"})
    found = inspect_archive(data, "animals.zip")
    assert found["splits"] == {"train": 2, "validation": 1}
    assert found["cross_split_check_ran"] and found["cross_split_copy_groups"] == 1
    plan = build_plan(data, found, split="train")
    assert {row["path"] for row in plan["rows"]} == {"images/a.png", "images/b.png"}
    assert all(row["split"] == "train" for row in plan["rows"])


def test_separate_train_and_validation_csvs_match_their_splits():
    data = zipped({"train/images/a.png": png(1), "val/images/b.png": png(2),
                   "train.csv": b"filename,label\nimages/a.png,cat\n",
                   "val.csv": b"filename,label\nimages/b.png,dog\n"})
    found = inspect_archive(data, "animals.zip")
    assert build_plan(data, found, split="train")["class_distribution"] == {"cat": 1}
    assert build_plan(data, found, split="validation")["class_distribution"] == {"dog": 1}


def test_embedded_metadata_csv_and_external_override_conflict():
    data = zipped({"images/a.png": png(1), "images/b.png": png(2),
                   "metadata.csv": b"filename,category\nimages/a.png,cat\nimages/b.png,dog\n",
                   "predictions.csv": b"filename,prediction\nimages/a.png,dog\n"})
    found = inspect_archive(data, "images.zip")
    assert found["csv_candidates"][0]["path"] == "metadata.csv"
    assert build_plan(data, found)["class_distribution"] == {"cat": 1, "dog": 1}
    external = b"Image file,Label\nimages/a.png,bird\nimages/b.png,bird\n"
    assert build_plan(data, found, label_source="external", external_csv=external)["class_distribution"] == {"bird": 2}
    assert inspect_label_file(external, "labels.csv")["label_column"] == "Label"


def test_ambiguous_columns_can_be_mapped_and_partial_labels_kept():
    data = zipped({"images/a.png": png(1), "images/b.png": png(2), "images/c.png": png(3),
                   "metadata.csv": b"photo_name,kind\nimages/a.png,cat\nimages/b.png,dog\n"})
    found = inspect_archive(data, "animals.zip")
    with pytest.raises(ValueError, match="Match the image-file"):
        build_plan(data, found, label_source="embedded", csv_path="metadata.csv")
    plan = build_plan(data, found, label_source="embedded", csv_path="metadata.csv",
                      image_column="photo_name", label_column="kind")
    assert plan["labeled_count"] == 2 and plan["unlabeled_count"] == 1
    assert build_plan(data, found, label_source="embedded", csv_path="metadata.csv",
                      image_column="photo_name", label_column="kind",
                      partial_mode="labeled_only")["image_count"] == 2


def test_folder_csv_conflict_requires_authoritative_choice():
    data = zipped({"cat/a.png": png(1), "dog/b.png": png(2),
                   "labels.csv": b"image,label\ncat/a.png,dog\ndog/b.png,dog\n"})
    found = inspect_archive(data, "pets.zip")
    with pytest.raises(ValueError, match="Label conflict detected"):
        build_plan(data, found)
    assert build_plan(data, found, label_source="folders")["class_distribution"] == {"cat": 1, "dog": 1}
    assert build_plan(data, found, label_source="embedded", csv_path="labels.csv")["class_distribution"] == {"dog": 2}


def test_flat_unlabeled_plan_import_audit_and_export(tmp_path, monkeypatch):
    monkeypatch.setattr(custom_audit, "ROOT", tmp_path)
    monkeypatch.setattr("dataguard.utils.paths.ROOT", tmp_path)
    data = zipped({f"{i:02d}.png": png(i) for i in range(10)})
    found = inspect_archive(data, "wildlife_photos.zip")
    plan = build_plan(data, found)
    assert plan["class_count"] == 0 and plan["unlabeled_count"] == 10
    destination = tmp_path / "data/imported"
    manifest = import_plan(data, found, plan, destination, "wildlife", "Wildlife Photos")
    assert manifest["unlabeled_label_id"] == 0 and manifest["label_map"] == {}
    dataset = destination / "wildlife"
    def fake_features(samples, stage, config, progress):
        values = np.arange(len(samples) * 8, dtype=np.float32).reshape(len(samples), 8)
        np.save(stage / "embeddings/embeddings.npy", values)
        return values
    monkeypatch.setattr(custom_audit, "_features", fake_features)
    report = custom_audit.audit_custom_dataset(dataset, tmp_path / "artifacts/custom", load_config())
    assert report["checks"]["label_consistency"]["status"] == "NOT_AVAILABLE"
    assert report["checks"]["exact_copies"]["status"] == "AVAILABLE"
    samples = pd.read_parquet(dataset / "samples.parquet")
    state = load_effective_state(samples, tmp_path / "versions", "observed_v0")
    output = export_selected_zip(samples, state, dataset, "observed_v0", unlabeled_label_id=0)
    with zipfile.ZipFile(io.BytesIO(output)) as archive:
        assert all(row.endswith(",") for row in archive.read("labels.csv").decode().splitlines()[1:])


def test_partial_labels_audit_only_labeled_subset(tmp_path, monkeypatch):
    monkeypatch.setattr(custom_audit, "ROOT", tmp_path)
    monkeypatch.setattr("dataguard.utils.paths.ROOT", tmp_path)
    files = {f"images/{i:02d}.png": png(i) for i in range(10)}
    files["labels.csv"] = (b"filename,label\n" + b"".join(
        f"images/{i:02d}.png,{'cat' if i < 4 else 'dog'}\n".encode() for i in range(8)))
    data = zipped(files)
    found = inspect_archive(data, "partial.zip")
    plan = build_plan(data, found)
    assert (plan["labeled_count"], plan["unlabeled_count"], plan["partial_mode"]) == (8, 2, "all")
    destination = tmp_path / "data/imported"
    manifest = import_plan(data, found, plan, destination, "partial", "Partial")
    assert manifest["interpretation"]["validation_decisions"]["partial_mode"] == "all"
    def fake_features(samples, stage, config, progress):
        values = np.arange(len(samples) * 8, dtype=np.float32).reshape(len(samples), 8)
        np.save(stage / "embeddings/embeddings.npy", values)
        return values
    monkeypatch.setattr(custom_audit, "_features", fake_features)
    report = custom_audit.audit_custom_dataset(destination / "partial", tmp_path / "artifacts/custom", load_config())
    assert report["sample_count"] == 10
    assert report["labeled_count"] == 8 and report["unlabeled_count"] == 2
    assert report["checks"]["exact_copies"]["status"] == "AVAILABLE"
    assert report["checks"]["label_consistency"]["status"] == "AVAILABLE"
    assert report["checks"]["label_consistency"]["checked_images"] == 8
    evidence = pd.read_parquet(tmp_path / "artifacts/custom/partial/evidence.parquet")
    assert not evidence.loc[evidence.observed_label == manifest["unlabeled_label_id"], "label_issue_flag"].any()


def test_ambiguous_and_unsupported_tasks_are_not_inferred():
    ambiguous = inspect_archive(zipped({"images/originals/a.png": png(1),
                                        "images/resized/b.png": png(2)}), "images.zip")
    assert not ambiguous["folder_confident"]
    masks = inspect_archive(zipped({"images/a.png": png(1), "masks/a.png": png(2)}), "masks.zip")
    assert "segmentation" in masks["unsupported_task"]
    yolo = inspect_archive(zipped({"images/a.png": png(1), "labels/a.txt": b"0 0.5 0.5 0.1 0.1"}), "yolo.zip")
    assert "object-detection" in yolo["unsupported_task"]
    coco = inspect_archive(zipped({"images/a.png": png(1),
                                   "annotations.json": json.dumps({"images": [], "annotations": [], "categories": []})}), "coco.zip")
    assert "COCO" in coco["unsupported_task"]


def test_security_duplicate_path_missing_file_and_decode_rejection(tmp_path):
    with pytest.raises(ValueError, match="Unsafe ZIP path"):
        inspect_archive(zipped({"../escape.png": png(1)}), "bad.zip")
    duplicate = io.BytesIO()
    with zipfile.ZipFile(duplicate, "w") as archive:
        archive.writestr("a.png", png(1))
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr("a.png", png(2))
    with pytest.raises(ValueError, match="Duplicate path"):
        inspect_archive(duplicate.getvalue(), "bad.zip")
    data = zipped({"a.png": b"not an image", "labels.csv": b"image,label\nmissing.png,cat\n"})
    found = inspect_archive(data, "bad.zip")
    with pytest.raises(ValueError, match="missing or ambiguous image"):
        build_plan(data, found, label_source="embedded", csv_path="labels.csv")
    with pytest.raises(ValueError, match="Unreadable image"):
        import_plan(data, found, build_plan(data, found, label_source="unlabeled"),
                    tmp_path / "imported", "bad", "Bad")


def test_dot_slash_prefix_and_case_insensitive_collision(tmp_path):
    data = zipped({"./cat/a.png": png(1), "./dog/b.png": png(2)})
    found = inspect_archive(data, "dot_slash.zip")
    plan = build_plan(data, found)
    manifest = import_plan(data, found, plan, tmp_path / "imported", "dot_slash_ok", "Dot Slash")
    assert manifest["sample_count"] == 2

    collide = zipped({"Cat/a.png": png(1), "cat/a.png": png(2)})
    found_c = inspect_archive(collide, "collide.zip")
    plan_c = build_plan(collide, found_c)
    with pytest.raises(ValueError, match="Case-insensitive duplicate image path"):
        import_plan(collide, found_c, plan_c, tmp_path / "imported", "collide_bad", "Collide")


def test_quality_evidence_empty_and_empty_neighbors():
    from dataguard.evidence.build_evidence import compute_quality_evidence, consolidate_evidence

    empty = pd.DataFrame(columns=["sample_id", "source_index", "observed_label", "split", "relative_path_or_source_ref", "content_hash"])
    q_empty = compute_quality_evidence(empty)
    assert list(q_empty.columns) == ["sample_id", "laplacian_variance", "brightness", "quality_severity", "decode_failure"]

    samples = pd.DataFrame({"sample_id": ["s1"], "source_index": [0], "observed_label": [0], "split": ["train"], "relative_path_or_source_ref": ["x.png"], "content_hash": ["h1"]})
    art = pd.DataFrame(
        {
            "sample_id": ["s1"],
            "model_disagreement": [False],
            "group_size": [1],
            "duplicate_conflict": [False],
            "anomaly_severity": [0.1],
            "quality_severity": [0.1],
            "nearest_neighbor_similarities": [[]],
            "decode_failure": [False],
        }
    )
    ev = consolidate_evidence(samples, art)
    assert ev.loc[0, "explanation_codes"] == []


def test_normalize_dataset_name_cases():
    from dataguard.data.smart_import import normalize_dataset_name

    assert normalize_dataset_name("CIFAR-10") == ("CIFAR-10", "CIFAR-10")
    assert normalize_dataset_name("DataGuard_Demo") == ("DataGuard_Demo", "DataGuard_Demo")
    assert normalize_dataset_name("My Dataset") == ("My Dataset", "My_Dataset")
    assert normalize_dataset_name("dataset123") == ("dataset123", "dataset123")
    assert normalize_dataset_name("  My Dataset  ") == ("My Dataset", "My_Dataset")
    assert normalize_dataset_name("") == ("", "")
    assert normalize_dataset_name("   \t\n  ") == ("", "")
    assert normalize_dataset_name("!@#$%^&*()---___") == ("!@#$%^&*()---___", "")

