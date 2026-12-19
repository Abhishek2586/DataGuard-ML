"""End-Sem additions use temporary sources and leave frozen Mid-Sem evidence alone."""

import csv
import io
import json
import zipfile

import pandas as pd
import pytest
from PIL import Image

from dataguard.data.import_custom import import_custom_dataset
from dataguard.data.final_protocol import final_cifar10_splits, duplicate_safe_oof_folds
from dataguard.review.queue import build_review_queue
from dataguard.evaluation.review_budget import random_matched_queue, review_budget_metrics
from dataguard.versioning.store import commit_version, load_effective_state, preview_version, rollback_version


def _samples():
    return pd.DataFrame([
        {"sample_id": f"s{i}", "observed_label": i // 4, "content_hash": "same" if i in (0, 1) else f"h{i}"}
        for i in range(8)
    ])


def test_review_queue_budget_class_coverage_and_sibling_log():
    frame = _samples().assign(priority_score=[.9, .8, .7, .6, .5, .4, .3, .2],
                              duplicate_group_id=["g", "g", None, None, None, None, None, None])
    chosen, skipped = build_review_queue(frame, 3)
    assert len(chosen) == 3
    assert set(chosen.observed_label) == {0, 1}
    assert skipped.set_index("sample_id").loc["s1", "skip_reason"] == "duplicate_sibling"
    with pytest.raises(ValueError):
        build_review_queue(frame, -1)


def test_version_events_guards_and_rollback(tmp_path):
    samples = _samples()
    original = samples.copy(deep=True)
    decisions = [{"sample_id": "s1", "action": "DEDUPLICATE", "actor": "reviewer", "reason": "exact copy"},
                 {"sample_id": "s2", "action": "RELABEL", "new_label": 1, "actor": "reviewer", "reason": "visual check"}]
    proposed, summary = preview_version(samples, tmp_path, "observed_v0", decisions, .5, 1)
    assert not summary.warning.any()
    assert not proposed.set_index("sample_id").loc["s1", "selected"]
    manifest = commit_version(samples, tmp_path, "reviewed_v1", "observed_v0", decisions,
                              max_exclusion_fraction=.5)
    assert manifest["selected_count"] == 7
    assert len((tmp_path / "endsem_versions/reviewed_v1/review_events.jsonl").read_text().splitlines()) == 2
    with pytest.raises(FileExistsError):
        commit_version(samples, tmp_path, "reviewed_v1", "observed_v0", decisions,
                       max_exclusion_fraction=.5)
    restored = rollback_version(samples, tmp_path, "rollback_v2", "reviewed_v1", "observed_v0",
                                actor="reviewer", reason="revert decision")
    assert restored["rollback_of"] == "observed_v0"
    pd.testing.assert_frame_equal(load_effective_state(samples, tmp_path, "rollback_v2"),
                                  load_effective_state(samples, tmp_path, "observed_v0"))
    pd.testing.assert_frame_equal(samples, original)
    with pytest.raises(ValueError, match="safeguard"):
        commit_version(samples, tmp_path, "blocked", "observed_v0", decisions)
    with pytest.raises(ValueError, match="Unsafe deduplication"):
        commit_version(samples, tmp_path, "unsafe", "observed_v0",
                       [{"sample_id": "s3", "action": "DEDUPLICATE", "actor": "r", "reason": "test"}])


def _png():
    stream = io.BytesIO()
    Image.new("RGB", (4, 4), (10, 20, 30)).save(stream, format="PNG")
    return stream.getvalue()


def test_custom_import_zip_round_trip_and_rejection(tmp_path):
    archive = tmp_path / "images.zip"
    with zipfile.ZipFile(archive, "w") as out:
        out.writestr("a.png", _png())
        out.writestr("nested/b.png", _png())
    labels = tmp_path / "labels.csv"
    with labels.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["relative_path", "observed_label"])
        writer.writerows([["a.png", "cat"], ["nested/b.png", "dog"]])
    root = tmp_path / "imported"
    manifest = import_custom_dataset(archive, labels, root, "example")
    assert manifest["sample_count"] == 2
    saved = pd.read_parquet(root / "example/samples.parquet")
    assert set(saved.observed_label) == {0, 1}
    assert (root / "example/images/a.png").read_bytes() == _png()
    with pytest.raises(FileExistsError):
        import_custom_dataset(archive, labels, root, "example")
    labels.write_text("relative_path,observed_label\n../a.png,cat\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsafe"):
        import_custom_dataset(archive, labels, root, "bad")
    assert not (root / "bad").exists()


def test_final_protocol_coverage_reproducibility_and_group_isolation():
    labels = pd.Series(list(range(10)) * 5_000).to_numpy()
    first = final_cifar10_splits(labels, 2026)
    second = final_cifar10_splits(labels, 2026)
    assert {key: len(value) for key, value in first.items()} == {
        "audit_train": 40_000, "detector_development": 5_000, "model_validation": 5_000}
    for key in first:
        assert (first[key] == second[key]).all()
        assert set(pd.Series(labels[first[key]]).value_counts()) == {len(first[key]) // 10}
    assert len(set().union(*map(set, first.values()))) == 50_000
    small_labels = [0, 0, 0, 1, 1, 1, 0, 1]
    groups = ["a", "a", "b", "c", "c", "d", "e", "f"]
    assignment = duplicate_safe_oof_folds(small_labels, groups, folds=2)
    assert assignment[0] == assignment[1]
    assert assignment[3] == assignment[4]


def test_evaluator_only_budget_metrics_and_matched_random():
    candidates = _samples()
    candidates["priority_score"] = [8, 7, 6, 5, 4, 3, 2, 1]
    candidates["duplicate_group_id"] = candidates.sample_id
    queue, _ = build_review_queue(candidates, 4)
    random_a = random_matched_queue(candidates, queue, 123)
    random_b = random_matched_queue(candidates, queue, 123)
    pd.testing.assert_frame_equal(random_a, random_b)
    assert random_a.observed_label.value_counts().to_dict() == queue.observed_label.value_counts().to_dict()
    truth = pd.DataFrame({"sample_id": candidates.sample_id, "is_issue": [True, False, True, False, False, False, False, False]})
    report = review_budget_metrics(candidates, queue, truth, "is_issue", [1, 4])
    assert report.loc[0, "precision_at_budget"] == 1.0
    assert report.loc[1, "recall_at_budget"] == 1.0
    with pytest.raises(ValueError, match="membership"):
        review_budget_metrics(candidates, queue, truth.iloc[:-1], "is_issue", [4])
