"""Meaningful integrity tests independent of CIFAR downloads and model weights."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from dataguard.utils.config import ROOT, load_config
from dataguard.contracts.validators import validate_visible, validate_probabilities, join_artifact
from dataguard.data.sample_ids import sample_id
from dataguard.data.build_subset import stratified_indices
from dataguard.data.splits import reserve_validation
from dataguard.data.corrupt import generate_corruption
from dataguard.detection.exact_duplicates import infer_exact_duplicate_groups
from dataguard.detection.similarity import retrieve_neighbors
from dataguard.detection.oof_predictions import generate_oof_predictions
from dataguard.scoring.priority_score import compute_priority
from dataguard.repair.policy import score_and_route
from dataguard.repair.export_version import export_version
from dataguard.utils.hashing import pixel_hash

@pytest.fixture
def samples():
    rows = []
    for i in range(30):
        rows.append(dict(sample_id=sample_id(i), source_index=i, observed_label=i % 10, split="train", relative_path_or_source_ref=f"data/processed/{i}.png", content_hash=pixel_hash(np.full((32, 32, 3), i, np.uint8))))
    return pd.DataFrame(rows)

@pytest.fixture
def config():
    return load_config()

def test_stable_neutral_ids():
    assert sample_id(12) == "cifar10_train_00000012"
    assert len({sample_id(i) for i in range(100)}) == 100
    with pytest.raises(ValueError):
        sample_id(-1)

def test_stratified_membership_and_validation_isolation():
    labels = np.tile(np.arange(10), 20)
    subset = stratified_indices(labels, 100, 42)
    assert np.array_equal(subset, stratified_indices(labels, 100, 42))
    assert np.all(np.bincount(labels[subset]) == 10)
    validation = reserve_validation(labels, subset, 50, 42)
    assert not set(subset) & set(validation)

@pytest.mark.parametrize("column", ["reference_label", "original_label", "corruption_type", "issue_types", "was_corrupted", "injected_family_id", "source_sample_id"])
def test_forbidden_truth_columns(samples, column):
    with pytest.raises(ValueError, match="leaked"):
        validate_visible(samples.assign(**{column: 0}))

def test_detector_modules_do_not_access_truth():
    for folder in ["features", "detection", "evidence", "scoring", "repair"]:
        for path in (ROOT / "src/dataguard" / folder).glob("*.py"):
            text = path.read_text()
            assert "evaluator_only" not in text
            assert "read_parquet" not in text or "truth" not in text

def test_corruption_reproducible_and_originals_preserved(config, tmp_path):
    destination = tmp_path / "test_corruption"
    images = np.random.default_rng(1).integers(0, 256, (100, 32, 32, 3), dtype=np.uint8)
    labels = np.tile(np.arange(10), 10)
    before = images.copy()
    a, truth_a = generate_corruption(images, labels, np.arange(100), config, destination)
    b, truth_b = generate_corruption(images, labels, np.arange(100), config, destination)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(truth_a, truth_b)
    assert np.array_equal(before, images)
    assert len(a) == 105
    joined = a.merge(truth_a, on="sample_id")
    flipped = joined.issue_types.map(lambda x: "label_flip" in x)
    assert (joined.loc[flipped, "observed_label"] != joined.loc[flipped, "reference_label"]).all()
    validate_visible(a)

def test_join_survives_shuffle_and_rejects_missing_ids(samples):
    right = pd.DataFrame({"sample_id": samples.sample_id, "signal": np.arange(len(samples))})
    a = join_artifact(samples, right)
    b = join_artifact(samples, right.sample(frac=1, random_state=4))
    pd.testing.assert_frame_equal(a, b)
    with pytest.raises(ValueError):
        join_artifact(samples, right.iloc[:-1])

def test_duplicates_and_self_neighbor_removal(samples):
    samples.loc[1, ["content_hash", "observed_label"]] = samples.loc[0, ["content_hash", "observed_label"]].to_numpy()
    groups = infer_exact_duplicate_groups(samples).set_index("sample_id")
    assert groups.loc[sample_id(0), "group_size"] == 2
    assert groups.loc[sample_id(1), "representative_id"] == sample_id(0)
    embeddings = np.eye(30)
    embeddings[1] = embeddings[0]
    neighbors = retrieve_neighbors(embeddings, samples.sample_id, 3)
    for row in neighbors.itertuples():
        assert row.sample_id not in row.nearest_neighbor_ids
    assert neighbors.iloc[0].nearest_neighbor_ids[0] == sample_id(1)

def test_oof_duplicate_groups_and_provenance(samples, tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "evidence").mkdir()
    duplicate = samples.iloc[0].copy()
    duplicate["sample_id"] = sample_id(50000)
    samples = pd.concat([samples, pd.DataFrame([duplicate])], ignore_index=True)
    groups = infer_exact_duplicate_groups(samples)
    embeddings = np.random.default_rng(4).normal(size=(31, 12))
    embeddings[-1] = embeddings[0]
    result = generate_oof_predictions(samples, embeddings, groups, tmp_path, 3, 42)
    validate_probabilities(result[[f"p_class_{i}" for i in range(10)]].to_numpy())
    assert result.iloc[0].fold_id == result.iloc[-1].fold_id
    provenance = json.loads((tmp_path / "evidence/oof_protocol.json").read_text())
    assert provenance["class_order"] == list(range(10))
    for fold in provenance["folds"]:
        assert not set(fold["training_ids"]) & set(fold["held_out_ids"])
    with pytest.raises(ValueError):
        validate_probabilities(np.zeros((3, 10)))

def test_scores_recompute_and_missing_is_explicit(samples, config):
    evidence = samples[["sample_id"]].assign(label_inconsistency=.4, anomaly_severity=.2, duplicate_evidence=1., quality_severity=.5)
    scores = compute_priority(evidence, config)
    assert np.allclose(scores.priority_score, 100 * (.45*.4 + .25*.2 + .15 + .15*.5))
    evidence.loc[0, "anomaly_severity"] = np.nan
    scores = compute_priority(evidence, config)
    assert scores.iloc[0].missing_components == ["A"]
    assert np.isclose(scores.iloc[0].priority_score, 100 * (.45*.4 + .15 + .15*.5) / .75)
    evidence.loc[0, ["label_inconsistency", "anomaly_severity", "duplicate_evidence", "quality_severity"]] = np.nan
    assert np.isnan(compute_priority(evidence, config).iloc[0].priority_score)

def test_duplicate_conflicts_and_anomalies_are_reviewed(samples, config):
    samples.loc[1, "content_hash"] = samples.loc[0, "content_hash"]
    groups = infer_exact_duplicate_groups(samples)
    evidence = join_artifact(samples, groups).assign(decode_failure=False, label_issue_flag=False, anomaly_severity=.9, quality_severity=0.)
    scores = samples[["sample_id"]].assign(priority_score=40.)
    result = score_and_route(evidence, scores, 55)
    assert set(result.suggested_action) == {"REVIEW"}

def test_routing_and_export_use_ids_after_row_shuffle(samples, config, tmp_path):
    samples.loc[1, ["content_hash", "observed_label"]] = samples.loc[0, ["content_hash", "observed_label"]].to_numpy()
    groups = infer_exact_duplicate_groups(samples)
    evidence = join_artifact(samples, groups).assign(decode_failure=False, label_issue_flag=False, anomaly_severity=0., quality_severity=0.)
    scores = samples[["sample_id"]].assign(priority_score=0.)
    shuffled = scores.sample(frac=1, random_state=7)
    routed = score_and_route(evidence, shuffled, 55).set_index("sample_id")
    assert routed.loc[sample_id(1), "suggested_action"] == "DEDUPLICATE"
    assert routed.loc[sample_id(2), "suggested_action"] == "KEEP"
    config["review"]["max_auto_exclusion_fraction_per_class"] = .5
    version = export_version(samples.sample(frac=1, random_state=4), routed.reset_index(), tmp_path, config)
    assert version["excluded_sample_ids"] == [sample_id(1)]

def test_version_reconciliation_guard_and_immutability(samples, config, tmp_path):
    samples.loc[1, ["content_hash", "observed_label"]] = samples.loc[0, ["content_hash", "observed_label"]].to_numpy()
    scores = samples[["sample_id"]].assign(suggested_action="KEEP", priority_score=0.)
    scores.loc[1, "suggested_action"] = "DEDUPLICATE"
    # Tiny fixture's 25% class loss triggers guard, preserving the candidate.
    manifest = export_version(samples, scores, tmp_path, config)
    assert len(manifest["selected_sample_ids"]) == len(samples)
    decisions = pd.read_parquet(tmp_path / "versions/v1/decision_manifest.parquet")
    assert decisions.iloc[1].action == "REVIEW"
    with pytest.raises(FileExistsError):
        export_version(samples, scores, tmp_path, config)
    config["review"]["max_auto_exclusion_fraction_per_class"] = .5
    manifest = export_version(samples, scores, tmp_path, config, version_id="v2")
    assert len(manifest["excluded_sample_ids"]) == 1
    assert set(manifest["selected_sample_ids"]) | set(manifest["excluded_sample_ids"]) == set(samples.sample_id)
    with pytest.raises(ValueError, match="Unsafe deduplication"):
        export_version(samples, scores, tmp_path, config, "v3", {sample_id(3): {"action": "DEDUPLICATE", "reason": "invalid"}})
