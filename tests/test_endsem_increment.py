"""Scientific and UI contracts for the second End-Sem increment."""

import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

from dataguard.data.cifar10n import VARIANTS, build_cifar10n_tables, load_human_labels
from dataguard.evaluation.ablations import ablation_rankings, evaluator_topk_selection
from dataguard.evaluation.baselines import matched_baselines, evaluator_reference_condition
from dataguard.evaluation.final_train import TrainingBudget, aggregate_seed_metrics
from dataguard.utils.config import ROOT
from dataguard.versioning.export import export_selected_zip
from dataguard.versioning.store import commit_version, load_effective_state, rollback_version


def test_cifar10n_alignment_mapping_and_truth_isolation(tmp_path):
    clean = np.tile(np.arange(10), 5_000).astype(np.int64)
    arrays = {"clean_label": clean.copy()}
    for index, name in enumerate(VARIANTS.values()):
        arrays[name] = np.roll(clean, index + 1)
    source = tmp_path / "human.pt"
    torch.save(arrays, source)
    loaded = load_human_labels(source, clean)
    pixels = np.broadcast_to(np.zeros((1, 32, 32, 3), dtype=np.uint8), (50_000, 32, 32, 3))
    visible, truth = build_cifar10n_tables(pixels, clean, loaded, [20, 7, 500],
                                           "aggregate", "data/processed/test")
    assert visible.source_index.tolist() == [20, 7, 500]
    assert visible.sample_id.tolist() == ["cifar10_train_00000020", "cifar10_train_00000007", "cifar10_train_00000500"]
    assert visible.observed_label.tolist() == [loaded["aggre_label"][i] for i in [20, 7, 500]]
    assert "reference_label" not in visible and "is_label_issue" not in visible
    assert set(truth.columns) == {"sample_id", "source_index", "reference_label", "is_label_issue"}
    with pytest.raises(ValueError, match="align"):
        load_human_labels(source, np.roll(clean, 1))
    with pytest.raises(ValueError, match="duplicate"):
        build_cifar10n_tables(pixels, clean, loaded, [7, 7], "aggregate", "x")


def _baseline_fixture():
    samples = pd.DataFrame({"sample_id": [f"s{i}" for i in range(20)],
                            "observed_label": [i // 10 for i in range(20)]})
    probs = np.full((20, 10), .01)
    probs[:10, 0] = .91
    probs[10:, 1] = .91
    oof = samples.copy()
    for cls in range(10):
        oof[f"p_class_{cls}"] = probs[:, cls]
    automatic = pd.DataFrame({"sample_id": samples.sample_id,
                              "effective_label": samples.observed_label,
                              "selected": [i not in {0, 1, 10, 11} for i in range(20)]})
    return samples, oof, automatic


def test_baselines_match_removal_counts_without_truth():
    samples, oof, automatic = _baseline_fixture()
    states = matched_baselines(samples, oof, automatic, seed=9, reviewed_state=automatic)
    assert set(states) == {"observed", "random_matched", "cleanlab_only",
                           "dataguard_automatic", "dataguard_reviewed"}
    for name in ("random_matched", "cleanlab_only", "dataguard_automatic"):
        assert states[name].selected.sum() == 16
        assert states[name].join(samples.observed_label).groupby("observed_label").selected.sum().tolist() == [8, 8]
    again = matched_baselines(samples, oof, automatic, seed=9)
    pd.testing.assert_frame_equal(states["random_matched"], again["random_matched"])
    truth = samples[["sample_id"]].assign(reference_label=samples.observed_label)
    reference = evaluator_reference_condition(samples, truth)
    assert reference.selected.all()
    with pytest.raises(ValueError, match="membership"):
        evaluator_reference_condition(samples, truth.iloc[:-1])


def test_fixed_update_budget_and_paired_aggregation():
    with pytest.raises(ValueError):
        TrainingBudget(optimizer_updates=0)
    records = []
    for condition, accuracy in (("observed", [.2, .3, .4]), ("cleanlab", [.3, .4, .5])):
        for seed, value in zip((11, 22, 33), accuracy):
            records.append({"condition": condition, "seed": seed, "accuracy": value,
                            "macro_precision": value, "macro_recall": value, "macro_f1": value})
    aggregate = aggregate_seed_metrics(records)
    assert aggregate[0]["n_seeds"] == 3
    assert aggregate[0]["std_accuracy"] == pytest.approx(.1)
    with pytest.raises(ValueError, match="paired"):
        aggregate_seed_metrics(records[:-1])


def test_ablation_rankings_and_evaluator_only_class_guard():
    samples, _, _ = _baseline_fixture()
    scores = pd.DataFrame({"sample_id": samples.sample_id, "L": np.linspace(1, 0, 20),
                           "A": np.linspace(0, 1, 20), "D": np.zeros(20), "Q": np.zeros(20)})
    rankings = ablation_rankings(scores, {"L": .45, "A": .25, "D": .15, "Q": .15})
    assert set(rankings) == {"label_only", "duplicate_only", "anomaly_only", "quality_only", "full"}
    assert rankings["label_only"].iloc[0].sample_id == "s0"
    with_guard = evaluator_topk_selection(samples, rankings["label_only"], 2, max_exclusion_fraction=.1)
    without_guard = evaluator_topk_selection(samples, rankings["label_only"], 2, max_exclusion_fraction=None)
    assert with_guard.selected.sum() == without_guard.selected.sum() == 18
    assert with_guard.loc[:9, "selected"].sum() == 9
    assert without_guard.loc[:9, "selected"].sum() == 8


def test_version_lineage_events_restore_and_export(tmp_path):
    image_root = tmp_path / "images_root"
    image_root.mkdir()
    image = Image.new("RGB", (3, 3), (1, 2, 3))
    image.save(image_root / "a.png")
    samples = pd.DataFrame({"sample_id": ["a", "b", "c", "d"],
                            "observed_label": [0, 0, 1, 1],
                            "content_hash": ["same", "same", "x", "y"],
                            "relative_path_or_source_ref": ["a.png"] * 4})
    first = commit_version(samples, tmp_path, "v1", "observed_v0",
                           [{"sample_id": "b", "action": "DEDUPLICATE", "actor": "A", "reason": "exact"}],
                           max_exclusion_fraction=.5)
    second = rollback_version(samples, tmp_path, "v2", "v1", "observed_v0",
                              actor="A", reason="restore")
    assert first["parent_id"] == "observed_v0" and second["parent_id"] == "v1"
    assert second["rollback_of"] == "observed_v0"
    events = [json.loads(line) for line in (tmp_path / "endsem_versions/v2/review_events.jsonl").read_text().splitlines()]
    assert events[0]["action"] == "ROLLBACK" and events[0]["old_selected"] is False
    state = load_effective_state(samples, tmp_path, "v1")
    data = export_selected_zip(samples, state, image_root, "v1")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert len([name for name in archive.namelist() if name.startswith("images/")]) == 3
        assert len(archive.read("labels.csv").decode().splitlines()) == 4


def test_workspace_ui_renders_budget_and_import_controls(monkeypatch, tmp_path):
    monkeypatch.setattr("dataguard.review.drafts.ROOT", tmp_path)
    app = AppTest.from_file(str(ROOT / "app/Home.py"), default_timeout=60).run()
    app.switch_page("views/2_My_Dataset.py").run()
    assert any("Dataset ZIP" == item.label for item in app.get("file_uploader"))
    app.session_state["workflow_dataset"] = "demo"
    app.session_state["workflow_version_demo"] = "midsem_v1"
    app.switch_page("views/4_Clean_and_Review.py").run()
    next(item for item in app.radio if item.label == "Choose a step").set_value("Optional review").run()
    assert not app.exception
    assert any(item.label == "Reviewer name" for item in app.text_input)
    next(item for item in app.button if item.label == "Save Decision").click().run()
    assert not app.exception
    assert any(item.label == "Create Reviewed Version" for item in app.button)
