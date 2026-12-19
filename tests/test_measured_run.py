"""Acceptance checks on the measured run; skipped before first generation."""
import json
import pandas as pd
import numpy as np
import pytest
from dataguard.utils.config import ROOT
from dataguard.utils.hashing import file_hash
from dataguard.evaluation.metrics import classification_metrics

RUN = ROOT / "artifacts/midsem/demo_run"
pytestmark = pytest.mark.skipif(not (RUN / "metrics/comparison.json").exists(), reason="Generate the full measured mid-sem run first")

def test_full_subset_and_complete_frozen_manifest():
    manifest = json.loads((RUN / "run_manifest.json").read_text())
    assert manifest["state"] == "complete"
    subset = pd.read_parquet(RUN / "manifests/subset_manifest.parquet")
    samples = pd.read_parquet(RUN / "manifests/samples.parquet")
    assert len(subset) == 5000
    assert len(samples) == 5250
    assert samples.sample_id.nunique() == 5250

def test_frozen_artifact_checksums():
    manifest = json.loads((RUN / "run_manifest.json").read_text())
    for relative, expected in manifest["artifact_hashes"].items():
        assert file_hash(RUN / relative) == expected, relative

def test_matched_recipes_and_recomputed_metrics():
    comparison = json.loads((RUN / "metrics/comparison.json").read_text())
    assert {item["condition"] for item in comparison} == {"original", "corrupted", "cleaned"}
    for key in ["model_id", "config_hash", "split_hash", "validation_size", "evaluation_size"]:
        assert len({item[key] for item in comparison}) == 1
    for item in comparison:
        prediction = pd.read_parquet(RUN / f"predictions/{item['condition']}_seed{item['seed']}.parquet")
        result = classification_metrics(prediction.evaluation_label, prediction.predicted_label)
        assert result["accuracy"] == item["accuracy"]
        assert result["macro_f1"] == item["macro_f1"]

def test_stored_priority_recomputes():
    scores = pd.read_parquet(RUN / "scores/scores.parquet")
    assert np.allclose(scores.priority_score, 100 * (.45*scores.L + .25*scores.A + .15*scores.D + .15*scores.Q))

def test_frozen_metrics_stay_archived_and_product_pages_load():
    from streamlit.testing.v1 import AppTest
    summary = json.loads((RUN / "scores/audit_summary.json").read_text())
    home = AppTest.from_file(str(ROOT / "app/Home.py"), default_timeout=60).run()
    assert not home.exception
    version = json.loads((RUN / "versions/v1/dataset_version.json").read_text())
    assert summary["observed_occurrences"] == 5250
    assert len(version["selected_sample_ids"]) == 5000
    assert any(button.label == "Audit My Dataset" for button in home.button)
    assert "38.30%" not in " ".join(str(x.value) for x in home.main.get("markdown"))
    archive = home.switch_page("views/6_Research_and_Validation.py").run()
    assert any("Earlier Mid-Sem experiment" in str(x.value) for x in archive.main.get("subheader"))
    for page in (ROOT / "app/views").glob("*.py"):
        app = AppTest.from_file(str(ROOT / "app/Home.py"), default_timeout=60).run()
        app.switch_page(f"views/{page.name}").run()
        assert not app.exception, page.name

def test_product_review_decision_is_drafted_before_commit(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr("dataguard.review.drafts.ROOT", tmp_path)
    app = AppTest.from_file(str(ROOT / "app/Home.py"), default_timeout=60).run()
    app.session_state["workflow_dataset"] = "demo"
    app.session_state["workflow_version_demo"] = "midsem_v1"
    app.switch_page("views/4_Clean_and_Review.py").run()
    next(x for x in app.radio if x.label == "Choose a step").set_value("Optional review").run()
    next(x for x in app.button if x.label == "Save Decision").click().run()
    assert not app.exception
    assert len(app.session_state["product_decisions_demo_midsem_v1"]) == 1
