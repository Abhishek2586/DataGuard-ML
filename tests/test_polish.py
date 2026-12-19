"""Small checks for preflight, provenance and saved training-curve presentation."""
import json
import pandas as pd
import pytest
import torch
from app.components.training_curves import read_training_curves
from dataguard.utils.config import ROOT
from dataguard.utils.demo import check_saved_demo
from dataguard.utils.hashing import file_hash
from dataguard.utils.run_info import saved_run_details, run_summary
from dataguard.utils.seed import execution_metadata

RUN = ROOT / "artifacts/midsem/demo_run"


def test_preflight_detects_missing_images_and_changed_results(tmp_path):
    run = tmp_path / "artifacts/midsem/demo_run"
    relatives = ["manifests/samples.parquet", "evidence/evidence.parquet",
                 "scores/scores.parquet", "scores/audit_summary.json",
                 "versions/v1/dataset_version.json", "metrics/comparison.json"]
    for relative in relatives:
        path = run / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    pd.DataFrame({"relative_path_or_source_ref": ["data/processed/image.png"]}).to_parquet(run / relatives[0])
    image = tmp_path / "data/processed/image.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"fixture image reference")
    manifest = {"state": "complete", "run_id": "test", "artifact_hashes": {name: file_hash(run / name) for name in relatives}}
    (run / "run_manifest.json").write_text(json.dumps(manifest))
    assert check_saved_demo(tmp_path)["image_files"] == 1
    image.unlink()
    with pytest.raises(ValueError, match="image files are missing"):
        check_saved_demo(tmp_path)
    image.write_bytes(b"fixture image reference")
    (run / "scores/scores.parquet").write_text("changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        check_saved_demo(tmp_path)


def test_curve_parser_preserves_saved_values_and_rejects_invalid_epochs(tmp_path):
    results = [{"condition": "original", "seed": 42}]
    logs = tmp_path / "logs"
    logs.mkdir()
    source = pd.DataFrame({"epoch": [1, 2], "training_loss": [2.1, 1.9], "validation_accuracy": [.25, .3]})
    path = logs / "original_seed42_training_log.csv"
    source.to_csv(path, index=False)
    frame, missing = read_training_curves(tmp_path, results)
    assert not missing
    pd.testing.assert_frame_equal(frame[source.columns], source)
    source.epoch = [1, 1]
    source.to_csv(path, index=False)
    with pytest.raises(ValueError, match="epoch numbers"):
        read_training_curves(tmp_path, results)
    assert read_training_curves(tmp_path, [{"condition": "cleaned", "seed": 42}])[1] == ["logs/cleaned_seed42_training_log.csv"]


def test_recorded_provenance_and_runtime_summary_do_not_invent_history():
    manifest = json.loads((RUN / "run_manifest.json").read_text())
    details = saved_run_details(RUN, manifest)
    assert details["random_seed"] == manifest["config"]["seed"]
    assert details["git_commit"] == manifest["verified_git_commit"]
    assert details["last_execution"] is None
    assert details["split_fingerprints"]
    summary = run_summary(RUN, manifest, 1.25)
    assert "Base audit images: 5,000" in summary and "Observed occurrences: 5,250" in summary
    assert "this invocation" in summary
    before = torch.get_rng_state().clone()
    metadata = execution_metadata(42)
    assert torch.equal(before, torch.get_rng_state())
    assert metadata["device"] == "cpu"


def test_training_curves_render_all_saved_conditions():
    results = json.loads((RUN / "metrics/comparison.json").read_text())
    curves, missing = read_training_curves(RUN, results)
    assert not missing and len(curves) == 15
    for result in results:
        saved = pd.read_csv(RUN / f"logs/{result['condition']}_seed{result['seed']}_training_log.csv")
        actual = curves[curves.condition == result["condition"]][saved.columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, saved)
