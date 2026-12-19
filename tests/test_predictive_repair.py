"""Tests for the Predictive Safe-Repair Intelligence Engine and UI integration."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from dataguard.contracts.validators import validate_visible
from dataguard.evidence.build_evidence import compute_quality_evidence
from dataguard.repair.counterfactual_simulator import (
    simulate_counterfactual_scenarios,
    simulate_sample_counterfactuals,
)
from dataguard.repair.predictive_repair import (
    explain_sample_prediction,
    map_decisions_to_version_events,
    run_predictive_repair_engine,
    save_predictive_repair_artifacts,
)
from dataguard.repair.rare_pattern_analyzer import analyze_rare_patterns
from dataguard.repair.repair_certificate import (
    build_repair_certificates,
    certificates_to_csv,
    certificates_to_json,
)
from dataguard.repair.repair_decision_engine import evaluate_repair_decisions
from dataguard.repair.repair_risk_metrics import REPAIR_ACTIONS, compute_repair_risk_metrics
from dataguard.utils.config import ROOT, load_predictive_repair_config
from dataguard.utils.hashing import pixel_hash
from dataguard.versioning.store import commit_version, compare_versions, load_effective_state, rollback_version


def _synthetic_fixture():
    """Create a 30-sample truth-free fixture covering all 4 actions + rare pattern + uncertainty."""
    n = 30
    rng = np.random.default_rng(7)
    # 3 classes x 10 samples each
    labels = np.array([0] * 10 + [1] * 10 + [2] * 10, dtype=int)
    sample_ids = [f"cifar10_train_{i:08d}" for i in range(n)]
    hashes = [pixel_hash(np.full((8, 8, 3), i + 1, dtype=np.uint8)) for i in range(n)]
    # Make s1 an exact same-label duplicate of s0
    hashes[1] = hashes[0]
    # Make s11 a duplicate of s10 with conflicting label (s10=1, s11=2)
    hashes[11] = hashes[10]
    labels[11] = 2

    samples = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "source_index": list(range(n)),
            "observed_label": labels,
            "split": ["train"] * n,
            "relative_path_or_source_ref": [f"data/processed/{i}.png" for i in range(n)],
            "content_hash": hashes,
        }
    )

    # Embeddings: 3 tight class clusters, except s2 (rare pattern in class 0) and s15 (high-confidence flip to class 2)
    embeddings = np.zeros((n, 16), dtype=np.float32)
    for i in range(n):
        c = int(labels[i])
        base = np.zeros(16, dtype=np.float32)
        base[c * 4 : (c + 1) * 4] = 1.0
        embeddings[i] = base + rng.normal(0, 0.03, size=16).astype(np.float32)
    embeddings[1] = embeddings[0]
    # s2: distinct rare visual mode inside class 0 (different subspace, isolated from dense class-0 core)
    embeddings[2] = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    # s15 (labeled 1): sits cleanly inside class 2 manifold
    embeddings[15] = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1.0, 1.0, 1.0, 1.0, 0, 0, 0, 0], dtype=np.float32)

    # OOF probabilities
    probs = np.full((n, 10), 0.005, dtype=float)
    for i in range(n):
        c = int(labels[i])
        probs[i, c] = 0.955
    # s15 strongly predicted as class 2
    probs[15] = np.full(10, 0.005)
    probs[15, 2] = 0.955
    # s2 moderate/uncertain support for class 0 (not strongly flipped)
    probs[2] = np.full(10, 0.05)
    probs[2, 0] = 0.55
    # s20 high uncertainty / entropy
    probs[20] = np.full(10, 0.10)

    oof = pd.DataFrame({"sample_id": sample_ids, "fold_id": [i % 3 for i in range(n)], "observed_label": labels})
    for cls in range(10):
        oof[f"p_class_{cls}"] = probs[:, cls]

    # Build evidence table
    # Cluster IDs: s2 gets its own minority subcluster 9; class 0 mostly cluster 0
    cluster_ids = [int(lbl) for lbl in labels]
    cluster_ids[2] = 9

    # Nearest neighbors
    nn_ids = []
    nn_sims = []
    for i in range(n):
        if i == 15:
            # s15 neighbors are all class 2
            nns = [sample_ids[22], sample_ids[23], sample_ids[24]]
        elif i == 2:
            nns = [sample_ids[0], sample_ids[3], sample_ids[20]]
        else:
            same = [sample_ids[j] for j in range(n) if j != i and labels[j] == labels[i]][:3]
            nns = same
        nn_ids.append(nns)
        nn_sims.append([0.95, 0.90, 0.85])

    label_inc = np.array([1.0 - probs[i, labels[i]] for i in range(n)], dtype=float)
    label_flag = np.zeros(n, dtype=bool)
    label_flag[15] = True
    label_flag[20] = True
    top_prob_lbl = probs.argmax(axis=1)

    anom = np.full(n, 0.10, dtype=float)
    anom[2] = 0.92   # rare valid visual pattern -> high anomaly!
    anom[20] = 0.85  # uncertain outlier

    qual = np.full(n, 0.05, dtype=float)
    qual[25] = 0.96  # severe quality issue
    decode_fail = np.zeros(n, dtype=bool)
    decode_fail[26] = True  # decode failure -> QUARANTINE
    qual[26] = 1.0

    group_size = np.ones(n, dtype=int)
    group_size[0] = group_size[1] = 2
    group_size[10] = group_size[11] = 2
    rep_id = list(sample_ids)
    rep_id[1] = sample_ids[0]
    rep_id[11] = sample_ids[10]
    dup_conflict = np.zeros(n, dtype=bool)
    dup_conflict[10] = dup_conflict[11] = True

    codes = []
    for i in range(n):
        c_list = []
        if label_flag[i]:
            c_list.append("LABEL_MODEL_DISAGREEMENT")
        if group_size[i] > 1:
            c_list.append("EXACT_DUPLICATE")
        if dup_conflict[i]:
            c_list.append("LABEL_CONFLICT_IN_DUPLICATE_GROUP")
        if anom[i] >= 0.8:
            c_list.append("HIGH_ANOMALY")
        if qual[i] >= 0.8:
            c_list.append("LOW_IMAGE_QUALITY")
        if decode_fail[i]:
            c_list.append("DECODE_FAILURE")
        codes.append(c_list)

    evidence = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "observed_label": labels,
            "label_quality": 1.0 - label_inc,
            "label_inconsistency": label_inc,
            "label_issue_flag": label_flag,
            "top_probable_label": top_prob_lbl,
            "model_disagreement": top_prob_lbl != labels,
            "anomaly_severity": anom,
            "duplicate_evidence": (group_size > 1).astype(float),
            "group_size": group_size,
            "representative_id": rep_id,
            "duplicate_conflict": dup_conflict,
            "quality_severity": qual,
            "decode_failure": decode_fail,
            "cluster_id": cluster_ids,
            "nearest_neighbor_ids": nn_ids,
            "nearest_neighbor_similarities": nn_sims,
            "explanation_codes": codes,
            "signals_available": [["label", "anomaly", "duplicate", "quality"] for _ in range(n)],
        }
    )
    priority = 100.0 * (0.45 * label_inc + 0.25 * anom + 0.15 * evidence.duplicate_evidence + 0.15 * qual)
    scores = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "L": label_inc,
            "A": anom,
            "D": evidence.duplicate_evidence,
            "Q": qual,
            "priority_score": priority,
            "suggested_action": "REVIEW",
        }
    )
    return samples, evidence, scores, embeddings, oof


def test_rare_pattern_analyzer_protects_rare_modes_and_not_duplicates():
    samples, evidence, _, embeddings, oof = _synthetic_fixture()
    cfg = load_predictive_repair_config()
    rare = analyze_rare_patterns(samples, evidence, embeddings=embeddings, oof=oof, config=cfg).set_index("sample_id")

    # s2 is an isolated minority subcluster inside class 0 -> protected!
    s2 = "cifar10_train_00000002"
    assert rare.loc[s2, "rare_pattern_protected"]
    assert rare.loc[s2, "rare_pattern_score"] >= cfg["rare_pattern"]["rare_protection_threshold"]

    # s1 is an exact redundant duplicate of s0 -> NOT protected (identical copy stays)
    s1 = "cifar10_train_00000001"
    assert not rare.loc[s1, "rare_pattern_protected"]
    assert not rare.loc[s1, "is_unique_representative"]


def test_all_four_repair_actions_and_uncertainty_abstention():
    samples, evidence, scores, embeddings, oof = _synthetic_fixture()
    cfg = load_predictive_repair_config()
    # Allow auto exclusions even on 10-sample class for this unit test
    cfg["safeguards"]["max_class_loss_fraction"] = 0.25

    result = run_predictive_repair_engine(
        samples,
        evidence,
        scores,
        embeddings=embeddings,
        oof=oof,
        config=cfg,
        label_names={0: "Airplane", 1: "Automobile", 2: "Bird"},
    )
    dec = result.decisions.set_index("sample_id")

    # 1. REMOVE: exact redundant copy s1
    assert dec.loc["cifar10_train_00000001", "recommended_action"] == "REMOVE"
    assert dec.loc["cifar10_train_00000001", "auto_repaired"]

    # 2. RELABEL: high-confidence label flip s15 (1 -> 2)
    assert dec.loc["cifar10_train_00000015", "recommended_action"] == "RELABEL"
    assert int(dec.loc["cifar10_train_00000015", "suggested_label"]) == 2
    assert dec.loc["cifar10_train_00000015", "auto_repaired"]

    # 3. QUARANTINE: decode failure s26
    assert dec.loc["cifar10_train_00000026", "recommended_action"] == "QUARANTINE"
    assert dec.loc["cifar10_train_00000026", "auto_repaired"]

    # 4. KEEP + rare-pattern protection on s2 (rejected for removal)
    assert dec.loc["cifar10_train_00000002", "recommended_action"] == "KEEP"
    assert dec.loc["cifar10_train_00000002", "rare_pattern_protected"]
    assert dec.loc["cifar10_train_00000002", "rejected_for_removal"]

    # 5. Uncertainty-based abstention on s20 and duplicate conflict s10/s11
    assert dec.loc["cifar10_train_00000020", "abstained"]
    assert dec.loc["cifar10_train_00000020", "needs_human_review"]
    assert not dec.loc["cifar10_train_00000020", "auto_repaired"]
    assert dec.loc["cifar10_train_00000011", "abstained"]
    assert dec.loc["cifar10_train_00000011", "needs_human_review"]


def test_missing_signals_increase_uncertainty_and_abstain():
    samples, evidence, scores, _, _ = _synthetic_fixture()
    # Remove learned signals (embeddings=None, oof=None, NaN L and A)
    degraded_ev = evidence.copy()
    degraded_ev["label_inconsistency"] = np.nan
    degraded_ev["anomaly_severity"] = np.nan
    degraded_ev["top_probable_label"] = np.nan
    degraded_ev["label_issue_flag"] = False

    result = run_predictive_repair_engine(samples, degraded_ev, scores, embeddings=None, oof=None)
    dec = result.decisions.set_index("sample_id")
    # s15 had label_flag removed & signals NaN -> no auto-relabel without evidence
    assert dec.loc["cifar10_train_00000015", "recommended_action"] == "KEEP"
    assert not dec.loc["cifar10_train_00000015", "auto_repaired"]
    # s20 still suspicious due to priority_score -> must abstain rather than auto-repair
    assert dec.loc["cifar10_train_00000020", "abstained"]
    assert not dec.loc["cifar10_train_00000020", "auto_repaired"]


def test_counterfactual_simulator_marks_estimates_and_compares_all_actions():
    samples, evidence, scores, embeddings, oof = _synthetic_fixture()
    result = run_predictive_repair_engine(samples, evidence, scores, embeddings=embeddings, oof=oof)

    assert len(result.scenarios) == 5
    assert set(result.scenarios.scenario) == {
        "KEEP_ORIGINAL",
        "REMOVE_ALL_SUSPICIOUS",
        "RELABEL_ALL_SUSPICIOUS",
        "QUARANTINE_ALL_SUSPICIOUS",
        "PREDICTIVE_SAFE_REPAIR",
    }
    assert (result.scenarios.result_type == "SIMULATED_ESTIMATE").all()
    assert result.scenarios.is_predicted_estimate.all()

    # Single-sample counterfactuals cover all 4 actions
    sample_cf = simulate_sample_counterfactuals(
        "cifar10_train_00000002", samples, evidence, result.rare_patterns, result.risk_metrics
    )
    assert list(sample_cf.action) == list(REPAIR_ACTIONS)
    # REMOVE on rare-pattern protected s2 triggers safeguard_violation
    assert bool(sample_cf.set_index("action").loc["REMOVE", "safeguard_violation"])


def test_repair_certificates_json_csv_and_truth_isolation():
    samples, evidence, scores, embeddings, oof = _synthetic_fixture()
    result = run_predictive_repair_engine(
        samples,
        evidence,
        scores,
        embeddings=embeddings,
        oof=oof,
        label_names={0: "Airplane", 1: "Automobile", 2: "Bird"},
    )
    validate_visible(result.rare_patterns)
    validate_visible(result.risk_metrics)
    validate_visible(result.decisions)

    assert len(result.certificates) > 0
    cert = result.certificates[0]
    required_keys = {
        "certificate_id",
        "sample_id",
        "observed_class_label",
        "suggested_class_label",
        "detection_evidence",
        "candidate_actions",
        "predicted_benefit",
        "predicted_risk",
        "rare_pattern_preservation_score",
        "confidence_score",
        "uncertainty_score",
        "final_decision",
        "timestamp",
        "dataset_version",
        "restoration_info",
    }
    assert required_keys <= set(cert.keys())
    assert set(cert["candidate_actions"].keys()) == set(REPAIR_ACTIONS)

    parsed_json = json.loads(certificates_to_json(result.certificates))
    assert parsed_json["certificate_count"] == len(result.certificates)

    csv_text = certificates_to_csv(result.certificates)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == len(result.certificates)
    assert rows[0]["certificate_id"] == cert["certificate_id"]


def test_restoration_and_source_preservation_roundtrip(tmp_path):
    samples, evidence, scores, embeddings, oof = _synthetic_fixture()
    original_copy = samples.copy(deep=True)
    cfg = load_predictive_repair_config()
    cfg["safeguards"]["max_class_loss_fraction"] = 0.25

    result = run_predictive_repair_engine(samples, evidence, scores, embeddings=embeddings, oof=oof, config=cfg)
    events = map_decisions_to_version_events(samples, evidence, result.decisions, include_auto_decisions=True)
    assert any(ev["action"] == "RELABEL" for ev in events)
    assert any(ev["action"] == "DEDUPLICATE" for ev in events)
    assert any(ev["action"] == "QUARANTINE" for ev in events)

    store_root = tmp_path / "versions"
    commit_version(samples, store_root, "psr_v1", "observed_v0", events, max_exclusion_fraction=0.25)
    diff = compare_versions(samples, store_root, "observed_v0", "psr_v1")
    assert diff["total_changed_samples"] > 0
    assert diff["relabeled_count"] >= 1

    rollback_version(
        samples,
        store_root,
        "restored_v2",
        "psr_v1",
        "observed_v0",
        actor="Tester",
        reason="Verify lossless restoration",
    )
    orig_state = load_effective_state(samples, store_root, "observed_v0")
    restored_state = load_effective_state(samples, store_root, "restored_v2")
    pd.testing.assert_frame_equal(orig_state, restored_state)
    pd.testing.assert_frame_equal(samples, original_copy)

    # Saving artifacts does not touch source tables
    saved = save_predictive_repair_artifacts(result, tmp_path / "psr_artifacts")
    assert all(Path(p).is_file() for p in saved.values())


def test_corrupted_and_missing_image_handling(tmp_path, monkeypatch):
    monkeypatch.setattr("dataguard.utils.paths.ROOT", tmp_path)
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    valid_path = img_dir / "valid.png"
    Image.new("RGB", (16, 16), (40, 80, 120)).save(valid_path)
    corrupt_path = img_dir / "corrupt.png"
    corrupt_path.write_bytes(b"not_an_image")

    samples = pd.DataFrame(
        {
            "sample_id": ["s_valid", "s_corrupt", "s_missing"],
            "source_index": [0, 1, 2],
            "observed_label": [0, 1, 2],
            "split": ["train", "train", "train"],
            "relative_path_or_source_ref": ["imgs/valid.png", "imgs/corrupt.png", "imgs/missing.png"],
            "content_hash": ["h0", "h1", "h2"],
        }
    )
    quality = compute_quality_evidence(samples).set_index("sample_id")
    assert not bool(quality.loc["s_valid", "decode_failure"])
    assert bool(quality.loc["s_corrupt", "decode_failure"])
    assert bool(quality.loc["s_missing", "decode_failure"])

    evidence = samples[["sample_id", "observed_label"]].merge(quality.reset_index(), on="sample_id").assign(
        label_inconsistency=np.nan,
        anomaly_severity=np.nan,
        duplicate_evidence=0.0,
        group_size=1,
        representative_id=samples.sample_id,
        duplicate_conflict=False,
        label_issue_flag=False,
        top_probable_label=np.nan,
        nearest_neighbor_ids=[[] for _ in range(3)],
        nearest_neighbor_similarities=[[] for _ in range(3)],
        explanation_codes=[[], ["DECODE_FAILURE"], ["DECODE_FAILURE"]],
        signals_available=[["quality"] for _ in range(3)],
    )
    scores = pd.DataFrame({"sample_id": samples.sample_id, "priority_score": [5.0, 90.0, 90.0]})
    cfg = load_predictive_repair_config()
    cfg["safeguards"]["max_class_loss_fraction"] = 1.0
    cfg["safeguards"]["min_retained_per_class"] = 0

    result = run_predictive_repair_engine(samples, evidence, scores, embeddings=None, oof=None, config=cfg)
    dec = result.decisions.set_index("sample_id")
    assert dec.loc["s_corrupt", "recommended_action"] == "QUARANTINE"
    assert dec.loc["s_missing", "recommended_action"] == "QUARANTINE"
    assert dec.loc["s_valid", "recommended_action"] == "KEEP"
    # Original files untouched
    assert corrupt_path.read_bytes() == b"not_an_image"


def test_join_survives_row_shuffle():
    samples, evidence, scores, embeddings, oof = _synthetic_fixture()
    shuffled_ev = evidence.sample(frac=1, random_state=99).reset_index(drop=True)
    shuffled_sc = scores.sample(frac=1, random_state=77).reset_index(drop=True)

    res_a = run_predictive_repair_engine(samples, evidence, scores, embeddings=embeddings, oof=oof)
    res_b = run_predictive_repair_engine(samples, shuffled_ev, shuffled_sc, embeddings=embeddings, oof=oof)

    pd.testing.assert_frame_equal(
        res_a.decisions.sort_values("sample_id").reset_index(drop=True),
        res_b.decisions.sort_values("sample_id").reset_index(drop=True),
    )


def test_streamlit_predictive_safe_repair_ui_renders_and_handles_buttons():
    ui = AppTest.from_file(str(ROOT / "app/Home.py"), default_timeout=120).run()
    ui.session_state["workflow_dataset"] = "demo"
    ui.session_state["workflow_version_demo"] = "observed_v0"
    ui.switch_page("views/4_Clean_and_Review.py").run()
    next(r for r in ui.radio if r.label == "Choose a step").set_value("Predictive Safe-Repair Intelligence").run()
    assert not ui.exception

    labels = {b.label for b in ui.button}
    assert {"Approve Repair", "Reject Repair", "Send for Human Review", "Restore Original"} <= labels

    metric_labels = {m.label for m in ui.metric}
    assert {
        "Total suspicious images",
        "Recommended auto-repair",
        "Requires human review",
        "Protected (rare pattern)",
        "Rejected for removal",
    } <= metric_labels

    # Click Reject Repair, Send for Human Review, Restore Original, Approve Repair
    next(b for b in ui.button if b.label == "Reject Repair").click().run()
    assert not ui.exception
    assert len(ui.session_state["psr_overrides_demo_observed_v0"]) == 1

    next(b for b in ui.button if b.label == "Send for Human Review").click().run()
    assert not ui.exception
    assert next(iter(ui.session_state["psr_overrides_demo_observed_v0"].values()))["action"] == "QUARANTINE"

    next(b for b in ui.button if b.label == "Restore Original").click().run()
    assert not ui.exception
    assert next(iter(ui.session_state["psr_overrides_demo_observed_v0"].values()))["action"] == "RESTORE"

    next(b for b in ui.button if b.label == "Approve Repair").click().run()
    assert not ui.exception


def test_streamlit_history_comparison_and_research_tab():
    ui = AppTest.from_file(str(ROOT / "app/Home.py"), default_timeout=120).run()
    ui.session_state["workflow_dataset"] = "demo"
    ui.session_state["workflow_version_demo"] = "midsem_v1"
    ui.switch_page("views/7_History_and_Help.py").run()
    assert not ui.exception
    assert any("Before-and-after version comparison" in str(e.label) for e in ui.expander)
    assert any(cb.label == "Confirm creating a new restored dataset version" for cb in ui.checkbox)

    ui.switch_page("views/6_Research_and_Validation.py").run()
    assert not ui.exception
    assert any("Predictive Safe-Repair Intelligence Experiments" in str(s.value) for s in ui.subheader)


def test_streamlit_commit_compare_and_rollback_e2e(tmp_path, monkeypatch):
    """Verify full UI workflow: Predictive Safe-Repair commit -> version compare -> rollback."""
    import csv
    from dataguard.data import custom_audit
    from dataguard.data.import_custom import import_custom_dataset
    from dataguard.utils.config import load_config

    monkeypatch.syspath_prepend(str(ROOT / "app"))
    import components.product_app as product_app
    import components.predictive_repair_ui as psr_ui

    monkeypatch.setattr(custom_audit, "ROOT", tmp_path)
    monkeypatch.setattr("dataguard.utils.paths.ROOT", tmp_path)
    monkeypatch.setattr(product_app, "ROOT", tmp_path)
    monkeypatch.setattr(product_app, "IMPORTED", tmp_path / "data/imported")
    monkeypatch.setattr(product_app, "CUSTOM_AUDITS", tmp_path / "artifacts/endsem/custom")
    monkeypatch.setattr(product_app, "CUSTOM_VERSIONS", tmp_path / "artifacts/endsem/versions")
    monkeypatch.setattr(psr_ui, "ROOT", tmp_path)

    source = tmp_path / "src_imgs"
    source.mkdir()
    rows = []
    first_bytes = None
    for cls in range(3):
        for i in range(10):
            p = source / f"c{cls}_{i}.png"
            arr = np.random.default_rng(cls * 50 + i).integers(0, 256, (16, 16, 3), dtype=np.uint8)
            Image.fromarray(arr).save(p)
            if first_bytes is None:
                first_bytes = p.read_bytes()
            rows.append((p.name, f"cls_{cls}"))
    # Add one exact same-label copy (1/11 = 9.1% <= 10% class cap)
    dup = source / "c0_dup.png"
    dup.write_bytes(first_bytes)
    rows.append((dup.name, "cls_0"))

    csv_path = tmp_path / "labels.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["relative_path", "observed_label"])
        w.writerows(rows)

    imported = tmp_path / "data/imported"
    import_custom_dataset(source, csv_path, imported, "mini_ds")

    def fake_features(samples, stage, config, progress):
        vals = np.random.default_rng(11).normal(size=(len(samples), 8)).astype(np.float32)
        np.save(stage / "embeddings/embeddings.npy", vals)
        return vals

    monkeypatch.setattr(custom_audit, "_features", fake_features)
    custom_audit.audit_custom_dataset(imported / "mini_ds", tmp_path / "artifacts/endsem/custom", load_config())

    ui = AppTest.from_file(str(ROOT / "app/Home.py"), default_timeout=120).run()
    ui.session_state["workflow_dataset"] = "custom:mini_ds"
    ui.session_state["workflow_version_custom:mini_ds"] = "observed_v0"
    ui.switch_page("views/4_Clean_and_Review.py").run()
    next(r for r in ui.radio if r.label == "Choose a step").set_value("Predictive Safe-Repair Intelligence").run()
    assert not ui.exception

    # Confirm and commit Predictive Safe-Repair version
    next(cb for cb in ui.checkbox if "I confirm creating a new immutable dataset version" in cb.label).check().run()
    next(b for b in ui.button if b.label == "Commit Predictive Safe-Repair Version").click().run()
    assert not ui.exception
    new_vid = ui.session_state["workflow_version_custom:mini_ds"]
    assert new_vid.startswith("psr_")

    # Switch to History & Help -> inspect before/after comparison and rollback to observed_v0
    ui.switch_page("views/7_History_and_Help.py").run()
    assert not ui.exception
    assert any("Before-and-after version comparison" in str(e.label) for e in ui.expander)
    next(cb for cb in ui.checkbox if cb.label == "Confirm creating a new restored dataset version").check().run()
    next(b for b in ui.button if b.label == "Create Restored Version").click().run()
    assert not ui.exception
    restored_vid = ui.session_state["workflow_version_custom:mini_ds"]
    assert restored_vid.startswith("restored_selection_")

    # Verify restored state matches observed_v0 100%
    samples = pd.read_parquet(imported / "mini_ds/samples.parquet")
    v_root = tmp_path / "artifacts/endsem/versions/mini_ds"
    pd.testing.assert_frame_equal(
        load_effective_state(samples, v_root, "observed_v0"),
        load_effective_state(samples, v_root, restored_vid),
    )


def test_redesigned_ui_pages_and_results_rollback(tmp_path, monkeypatch):
    """Verify redesigned Home, Upload Dataset, Analyze Dataset, Review & Clean, and Results & Export rollback."""
    import csv
    from dataguard.data import custom_audit
    from dataguard.data.import_custom import import_custom_dataset
    from dataguard.utils.config import load_config

    monkeypatch.syspath_prepend(str(ROOT / "app"))
    import components.product_app as product_app
    import components.predictive_repair_ui as psr_ui

    monkeypatch.setattr(custom_audit, "ROOT", tmp_path)
    monkeypatch.setattr("dataguard.utils.paths.ROOT", tmp_path)
    monkeypatch.setattr(product_app, "ROOT", tmp_path)
    monkeypatch.setattr(product_app, "IMPORTED", tmp_path / "data/imported")
    monkeypatch.setattr(product_app, "CUSTOM_AUDITS", tmp_path / "artifacts/endsem/custom")
    monkeypatch.setattr(product_app, "CUSTOM_VERSIONS", tmp_path / "artifacts/endsem/versions")
    monkeypatch.setattr(psr_ui, "ROOT", tmp_path)

    source = tmp_path / "src_imgs"
    source.mkdir()
    rows = []
    first_bytes = None
    for cls in range(3):
        for i in range(10):
            p = source / f"c{cls}_{i}.png"
            arr = np.random.default_rng(cls * 70 + i).integers(0, 256, (16, 16, 3), dtype=np.uint8)
            Image.fromarray(arr).save(p)
            if first_bytes is None:
                first_bytes = p.read_bytes()
            rows.append((p.name, f"cls_{cls}"))
    dup = source / "c0_dup.png"
    dup.write_bytes(first_bytes)
    rows.append((dup.name, "cls_0"))

    csv_path = tmp_path / "labels.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["relative_path", "observed_label"])
        w.writerows(rows)

    imported = tmp_path / "data/imported"
    import_custom_dataset(source, csv_path, imported, "redesign_ds")

    def fake_features(samples, stage, config, progress):
        vals = np.random.default_rng(19).normal(size=(len(samples), 8)).astype(np.float32)
        np.save(stage / "embeddings/embeddings.npy", vals)
        return vals

    monkeypatch.setattr(custom_audit, "_features", fake_features)

    # 1. Home with active un-analyzed dataset
    ui = AppTest.from_file(str(ROOT / "app/Home.py"), default_timeout=120).run()
    ui.session_state["workflow_dataset"] = "custom:redesign_ds"
    ui.session_state["workflow_version_custom:redesign_ds"] = "observed_v0"
    ui.switch_page("views/1_Start.py").run()
    assert not ui.exception
    home_buttons = {b.label for b in ui.button}
    assert {"Start New Analysis", "Continue Previous Analysis", "Audit My Dataset"} <= home_buttons

    # 2. Analyze Dataset -> click "Start Dataset Analysis"
    ui.switch_page("views/3_Data_Check.py").run()
    assert not ui.exception
    assert any(b.label == "Start Dataset Analysis" for b in ui.button)
    next(b for b in ui.button if b.label == "Start Dataset Analysis").click().run()
    assert not ui.exception
    assert any(b.label == "Continue to Review & Clean" for b in ui.button)

    # 3. Review & Clean -> Predictive Safe-Repair Intelligence -> commit version
    ui.switch_page("views/4_Clean_and_Review.py").run()
    assert not ui.exception
    next(b for b in ui.button if b.label == "Open Smart Repair Assistant (Predictive Safe-Repair)").click().run()
    assert not ui.exception
    next(cb for cb in ui.checkbox if "I confirm creating a new immutable dataset version" in cb.label).check().run()
    next(b for b in ui.button if b.label == "Commit Predictive Safe-Repair Version").click().run()
    assert not ui.exception

    # 4. Results & Export -> verify certificates, dataset ZIP prep, and rollback right on Results page
    ui.switch_page("views/5_Downloads.py").run()
    assert not ui.exception
    dl_labels = {b.label for b in ui.download_button}
    assert {"Download Repair Evidence Certificate (JSON)", "Download Repair Evidence Certificate (CSV)"} <= dl_labels
    next(b for b in ui.button if b.label == "Prepare Clean Dataset Download").click().run()
    assert not ui.exception
    assert any(b.label == "Download Cleaned Dataset" for b in ui.download_button)

    next(cb for cb in ui.checkbox if cb.label == "Confirm restoring original selection and labels").check().run()
    next(b for b in ui.button if b.label == "Restore Original Version").click().run()
    assert not ui.exception
    restored_vid = ui.session_state["workflow_version_custom:redesign_ds"]
    assert restored_vid.startswith("restored_selection_")


def test_partial_oof_nan_embeddings_and_empty_samples():
    samples, evidence, scores, embeddings, oof = _synthetic_fixture()
    # Partial OOF: drop last 3 rows (e.g., unlabeled subset)
    partial_oof = oof.iloc[:-3].copy()
    nan_emb = embeddings.copy()
    nan_emb[0, 0] = np.nan
    res = run_predictive_repair_engine(samples, evidence, scores, embeddings=nan_emb, oof=partial_oof)
    assert len(res.decisions) == len(samples)
    assert np.isfinite(res.decisions.confidence_score).all()
    assert np.isfinite(res.scenarios.image_diversity_score).all()
    parsed = json.loads(certificates_to_json(res.certificates))
    assert parsed["certificate_count"] == len(res.certificates)

    # Empty samples should return typed empty outputs without crashing
    empty_res = run_predictive_repair_engine(
        samples.iloc[:0],
        evidence.iloc[:0],
        scores.iloc[:0],
        embeddings=None,
        oof=None,
    )
    assert len(empty_res.decisions) == 0
    assert len(empty_res.rare_patterns) == 0
    assert len(empty_res.risk_metrics) == 0


def test_duplicate_representative_quarantine_override_reconciled(tmp_path):
    samples, evidence, scores, embeddings, oof = _synthetic_fixture()
    cfg = load_predictive_repair_config()
    cfg["safeguards"]["max_class_loss_fraction"] = 0.25
    res = run_predictive_repair_engine(samples, evidence, scores, embeddings=embeddings, oof=oof, config=cfg)

    # s10 is representative_id of s10/s11/s12; s11/s12 have duplicate_conflict or s10 is rep.
    # Find any auto-DEDUPLICATE sibling and quarantine its representative via human override.
    rep_sid = str(evidence.loc[evidence.sample_id == "cifar10_train_00000010", "representative_id"].iloc[0])
    # Add an identical non-conflicting sibling to s0 so s0 is representative and sibling is auto-REMOVE
    s_dup = samples.iloc[[0]].copy()
    s_dup["sample_id"] = "cifar10_train_00000099"
    samples2 = pd.concat([samples, s_dup], ignore_index=True)
    ev_dup = evidence.iloc[[0]].copy()
    ev_dup["sample_id"] = "cifar10_train_00000099"
    ev_dup["group_size"] = 2
    ev_dup["duplicate_evidence"] = 1.0
    ev_dup["representative_id"] = "cifar10_train_00000000"
    evidence2 = evidence.copy()
    evidence2.loc[evidence2.sample_id == "cifar10_train_00000000", ["group_size", "duplicate_evidence"]] = [2, 1.0]
    evidence2 = pd.concat([evidence2, ev_dup], ignore_index=True)
    sc_dup = scores.iloc[[0]].copy()
    sc_dup["sample_id"] = "cifar10_train_00000099"
    scores2 = pd.concat([scores, sc_dup], ignore_index=True)

    res2 = run_predictive_repair_engine(samples2, evidence2, scores2, embeddings=None, oof=None, config=cfg)
    events = map_decisions_to_version_events(
        samples2,
        evidence2,
        res2.decisions,
        overrides={"cifar10_train_00000000": {"action": "QUARANTINE", "actor": "QA", "reason": "Manual quarantine of rep"}},
        include_auto_decisions=True,
    )
    saved = commit_version(samples2, tmp_path / "versions", "rep_quarantine_v1", "observed_v0", events, max_exclusion_fraction=0.25)
    assert saved["version_id"] == "rep_quarantine_v1"
    state = load_effective_state(samples2, tmp_path / "versions", "rep_quarantine_v1").set_index("sample_id")
    assert not bool(state.loc["cifar10_train_00000000", "selected"])
    assert any(bool(state.loc[sid, "selected"]) for sid in ("cifar10_train_00000001", "cifar10_train_00000099"))


