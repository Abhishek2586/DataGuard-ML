# Test Report — DataGuard ML (Predictive Safe-Repair Upgrade)

## 1. Baseline Before Modification

Before making any code changes, the existing test suite and validators were executed against the baseline repository (`main` branch):
- **`pytest -q`:** **72 passed** in `114.46s` (`0:01:54`), 0 failed, 0 skipped.
- **`scripts/validate_endsem_final.py`:** `state = passed` (`49` frozen Mid-Sem hashes, `42,000` synthetic sample-ID joins, `18` paired SmallCNN checks, `5` CIFAR-10N variants).
- **`scripts/check_demo.py`:** Passed (`Python 3.11.9`, `49` checksums, `5,000` local images, `5,250` training entries).

---

## 2. Final Verification Results (After All Edits)

Executed after all source, UI, experiment, and test changes on branch `feature/predictive-safe-repair`:

### 2.1 Full Pytest Suite (`python -m pytest -v`)
- **Result:** **83 passed in `134.42s` (`0:02:14`)**, **0 failed**, **0 skipped**.
- **Test files covered:**
  - `tests/test_custom_full_audit.py` — 12 passed
  - `tests/test_endsem_foundations.py` — 5 passed
  - `tests/test_endsem_increment.py` — 6 passed
  - `tests/test_integrity.py` — 18 passed (includes `test_detector_modules_do_not_access_truth` and `test_forbidden_truth_columns` covering all new `repair/` modules)
  - `tests/test_measured_run.py` — 6 passed (all 49 frozen Mid-Sem checksums intact)
  - `tests/test_polish.py` — 4 passed
  - `tests/test_predictive_repair.py` — **11 passed** (new unit & UI integration suite)
  - `tests/test_product_ui.py` — 5 passed
  - `tests/test_smart_import.py` — 16 passed

### 2.2 New Predictive Safe-Repair Tests (`tests/test_predictive_repair.py`)

| Test Case | Coverage | Status |
|---|---|---|
| `test_rare_pattern_analyzer_protects_rare_modes_and_not_duplicates` | Intra-class isolation & minority sub-cluster protection vs redundant duplicate non-protection | PASSED |
| `test_all_four_repair_actions_and_uncertainty_abstention` | `KEEP`, `REMOVE`, `RELABEL`, `QUARANTINE`, rare-pattern guard, and abstention on high-entropy/duplicate-conflict samples | PASSED |
| `test_missing_signals_increase_uncertainty_and_abstain` | Abstention and original-sample preservation when `L`/`A`/embeddings are unavailable | PASSED |
| `test_counterfactual_simulator_marks_estimates_and_compares_all_actions` | Scenario-level & single-sample 4-action simulation with explicit `SIMULATED_ESTIMATE` tagging | PASSED |
| `test_repair_certificates_json_csv_and_truth_isolation` | Certificate schema, JSON/CSV serialization, and `validate_visible` truth-isolation checks | PASSED |
| `test_restoration_and_source_preservation_roundtrip` | `commit_version` -> `compare_versions` -> `rollback_version` to `observed_v0`, verifying source DataFrame unchanged | PASSED |
| `test_corrupted_and_missing_image_handling` | Unreadable/missing images (`decode_failure=True`) routed to `QUARANTINE` without modifying source bytes | PASSED |
| `test_join_survives_row_shuffle` | Strict `sample_id` joins remain invariant to shuffled evidence/score tables | PASSED |
| `test_streamlit_predictive_safe_repair_ui_renders_and_handles_buttons` | Streamlit `AppTest` rendering of 6 KPIs, counterfactuals, `Approve Repair`, `Reject Repair`, `Send for Human Review`, `Restore Original` | PASSED |
| `test_streamlit_history_comparison_and_research_tab` | Streamlit `AppTest` verification of `History & Help` version diffing, restore confirmation, and `Research & Validation` Predictive Safe-Repair tab | PASSED |
| `test_streamlit_commit_compare_and_rollback_e2e` | End-to-end UI flow: commit Predictive Safe-Repair version -> inspect diff -> rollback to `observed_v0` | PASSED |

### 2.3 Artifact, Package, and Launcher Validators
- **`scripts/validate_endsem_final.py`:** `state = passed` (`49` frozen Mid-Sem hashes, `42,000` synthetic entries, `18` paired runs, `5` CIFAR-10N variants).
- **`scripts/validate_portable_package.py`:** `state = passed` (`18` final models, `18` final predictions, `5` review budget models, `85,000` saved image references, `sha256_prefix_verified`).
- **`scripts/check_demo.py`:** Passed (`Python 3.11.9`, `49` checksums, `5,000` local images, `5,250` training entries).
- **`Start-DataGuard.ps1 -CheckOnly`:** Exited with code `0` (`[APP] Ready to launch. No saved results were regenerated.`).

---

## 3. Issues Encountered and Fixed During Development

1. **Duplicate-group representative relabel conflict (`mixed_issues_v1`):** Initially, `repair_decision_engine.py` could auto-relabel a duplicate group's representative while deduplicating its sibling, triggering `Unsafe deduplication` in `versioning/store.py` because siblings diverged in `effective_label`. Fixed by restricting auto-relabel and quality auto-quarantine to `group_size == 1`, keeping duplicate label disputes for human review.
2. **Abstained quarantine mapping:** `map_decisions_to_version_events()` initially excluded abstained `QUARANTINE` recommendations automatically, which could exceed the 10% per-class retention cap. Fixed so abstained `needs_human_review` entries map to `DEFER` (preserving originals until human confirmation).
3. **Calibration merge suffix:** `compute_calibration_metrics()` merged `observed_label` twice (`decisions` + `samples`), creating `observed_label_x`. Fixed by merging only `["sample_id", "content_hash"]` from `samples`.
4. **E2E UI test module-path monkeypatch:** `test_streamlit_commit_compare_and_rollback_e2e` initially imported `app.components.product_app` instead of `components.product_app` (as resolved by `app/Home.py`) and used 10% cap on an 11-vs-9 sample class. Fixed the `sys.path` import target and fixture size.

