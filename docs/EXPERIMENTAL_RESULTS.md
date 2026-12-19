# Experimental Results — Predictive Safe-Repair Intelligence Engine

## 1. Experiment Protocol and Scope

All experiments were executed reproducibly on the **42,000-entry CIFAR-10 Mixed-Issues Benchmark** (`artifacts/endsem/final/mixed_issues_v1/`):
- **Audit Pool:** 40,000 source CIFAR-10 training images with controlled mixed corruption (~10% label flips, ~5% image degradation) + 2,000 appended exact-byte duplicates = **42,000 observable entries**.
- **Isolated Evaluation Splits:** Separate 5,000-image clean validation set (`model_validation.parquet`) and untouched 10,000-image official CIFAR-10 test set (`test_split_hash`: `d71ef48b9dab0403e4c34efe193499ab9d2798db188e4619f78a973691e3d6d1`).
- **Truth Isolation:** Evaluator truth (`data/evaluator_only/endsem/mixed_issues_v1_truth.parquet`) is never accessed by `predictive_repair` or any detector module.
- **Downstream Model & Matched Budget:** `SmallCNN` (`160,202` parameters), `Adam` (`lr=0.001`), batch size `128`, **800 optimizer updates**, paired seeds `[42, 123, 777]` (`training_config_hash`: `d2e00c1f1e50aede6b52047d9fdb2c66b618850ab9896c48b834137c8f8dc627`).
- **Artifact Outputs:** `artifacts/predictive_repair/experiment_results.json`, `safety_metrics.csv`, `downstream_summary.csv`, `plots/`, `engine/`, and `downstream/`.

> [!IMPORTANT]
> **Result Classification:** Sections **2–5** report **real measured results** computed on actual checkpoints, predictions, and evaluator truth. Section **6** reports **simulated counterfactual estimates** computed *prior* to modifying data (never presented as measured CNN accuracy).

---

## 2. Measured Downstream Classifier Comparison (10,000 Official Test Images)

### 2.1 Mean ± Sample Standard Deviation Across Paired Seeds (`42`, `123`, `777`)

| Method / Condition | Training Entries | Test Accuracy (Mean ± SD) | Macro Precision (Mean ± SD) | Macro Recall (Mean ± SD) | Macro F1 (Mean ± SD) | Result Type |
|---|---:|---:|---:|---:|---:|---|
| **Original Corrupted (`observed`)** | 42,000 | 57.48% ± 0.82% | 58.80% ± 1.19% | 57.48% ± 0.82% | 56.67% ± 1.34% | **Measured (Real CNN)** |
| **Random Removal (`random_matched`)** | 40,000 | 57.71% ± 0.89% | 59.18% ± 0.39% | 57.71% ± 0.89% | 56.85% ± 0.86% | **Measured (Real CNN)** |
| **Existing DataGuard (`dataguard_automatic`)** | 40,000 | **59.32%** ± 1.88% | 59.50% ± 1.01% | **59.32%** ± 1.88% | **58.89%** ± 1.54% | **Measured (Real CNN)** |
| **Predictive Safe-Repair (`predictive_safe_repair`)** | 40,000 | 59.17% ± 1.27% | **59.64%** ± 0.56% | 59.17% ± 1.27% | 58.88% ± 0.89% | **Measured (Real CNN)** |
| **Oracle-Assisted (`oracle_assisted_reviewed`)** | 40,000 | **59.41%** ± 0.89% | 59.16% ± 0.53% | **59.41%** ± 0.89% | **58.97%** ± 0.62% | **Measured (Oracle Simulation)** |

### 2.2 Per-Seed Measured Breakdown

| Condition | Seed 42 Acc / F1 | Seed 123 Acc / F1 | Seed 777 Acc / F1 |
|---|---|---|---|
| `observed` | 57.96% / 58.03% | 57.95% / 56.60% | 56.53% / 55.37% |
| `random_matched` | 58.53% / 57.55% | 57.82% / 57.11% | 56.77% / 55.88% |
| `dataguard_automatic` | 57.19% / 57.13% | 60.76% / 59.97% | 60.01% / 59.58% |
| `predictive_safe_repair` | 57.76% / 57.88% | 60.24% / 59.59% | 59.51% / 59.16% |
| `oracle_assisted_reviewed` | 58.50% / 58.47% | 59.46% / 58.78% | 60.27% / 59.67% |

**Observations:**
- `predictive_safe_repair` achieves **+1.69 percentage points** higher mean accuracy and **+2.21 percentage points** higher mean macro F1 than `observed`, and **+1.46 percentage points** higher accuracy than `random_matched`.
- `predictive_safe_repair` achieves the highest mean **macro precision (59.64% ± 0.56%)** and substantially lower cross-seed variance (`SD = 1.27%` accuracy, `0.89%` F1) compared to `dataguard_automatic` (`SD = 1.88%` accuracy, `1.54%` F1).
- However, the mean accuracy difference between `predictive_safe_repair` (`59.17%`), `dataguard_automatic` (`59.32%`), and `oracle_assisted_reviewed` (`59.41%`) lies well within cross-seed variation (`0.89%–1.88%` SD). Three seeds on a single architecture do **not** establish statistical significance.

---

## 3. Measured Safety, Rare-Pattern Retention, and Workload Metrics (42,000 Entries)

The engine flagged **12,168** suspicious images out of 42,000 (`total_suspicious_images`), issued **3,578** high-confidence automatic repairs (`2,000` `REMOVE` exact duplicates + `1,578` `RELABEL` corrections), protected **373** rare-pattern samples, rejected **8,590** risky removals, and routed **8,590** uncertain/conflicting samples to human review (`DEFER` / `KEEP` / `QUARANTINE`).

| Policy | Retained | Excluded | Auto Relabels | Total Auto Repairs | Safe Auto Repair Rate | Harmful Repair Rate | Rare-Pattern Retention | Clean Label Rate in Retained Pool | Human Review Workload |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `original_corrupted` | 42,000 | 0 | 0 | 0 | 100.00% (N/A) | 0.00% | 100.00% | 89.96% | 0 (0.00%) |
| `existing_dataguard` | 40,000 | 2,000 | 0 | 2,000 | 100.00% | 0.00% | 100.00% | 90.00% | 7,041 (16.76%) |
| `random_removal` | 40,000 | 2,000 | 0 | 2,000 | 19.60% | **80.40%** | 95.44% | 89.95% | 0 (0.00%) |
| `predictive_safe_repair` | 40,000 | 2,000 | **1,578** | **3,578** | **96.56%** (3,455 / 3,578) | **3.44%** (123 / 3,578) | **100.00%** | **93.35%** | 8,590 (20.45%) |
| `oracle_assisted_top100` | 40,000 | 2,000 | 73 | 2,073 | 100.00% | 0.00% | 100.00% | 90.18% | 100 (0.24%) |

**Key Takeaways:**
- **Random removal** inflicts an **80.40% harmful repair rate** (`1,608` clean images removed) and drops rare-pattern retention to **95.44%**.
- **Predictive Safe-Repair** resolves **1,578** high-confidence label errors automatically (`3,455` safe repairs out of `3,578` = **96.56% safe repair rate**, **3.44% harmful repair rate**), boosting the retained pool's clean-label rate from **90.00% to 93.35%** while maintaining **100.00% rare-pattern retention** across all 373 rare-pattern-protected images.

---

## 4. Measured Decision Confidence Calibration

Evaluated on all `12,168` suspicious samples against evaluator truth:
- **Overall Decision Accuracy (Suspicious Set):** `82.45%`
- **Expected Calibration Error (ECE, 5 bins):** `0.1600`
- **Brier Score:** `0.1894`

| Confidence Bin | Sample Count | Mean Predicted Confidence | Empirical Decision Accuracy |
|---|---:|---:|---:|
| `[0.0, 0.2]` | 11 | 0.1621 | 100.00% |
| `[0.2, 0.4]` | 1,760 | 0.3525 | 90.57% |
| `[0.4, 0.6]` | 3,339 | 0.4929 | 71.28% |
| `[0.6, 0.8]` | 2,394 | 0.6936 | 65.96% |
| `[0.8, 1.0]` | 4,664 | **0.9263** | **95.80%** |

Notice that in the auto-repair eligibility region (`[0.8, 1.0]`), empirical accuracy (`95.80%`) meets and exceeds predicted confidence (`92.63%`), whereas lower bins (`[0.2, 0.6]`) are conservative (under-confident) because abstained `KEEP` decisions on valid noisy/anomalous images frequently turn out to be correct. Post-hoc temperature scaling or Platt calibration on a held-out detector-development split could further reduce ECE.

---

## 5. Measured Dataset Restoration Correctness

Round-trip verification (`artifacts/predictive_repair/restoration_test/`):
- Committed `psr_verify_v1` with `12,168` review/repair events from `observed_v0`.
- Verified `compare_versions("observed_v0", "psr_verify_v1")` reported `12,168` sample diffs.
- Rolled back via `rollback_version(..., restore_id="observed_v0")` to `psr_restored_v2`.
- **Result:** `status = PASSED`, `exact_state_restored = True` (`selected` and `effective_label` match `observed_v0` for all 42,000 samples; source images and `samples.parquet` unchanged).

---

## 6. Simulated Pre-Repair Counterfactual Forecast (Not Measured CNN Performance)

Before modifying any data, `counterfactual_simulator.py` produced these **simulated pre-repair estimates** (`result_type = SIMULATED_ESTIMATE`):

| Simulated Scenario | Retained | Removed | Quarantined | Relabeled | Diversity Score | Rare-Pattern Retention | Safeguard Violations | Est. Acc Delta (Simulated) | Est. F1 Delta (Simulated) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `KEEP_ORIGINAL` | 42,000 | 0 | 0 | 0 | 1.000 | 100.0% | 0 | +0.00% | +0.00% |
| `REMOVE_ALL_SUSPICIOUS` | 29,832 | 12,168 | 0 | 0 | 0.929 | 84.1% | 10 | -0.49% | -1.39% |
| `RELABEL_ALL_SUSPICIOUS` | 42,000 | 0 | 0 | 8,797 | 0.973 | 100.0% | 0 | -0.34% | -0.38% |
| `QUARANTINE_ALL_SUSPICIOUS` | 29,832 | 0 | 12,168 | 0 | 0.929 | 84.1% | 10 | -0.49% | -1.39% |
| `PREDICTIVE_SAFE_REPAIR` | 37,203 | 2,000 | 2,797 | 1,578 | **0.987** | **100.0%** | 8 | **+0.64%** | **+0.72%** |

*(Note: `PREDICTIVE_SAFE_REPAIR` simulation includes both auto-repairs and recommended `QUARANTINE` isolations, whereas the committed automatic downstream version `psr_auto_v1` defers abstained `QUARANTINE` cases to human review, retaining 40,000 samples.)*

---

## 7. Saved Figures & Logs

- `artifacts/predictive_repair/plots/downstream_accuracy_f1.png`
- `artifacts/predictive_repair/plots/safety_and_rare_retention.png`
- `artifacts/predictive_repair/plots/confidence_calibration.png`
- `artifacts/predictive_repair/downstream/logs/predictive_safe_repair_seed{42,123,777}_training_log.csv`
- `artifacts/predictive_repair/downstream/plots/predictive_safe_repair_seed{42,123,777}_confusion_matrix.png`

---

## 8. Honest Limitations and Unmeasured Scope

1. **No statistical significance claim:** Three paired seeds on one 32×32 dataset (`CIFAR-10`) and one compact model (`SmallCNN`, 800 optimizer updates) cannot establish statistical significance or cross-domain generalization.
2. **Non-zero harmful auto-relabels:** `123` out of `1,578` auto-relabels (`3.44%` of total auto-repairs) did not match reference truth, illustrating why strict thresholds, certificates, and lossless rollback remain essential.
3. **Simulated vs. actual performance:** The counterfactual simulator's predicted accuracy/F1 deltas (`+0.64%` / `+0.72%`) are heuristic forecasts; real measured SmallCNN delta was `+1.69%` / `+2.21%` vs. `observed` and `-0.15%` / `-0.01%` vs. `dataguard_automatic`.
4. **Unmeasured items:** Human-in-the-loop resolution of the `8,590` abstained samples, downstream training on datasets other than CIFAR-10, and deeper backbone architectures (e.g., ResNet-18 fine-tuning) have not yet been measured.

