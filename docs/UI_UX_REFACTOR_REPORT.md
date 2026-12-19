# DataGuard ML UI/UX Refactor Report

# Humanization and Product-Framing Pass

Completed on 28 September 2026. This pass changes the presentation of the existing dataset-auditing workflow. It does not add detection, training, label correction, upload, rollback or multi-user capabilities.

## Product framing

The application is branded **DataGuard ML**. The homepage explains the product before presenting the current dataset, findings, decisions, resulting version, model outcome and next steps.

Removed the actual prior UI phrases:

- “Image dataset auditing · Mid-Sem review”
- “Frozen Mid-Sem snapshot”
- “How this working Mid-Sem pipeline connects”
- “Working vertical slice … remain End-Sem work”

The sidebar now presents Current Dataset, Analysis Complete, Saved Analysis Run and Dataset Version 1. This describes the saved analysis, not completion of all planned product capabilities. No production-ready or enterprise-ready claim was added. Existing measured project documentation and historical screenshots were preserved.

## Terminology map

| Earlier / internal wording | Primary product wording | Technical depth retained |
|---|---|---|
| Observed label / observed_label | Current Label | Stored field name in raw evidence |
| Classifier / predicted label | Model Suggestion | Independent model probabilities |
| Label quality / self-confidence | Label Confidence, under Label Check | Cleanlab self-confidence |
| Label inconsistency | Label Disagreement | L component in the priority formula |
| Anomaly severity | Unusualness | PCA and Isolation Forest; original normalized value |
| Exact duplicate / duplicate evidence | Exact Copy / Duplicate Check | Hash grouping and representative ID |
| Quality severity | Image Quality | Laplacian variance, brightness and decode checks |
| Priority score | Review Priority | Unchanged weighted formula and missing-signal policy |
| Trust index | Dataset Health / Audit Index | 100 minus mean heuristic priority |
| OOF prediction | Independent Model Check | Grouped out-of-fold protocol |
| Embedding | Image Features | Frozen 512-D ResNet-18 representation |
| Cosine similarity | Visual Similarity | Cosine value × 100, explicitly not a probability |
| Cluster | Similar Image Group | MiniBatchKMeans context, not a semantic class |
| KEEP | Keep in Dataset | Backend action unchanged |
| REVIEW | Needs Review | Remains selected, with current label |
| DEDUPLICATE | Remove Redundant Copy | Matching-label retained copy required |
| QUARANTINE | Exclude From This Version | Selection exclusion without deleting source bytes |
| Class retention | Class Balance Protection | Existing exclusion cap and export validator |
| Manifest / artifact | Dataset Record / Saved Result | Original records, paths and hashes in Technical Details |
| Corruption | Controlled Test Issue | Synthetic benchmark protocol |

Class names are title-cased through a display-only map; numeric labels and the canonical class order are unchanged. Model conditions are shown as Original Data, Test-Issue Dataset and DataGuard Version. Technical condition names remain in saved results.

## Pages rewritten

| Navigation | Purpose and next action |
|---|---|
| Overview | Product introduction, five real KPIs, findings, actions, outcome and six-step “How DataGuard ML works” guide; links to the workflow |
| Dataset | Explain CIFAR-10, source images versus repeated entries, intentional test problems and separate validation/test data; continue to inspection |
| Inspect Samples | Current Label, Model Suggestion, Recommended Action, Review Priority and four understandable evidence checks; continue to review |
| Review & Clean | Explain actions, require a reason, compare exact copies, preview Class Balance Protection and save a new version |
| Model Results | Explain the three training conditions before accuracy; describe the lack of improvement and show category recognition rates |
| Versions & Details | Read saved selections, counts and decisions; explain available capabilities and current limitations |

The Dataset and Versions & Details pages are read-only views of existing files. Saved Version choices include live exported records, while Dataset Version 1 stays explicitly tied to the saved model comparison. No new version was exported during this refactor.

## Scientific language and safeguards

- Candidates and warnings are not called confirmed errors. The 1,461 label-review candidates are separate from the 1,497 backend REVIEW actions.
- The 500 exact-copy group members include representatives and copies; only 250 occurrences are excluded as redundant copies.
- Dataset Health and Review Priority are explicitly uncalibrated audit indicators, not correctness probabilities.
- Unusualness and Image Quality show the original normalized values multiplied by 100 for readability. These scales are not new algorithms or calibrated probabilities.
- Independent Model Check explains that neither the sample nor its exact copies trained the model producing its suggestion.
- The selected version did not improve accuracy in this run. The UI explains that suspicious labels and blur remain, without claiming these facts prove the cause of the accuracy difference.
- Existing review reasons, class safeguards, duplicate validity, immutable exports and run-specific session decisions remain in place. New selections do not acquire new model metrics automatically.
- Missing results, missing image previews, invalid version names, unsafe duplicate removal, class-balance violations and version-name conflicts use plain-English messages. Raw diagnostics remain expandable.

## Advanced technical details retained

Inspect Samples exposes ResNet-18, PCA, Isolation Forest, MiniBatchKMeans, StratifiedGroupKFold, StandardScaler, Logistic Regression, Cleanlab, L/A/D/Q, cosine similarity, OOF fold IDs and raw evidence only in calculation/raw-evidence expanders.

Dataset retains the synthetic corruption protocol and split definitions in Technical Details. Model Results retains the confusion matrix, exact accuracy/precision/recall/F1, SmallCNN training protocol and detector benchmark caveats in technical/method sections. Versions & Details retains manifests, run/config IDs, hashes, source paths and the saved validation report in its reproducibility expander.

## Visible-term audit

Programmatically searched Python string literals with:

```text
mid[ -]?sem | end[ -]?sem | whole-word MSE | faculty | reviewer | 32–40 | 32-40
```

All six rendered normal pages were also checked using browser-visible text with the technical sections closed. **Zero forbidden terms were found on normal product screens.** The product-language regression test separately checks rendered primary text across all six pages.

The only matching static UI-source literals are intentional:

| Remaining literal | Location / reason |
|---|---|
| artifacts/midsem/demo_run | Internal default data-source path; never displayed as primary branding |
| artifacts/midsem | Internal fallback path; retained to preserve integration |
| python scripts/run_midsem_all.py | Exact existing setup command, shown only in Technical Details when a saved analysis is missing |

Advanced saved records can still contain midsem_v1 and original internal paths. They remain inside reproducibility/raw-record sections because renaming them would misrepresent provenance. No academic term is required on the normal screens.

## Screenshots regenerated

Real browser captures, with technical sections closed:

1. [01_overview.png](../review_assets/final_ui/01_overview.png)
2. [02_dataset.png](../review_assets/final_ui/02_dataset.png)
3. [03_inspect_sample.png](../review_assets/final_ui/03_inspect_sample.png)
4. [04_review_clean.png](../review_assets/final_ui/04_review_clean.png)
5. [05_model_results.png](../review_assets/final_ui/05_model_results.png)
6. [06_versions_details.png](../review_assets/final_ui/06_versions_details.png)

These are viewport screenshots of the real local application. Existing review_assets/midsem files were not overwritten. Each page was inspected for a clear purpose, understandable numbers, an explanation of why they matter, a next action and accessible technical depth. Metric labels wrap rather than truncating.

## Tests and integrity verification

```bash
python -m pytest -q
```

**26 passed** in the prepared Python environment. UI assertions were adapted to the five homepage KPIs and six-page navigation. Added meaningful checks for academic wording on normal screens, empty filters, selected-image handoff, unchanged default selection and a fresh reason when switching samples.

The existing validate_artifacts function passed against temporary copies of the saved files. It checked visible contracts, probability validity, duplicate-family folds, validation isolation, selected/excluded reconciliation and prediction-derived metrics. Its generated report was written only to the temporary copy, preserving the saved artifact report.

SHA-256 checks found **no changes in 5,286 existing protected files** across src/, artifacts/, data/, configs/ and the prior review assets. New final_ui screenshots are presentation outputs, not measured artifacts.

| Scientific value | Preserved result |
|---|---|
| Source audit images | 5,000 |
| Analyzed training occurrences | 5,250 |
| Selected Dataset Version 1 | 5,000 |
| Backend KEEP / REVIEW / DEDUPLICATE | 3,503 / 1,497 / 250 |
| Dataset Health, original audit-index value | 70.11982102642742, displayed as 70.12 / 100 |
| Original / test-issue / selected accuracy | 40.95% / 39.79% / 38.30% |
| Scoring, evidence, truth isolation, OOF and checkpoints | Unchanged |

The application remains a functioning current product build with stated limitations. Removing academic branding does not claim final completion.

# Mid-Sem Polish Pass

This pass improves setup, pipeline transparency and presentation of the existing experiment. It adds no model, dataset, training experiment or repair workflow. The frozen measured run was read only throughout this pass.

## Launcher improvements

Prepared-machine launch remains `./Start-Demo.ps1`. It selects the existing project environment (or the prepared workspace environment), checks Python >= 3.11 and key imports, verifies all recorded artifact checksums and required local image files, and starts Streamlit on localhost. It installs nothing and regenerates nothing. `-CheckOnly` performs preflight without starting the app; `-NoBrowser` disables browser opening; `-Port` selects a port. Errors identify missing dependencies, missing assets, incomplete runs or checksum mismatches.

Fresh-machine setup remains `./Setup.ps1`, followed by `./Start-Demo.ps1`. Setup checks Python, creates or reuses `.venv`, installs requirements and the editable project, and checks imports. Missing saved assets produce an explanation rather than automatic regeneration. The script explains that the measured demo needs both `artifacts/midsem/demo_run` and `data/processed`, and that explicit full regeneration may download CIFAR-10 and pretrained ResNet weights. `Setup.ps1 -CheckOnly` checks an existing environment without installing packages. README launch instructions were updated accordingly.

## Logging, summary and provenance

The existing centralized logger and `seed_everything` behavior are preserved. Stage messages now label data, features, detection, scoring, version generation, training and evaluation. Epoch messages report the same measured values through the shared logger, with no per-sample logging.

The pipeline prints a compact summary from actual saved manifests and file presence: dataset sizes, generated outputs, run ID, artifact location and elapsed time for the current invocation, including cache checks. New runs record environment/device/seed/determinism metadata and available Git commit/tag/worktree status. Completed future invocations record elapsed time through stage completion and validation, before snapshot creation, plus split-manifest hashes. Console elapsed time includes snapshot handling. No full pipeline run was performed for this polish pass, and historical manifests were not backfilled.

Versions & Details includes an expandable **Reproducibility & Run Details** section with status, seed, selected dataset version, recorded device and UTC timestamps. Nested technical details show actual Python/PyTorch/platform, config fingerprint, recorded Git commit/tag, split fingerprint, validation status and checksum-record count. The UI explicitly distinguishes recorded validation from a new live verification. The CPU description for the historical run is grounded in its recorded CPU-only PyTorch build. Historical total and per-stage durations were not recorded reliably; timestamp gaps are not claimed as execution time. Reproducibility is described as configured under the recorded environment, without a guarantee across hardware or library versions.

## Training curves and saved images

Model Results now includes **Training Progress**, with validation accuracy and training loss for the three saved conditions. The parser reads these exact sources, selected using condition and seed in the saved comparison:

- `artifacts/midsem/demo_run/logs/original_seed42_training_log.csv`
- `artifacts/midsem/demo_run/logs/corrupted_seed42_training_log.csv`
- `artifacts/midsem/demo_run/logs/cleaned_seed42_training_log.csv`

There are 15 real epoch records: five epochs per condition, seed 42. The labels are Original Data, Test-Issue Dataset and DataGuard Version. Raw saved-log values are available in an expander. Missing or invalid logs show an explicit message; there is no fabricated fallback series. No train-accuracy series was added because it is not recorded. The charts state that this preliminary experiment does not establish statistical significance.

`scripts/export_training_curves.py` reads those logs without training and generates:

- [07_training_validation_accuracy.png](../review_assets/final_ui/07_training_validation_accuracy.png)
- [08_training_loss.png](../review_assets/final_ui/08_training_loss.png)

Both images are 3600 x 1800 pixels at 300 DPI, with consistent condition colors, integer epoch axes, raw points and straight connecting lines. Validation accuracy is displayed as a percentage; loss starts at zero. Both images were visually inspected. Existing review assets were preserved.

## Exact files changed or added in this pass

Paths below are relative to the DataGuard-ML repository root. Earlier UI refactor changes are not part of this inventory.

```text
Setup.ps1
Start-Demo.ps1
README.md
scripts/check_demo.py
scripts/export_training_curves.py
src/dataguard/utils/demo.py
src/dataguard/utils/logging.py
src/dataguard/utils/seed.py
src/dataguard/utils/run_info.py
src/dataguard/pipeline.py
src/dataguard/evaluation/train.py
app/components/dashboard.py
app/components/training_curves.py
tests/test_polish.py
docs/UI_UX_REFACTOR_REPORT.md
review_assets/final_ui/07_training_validation_accuracy.png
review_assets/final_ui/08_training_loss.png
```

A separate live-browser proof is saved outside the repository at `../polish_training_progress.png`; it shows the rendered validation curves. No prior UI screenshots were overwritten.

## Verification

From the repository root, the exact test command was:

```powershell
& '.\.venv\Scripts\python.exe' -m pytest -q
```

Result: **30 passed in 31.11 seconds**. Four focused tests cover missing/tampered demo assets, saved-curve parsing and invalid logs, metadata without RNG mutation or invented timing, and actual three-series UI chart rendering against saved CSV values. Existing tests were not weakened in this pass.

Both PowerShell launch scripts parsed successfully. `./Setup.ps1 -CheckOnly` and `./Start-Demo.ps1 -CheckOnly` passed in the prepared environment. `./Start-Demo.ps1 -NoBrowser -Port 8502` then started the live app successfully after verifying 49 checksums, 5,000 local image files and 5,250 training entries. Browser inspection confirmed the training curves, original headline accuracies, and expandable run provenance. Fresh-machine installation and automatic browser opening were not executed on a separate clean Windows machine; their script paths were inspected, while prepared-machine checks and launch were exercised.

Existing `validate_artifacts` passed on temporary copies, including visible contracts, OOF probabilities, duplicate folds, validation isolation, version reconciliation and recomputed prediction metrics. It wrote its report only to the temporary copy. SHA-256 comparison confirmed **all 5,250 pre-existing protected files unchanged** across artifacts, data, configs and prior review assets. Source instrumentation is excluded from that protected baseline because logging/provenance changes are explicitly requested.

| Scientific value | Unchanged result |
|---|---:|
| Base audit images | 5,000 |
| Observed training occurrences | 5,250 |
| Validation images | 1,000 |
| Official test images | 10,000 |
| KEEP / REVIEW / DEDUPLICATE | 3,503 / 1,497 / 250 |
| Selected Dataset Version 1 | 5,000 |
| Audit index | 70.11982102642742 |
| Original accuracy | 40.95% |
| Test-issue accuracy | 39.79% |
| DataGuard-selected accuracy | 38.30% |

Frozen evidence, detector metrics, score formula, OOF/Cleanlab/truth separation, dataset/version manifests, checkpoints, predictions and training outputs remain unchanged. No retraining was performed. Larger benchmark suites, additional models/datasets, relabel/defer/restore/rollback workflows, uploader, deployment and architecture changes remain outside this pass.
