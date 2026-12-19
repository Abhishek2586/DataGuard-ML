# DataGuard ML End-Sem measured results

This guide describes the saved **final mixed-issue CIFAR-10 benchmark** (`artifacts/endsem/final/mixed_issues_v1/`) and its separate official CIFAR-10N human-label evaluation. Generated Parquet files, checkpoints and evaluator truth are local ignored artifacts; the source repository contains the exact runners and configuration needed to reproduce them. The frozen Mid-Sem run and its negative cleaned-model result were not modified.

## Protocol and data boundaries

The deterministic seed-2026 split allocates 40,000 official CIFAR-10 training images to the audit, 5,000 to detector development and 5,000 to model validation. The untouched official 10,000-image test set is used only for final CNN scoring. Controlled corruption changes approximately 10% of source labels, degrades 5% of source images and appends 5% exact copies, producing **42,000 observable training entries**. The evaluator-only truth is outside the detector run. Detector input, OOF predictions, scores and product UI do not include reference-label or injected-issue columns.

The fixed detector uses frozen ImageNet ResNet-18 embeddings, exact decoded-pixel hashes, cosine neighbors, Isolation Forest/PCA anomaly evidence, clustering, grouped out-of-fold label probabilities, Cleanlab label flags and image-quality heuristics. It joined and scored all 42,000 IDs. The automatic version excluded **2,000 exact redundant occurrences** and retained **40,000** entries; it did not automatically relabel suspicious images.

## Synthetic detector measurements

| Injected issue | Known affected occurrences | Flagged occurrences | Precision | Recall | F1 | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Label flip | 4,217 | 6,376 | 0.583 | 0.881 | 0.702 | 0.907 |
| Appended exact duplicate | 2,000 | 4,000 | 0.500 | 1.000 | 0.667 | 0.500 |
| Degradation | 2,094 | 769 | 0.997 | 0.366 | 0.536 | 0.986 |

The duplicate detector flags both members of each exact-content pair, while injection truth marks the appended copy only. Its 0.500 occurrence precision is therefore a target-definition mismatch, not 2,000 missed exact pairs. The quality cutoff is fixed at severity 0.8 and yields high precision but low recall. These are controlled-injection measurements, not calibrated probabilities of correctness.

## Paired downstream comparison

All six conditions used `configs/endsem_final.yaml`: SmallCNN, the same CIFAR-10 normalization, Adam at 0.001, batch size 128, **800 optimizer updates per run**, and paired seeds 42, 123 and 777. Validation used the same separate 5,000 images; test predictions cover the same official 10,000 images. The saved fairness report verifies all 18 condition/seed runs, prediction-derived metrics, model/preprocessing identity, training-config hash, test-membership hash and matching per-observed-class exclusion counts for random, Cleanlab-only and automatic selections.

| Condition | Training entries | Accuracy mean ± sample SD | Macro F1 mean ± sample SD |
| --- | ---: | ---: | ---: |
| Clean reference | 40,000 | 59.30% ± 0.73% | 59.18% ± 0.38% |
| Observed data | 42,000 | 57.48% ± 0.82% | 56.67% ± 1.34% |
| Class-matched random removal | 40,000 | 57.71% ± 0.89% | 56.85% ± 0.86% |
| Cleanlab-only removal | 40,000 | 58.27% ± 0.30% | 57.34% ± 0.52% |
| DataGuard automatic | 40,000 | 59.32% ± 1.88% | 58.89% ± 1.54% |
| Oracle-assisted simulation | 40,000 | 59.41% ± 0.89% | 58.97% ± 0.62% |

Automatic DataGuard is **+1.84 percentage points** in mean accuracy versus observed data in this protocol. The oracle-assisted simulation is **+1.93 points** versus observed and only **+0.09 points** versus automatic. These descriptive differences do not establish statistical significance, causality, or performance on other datasets. The earlier frozen Mid-Sem experiment remained negative; it used a smaller audit and different training budget, so the two deltas should not be treated as a controlled before/after comparison.

The random baseline selects the same number of exclusions per observed class as DataGuard automatic. The Cleanlab-only baseline removes the lowest out-of-fold self-confidence examples per observed class. Both consume only observable samples and OOF probabilities. The clean-reference condition uses original CIFAR training labels by design. The oracle-assisted condition derives 73 relabels from isolated evaluator truth; it is **not human review**. Its version also records 25 deferred decisions. Two members of the top-100 queue were already excluded by the automatic parent, leaving 98 event decisions. The event log and immutable overlay make this research simulation replayable.

## Official CIFAR-10N human-label benchmark

The official `CIFAR-10_human.pt` label release was aligned index-for-index with local torchvision CIFAR-10 training order and passed the exact clean-label alignment check. Each of its five supported noisy-label variants was audited on the same deterministic **40,000 distinct training images**. Images and verified frozen embeddings were reused; observed human labels, grouped OOF probabilities and evaluator metrics were calculated separately for every variant. Original CIFAR clean labels remained in evaluator-only files outside detector runs. Here, a “known label issue” means disagreement with the CIFAR reference label, not proof that an individual human annotation is objectively wrong.

| Human-label variant | Reference disagreements | Flagged | Precision | Recall | F1 | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Aggregate | 3,592 | 4,051 | 0.543 | 0.612 | 0.575 | 0.691 |
| Worst | 16,106 | 14,233 | 0.854 | 0.755 | 0.801 | 0.908 |
| Random 1 | 6,913 | 7,237 | 0.716 | 0.750 | 0.732 | 0.842 |
| Random 2 | 7,247 | 7,493 | 0.726 | 0.750 | 0.738 | 0.849 |
| Random 3 | 7,065 | 7,278 | 0.718 | 0.739 | 0.728 | 0.841 |

These are label-disagreement detection metrics only. They are neither synthetic-corruption metrics nor downstream CNN accuracy. The different disagreement prevalence across variants affects precision, so the rows should be interpreted separately. Source and variant identity are recorded in each final CIFAR-10N protocol manifest.

## Review efficiency and ablations

Known issue means any injected issue in evaluator-only truth; there are 7,804 such observed entries. The class-aware queue covers distinct exact-content groups where possible. The class-matched random comparator uses the same observed-class counts at each budget.

| Images reviewed | DataGuard known issues found | Random known issues found | DataGuard precision | DataGuard recall of 7,804 |
| ---: | ---: | ---: | ---: | ---: |
| 25 | 24 | 2 | 0.960 | 0.0031 |
| 50 | 46 | 9 | 0.920 | 0.0059 |
| 100 | 89 | 21 | 0.890 | 0.0114 |
| 250 | 194 | 45 | 0.776 | 0.0249 |
| 500 | 367 | 94 | 0.734 | 0.0470 |

These are review-yield results. Queue placement does **not** automatically exclude images. The report separately shows counterfactual valid-data loss and class retention if all top-ranked entries were excluded.

An additional **one-seed exploratory** experiment trained the same 800-update CNN separately after evaluator-confirmed relabels within each fixed review budget. All conditions start from the 40,000-entry automatic version. This is an oracle-assisted simulation, not human review or a three-seed confirmation. The automatic seed-42 accuracy was 57.19%.

| Review slots | Simulated relabels | Seed-42 test accuracy | Difference from automatic seed 42 |
| ---: | ---: | ---: | ---: |
| 25 | 20 | 56.67% | −0.52 percentage points |
| 50 | 37 | 56.75% | −0.44 percentage points |
| 100 | 73 | 58.50% | +1.31 percentage points |
| 250 | 154 | 56.94% | −0.25 percentage points |
| 500 | 294 | 57.76% | +0.57 percentage points |

The response is **not monotonic**. More evaluator-assisted corrections did not reliably improve this single-seed classifier. The local `artifacts/endsem/review_budget/final/mixed_issues_v1/budget_downstream.json` and plot retain all points; the report makes no claim that a particular budget is optimal. The 100-slot point was also used in the primary three-seed oracle-assisted condition, but the other four budget points have only one seed.

At a top-100 review budget, evaluator-only component rankings found 100 known issues with label evidence alone, 12 with duplicate evidence alone, 18 with anomaly evidence alone, 100 with quality evidence alone and 96 with the full weighted score. Ranking by duplicate evidence alone places exact-group representatives as well as appended copies near the top; only appended copies count as injected duplicate truth. The anomaly-only ranking would exclude 82 benchmark-known valid entries if every suggestion were removed. At 500 hypothetical exclusions, the 10%-per-class safeguard and unguarded ranking selected the same entries; it had no measured impact at this budget. No product weights or thresholds were changed after seeing these results. Component-specific downstream models were not trained.

## Human review boundary and limitations

The application can persist real decisions, reasons, version lineage and rollback, and the [observable top-100 queue](../review_assets/endsem/top100_human_review_queue.csv) is ready for a person to inspect. **No independent human-reviewed final version has been accepted yet.** The oracle-assisted simulation is explicitly separated from real review in its version metadata, UI and report package. The final evaluation uses one benchmark dataset, one downstream architecture and three seeds; no significance or generalization claim is made. See the [failure analysis](ENDSEM_FAILURE_ANALYSIS.md) for grounded success and failure examples and the [workflow guide](ENDSEM_WORKFLOWS.md) for exact commands.
