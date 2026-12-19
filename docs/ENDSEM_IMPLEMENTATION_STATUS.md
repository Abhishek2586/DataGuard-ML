# DataGuard ML End-Sem implementation status

This status describes the local `endsem-development` branch and measured artifacts. The frozen Mid-Sem run remains unchanged, including its negative selected-model outcome. Generated full-scale data, checkpoints, evaluator truth and reports live in ignored local `data/` and `artifacts/` folders; a source-only Git clone must regenerate or transfer the matching artifact bundle.

## Fully Implemented

- Deterministic 40k audit / 5k detector-development / 5k model-validation CIFAR-10 split, separate untouched 10k official test set, controlled mixed corruption, stable IDs and evaluator-only truth.
- Frozen ResNet-18 features, exact-content groups, similarity, anomaly, clustering, duplicate-safe grouped OOF probabilities, Cleanlab label evidence, quality warnings, consolidated evidence and saved priority scores on the final-scale run.
- Automatic selection, class-aware review queue, persistent decision events, immutable version overlays, lineage, rollback, selected-data export and observable top-100 human-review handoff.
- Official CIFAR-10N label loader with exact torchvision-order verification; all five supported variants have isolated visible labels, evaluator reference files and separate full-scale detector runs. Identical image/feature caches are reused only after ID/content checks.
- Class-matched random-removal and Cleanlab-only baselines, equal 800-update SmallCNN training, three paired seeds, per-run checkpoints/predictions/logs/plots, aggregate mean/sample-SD and machine-readable fairness validation.
- Evaluator-only review-budget, component-ablation and class-retention studies. The automatic-versus-reviewed research arm is explicitly labeled **oracle-assisted evaluator simulation**, never human review.
- Validated custom ZIP/CSV import with a limited exact-copy and quality audit. Without independent reference labels, the app does not invent benchmark precision or classifier accuracy for user data.

## Fully Measured

- `artifacts/endsem/final/mixed_issues_v1/`: 40,000 audit source images, 42,000 observed entries, complete 42,000-ID evidence/score joins and a 40,000-entry automatic version after 2,000 exact-copy exclusions.
- Synthetic label-flip precision/recall 0.583/0.881; appended-copy occurrence precision/recall 0.500/1.000 with a documented target-definition caveat; degradation precision/recall 0.997/0.366.
- Eighteen complete CNN runs across six conditions and seeds 42/123/777, using the same SmallCNN, preprocessing, validation/test membership and 800 updates. Automatic mean accuracy 59.32% ± 1.88%; observed 57.48% ± 0.82%; oracle-assisted simulation 59.41% ± 0.89%. All six aggregates are in [End-Sem results](ENDSEM_RESULTS.md).
- Five official CIFAR-10N variants, each on 40,000 images, measured independently. Aggregate-label precision/recall 0.543/0.612; worst-label 0.854/0.755; each random annotator variant is reported separately in [End-Sem results](ENDSEM_RESULTS.md).
- Top-25/50/100/250/500 review-yield curves, class-matched random comparator, valid-data exclusion counterfactuals, component rankings and the 500-entry class-safeguard check. At 100 reviews, the queue found 89 known injected issues versus 21 for class-matched random review.
- Five one-seed, 800-update exploratory CNN runs for evaluator-assisted budgets 25/50/100/250/500. Their accuracy response was non-monotonic: 56.67%, 56.75%, 58.50%, 56.94% and 57.76%, versus the automatic seed-42 reference of 57.19%.
- A labeled top-100 oracle-assisted simulation recorded 73 reference-confirmed relabels and 25 deferred decisions among 98 selected queue entries. The separate automatic parent had already excluded two queue entries.

## UI Integrated

The eight-page Streamlit app retains its earlier saved-run flow and adds **Audit Workspace** and **Benchmark Evaluation**. The workspace can select the full final CIFAR-10 benchmark, start from its automatic version, inspect images, record reasons and create a separate real-decision version. The benchmark page reads saved multi-seed comparisons, synthetic detector findings, review efficiency, CIFAR-10N human-label results and version lineage. The oracle-assisted result is clearly identified as a simulation. Custom datasets show audit evidence without fake ground-truth metrics.

## Final Results

The final synthetic downstream accuracy means are clean reference 59.30%, observed 57.48%, class-matched random 57.71%, Cleanlab-only 58.27%, DataGuard automatic 59.32% and oracle-assisted simulation 59.41%. The automatic minus observed descriptive difference is +1.84 percentage points under this protocol. No significance or generalization claim is made from three seeds. The frozen Mid-Sem selected-model result remains 38.30% versus 39.79% corrupted under its smaller, fixed-epoch protocol; the two experiments are not a controlled before/after comparison.

The local final package under `artifacts/endsem/final/report/` is built only after all required sources are present and contains JSON/CSV summaries, fairness evidence, plots and validation. The [failure analysis](ENDSEM_FAILURE_ANALYSIS.md) cites real saved sample IDs, including false-positive and unresolved cases. The [workflow guide](ENDSEM_WORKFLOWS.md) lists exact regeneration commands.

Final verification passed: **41 tests**, **49/49 frozen Mid-Sem artifact hashes**, **42,000/42,000 synthetic sample-ID joins**, **18/18 paired prediction-derived metric checks**, **five exploratory budget-model checks**, **five ablation components**, **eight report plots**, and **five 40,000-image CIFAR-10N variant checks**. The machine-readable record is `artifacts/endsem/final/report/validation.json`.

## Remaining Limitations

- **Human-review acceptance remains open.** The app and observable queue support a documented pilot, but no independently completed human-reviewed final version exists. The oracle-assisted result cannot substitute for it.
- One benchmark dataset, one CNN architecture and three paired seeds limit inference; no statistical significance test or cross-dataset validation was performed.
- The priority score and thresholds are heuristic. Exact-duplicate occurrence precision uses a different target definition from exact-group recovery; unusual or similar images can be valid.
- Component-ablation downstream CNN training was not run. Budget-specific CNN results, when shown, are one-seed exploratory evaluator-assisted simulations, not a human-review study.
- The custom dataset path intentionally lacks full pretrained label/anomaly evidence and benchmark metrics without independent truth. There is no multi-user review service.
- Full generated assets are ignored by Git because of their size; the repository alone cannot display the measured final result panels until artifacts are restored or regenerated.
