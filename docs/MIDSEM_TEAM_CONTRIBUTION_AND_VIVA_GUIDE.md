# 1. Mid-Sem Project Summary

**DataGuard ML — Evidence-Guided Image Dataset Auditing and Reversible Repair**

DataGuard ML examines an image training dataset before downstream training. It combines evidence about identical images, unusual visual content, image quality and disagreement with observed labels. It ranks samples for review and exports a traceable dataset selection while preserving original data. Dataset quality matters because wrong labels can teach a classifier the wrong association, redundant copies can change the effective weighting of examples, and damaged images can weaken useful visual information.

Suspicion is not proof of error. An unusual image can be a valid rare example, a classifier can disagree with a correct label, and visually similar images can be distinct. The implemented policy therefore retains samples needing review, removes verified redundant copies conservatively, and checks class retention before export.

> The Mid-Sem milestone is a working vertical slice, not just a frontend prototype.

The complete implemented flow is:

```text
CIFAR-10
→ deterministic subset
→ controlled corruption
→ hidden ground-truth separation
→ feature extraction
→ duplicate / anomaly / label analysis
→ evidence consolidation
→ risk / priority scoring
→ basic cleaning / version creation
→ CNN comparison
→ Streamlit visualization
```

The measured milestone contains a 5,000-image audit subset, 5,250 observed occurrences after appended copies, cached pretrained features, detector evidence, priority scores, a conservative exported version, three trained comparison CNNs, saved predictions and metrics, and a dashboard reading those artifacts. Approximately **32–40%** describes the planned foundation and integration milestone; it is not a measured percentage of engineering effort. The final project still needs stronger experiments, real human-noise data and deeper review/version workflows.

**Basis of this guide.** This document was prepared by inspecting the current repository on 28 September 2026: source, scripts, app, tests, configs, dependencies, evaluator truth, frozen tables, fitted models, checkpoints, predictions, logs and review assets. Measured results below use `midsem_v1` and frozen `artifacts/midsem/demo_run/`. The recorded source revision is `f9925ae00397fa1bb01ab48ce7be6ab4a8062490`, tagged `mse-review-ready`. Later live exports are discussed separately. Earlier specifications are background; actual code and saved artifacts determine the claims here.

# 2. What Was Actually Built and How It Flows

## 2.1 Verified dataset protocol

| Item | Actual implementation / measured population |
|---|---|
| Dataset | Torchvision CIFAR-10, RGB images, 32 × 32 pixels, 10 classes |
| Audit source subset | 5,000 official training images, 500 per original class, seed 42 |
| Validation | 1,000 clean images reserved from remaining official training data, outside the audit subset |
| Test | All 10,000 official test images, untouched by corruption and detector fitting |
| Label flips on base subset | 500; replacement label always differs from the source label |
| Visual degradation on base subset | 250; Pillow Gaussian blur with radius 2.0 |
| Appended copies | 250 extra sample occurrences referencing existing processed images |
| Detector-visible audit population | 5,250 rows, all with `split="train"` |
| Processed image files | 5,000 PNGs under `data/processed/midsem_v1/`; copies share image references |
| Hidden benchmark table | 5,250 rows in `data/evaluator_only/midsem_v1_truth.parquet` |

The current protocol does **not** split the 5,000 audit images into 4,000 training and 1,000 validation images. All 5,000 source images form the training/audit pool; validation is reserved outside it. This differs from the older suggested 80/20 split. Explain the protocol actually used.

Copies are appended **after** flips and blur. A copied occurrence inherits its source's observed label, pixels and issue tags. Consequently the evaluator table contains **525 label-flip occurrences** and **266 degradation occurrences**, although only 500 and 250 base images were changed. Issue families can overlap; their counts must not be added as if they were mutually exclusive.

Canonical class order is `0 airplane, 1 automobile, 2 bird, 3 cat, 4 deer, 5 dog, 6 frog, 7 horse, 8 ship, 9 truck`.

## 2.2 The implemented stages and their evidence

Paths in this table are relative to the repository root. Artifact paths identify the live run; the frozen demo contains the corresponding files beneath `artifacts/midsem/demo_run/`.

| Stage | Actual operation | Principal code | Concrete output |
|---|---|---|---|
| Prepare | Load CIFAR-10; class-stratified sampling without replacement; reserve disjoint validation; save membership | `data/load_cifar10.py`, `data/build_subset.py`, `data/splits.py` under `src/dataguard/` | `artifacts/midsem/manifests/subset_manifest.parquet`, `validation_manifest.parquet`, `test_manifest.parquet` |
| Corrupt and isolate | Seeded flips, blur and appended occurrences; separate observable and answer tables | `src/dataguard/data/corrupt.py` | `manifests/samples.parquet`; evaluator-only truth outside artifacts |
| Embed | Frozen ResNet-18, official ImageNet weights and transforms; one vector per occurrence | `src/dataguard/features/embeddings.py` | `embeddings/embeddings.npy`, `embedding_index.parquet`, `extractor.json` |
| Detect exact copies | Group saved decoded RGB content hashes; identify representative and label conflicts | `src/dataguard/detection/exact_duplicates.py` | `evidence/duplicate_groups.parquet` |
| Retrieve neighbors | Normalize features; chunked cosine top-10, excluding self | `src/dataguard/detection/similarity.py` | `evidence/neighbors.parquet` |
| Detect unusual features | PCA then Isolation Forest; normalize anomaly severity | `src/dataguard/detection/anomaly.py` | `evidence/anomaly.parquet`; `models/anomaly.joblib` |
| Add cluster context | MiniBatchKMeans and distance to assigned centroid | `src/dataguard/detection/clustering.py` | `evidence/clusters.parquet`; `models/clustering.joblib` |
| Generate held-out probabilities | Three StratifiedGroupKFold splits; fold-specific scaling and logistic regression | `src/dataguard/detection/oof_predictions.py` | `evidence/oof_predictions.parquet`, `oof_protocol.json`; three fitted fold models |
| Analyze labels | Cleanlab self-confidence label quality and label-issue flags | `src/dataguard/detection/label_issues.py` | `evidence/label_issues.parquet` |
| Measure visual quality and consolidate | Laplacian variance, brightness, decode flag; validated joins by ID and explanation codes | `src/dataguard/evidence/build_evidence.py` | `evidence/quality.parquet`, `evidence/evidence.parquet` |
| Score and route | Store components, weighted priority, missing-component metadata and suggested action | `src/dataguard/scoring/`; `src/dataguard/repair/policy.py` | `scores/scores.parquet`, `scores/audit_summary.json` |
| Export selection | Verify exclusions, class retention, decisions and immutable version ID | `src/dataguard/repair/preview.py`, `export_version.py` | `versions/v1/` with six selection/decision/retention/manifest files |
| Compare CNNs | Train original-reference, corrupted and cleaned conditions with a common recipe | `src/dataguard/evaluation/cnn.py`, `train.py`, `metrics.py` | Three checkpoints, three prediction tables, metrics, five-epoch logs and confusion matrices |
| Validate and report | Check visible contracts, folds, reconciliation and metrics; generate review figures | `src/dataguard/evaluation/compare.py`, `review_assets.py` | `metrics/validation_report.json`, detector metrics, `review_assets/midsem/` |
| Visualize | Load saved artifacts; image/neighbor exploration, session review, preview/export and comparison | `app/components/dashboard.py`; page entry files | Home plus four Streamlit pages |

## 2.3 One-command integration and configuration

[`scripts/run_midsem_all.py`](../scripts/run_midsem_all.py) invokes [`src/dataguard/pipeline.py`](../src/dataguard/pipeline.py). The actual top-level stages are `prepare → detect → version → train → report`; the detector stage contains embedding, individual evidence modules and scoring. Thin scripts select individual stages:

```bash
python scripts/prepare_midsem_data.py
python scripts/run_midsem_detection.py
python scripts/build_midsem_version.py
python scripts/train_midsem_models.py
python scripts/run_midsem_all.py --stage report
# Complete flow:
python scripts/run_midsem_all.py
```

The CLI uses [`configs/midsem.yaml`](../configs/midsem.yaml) as its canonical configuration. `data.yaml`, `corruption.yaml`, `detection.yaml`, `scoring.yaml` and `training.yaml` are reference extracts; they are **not automatically merged**. `configs/smoke.yaml` defines a smaller separate experiment, not the measured mid-sem run. Some descriptive choices, such as ResNet-18 and the detector algorithms, are fixed in code; the YAML names do not constitute a general interchangeable-backbone or detector interface.

Completed stages are cached using run state and the config fingerprint. Embedding reuse additionally checks the sample/content and preprocessing identity. Training can reuse existing per-condition metrics. A changed configuration requires a new run name and artifact root. These are practical caches, not a full dependency-tracking experiment scheduler. The pipeline writes a run manifest, records successful stages, validates completed artifacts and copies the first complete run to `demo_run/` if that folder does not already exist.

# 3. Team Ownership and Explanation Boundaries

The assignment below matches the current module boundaries and the ownership described in the repository. It specifies **review responsibility and technical ownership**, not independently established historical authorship. Git currently records one integrated commit attributed to `Codex`; it does not prove which human wrote each file. Members should demonstrate understanding and state their actual personal work honestly rather than treating a module assignment as authorship evidence.

| Member | Primary review responsibility | Inputs received | Outputs handed to the next member | Shared boundary |
|---|---|---|---|---|
| **Pranav Bhandare** | Dataset preparation, identity, split integrity and controlled corruption | Official CIFAR-10 plus config/seed | Observable sample manifest and images; separate validation/test manifests; evaluator-only benchmark answers | Contracts and data integrity support every module |
| **Sanskar Bhandari** | Frozen features, duplicates, neighbors, anomalies, clusters, OOF label evidence and consolidation | Observable samples and pixels; observed labels only where needed | One evidence row per sample, fitted evidence models and fold provenance | Visual-quality implementation sits in the evidence layer; Pranav explains the underlying degradation scenario |
| **Abhishek Bhangdiya** | Priority/trust scoring, review policy, retention safeguards and dataset selections | ID-keyed evidence | Scores, decisions, selected/excluded tables and version manifest | Review UI uses these backend functions; frontend integration is Krushnmegh's explanation responsibility |
| **Krushnmegh Chakke** | Downstream CNN comparisons, benchmark metrics, pipeline integration, dashboard and review assets | Dataset versions, separate evaluation manifests and saved audit artifacts | Checkpoints, test predictions, metrics, plots and artifact-driven pages | Only evaluator code reads benchmark answers; all four members understand orchestration |

Suggested handoff sentence: **“My output is the next member's input, linked through `sample_id`; we can trace a sample rather than presenting four disconnected modules.”**

# 4. Pranav Bhandare — Data Preparation, Quality and Controlled Corruption

## 4.1 What to explain

Pranav should explain where the images originate, which images enter each population, how observed data differs from benchmark answers, and how the experiment can be reproduced.

[`stratified_indices()`](../src/dataguard/data/build_subset.py) samples equally from the ten CIFAR classes with NumPy's explicit RNG seed and sorts the chosen source indices. [`reserve_validation()`](../src/dataguard/data/splits.py) removes audit membership first, then samples validation using seed `42 + 1`. The saved manifests make membership inspectable without silently redrawing a subset.

[`sample_id()`](../src/dataguard/data/sample_ids.py) formats IDs such as `cifar10_train_00023052`. Appended occurrences use new numbers starting at 50,000 in the same format. These IDs have no textual corruption suffix, but they are predictable identifiers, not cryptographic concealment. The detector's scientific protection comes from not using injection metadata as features.

[`generate_corruption()`](../src/dataguard/data/corrupt.py) makes a benchmark with known changes. A flip uses `(source_label + random_integer_from_1_to_9) % 10`; blur uses Pillow; a copy adds a manifest row, not another image file. Official raw CIFAR data remain available unchanged. The processed observed-label table is preserved during repair; selection is represented separately.

## 4.2 Observable data versus evaluator truth

| Observable sample fields | Separate evaluator-only fields |
|---|---|
| `sample_id`, `source_index`, `observed_label`, `split`, `relative_path_or_source_ref`, `content_hash` | `sample_id`, `reference_label`, `issue_types`, `corruption_parameters`, `source_sample_id` |

[`contracts/schemas.py`](../src/dataguard/contracts/schemas.py) defines forbidden answer columns; [`validators.py`](../src/dataguard/contracts/validators.py) rejects them from visible tables and validates IDs, class labels and probability shape. Truth isolation is a code/data-contract boundary, not an operating-system access-control sandbox. The benchmark generator knows the answers to create the scenario; detector modules do not read the truth file. Evaluator modules read it after detection. The regular dashboard does not display the answer table; the labeled corruption illustration is explicitly evaluator-only.

The decoded hash in [`utils/hashing.py`](../src/dataguard/utils/hashing.py) is SHA-256 over RGB array shape plus contiguous uint8 pixel bytes. It is computed during preparation and stored in the sample manifest; the exact-duplicate module groups that saved hash rather than independently decoding every file again.

## 4.3 Files and artifacts that prove the module

| Show the reviewer | What it proves |
|---|---|
| `src/dataguard/data/load_cifar10.py` | Actual `torchvision.datasets.CIFAR10` loader, not hand-invented images |
| `src/dataguard/data/build_subset.py`, `splits.py`, `sample_ids.py`, `corrupt.py` | Deterministic membership, independent validation, stable identity and actual corruption operations |
| `artifacts/midsem/demo_run/manifests/` | 5,000 subset rows, 1,000 validation rows, 10,000 test rows and 5,250 observable occurrences |
| `data/evaluator_only/midsem_v1_truth.parquet` | Separate benchmark annotations; show only when explaining evaluation |
| `data/processed/midsem_v1/` | Real processed PNG images and references shared by copies |
| `tests/test_integrity.py` | `test_stable_neutral_ids`, `test_stratified_membership_and_validation_isolation`, parametrized forbidden-column tests, `test_corruption_reproducible_and_originals_preserved` |
| `review_assets/midsem/02_dataset_summary.png`, `03_corruption_examples.png`, `04_truth_isolation.png` | Prepared visual evidence of populations, evaluator examples and validation |

Libraries genuinely used here: Torchvision, NumPy, pandas, Pillow, `hashlib`, JSON and pathlib. PyArrow supports Parquet storage through pandas rather than a direct project-level `import pyarrow`.

## 4.4 Suggested opening explanation

> “My responsibility is the data foundation. We reserve a reproducible 5,000-image CIFAR-10 audit subset, a separate clean validation set and the untouched official test set. We introduce known flips, blur and copies only into the audit training pool. Detectors receive observed samples; the reference answer table is kept separately for evaluation. Saved IDs and membership connect every later artifact.”

## 4.5 Faculty questions and grounded answers

**Q: Why use CIFAR-10?**  
**A:** It provides a real, standardized ten-class image dataset with a separate official test set. Its small images make a complete local mid-sem experiment feasible. This is a synthetic-issue benchmark on CIFAR-10, not evidence of performance on every real dataset.

**Q: Why is validation not 20% of the audit subset?**  
**A:** The actual implementation reserves 1,000 images from the remaining official training pool, outside the 5,000-image audit subset. This keeps validation uncorrupted and out of detector fitting while preserving 5,000 source training images. The code and protocol JSON are the authority.

**Q: How can the benchmark be reproduced?**  
**A:** Seed 42 governs subset selection and corruption; validation uses seed 43. Config, membership and corruption parameters are saved. Hashes connect the measured run to its inputs. Reproduction still depends on the recorded environment and recipe; we do not claim bitwise equality across every platform or library version.

**Q: Why are there 5,250 samples but only 5,000 image files?**  
**A:** A sample occurrence is a manifest record. The 250 appended copies have distinct occurrence IDs but reuse an existing image reference. This preserves identity and avoids copying identical bytes.

**Q: Why do results say 525 label flips rather than 500?**  
**A:** Five hundred base images were flipped. Twenty-five of their copies inherited the flip, giving 525 affected occurrences. Similarly, 250 blurred base images plus 16 copied blurred images give 266 degradation occurrences.

**Q: Are flips and blur applied to different, disjoint samples?**  
**A:** They are sampled independently and may overlap. Copies can inherit either or both. `issue_types` is a list, so counts are not exclusive categories.

**Q: Is hiding truth in another folder enough to prevent cheating?**  
**A:** The folder boundary alone is not a security guarantee. The protection also comes from explicit visible schemas, forbidden-column validation, source checks in tests and detector APIs that use observable samples and evidence. Evaluation reads the answer table only after detection.

**Q: Are the test labels used anywhere?**  
**A:** They are used for downstream evaluation, not training or detector fitting. Preparation uses test targets to construct the configured class-stratified test membership; the full mid-sem configuration selects all 10,000 official test images. We should not claim test targets are never read at all.

# 5. Sanskar Bhandari — Feature Extraction and Suspicious-Data Detection

## 5.1 Explain the two kinds of learned models

The pretrained ResNet-18 is a **frozen feature extractor**, not one of the downstream comparison CNNs. The lightweight OOF logistic-regression models use its features to estimate observed-label evidence. Krushnmegh's separate `SmallCNN` models measure downstream classification under three dataset conditions.

[`extract_features()`](../src/dataguard/features/embeddings.py) loads `ResNet18_Weights.DEFAULT`, recorded as `IMAGENET1K_V1`, replaces the final head with `torch.nn.Identity`, calls `eval()`, disables gradients and runs inference batches of 32. The actual saved transform resizes to 256, center-crops to 224 and uses ImageNet means `[0.485, 0.456, 0.406]` and standard deviations `[0.229, 0.224, 0.225]`. Unique content is encoded once and mapped back to each occurrence. The measured cache is a finite **5,250 × 512 float32** matrix with an explicit ID-to-row index. Observed labels are present in the validated sample table but are not used to calculate embeddings.

## 5.2 What each evidence signal means

| Signal | Implemented method and settings | Meaning and limit |
|---|---|---|
| Exact copy | Equal saved decoded-pixel hashes; lexicographically smallest ID as representative; label-conflict check | Same prepared image content; conflicting observed labels need review |
| Visual neighbor | L2-normalized features; cosine dot products; top 10; query chunks of 256; self set to negative infinity | Similar features, not proof of identical pixels; no FAISS is used |
| Anomaly | PCA to 64 dimensions, then 150-tree Isolation Forest, `contamination="auto"`, seed 42, `n_jobs=1` | Unusual relative to this audit pool, not necessarily harmful |
| Cluster context | MiniBatchKMeans, 20 clusters, `n_init=3`, batch size 256, seed 42 | Neighborhood context and centroid distance; cluster ID is not a true class |
| OOF label evidence | Three duplicate-aware StratifiedGroupKFold splits; fold-local StandardScaler and LogisticRegression, `C=0.1`, `max_iter=1500` | Probability evidence from a classifier that did not train on the held-out sample or its exact family |
| Label quality / flag | Cleanlab `get_label_quality_scores(method="self_confidence")` and `find_label_issues(n_jobs=1)` | Quality is model probability assigned to the observed label; a flag remains a review suggestion |
| Image quality | Grayscale Laplacian variance, normalized brightness and Pillow decode checks | Blur/exposure heuristics, not a universal definition of bad imagery |

The similarity method avoids storing a full N × N matrix, but still compares every query with the entire pool in chunks. It reduces memory pressure; it does not remove the quadratic all-pairs computation.

Anomaly severity is min–max normalized from `-IsolationForest.score_samples()` so larger values mean more suspicious. The fitted PCA, forest and normalization range are saved together. The injected corruption rates are not passed as the forest's contamination answer.

For quality, let `v` be grayscale Laplacian variance and `b` mean grayscale brightness divided by 255:

```text
blur = max(0, 1 - v / 100)
exposure = max(0, (0.1 - b) / 0.1, (b - 0.9) / 0.1)
Q = clip(max(blur, exposure), 0, 1)
```

These numerical cutoffs are engineering defaults in code. They were not scientifically calibrated using the official test set.

## 5.3 Why the OOF step matters

Exact groups are discovered before fold creation. Each measured fold has 3,500 training occurrences and 1,750 held-out occurrences. A fold's scaler and classifier fit only its training rows. Probabilities are then written into canonical class columns `p_class_0` through `p_class_9`. Saved provenance records training and held-out IDs, and validators require finite, nonnegative probabilities summing to one.

The same pixel family never straddles training and held-out rows in this protocol. This prevents an exact copy from supplying the answer to its held-out twin. The grouping protection covers **exact hash groups**, not all potentially similar images or semantic families.

[`consolidate_evidence()`](../src/dataguard/evidence/build_evidence.py) joins each signal by unique `sample_id`, verifies equal population membership and adds explanation codes. The code uses anomaly/quality thresholds of 0.8, and a near-neighbor threshold of 0.98 for `POSSIBLE_NEAR_DUPLICATE` when there is no exact group. Explanation codes explain signal conditions; they are not benchmark truth tags.

## 5.4 Evidence to show

| Code / artifact | Reviewer proof |
|---|---|
| `src/dataguard/features/embeddings.py` and frozen `embeddings/extractor.json` | Genuine pretrained frozen model, preprocessing identity and `labels_used: false` |
| All six files under `src/dataguard/detection/` | Exact grouping, cosine retrieval, PCA/forest, clusters, OOF fitting and Cleanlab calls |
| `src/dataguard/evidence/build_evidence.py` | Quality evidence, ID-based consolidation and explanation codes |
| Frozen `evidence/duplicate_groups.parquet`, `neighbors.parquet`, `anomaly.parquet`, `clusters.parquet`, `quality.parquet`, `label_issues.parquet` | Real signal outputs for 5,250 occurrences each |
| Frozen `evidence/oof_predictions.parquet`, `oof_protocol.json` | Actual held-out probabilities, class order and fold provenance |
| Frozen `models/anomaly.joblib`, `clustering.joblib`, `oof_fold_0.joblib`, `oof_fold_1.joblib`, `oof_fold_2.joblib` | Fitted PCA/forest, cluster centers and three scaler/classifier pipelines |
| `tests/test_integrity.py` | Duplicate grouping, self-neighbor exclusion, OOF provenance/probabilities and shuffle-safe joins |
| `review_assets/midsem/05_duplicate_example.png`, `06_label_issue_example.png`; Evidence Explorer | Images with inspectable evidence and neighbors |

## 5.5 Suggested opening explanation

> “My responsibility is converting observable samples into evidence. We freeze a pretrained ResNet-18, detect exact copies from pixel hashes, retrieve similar images, measure unusual features and visual quality, and estimate label quality from duplicate-aware held-out predictions. We store the signals separately and then join them by sample ID. No signal by itself declares a sample wrong.”

## 5.6 Faculty questions and grounded answers

**Q: Why use pretrained features?**  
**A:** They give a reusable visual representation without fitting the extractor to our noisy observed labels. This makes the local milestone practical. ImageNet-to-CIFAR domain mismatch is a limitation, and alternative representations need later evaluation.

**Q: Did you train ResNet-18 on CIFAR-10?**  
**A:** No. We use official ImageNet weights, freeze them and replace the classifier head to obtain 512-dimensional features. The downstream trained CNN is a different model.

**Q: What is cosine similarity?**  
**A:** It is the dot product of two L2-normalized feature vectors. It compares feature direction, so larger values indicate stronger alignment. High cosine similarity is visual evidence, not an exact-copy guarantee.

**Q: Why hashes rather than file names or embedding similarity for exact copies?**  
**A:** Different names can refer to the same pixels, while similar embeddings can describe different images. Our hash includes decoded RGB shape and bytes. The detector groups the hashes saved during preparation; it does not use the hidden source-family answer.

**Q: Why PCA before Isolation Forest?**  
**A:** The implemented transform compresses 512 feature dimensions to 64 before the forest. It is a computational and representation choice, not a proven optimal setting. The fitted transform is saved so its output can be traced.

**Q: Why three-fold OOF and group-aware splitting?**  
**A:** Every sample needs probabilities from a classifier that did not train on it. Grouping identical content also holds out its copies. Otherwise label confidence can be inflated by memorization or copy leakage. Three folds are the chosen mid-sem runtime tradeoff.

**Q: Does label quality tell you the true class?**  
**A:** No. Self-confidence measures the OOF probability assigned to the observed class. The top probable class is a suggestion from the model. We store disagreement and flags, and defer relabeling to review.

**Q: Why are there 500 duplicate flags for 250 appended copies?**  
**A:** The detector flags both members of each of the 250 two-member groups. The injection answer marks only the appended occurrence. This makes occurrence-level precision 0.5 under that target, despite recovery of all injected copies. The evaluator documents the target mismatch.

**Q: How good is label detection in this run?**  
**A:** Against 525 affected occurrences, Cleanlab flagged 1,461. Saved precision is 0.3155, recall 0.8781 and average precision 0.7600. High recall comes with many false positives, reinforcing why flags route to review rather than automatic deletion.

**Q: Can clustering or anomaly detection decide a label is wrong?**  
**A:** Not on their own. They describe visual context and unusualness. Label evidence comes from held-out class probabilities; the policy combines evidence cautiously.

# 6. Abhishek Bhangdiya — Risk, Review, Cleaning and Versioning

## 6.1 Explain what the score actually represents

[`component_table()`](../src/dataguard/scoring/components.py) maps the evidence fields to bounded components. [`compute_priority()`](../src/dataguard/scoring/priority_score.py) stores them and computes a transparent ranking:

```text
L = label_inconsistency = 1 - label_quality
A = anomaly_severity
D = duplicate_evidence: 1 for every member of an exact group, otherwise 0
Q = quality_severity

R = 100 × (0.45L + 0.25A + 0.15D + 0.15Q)
```

The measured run has all four components available. The generic scoring function records missing components explicitly, renormalizes over available weights and returns NaN if none are available. It does not silently interpret missing evidence as zero suspicion. The score version is `heuristic_v1_available_weight_renormalized`.

[`trust_score()`](../src/dataguard/scoring/trust_score.py) computes `100 - mean(priority_score)`. The measured index is **70.11982102642742**, displayed as **70.12/100**. The equivalent mean priority is about 29.88018. Neither number is a calibrated probability. The weights, review cutoff and class cap are configured engineering choices; do not say an optimizer learned them.

## 6.2 Actual routing order

[`score_and_route()`](../src/dataguard/repair/policy.py) applies these rules in order, then maps the action back by ID:

| Precedence | Condition | Action |
|---|---|---|
| 1 | Decode failure flag | `QUARANTINE` |
| 2 | Exact group has conflicting observed labels | `REVIEW` |
| 3 | Non-representative of an exact group without the above conditions | `DEDUPLICATE` |
| 4 | Priority ≥ 55 **or** Cleanlab label flag **or** anomaly ≥ 0.8 **or** quality ≥ 0.8 | `REVIEW` |
| 5 | Otherwise | `KEEP` |

Review can therefore happen below priority 55. A non-representative exact copy can be deduplicated even when it also has label disagreement; backend export still requires a matching retained representative and no observed-label conflict. The measured run has zero decode failures and zero duplicate-label conflicts. Those branches are implemented, but they are not demonstrated as naturally occurring problems in the frozen dataset.

## 6.3 Class safeguards and reversible selection

[`preview_version()`](../src/dataguard/repair/preview.py) counts original observed occurrences, proposed exclusions, retained occurrences and exclusion fraction per observed class. The configured cap is 10%. If an automatic proposal exceeds the cap, the exporter defers exclusions in that class to `REVIEW`; when a nonempty human override proposal exceeds the cap, export raises an error. The UI also disables export when its preview warns. In frozen v1 all ten class fractions are below the cap, so no class guard was triggered.

[`export_version()`](../src/dataguard/repair/export_version.py) rejects existing version directories, validates IDs/actions/reasons, rejects unsafe deduplication and writes a selection manifest without overwriting pixels or observed labels. Its files are:

```text
artifacts/midsem/demo_run/versions/v1/
├── dataset_version.json
├── selected_samples.parquet
├── excluded_samples.parquet
├── label_overlay.parquet
├── decision_manifest.parquet
└── class_retention.parquet
```

The selected and excluded IDs reconcile exactly to source population. KEEP and REVIEW remain selected. `label_overlay.parquet` has **zero rows**; no automatic or reviewed relabeling was applied. The parent marker is `observed_v0`, a reference to the observed source population, not evidence of a complete historical version graph or a saved v0 directory.

### Frozen v1 decisions

| Action | Occurrences | In the exported selection? |
|---|---:|---|
| KEEP | 3,503 | Yes |
| REVIEW | 1,497 | Yes, observed label unchanged |
| DEDUPLICATE | 250 | No; matching representative remains |
| QUARANTINE | 0 | None in this measured export |
| **Total** | **5,250** | **5,000 selected + 250 excluded** |

“Reversible repair” at Mid-Sem means preserved sources, explicit decisions and recoverable selection membership. It does **not** mean a complete rollback command, append-only review-event history, RELABEL/RESTORE interface or multi-user review service.

## 6.4 Session review and the actual later export

`app/components/dashboard.py` stores overrides in `st.session_state.review_overrides`. Each session decision requires an action and nonempty reason. Export writes a new version under the **live** artifact root even while the app displays the frozen benchmark. It does not change frozen v1 or automatically train/evaluate that new selection.

At inspection time, `artifacts/midsem/versions/review_v2/` exists outside the frozen snapshot. Its selected count, exclusions, actions, reasons and input hash match v1: 5,000 selected, 250 excluded, no action/reason differences. This proves another export exists, not that a beneficial human correction or a new CNN experiment was performed. Its parent is also `observed_v0`; do not portray it as a implemented v1→v2 rollback chain.

## 6.5 Files and artifacts to show

| Evidence | What to point out |
|---|---|
| `src/dataguard/scoring/components.py`, `priority_score.py`, `trust_score.py` | Exact formula, component bounds, missing evidence and heuristic trust |
| `src/dataguard/repair/policy.py`, `preview.py`, `export_version.py` | Routing precedence, safeguards, verified exclusions and immutable export IDs |
| Frozen `scores/scores.parquet`, `scores/audit_summary.json` | Actual components, ranking and measured aggregate |
| Frozen `versions/v1/` | Selected/excluded reconciliation, reasons, empty overlay and retention |
| `tests/test_integrity.py` | Score recomputation, explicit missingness, conflict/anomaly review, row-shuffle routing/export, class guard and immutability |
| `tests/test_measured_run.py` | Stored priority recomputation and review-reason/session checks |
| `review_assets/midsem/07_risk_breakdown.png`, `08_cleaning_preview.png` | Explain a score and show class counts before/after |

## 6.6 Suggested opening explanation

> “My responsibility is deciding what to do with evidence without damaging the dataset. We store four transparent score components and use the score for review priority. Label uncertainty and anomalies are retained for review; verified redundant copies can be excluded. Class previews and guards protect representation. The exported manifest records the exact selection and decisions while preserving source images and observed labels.”

## 6.7 Faculty questions and grounded answers

**Q: Is 70.12 a 70.12% chance that the dataset is safe?**  
**A:** No. It is 100 minus mean heuristic priority. It summarizes this scoring recipe on this population, not a calibrated probability of safety or accuracy.

**Q: Why those four weights?**  
**A:** They are configurable mid-sem heuristics emphasizing label evidence. The current experiments do not establish that 0.45/0.25/0.15/0.15 is optimal. End-Sem needs ablations and sensitivity analysis.

**Q: Why not delete all 1,461 label flags?**  
**A:** Benchmark label precision is about 31.55%, so many flags are not injected flips. Automatic deletion could remove useful samples and distort classes. REVIEW retains the sample while exposing its evidence.

**Q: Why can a high-scoring duplicate be removed while another high-scoring image is retained?**  
**A:** Priority ranks review; the policy considers stronger structural evidence separately. A redundant same-label exact copy can be excluded while its retained representative preserves that image's contribution. A label conflict forces review, and export verifies the representative exists.

**Q: What happens if an entire duplicate group is excluded?**  
**A:** A DEDUPLICATE proposal needs at least one identical same-label occurrence not marked DEDUPLICATE or QUARANTINE. If none remains, export rejects the unsafe proposal.

**Q: How do class safeguards work?**  
**A:** We count losses by observed class and compare them with a 10% cap. Automatic excessive exclusions are deferred; override exports exceeding the cap are blocked. This is a chosen engineering safeguard, not a statistically derived optimum. It was tested on a fixture but not triggered in frozen v1.

**Q: Does restoring selection require recovering deleted image bytes?**  
**A:** No source bytes are deleted by export. Selected/excluded manifests retain references. However, a dedicated rollback/restore workflow is planned; the current app does not provide a complete history management interface.

**Q: Are review decisions permanently stored as soon as Save is clicked?**  
**A:** Save stores them in the current Streamlit session. Export persists the effective decisions in a new version. There is no append-only multi-user event log yet.

**Q: Does a new review export update the comparison chart?**  
**A:** No. Saved CNN metrics still describe original/corrupted/frozen-v1-cleaned conditions. A new version requires a deliberately linked new experiment; the current training code reads `versions/v1/`.

# 7. Krushnmegh Chakke — CNN Evaluation, Metrics, Integration and Streamlit

## 7.1 Actual comparison architecture and training recipe

[`SmallCNN`](../src/dataguard/evaluation/cnn.py) is a compact network trained from scratch, with **160,202 parameters** verified from each checkpoint's tensor shapes:

```text
32×32 RGB
→ Conv(3→32, 3×3, padding 1) → ReLU → MaxPool(2)
→ Conv(32→64, 3×3, padding 1) → ReLU → MaxPool(2)
→ Conv(64→128, 3×3, padding 1) → ReLU
→ AdaptiveAvgPool(2×2) → Flatten(512)
→ Linear(512→128) → ReLU → Linear(128→10)
```

[`train.py`](../src/dataguard/evaluation/train.py) uses Adam, learning rate 0.001, CrossEntropyLoss, five epochs, batch size 128, seed 42 and four CPU threads. Images remain 32×32 for this CNN; tensors are divided by 255 and normalized with CIFAR means `[0.4914, 0.4822, 0.4465]` and standard deviations `[0.2470, 0.2435, 0.2616]`. This differs from the feature extractor's ImageNet resizing and normalization. No augmentation, early stopping, best-validation checkpoint selection or fine-tuning of ResNet is implemented.

Each condition reinitializes the seed/model and uses the same validation and test membership, optimizer and recipe. Training loaders shuffle with a seeded generator; validation/test loaders do not. The final epoch checkpoint is evaluated, without selecting a model from test results.

| Condition | Training input | Training occurrences |
|---|---|---:|
| Original-reference | Original CIFAR source pixels and source labels at saved subset indices | 5,000 |
| Corrupted | Processed observed image references and observed labels | 5,250 |
| DataGuard-cleaned | Frozen-v1 selection of processed observed references and unchanged observed labels | 5,000 |

The original-reference condition reads clean source labels in evaluator training code; those labels are not detector features. “Cleaned” means selected by the mid-sem policy, not ground-truth-perfect. It still contains source label flips and blurred images.

The budget is **fixed epochs**, not exactly matched optimizer updates or wall time. With batch size 128 and no dropped final batch, 5,000 occurrences imply 40 batches per epoch and 5,250 imply 42. Thus the original/cleaned models receive 200 optimizer steps, while corrupted receives 210. This follows directly from the inspected loader/loop; do not claim identical update counts.

## 7.2 Measured CNN results

These are official-test results from the frozen [comparison JSON](../artifacts/midsem/demo_run/metrics/comparison.json), independently checked against the saved predictions during preparation of this guide. Values below are rounded from stored metrics, not invented examples.

| Condition, seed 42 | Test accuracy | Macro precision | Macro recall | Macro F1 | Final validation accuracy |
|---|---:|---:|---:|---:|---:|
| Original-reference | **40.95%** | 0.4274 | 0.4095 | 0.3989 | 41.40% |
| Corrupted | **39.79%** | 0.3938 | 0.3979 | 0.3733 | 40.40% |
| DataGuard-cleaned v1 | **38.30%** | 0.4084 | 0.3830 | 0.3549 | 39.30% |

Accuracy is correct predictions divided by test size. Macro precision, recall and F1 average across the ten classes, giving each class equal weight. Per-class recalls and a 10×10 confusion matrix are also stored. Final validation values come from the fifth row of each training log; they are not test accuracy.

**The cleaned condition is 1.49 percentage points below corrupted and 2.65 points below original-reference in this run.** No cleaning benefit or statistical significance is established. Conservative deduplication leaves label errors and blur unchanged; changes in training frequency, ordering and fixed-epoch update counts are plausible contributors, not causally proven explanations. A single seed and five epochs cannot settle those effects.

![Measured preliminary comparison](../review_assets/midsem/09_model_comparison.png)

## 7.3 Detector metrics are a different evaluation

[`evaluate_detector()`](../src/dataguard/evaluation/metrics.py) joins finished evidence to evaluator truth and measures issue recovery. It does not train the CNN or change scores. The frozen [detector metrics](../artifacts/midsem/demo_run/metrics/detector_metrics.json) contain:

| Issue family | Affected occurrences | Flagged occurrences | Precision | Recall | Average precision |
|---|---:|---:|---:|---:|---:|
| Label flips | 525 | 1,461 | 0.3155 | 0.8781 | 0.7600 |
| Appended exact copies | 250 | 500 group members | 0.5000 | 1.0000 | 0.5000 |
| Degradation | 266 | 104 at quality ≥ 0.8 | 1.0000 | 0.3910 | 0.9851 |

Exact-copy group recovery is 1.0. The occurrence-level duplicate precision/AP target mismatch is documented: the answer marks appended copies, while detection marks all group members. Degradation AP summarizes ranking across thresholds; it is not the same as recall at the fixed 0.8 quality cutoff. The top-100 priority list has an injected-issue fraction of 0.78; this is not “78% classifier accuracy.” No anomaly precision/recall or standalone near-duplicate benchmark is saved here.

## 7.4 Checkpoints, predictions and reproducible reporting

For each condition `original`, `corrupted` and `cleaned`, frozen artifacts include:

```text
models/<condition>_seed42.pt
predictions/<condition>_seed42.parquet
metrics/<condition>_seed42.json
logs/<condition>_seed42_training_log.csv
plots/<condition>_seed42_confusion_matrix.png
```

Checkpoint contents are `state_dict`, `model_id="small_cnn_v1"` and seed 42. They are final model weights, not complete optimizer-resume checkpoints. Each prediction table has 10,000 sample IDs, `evaluation_label`, `predicted_label` and ten class probabilities. Individual metrics record the training recipe hash and common test split hash.

[`validate_artifacts()`](../src/dataguard/evaluation/compare.py) recomputes classification metrics from saved predictions and checks data integrity. [`review_assets.py`](../src/dataguard/evaluation/review_assets.py) generates report figures and documents from artifacts; it reads hidden truth only for evaluator examples and benchmark reporting. Dashboard screenshots were captured from the running app; this generator does not itself create `11_dashboard_overview.png`.

## 7.5 Actual Streamlit integration

| Entry file | Function in `app/components/dashboard.py` | Reviewer-visible behavior |
|---|---|---|
| `app/Home.py` and `app/pages/1_Dataset_Overview.py` | `overview()` | Populations, heuristic trust, observed class counts, signal counts, effective frozen-v1 decisions and protocol |
| `app/pages/2_Evidence_Explorer.py` | `explorer()` | Ranked sample selection, image, observed/suggested labels, stored evidence, exact group, ten neighbor thumbnails and OOF class probabilities |
| `app/pages/3_Review_and_Repair.py` | `review()` | 50-row queue pages, sample inspection, required-reason session actions, class preview and new live version export |
| `app/pages/4_Experiment_Comparison.py` | `comparison()` | Saved three-condition metrics, confusion matrices, per-class recall and comparison JSON download |

The app defaults to `artifacts/midsem/demo_run/` when present; otherwise it uses live `artifacts/midsem/`. `DATAGUARD_RUN` can override that path. Parquet reads are cached with file modification time as part of the cache key. Missing-artifact states display a message instead of fake metrics. No widget interaction launches feature extraction, detector fitting or CNN training. Review/export can modify live **version artifacts**, so “artifact-driven” should not be described as “every page is strictly read-only.”

Libraries genuinely used here include PyTorch, NumPy, pandas, scikit-learn metrics, matplotlib, Streamlit, Plotly Express and Pillow. [`tests/test_measured_run.py`](../tests/test_measured_run.py) uses Streamlit AppTest to check page loading, overview values and required review reasons.

## 7.6 Suggested opening explanation

> “My responsibility is checking downstream effects and integrating the evidence into a usable demo. We train the same compact CNN recipe on original, corrupted and selected data, save test predictions and recomputable metrics, and show those saved outputs in Streamlit. This preliminary run does not show an accuracy improvement after cleaning. The dashboard makes that result and individual sample decisions traceable.”

## 7.7 Faculty questions and grounded answers

**Q: Why train three conditions?**  
**A:** Original-reference provides a source-data reference, corrupted measures the benchmark changes, and cleaned measures the actual selection policy. The third condition is not silently supplied with hidden correct labels.

**Q: Is the comparison fair?**  
**A:** Architecture, initialization seed, preprocessing, optimizer, epochs, validation and test membership match. Dataset size differs because copies are added and removed, so optimizer update counts differ under fixed epochs. Stronger matched-budget comparisons are still needed.

**Q: Did cleaning improve accuracy?**  
**A:** No. Test accuracy fell from 39.79% corrupted to 38.30% cleaned in this run. We report that honestly. The milestone demonstrates the pipeline, not a proven performance gain.

**Q: Why might cleaned accuracy be lower?**  
**A:** Label flips and blur remain, and deduplication changes sample weighting and optimization order; the larger corrupted set also gets more updates at fixed epochs. These are plausible mechanisms. We have not isolated a cause with matched budgets, multiple seeds or ablations.

**Q: Why use macro F1 if accuracy is already available?**  
**A:** Macro F1 summarizes classwise precision/recall with equal class weighting. It can reveal uneven behavior that an aggregate correct-count measure hides. The per-class recalls and confusion matrix provide further detail.

**Q: How do you know dashboard numbers are real?**  
**A:** They are read from saved JSON and Parquet artifacts. Prediction-based recomputation agrees with saved CNN metrics, and AppTest compares the overview's displayed values with saved audit values. There are no hard-coded headline accuracy or trust results in the dashboard.

**Q: Is Cleanlab precision the same as CNN precision?**  
**A:** No. Detector precision counts flagged samples that match an injected issue target. CNN macro precision measures predicted class correctness, averaged over classes on the official test set. They concern different targets and populations.

**Q: Why is degradation AP high but recall only about 39.10%?**  
**A:** AP evaluates the ranking over thresholds. The reported recall uses a strict fixed quality cutoff of 0.8; only 104 of 266 affected occurrences pass it. Good ranking does not imply every affected image exceeds that cutoff.

**Q: Can faculty run this offline?**  
**A:** The prepared frozen demo uses local artifacts and `data/processed/midsem_v1/` images, so it does not need fresh downloads or training. First-time installation/regeneration needs dependencies, CIFAR-10 and pretrained weights. Copying frozen tables without their referenced images is insufficient.

**Q: What does the 24-test claim mean?**  
**A:** The recorded completed build reports 24 passing pytest cases, including parameterized contract checks and measured-run/AppTest checks. It covers specific integrity and integration properties, not a proof of all possible failure modes or scientific superiority.

# 8. How the Four Parts Connect During the Review

## 8.1 A real sample trace for all four members

Use **`cifar10_train_00050186`**, the measured highest-priority occurrence, rather than an illustrative ID. Its retained counterpart is **`cifar10_train_00023052`**.

| Speaker | Actual saved fact to show | Explanation |
|---|---|---|
| Pranav | Sample row references source index 23,052 and `data/processed/midsem_v1/cifar10_train_00023052.png`; observed label 1 | This occurrence is linked to a real prepared image while retaining its own sample identity |
| Sanskar | Two-member exact group; representative `cifar10_train_00023052`; nearest cosine about 0.99999988; cluster 9 | Hash evidence establishes identical content, and feature similarity corroborates it |
| Sanskar | OOF label quality 0.0502628274; suggested class 9, truck; observed class 1, automobile | The model strongly disagrees, but its suggestion is still uncertain evidence |
| Abhishek | `L=0.9497371726`, `A=0.2581848007`, `D=1`, `Q=0.7806666565`; priority 75.9027926295 | The stored components reproduce the weighted priority, rounded to 75.90 in the app |
| Abhishek | Action DEDUPLICATE; excluded from v1; counterpart retained | Exclusion is justified by redundancy while preserving an identical same-label representative, not by accepting the suggested truck label |
| Krushnmegh | The cleaned CNN trains on v1's retained IDs; comparison is at condition level | A sample can be traced into selection, but there is no measured individual causal accuracy gain for removing this occurrence |

**Evaluator-only reveal, if asked:** this occurrence's reference label is also 1, automobile, and truth tags are `degradation` and `exact_duplicate`, not `label_flip`. The OOF truck suggestion is therefore a real example of model disagreement with a correct observed label. It is an especially useful explanation of why automatic relabeling was not implemented. Do not show that answer as though it had been a detector feature.

Proof tables: frozen `manifests/samples.parquet`, `evidence/evidence.parquet`, `scores/scores.parquet`, `versions/v1/decision_manifest.parquet`, `selected_samples.parquet` and `excluded_samples.parquet`; the evaluator reveal comes separately from `data/evaluator_only/midsem_v1_truth.parquet`.

## 8.2 Suggested eight-minute presentation handoff

| Approximate time | Member | What to show and say |
|---|---|---|
| 0:00–0:45 | Pranav | State the dataset-quality problem and the working vertical slice; show architecture |
| 0:45–2:00 | Pranav | Explain real populations, base/occurrence counts, corruption and truth isolation |
| 2:00–3:45 | Sanskar | Open the real trace in Evidence Explorer; explain features, exact copies, OOF probabilities and uncertain suggestions |
| 3:45–5:15 | Abhishek | Recompute the priority conceptually; show DEDUPLICATE versus REVIEW and class preview; explain version artifacts |
| 5:15–7:15 | Krushnmegh | Show actual three-condition metrics and confusion matrix; distinguish test from validation; state the negative cleaning result |
| 7:15–8:00 | All | State implemented boundaries and End-Sem experiments; each member connects an input and output |

Launch the existing app with `Start-Demo.ps1` from the repository, or `python -m streamlit run app/Home.py` in its prepared Python environment. Use frozen artifacts during review. Do not launch the training pipeline live or create another export merely to overwrite an existing version ID. If demonstrating export, explain that it creates a new live selection and does not update the frozen comparison.

## 8.3 Prepared review assets

All files below exist under `review_assets/midsem/`; they are not screenshots or plots being newly generated by this guide.

| Asset | Main speaker / use |
|---|---|
| `01_architecture.png` | All: complete pipeline overview |
| `02_dataset_summary.png` | Pranav: observed class distribution after corruption/copies |
| `03_corruption_examples.png` | Pranav: explicitly evaluator-only example labels |
| `04_truth_isolation.png` | Pranav / Krushnmegh: artifact validation summary |
| `05_duplicate_example.png` | Sanskar: same-content occurrences |
| `06_label_issue_example.png` | Sanskar: observed versus OOF suggested label |
| `07_risk_breakdown.png` | Abhishek: actual component values |
| `08_cleaning_preview.png` | Abhishek: observed versus retained counts |
| `09_model_comparison.png` | Krushnmegh: actual accuracy and macro F1 |
| `10_confusion_matrix.png` | Krushnmegh: copied cleaned-condition confusion matrix |
| `11_dashboard_overview.png` | Krushnmegh: captured working dashboard view |
| `12_limitations_and_next_steps.png` | All: accurate remaining scope |

Additional captured views are `dashboard_evidence.png`, `dashboard_review.png` and `dashboard_comparison.png`. The folder also contains `MSE_RESULTS_SUMMARY.md`, `MSE_DEMO_SCRIPT.md` and `MSE_KNOWN_LIMITATIONS.md`. These support the demo; source and tabular artifacts are the stronger evidence behind numerical claims.

## 8.4 Whole-team questions

**Q: What is your contribution if Cleanlab already exists?**  
**A:** We do not claim to invent label-error detection or the underlying algorithms. The implemented contribution is integrating multiple evidence types into a traceable, cautious audit/review/selection workflow and measuring its downstream effect under a shared recipe. Its superiority over single-signal and matched baselines is an End-Sem question, not established here.

**Q: Why call this explainable?**  
**A:** A reviewer can inspect component values, class probabilities, neighbors, duplicate groups, explanation codes and decisions by sample ID. This is traceable evidence-based explanation, not a claim that we implemented saliency maps, SHAP or formal causal explanations.

**Q: Is the project only a frontend?**  
**A:** No. The UI loads previously generated manifests, feature matrices, fitted detector models, selections, trained CNN checkpoints and saved predictions. The completed run manifest and actual artifacts establish the backend vertical slice.

**Q: Can you claim that every issue is found?**  
**A:** No. All injected exact copies were recovered in this benchmark, while label detection has false positives and degradation threshold recall is incomplete. We report family-specific metrics and limits rather than saying the dataset is fully corrected.

**Q: What is a result and what is a chosen setting?**  
**A:** Accuracies, measured signal/action counts, trust index, detector metrics and sample evidence are generated results. Seed, corruption rates, score weights, review cutoff, quality cutoffs, class cap and epoch budget are chosen settings. The 32–40% milestone label is a planning estimate. No illustrative result is presented as measured evidence in this guide.

# 9. Implemented Boundaries, Limitations and End-Sem Work

## 9.1 What the team may safely claim now

The repository contains an executed local CIFAR-10 vertical slice with stable identities, separated benchmark truth, frozen embeddings, multiple stored evidence signals, exact-family OOF protection, transparent priorities, basic class safeguards, conservative selection exports, three measured CNN conditions and artifact-driven Streamlit views. Sources and observed labels are preserved during repair. A frozen demo and review documentation exist.

## 9.2 What to avoid claiming

| Tempting statement | Repository-grounded replacement |
|---|---|
| “Cleaning improved accuracy.” | “It did not improve this preliminary run; we preserve and explain the measured result.” |
| “70.12% safe dataset.” | “70.12/100 heuristic audit index for this recipe.” |
| “The AI found 1,461 wrong labels.” | “Cleanlab flagged 1,461 occurrences; benchmark precision is about 31.55%.” |
| “Every similar image is a duplicate.” | “Only equal prepared pixel hashes support exact deduplication; high cosine similarity is context.” |
| “We automatically corrected labels.” | “The label overlay is empty; suspected labels remain observed labels.” |
| “Reversible repair includes full rollback history.” | “Sources and selection decisions are preserved; full history and restore workflows remain planned.” |
| “Training budgets are identical in all senses.” | “The recipe and epochs match; dataset size and optimizer update counts differ.” |
| “All arbitrary corrupt image files are handled end to end.” | “A decode-failure quality/policy branch exists, but the measured data have zero failures; embedding extraction can fail before quality scoring on an unreadable image.” |
| “New exports automatically produce new accuracy results.” | “The saved experiment trains v1; review exports require a separately linked evaluation.” |
| “The algorithms or weights are proven optimal.” | “They are explicit mid-sem choices requiring later baselines, sensitivity analysis and ablations.” |

Truth-isolation checks are useful contracts and source tests, not a formal proof against every possible leakage route. `signals_available` in consolidation lists the four expected signals; the scorer handles NaN explicitly, but there is no full fault-tolerant missing-detector execution framework. Version IDs are immutable by exporter convention, not protected against arbitrary external editing. Those boundaries should be explained without understating the completed work.

## 9.3 End-Sem work aligned with the four responsibilities

| Work remaining | Suggested lead / collaboration | Why it is needed |
|---|---|---|
| CIFAR-10N and real human label-noise evaluation | Pranav + Sanskar | Synthetic injected errors do not cover all naturally occurring mistakes |
| Validated custom dataset import/export and robust decode handling | Pranav + Abhishek + Krushnmegh | Current preparation supports the CIFAR benchmark, not arbitrary customer datasets |
| Alternative features, threshold/weight sensitivity and detector failure analysis | Sanskar + Abhishek | Current defaults and domain mismatch need evidence-driven assessment |
| Cleanlab-only, matched random-removal and stronger DataGuard baselines | Sanskar + Abhishek + Krushnmegh | Establish whether the integrated policy adds value over simpler alternatives |
| RELABEL, DEFER, RESTORE and append-only review events | Abhishek + Krushnmegh | Session overrides and empty overlays are only a basic review/export slice |
| Full parent history, reconstruction and rollback workflow | Abhishek | Current parent markers and preserved selections are not complete version history management |
| Budgeted/class-aware review allocation and richer safeguards | Abhishek + Sanskar | The simple ranked queue and class cap need stronger policy evaluation |
| Multiple paired seeds, matched training budgets, ablations and uncertainty reporting | Krushnmegh + all | One short run cannot establish causal benefit or reliable superiority |
| Final experiments, report/paper and reproducibility packaging | All | Turn an integrated prototype into defensible research conclusions |

These are remaining objectives, not claims of existing code. The current repository does not implement CIFAR-10N, FAISS, automatic relabeling, a full rollback interface, user authentication, multi-user review, custom import tooling or matched random-removal experiments.

# 10. Verification Record and Reviewer Evidence Index

## 10.1 What was verified for this document

During preparation, the inspection read the required documents, every Python source/script/page/test file, configs and dependency files, and the real artifact populations. It inspected fitted PCA/forest, cluster and OOF models; safely read the three CNN checkpoint state dictionaries; verified image files; checked evaluator annotations; and recomputed official-test accuracy, macro precision/recall/F1 and confusion matrices from all three prediction tables. The **49 artifacts recorded in the frozen manifest matched their SHA-256 hashes**.

The historical build evidence in [`QA_RESULTS.md`](QA_RESULTS.md), [`BUILD_STATUS.md`](../BUILD_STATUS.md) and both run manifests records **24 passing tests**. This documentation task did not rerun pytest, model training, artifact generation or UI exports: those operations can write fixtures, caches or artifacts and were outside the one-file scope. Read-only recomputation confirmed the measured results without changing implementation or benchmark files.

Useful tests to discuss include:

| Integrity property | Existing test / validation evidence |
|---|---|
| Neutral IDs, deterministic stratified membership and clean validation separation | `test_stable_neutral_ids`, `test_stratified_membership_and_validation_isolation` |
| Forbidden answer fields and detector source boundary | `test_forbidden_truth_columns` (seven parametrized cases), `test_detector_modules_do_not_access_truth` |
| Seeded corruption and preserved input image arrays | `test_corruption_reproducible_and_originals_preserved` |
| Artifact membership and row-shuffle-safe joins | `test_join_survives_shuffle_and_rejects_missing_ids` |
| Exact groups and self-neighbor exclusion | `test_duplicates_and_self_neighbor_removal` |
| Exact-family OOF and valid probabilities | `test_oof_duplicate_groups_and_provenance`; saved `oof_protocol.json` and validation report |
| Score reconstruction and explicit missingness | `test_scores_recompute_and_missing_is_explicit`; `test_stored_priority_recomputes` |
| Review safety, retention cap and immutable IDs | `test_duplicate_conflicts_and_anomalies_are_reviewed`, `test_routing_and_export_use_ids_after_row_shuffle`, `test_version_reconciliation_guard_and_immutability` |
| Complete frozen run and hash integrity | `test_full_subset_and_complete_frozen_manifest`, `test_frozen_artifact_checksums` |
| Matched recipes and prediction-derived results | `test_matched_recipes_and_recomputed_metrics`; evaluator validation |
| Actual dashboard values and review reason requirement | `test_dashboard_metrics_equal_artifacts_and_pages_load`, `test_review_session_decision_requires_reason` |

The measured-run tests skip when the frozen comparison is absent. A small fixture pass alone is not the same as a completed measured experiment.

## 10.2 Libraries actually used versus merely declared

| Dependency | Confirmed use in project code |
|---|---|
| PyTorch / Torchvision | CIFAR loading; frozen ResNet features; SmallCNN, data loaders, Adam, cross entropy and state-dictionary checkpoints |
| scikit-learn | PCA, Isolation Forest, MiniBatchKMeans, feature normalization, group-aware folds, StandardScaler, logistic regression and metrics |
| Cleanlab | OOF self-confidence label-quality scores and issue flags |
| NumPy / pandas | Seeded array operations, features/components, tables, ID joins and Parquet reads/writes |
| Pillow / OpenCV | PNG/image operations, Gaussian blur, image display/decoding, grayscale and Laplacian quality evidence |
| Joblib | Serialization of fitted detector/OOF models |
| PyYAML | Loading canonical configuration |
| Streamlit / Plotly | Local artifact-driven pages, review forms and interactive charts |
| matplotlib | Saved confusion matrices and reviewer figures |
| pytest / Streamlit AppTest | Existing integrity and measured UI checks |
| tqdm | Feature-extraction progress reporting |
| PyArrow | Installed Parquet engine used through pandas; no explicit direct import in project Python files |
| Pydantic | Declared/installed, but **not imported by the current project source**; contracts use custom pandas/NumPy validators |
| Python standard library | JSON, pathlib, hashlib, random, logging, datetime, argparse, platform and file-copy/error-handling utilities |

Dependency constraints live in [`requirements.txt`](../requirements.txt); [`requirements-lock.txt`](../requirements-lock.txt) records the prepared environment. The saved run reports Python 3.12.14 and CPU PyTorch 2.14.0. Declaring a package does not prove its algorithm was used. No paid model API, vector database or cloud GPU is part of this implementation.

## 10.3 Fast proof index

| Reviewer asks | Open this actual evidence |
|---|---|
| “Did it finish?” | [Frozen run manifest](../artifacts/midsem/demo_run/run_manifest.json), [build status](../BUILD_STATUS.md) |
| “How much data, and which split?” | [Data protocol](../artifacts/midsem/demo_run/manifests/data_protocol.json) and the three saved membership manifests |
| “Are answers isolated?” | [Contracts](../src/dataguard/contracts/schemas.py), [validators](../src/dataguard/contracts/validators.py), separate truth file and [validation report](../artifacts/midsem/demo_run/metrics/validation_report.json) |
| “Which features?” | [Extractor metadata](../artifacts/midsem/demo_run/embeddings/extractor.json) and [feature source](../src/dataguard/features/embeddings.py) |
| “Was label evidence held out?” | [OOF protocol](../artifacts/midsem/demo_run/evidence/oof_protocol.json), prediction table and [OOF implementation](../src/dataguard/detection/oof_predictions.py) |
| “Explain the score.” | [Priority implementation](../src/dataguard/scoring/priority_score.py), score table and [audit summary](../artifacts/midsem/demo_run/scores/audit_summary.json) |
| “What exactly was excluded?” | [Frozen v1 manifest](../artifacts/midsem/demo_run/versions/v1/dataset_version.json), decision/excluded/selected tables |
| “Were labels repaired?” | Empty frozen `versions/v1/label_overlay.parquet` and empty `label_overrides` in the manifest |
| “Where is the accuracy evidence?” | [Comparison JSON](../artifacts/midsem/demo_run/metrics/comparison.json), per-condition prediction tables, logs and checkpoints |
| “How good are the detectors?” | [Detector metrics](../artifacts/midsem/demo_run/metrics/detector_metrics.json), with occurrence-count caveats |
| “What does the app run?” | [Dashboard implementation](../app/components/dashboard.py) and the page entry files |
| “What remains?” | Section 9, [limitations](LIMITATIONS.md) and [progress report](MIDSEM_PROGRESS_REPORT.md) |

The team's defensible closing statement is: **“We have implemented and measured the full mid-sem vertical slice. We can trace data into evidence, priorities, selections and downstream evaluation. We preserve uncertain samples for review, report the actual negative cleaning result, and have a clear experimental plan for End-Sem.”**
