# DataGuard ML — Mid-Sem AI Build Specification
## 32–40% Working Project Milestone

> **Purpose:** This file is meant to be placed inside the DataGuard ML repository and given directly to an AI coding IDE/agent such as Codex, Antigravity, Cursor, Claude Code, or a similar coding assistant.
>
> The AI must treat this file as an **implementation contract**, not as a report-writing prompt.
>
> The goal is to build a **real, demonstrable 32–40% project milestone** for the Mid-Sem review. The AI must create code, folders, configurations, tests, generated artifacts, and a working Streamlit demo in the exact staged order below.

---

# 0. Project Identity

**Project Name:** DataGuard ML  
**Recommended Subtitle:** Evidence-Guided Image Dataset Auditing and Reversible Repair  
**Department:** CSE (AI & ML), VIT Pune  
**Semester:** 5  
**Group:** A2  

### Team

| Member | Ownership |
|---|---|
| Pranav Bhandare | Dataset pipeline, data integrity, controlled corruption |
| Sanskar Bhandari | Feature extraction, duplicate/anomaly/label evidence |
| Abhishek Bhangdiya | Risk scoring, cleaning decisions, dataset versioning |
| Krushnmegh Chakke | CNN evaluation, metrics, Streamlit integration |

---

# 1. What the AI is Expected to Build

The Mid-Sem project is **not** a mockup and is **not** a frontend-only demo.

The AI must create a small but complete vertical slice:

```text
CIFAR-10
    ↓
deterministic subset + stable IDs
    ↓
controlled corruption
    ↓
hidden benchmark truth separated from detector-visible data
    ↓
image embeddings
    ↓
duplicate / anomaly / label evidence
    ↓
sample-level risk / priority score
    ↓
basic review / quarantine / deduplicate decision
    ↓
cleaned dataset version
    ↓
small CNN comparison
    ↓
Streamlit dashboard reading real artifacts
```

The final Mid-Sem demo must allow the team to honestly say:

> We built the data foundation, simulated controlled dataset problems, created real model/data evidence, ranked suspicious images, created a first cleaned dataset version, trained comparison models, and connected those outputs to a working interface.

---

# 2. Strict AI Behaviour Rules

The coding agent must follow these rules.

## 2.1 Do not skip stages

Do **not** start with UI polish.

The required order is:

```text
Repository
→ Contracts
→ Data
→ Corruption
→ Embeddings
→ Detection
→ OOF label evidence
→ Evidence table
→ Scoring
→ Cleaning
→ Evaluation
→ Streamlit
→ Review preparation
```

## 2.2 Never fabricate results

Do not hard-code:

- accuracy
- F1
- risk scores
- trust scores
- issue counts
- duplicate counts
- anomaly counts
- model comparisons

All such values must come from generated artifacts.

## 2.3 No ground-truth leakage

The detector must never receive:

- `reference_label`
- original hidden clean label
- injected corruption type
- corruption flag
- corruption family ID
- answer key

These may exist only under:

```text
data/evaluator_only/
```

and may only be imported by evaluator modules.

## 2.4 Preserve originals

Never overwrite original images or original observed labels.

Repairs should be represented as:

- decisions
- overlays
- manifests
- exported versions

## 2.5 Mid-Sem means working vertical slice

Do not attempt every final feature.

The following are **not required for Mid-Sem**:

- full CIFAR-10N experiment suite
- multi-user authentication
- enterprise deployment
- production cloud backend
- LLM chatbot
- patent prototype
- full backdoor attack defence
- multi-modal data
- dozens of detectors
- final paper-quality experiments

---

# 3. Expected Repository Structure

Create exactly one integrated repository.

```text
DataGuard-ML/
│
├── README.md
├── AGENTS.md
├── MIDSEM_BUILD_SPEC.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── .env.example
│
├── configs/
│   ├── midsem.yaml
│   ├── data.yaml
│   ├── corruption.yaml
│   ├── detection.yaml
│   ├── scoring.yaml
│   └── training.yaml
│
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── evaluator_only/
│
├── artifacts/
│   └── midsem/
│       ├── manifests/
│       ├── embeddings/
│       ├── evidence/
│       ├── scores/
│       ├── versions/
│       ├── models/
│       ├── predictions/
│       ├── metrics/
│       ├── plots/
│       └── logs/
│
├── src/
│   └── dataguard/
│       ├── __init__.py
│       ├── contracts/
│       │   ├── schemas.py
│       │   └── validators.py
│       ├── data/
│       │   ├── load_cifar10.py
│       │   ├── build_subset.py
│       │   ├── sample_ids.py
│       │   ├── splits.py
│       │   └── corrupt.py
│       ├── features/
│       │   └── embeddings.py
│       ├── detection/
│       │   ├── exact_duplicates.py
│       │   ├── similarity.py
│       │   ├── anomaly.py
│       │   ├── clustering.py
│       │   ├── oof_predictions.py
│       │   └── label_issues.py
│       ├── evidence/
│       │   └── build_evidence.py
│       ├── scoring/
│       │   ├── components.py
│       │   ├── priority_score.py
│       │   └── trust_score.py
│       ├── repair/
│       │   ├── policy.py
│       │   ├── preview.py
│       │   └── export_version.py
│       ├── evaluation/
│       │   ├── cnn.py
│       │   ├── train.py
│       │   ├── metrics.py
│       │   └── compare.py
│       └── utils/
│           ├── config.py
│           ├── hashing.py
│           ├── logging.py
│           ├── paths.py
│           └── seed.py
│
├── app/
│   ├── Home.py
│   ├── pages/
│   │   ├── 1_Dataset_Overview.py
│   │   ├── 2_Evidence_Explorer.py
│   │   ├── 3_Review_and_Repair.py
│   │   └── 4_Experiment_Comparison.py
│   └── components/
│
├── scripts/
│   ├── prepare_midsem_data.py
│   ├── run_midsem_detection.py
│   ├── build_midsem_version.py
│   ├── train_midsem_models.py
│   └── run_midsem_all.py
│
├── tests/
│   ├── test_ids.py
│   ├── test_split_integrity.py
│   ├── test_truth_isolation.py
│   ├── test_artifact_joining.py
│   ├── test_duplicate_grouping.py
│   ├── test_score_reproducibility.py
│   └── test_version_export.py
│
└── docs/
    ├── MIDSEM_DEMO_SCRIPT.md
    ├── MIDSEM_RESULTS.md
    ├── DATA_CONTRACT.md
    └── LIMITATIONS.md
```

---

# 4. Dependency Set

Use free/open-source libraries.

Minimum stack:

```text
python
torch
torchvision
scikit-learn
cleanlab
numpy
pandas
pyarrow
Pillow
opencv-python
streamlit
plotly
matplotlib
joblib
PyYAML
pydantic
pytest
tqdm
```

Optional only if needed:

```text
faiss-cpu
```

Do not require:

- paid database
- paid vector database
- paid LLM
- OpenAI API
- FastRouter API
- cloud GPU

The core Mid-Sem project must run without them.

---

# 5. Configuration First

Before implementing ML logic, create configuration files.

## `configs/midsem.yaml`

Suggested values:

```yaml
run_name: midsem_v1
seed: 42

dataset:
  name: cifar10
  subset_size: 5000
  stratified: true

splits:
  train_ratio: 0.8
  validation_ratio: 0.2

corruption:
  label_flip_rate: 0.10
  exact_duplicate_rate: 0.05
  degraded_image_rate: 0.05

features:
  backbone: resnet18
  pretrained: true
  batch_size: 128

detection:
  top_k_neighbors: 10
  anomaly_method: isolation_forest
  clustering_method: minibatch_kmeans
  oof_folds: 3

scoring:
  label_weight: 0.45
  anomaly_weight: 0.25
  duplicate_weight: 0.15
  quality_weight: 0.15

review:
  max_auto_exclusion_fraction_per_class: 0.10

training:
  epochs: 5
  batch_size: 128
  learning_rate: 0.001
  seeds: [42]
```

Values are development defaults, not scientific conclusions.

---

# 6. Shared Data Contracts — Implement Before Anything Else

## 6.1 Observable sample table

Create:

```text
artifacts/midsem/manifests/samples.parquet
```

Required columns:

```text
sample_id
source_index
observed_label
split
relative_path_or_source_ref
content_hash
```

Must not include:

```text
reference_label
corruption_type
was_corrupted
original_label
```

## 6.2 Hidden benchmark truth

Create:

```text
data/evaluator_only/midsem_truth.parquet
```

Columns:

```text
sample_id
reference_label
issue_types
corruption_parameters
source_sample_id
```

Only evaluation modules may read this.

## 6.3 Embedding index

```text
sample_id
embedding_row
extractor_name
extractor_version
preprocessing_hash
```

## 6.4 Evidence table

```text
sample_id
label_quality
label_inconsistency
anomaly_severity
duplicate_evidence
quality_severity
cluster_id
nearest_neighbor_ids
nearest_neighbor_similarities
signals_available
```

## 6.5 Score table

```text
sample_id
L
A
D
Q
priority_score
suggested_action
score_version
```

## 6.6 Dataset version manifest

```text
version_id
parent_version_id
created_at
source_run_id
selected_sample_ids
label_overrides
excluded_sample_ids
decision_summary
config_hash
```

---

# 7. Stage A — Repository Bootstrap

The AI should create:

1. repository folders
2. Python package structure
3. config loader
4. path helper
5. logging helper
6. deterministic seed helper
7. `.gitignore`
8. tests folder
9. placeholder README

## `.gitignore`

Must exclude:

```text
data/raw/
data/interim/
data/processed/
data/evaluator_only/
artifacts/
*.pt
*.pth
*.npy
*.npz
.env
__pycache__/
.pytest_cache/
.streamlit/secrets.toml
```

## Acceptance

Run:

```bash
python -m pytest
```

No import errors.

---

# 8. Stage B — Load CIFAR-10

Implement using `torchvision.datasets.CIFAR10`.

Rules:

- train split is used to build audit pool
- official test split remains untouched
- download automatically if missing
- do not manually duplicate CIFAR files inside Git
- normalize class labels to canonical 0–9 order
- create a human-readable class-name mapping

Create stable `sample_id`.

Example pattern:

```text
cifar10_train_00001234
```

IDs must not reveal corruption status.

---

# 9. Stage C — Build Mid-Sem Subset

Create a deterministic stratified subset of **5,000 training images**.

Target:

```text
500 images per class
```

Use seed `42`.

Save membership to:

```text
artifacts/midsem/manifests/subset_manifest.parquet
```

Never regenerate subset implicitly without saving the membership.

---

# 10. Stage D — Controlled Corruption

Implement 3 issue families only.

## 10.1 Label flips

Randomly select approximately 10% of audit samples.

Rules:

- replacement label must differ from original/reference label
- observed label becomes corrupted label
- reference label goes only to evaluator truth

## 10.2 Exact duplicates

Append approximately 5% duplicates.

Rules:

- duplicate occurrence gets a new neutral `sample_id`
- image content is identical
- source relation exists only in evaluator metadata
- detector must discover duplication through content/similarity

## 10.3 Image degradation

Apply simple visible transformations to approximately 5%.

Allowed examples:

- Gaussian blur
- brightness shift
- additive noise

Do not automatically treat all degradation as removal-worthy.

Save corruption config and seed.

---

# 11. Stage E — Truth Isolation Test

Create an automated test that scans detector-visible dataframes.

It must fail if any of these appear:

```text
reference_label
original_label
corruption_type
issue_types
was_corrupted
injected_family_id
```

The AI must not proceed until this test passes.

---

# 12. Stage F — Frozen CNN Embeddings

Use pretrained ResNet-18 initially.

Procedure:

1. load official torchvision pretrained weights
2. set model to eval mode
3. remove final classification head
4. use documented preprocessing
5. resize CIFAR images as required
6. process in batches
7. cache embeddings
8. save sample-to-row mapping

Artifacts:

```text
artifacts/midsem/embeddings/embeddings.npy
artifacts/midsem/embeddings/embedding_index.parquet
```

Do not use labels during embedding extraction.

---

# 13. Stage G — Exact Duplicate Detection

Hash decoded RGB pixel content and image shape.

Output:

```text
duplicate_group_id
sample_id
representative_id
group_size
```

For same pixels + same observed label:

- mark redundant copies as duplicate candidates

For same pixels + conflicting observed labels:

- mark as review-required

Do not silently decide which label is correct.

---

# 14. Stage H — Near Similarity

Normalize embeddings.

For Mid-Sem:

- chunked cosine similarity is enough
- use FAISS only if implementation remains simple

For every sample store:

```text
top_k_neighbor_ids
top_k_similarities
```

Self-neighbor must be excluded.

Similarity is evidence, not proof.

---

# 15. Stage I — Anomaly Evidence

Recommended:

```text
PCA (optional)
→ IsolationForest
```

Requirements:

- output continuous anomaly score
- normalize so larger = more suspicious
- save fitted transform/model
- do not tell IsolationForest the true corruption rate as the answer

Artifact:

```text
artifacts/midsem/evidence/anomaly.parquet
```

---

# 16. Stage J — Clustering Context

Use:

```text
MiniBatchKMeans
```

Purpose:

- visualization
- inspect visual neighborhoods
- provide context

Do not use cluster ID alone to delete a sample.

Store:

```text
sample_id
cluster_id
distance_to_centroid
```

---

# 17. Stage K — Out-of-Fold Label Evidence

This is a critical stage.

Do not compute label quality using predictions from a model trained on that same sample.

Process:

```text
embeddings
→ duplicate-aware / group-aware folds
→ train lightweight classifier on folds
→ predict held-out fold
→ concatenate held-out probabilities
→ Cleanlab label-quality estimation
```

For Mid-Sem, use:

```text
3 folds
multinomial logistic regression
```

If exact duplicates are detected, keep duplicate family together in one fold.

Output:

```text
sample_id
fold_id
observed_label
p_class_0
...
p_class_9
```

Validate:

```text
sum(probabilities) ≈ 1
```

Then compute label-quality evidence.

---

# 18. Stage L — Consolidated Evidence Table

Join by `sample_id`, never row number.

Create:

```text
artifacts/midsem/evidence/evidence.parquet
```

Each sample should expose:

- observed label
- top probable label
- model disagreement
- label quality
- anomaly severity
- duplicate evidence
- image-quality evidence
- cluster
- nearest neighbors
- explanation codes

Example explanation codes:

```text
LABEL_MODEL_DISAGREEMENT
EXACT_DUPLICATE
POSSIBLE_NEAR_DUPLICATE
HIGH_ANOMALY
LOW_IMAGE_QUALITY
LABEL_CONFLICT_IN_DUPLICATE_GROUP
```

---

# 19. Stage M — Mid-Sem Priority / Risk Score

Use a transparent heuristic.

Suggested initial formula:

```text
R = 100 × (
    0.45 × L
  + 0.25 × A
  + 0.15 × D
  + 0.15 × Q
)
```

where:

```text
L = label inconsistency
A = anomaly severity
D = duplicate evidence
Q = image-quality severity
```

Requirements:

- every component mapped to [0,1]
- save raw components
- save score version
- missing components must remain explicitly unavailable
- never invent missing values as zero without flag

The score is a **review priority**, not probability of corruption.

---

# 20. Stage N — Dataset Trust Score

If synopsis terminology requires it, calculate:

```text
Trust = 100 × (1 - mean(priority_score / 100))
```

UI label:

```text
Dataset Trust Score — heuristic audit index
```

Display limitations.

Never describe it as:

```text
76% probability dataset is safe
```

---

# 21. Stage O — Basic Mid-Sem Repair Policy

Mid-Sem actions:

```text
KEEP
REVIEW
DEDUPLICATE
QUARANTINE
```

Rules:

### Exact duplicate, same observed label
Keep one representative, exclude redundant copies in exported version.

### Duplicate label conflict
Send to review.

### High label inconsistency
Send to review; do not auto-relabel for Mid-Sem.

### Severe decode failure
Quarantine.

### Anomaly only
Review, not delete.

---

# 22. Stage P — Class Retention Preview

Before committing cleaned version, calculate:

```text
original class counts
retained class counts
excluded per class
excluded percentage per class
```

Add warning when a class would lose too many samples.

Default development safeguard:

```text
10% maximum automatic exclusion per class
```

This is a configurable engineering default.

---

# 23. Stage Q — Export Mid-Sem Dataset Version

Create:

```text
artifacts/midsem/versions/v1/
```

Include:

```text
dataset_version.json
selected_samples.parquet
label_overlay.parquet
excluded_samples.parquet
decision_manifest.parquet
```

Do not copy all images unless needed.

Prefer references to source data plus selected IDs.

---

# 24. Stage R — CNN Comparison

For Mid-Sem, run three conditions:

1. original-reference subset
2. corrupted subset
3. DataGuard-cleaned subset

Use same:

- CNN architecture
- optimizer
- preprocessing
- validation split
- test/evaluation split
- training budget

Save:

```text
model checkpoint
predictions
metrics.json
confusion_matrix.png
training_log.csv
```

Metrics:

```text
accuracy
macro precision
macro recall
macro F1
per-class recall
```

Do not overclaim one-seed results.

Mid-Sem can label them:

```text
preliminary subset results
```

---

# 25. Stage S — Streamlit App

Only build the UI after artifacts exist.

Required pages:

## Page 1 — Dataset Overview

Show:

- dataset name
- subset size
- observed class counts
- issue counts
- heuristic trust index
- current version
- run ID

## Page 2 — Evidence Explorer

Show:

- selected image
- observed label
- most probable class
- label quality
- anomaly signal
- duplicate evidence
- top neighbors
- explanation codes

## Page 3 — Review & Repair

Show:

- ranked suspicious samples
- sample image
- reason for flag
- KEEP / REVIEW / DEDUPLICATE / QUARANTINE
- class-count preview
- export version button

Mid-Sem may use local session actions if persistent review events are not yet complete.

## Page 4 — Experiment Comparison

Show actual saved metrics:

```text
Original
Corrupted
DataGuard-cleaned
```

Also show:

- confusion matrices
- per-class chart
- result disclaimer: preliminary subset evaluation

---

# 26. Stage T — Mid-Sem Demo Data

Before review day, generate and freeze one known-good demo run:

```text
artifacts/midsem/demo_run/
```

It should contain all artifacts needed by the UI.

Do not run full ML training live during faculty review.

The UI should load the frozen measured run instantly.

---

# 27. Stage U — Mid-Sem Automated Tests

Minimum tests:

### Identity

- IDs unique
- row shuffle does not break joins

### Truth isolation

- evaluator-only columns absent from detector artifacts

### Splits

- test split untouched
- no duplicate family crosses OOF folds where grouping is known

### Probabilities

- class order stored
- row probabilities sum to 1

### Scores

- score recomputable

### Version

- selected + excluded reconcile with source population

### UI artifact integrity

- displayed metrics equal saved metrics

---

# 28. Stage V — Documentation AI Must Create

Generate these files:

```text
README.md
docs/DATA_CONTRACT.md
docs/MIDSEM_RESULTS.md
docs/MIDSEM_DEMO_SCRIPT.md
docs/LIMITATIONS.md
```

## README must contain

- project idea
- problem
- architecture
- installation
- command sequence
- screenshots after app is ready
- what is implemented
- what is planned for End-Sem

Do not claim unimplemented features.

---

# 29. Required One-Command Mid-Sem Flow

Create:

```bash
python scripts/run_midsem_all.py
```

Expected stages:

```text
1. validate environment
2. download/load CIFAR-10
3. build subset
4. create controlled corruption
5. isolate truth
6. extract/cache embeddings
7. run evidence modules
8. compute OOF label evidence
9. consolidate evidence
10. score samples
11. build cleaned version
12. train preliminary comparison models
13. compute metrics
14. generate plots
15. validate artifacts
```

Support skipping already-completed cached steps.

---

# 30. Exact Mid-Sem Review Story

The faculty demo should happen in this order.

## Step 1 — Explain problem

Show a few examples:

```text
wrong label
duplicate image
degraded / unusual image
```

Explain why blindly training on them can be problematic.

## Step 2 — Show dataset setup

Show:

```text
CIFAR-10
5,000-image deterministic subset
stable sample IDs
separate evaluation/test data
```

## Step 3 — Show corruption benchmark

Show:

```text
controlled label flips
duplicates
degradation
```

Important sentence:

> The corruption answer file is kept outside the detector and is used only to evaluate whether our detector works.

## Step 4 — Show embeddings / evidence

Open one suspicious image.

Show:

```text
nearest neighbors
label disagreement
anomaly severity
duplicate evidence
```

## Step 5 — Show scoring

Explain:

> The score is used for prioritization, not as proof that an image is bad.

## Step 6 — Show cleaning preview

Show class counts before/after.

Show a duplicate removed while retaining one representative.

## Step 7 — Show preliminary model comparison

Show real metrics.

Call them:

```text
preliminary subset results
```

## Step 8 — Show Streamlit

Now show frontend.

The frontend is evidence that modules have been integrated, not the project itself.

## Step 9 — Explain final-semester work

State planned additions:

```text
CIFAR-10N
real human-noise evaluation
review queue
relabel/defer/restore
immutable version history
rollback
matched baselines
class-retention guards
review-budget experiments
custom import/export
full experiments
paper
patentability study
```

---

# 31. What 32–40% Completion Actually Means

Mid-Sem is accepted as approximately 32–40% only if:

### Foundation complete
- repository
- contracts
- loader
- stable IDs
- reproducible subset
- truth isolation

### Detection core works
- embeddings
- duplicates
- anomaly
- OOF label evidence
- evidence table

### Decision core begins
- heuristic score
- basic cleaning policy
- one exported cleaned version

### Evaluation slice exists
- preliminary 3-condition comparison

### Integration exists
- functional Streamlit reading real artifacts

What remains for End-Sem is depth, reliability, human review, stronger evaluation, version history, import/export and research analysis.

---

# 32. Mid-Sem Exit Checklist

The AI must not mark Mid-Sem complete unless all are true:

```text
[ ] repository installs
[ ] tests pass
[ ] CIFAR-10 downloads/loads
[ ] 5k subset is deterministic
[ ] stable sample IDs created
[ ] hidden truth is isolated
[ ] corruption reproducible
[ ] embeddings cached
[ ] exact duplicates detected
[ ] similarity retrieval works
[ ] anomaly scores generated
[ ] OOF predictions generated
[ ] Cleanlab label evidence generated
[ ] evidence table generated
[ ] risk / priority score generated
[ ] trust index generated
[ ] cleaned version exported
[ ] class-count preview works
[ ] 3-condition CNN comparison completes
[ ] predictions and metrics saved
[ ] confusion matrices generated
[ ] Streamlit loads real artifacts
[ ] evidence explorer works
[ ] comparison page works
[ ] README reflects actual status
[ ] demo run frozen
[ ] demo script prepared
[ ] no fake numbers exist anywhere
```

---

# 33. AI Execution Instruction

When this file is provided to a coding agent, the agent must:

1. inspect the current repository first;
2. compare existing files against this specification;
3. preserve working code where correct;
4. create missing folders/modules;
5. implement checkpoints in order;
6. run tests after each checkpoint;
7. never jump to the final UI before artifact generation works;
8. use cached artifacts to avoid repeated work;
9. keep a progress section in `BUILD_STATUS.md`;
10. stop and report actual failures instead of fabricating successful outputs.

The agent should update:

```text
BUILD_STATUS.md
```

after each completed stage with:

```text
Stage
Files created
Files modified
Command run
Test result
Artifacts produced
Known limitations
Next stage
```

---

# 34. Final Instruction to the AI

Build the smallest scientifically defensible version first.

Do not optimize for visual impressiveness until:

```text
data → evidence → score → cleaned version → evaluation
```

works correctly.

The Mid-Sem reviewer should be able to trace one sample from raw dataset to evidence, decision, exported version and model comparison.

That traceability is the key proof that DataGuard ML is genuinely implemented rather than merely designed.
