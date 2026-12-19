# End-Sem workflows

Run commands from the repository root with the project environment active.
Generated inputs and results live in ignored `data/` and `artifacts/endsem/`.
The frozen `artifacts/midsem/demo_run/` is read only.

## Review and custom data

```bash
streamlit run app/Home.py
```

Open **My Dataset** to select or import data, run **Data Check**, then open **Clean & Review**. Choose how many training samples to review, inspect an image, record
your name and reason, and preview the class-level impact before saving. Saved
versions contain immutable state, lineage and event logs under the selected run's
`endsem_versions/<version>/` directory (or `artifacts/endsem/versions/<dataset>/endsem_versions/<version>/` for custom data). **History & Help**
can create a new restored version and export selected images/effective
labels without changing source images.

In the app, upload one ZIP. Class folders, an embedded CSV/TSV, or an unlabeled image collection can be recognized; an external labels CSV is optional. Review the detected title, split, label source and preview before validation. See [Smart dataset import](SMART_DATASET_IMPORT.md) for supported structures and safeguards. For the separate command-line importer, provide an image folder or ZIP and a CSV with `relative_path,observed_label`:

```bash
python scripts/endsem_review.py import-custom path/to/images path/to/labels.csv my_dataset
```

The current custom audit checks exact-byte copies and image quality, then attempts frozen ResNet-18 embeddings, cosine similarity, PCA/Isolation Forest unusualness, visual context, grouped out-of-fold logistic regression and Cleanlab label evidence when class labels exist. Checks that cannot run are recorded as unavailable or failed; available priority components are renormalized. This audit does not report detector precision or model accuracy without independent reference annotations. The importer accepts variable image dimensions and class counts for audit; the current SmallCNN recipe requires 32×32 RGB and ten classes. The smart UI normalizes accepted ZIP structures to the canonical import contract used by the command-line path.

CLI review remains available:

```bash
python scripts/endsem_review.py queue --budget 100
python scripts/endsem_review.py preview decisions.json
python scripts/endsem_review.py commit decisions.json --version-id reviewed_v1
python scripts/endsem_review.py rollback --parent reviewed_v1 --restore observed_v0 --version-id restored_v2 --actor name --reason "Undo decision"
```

Use `--samples` and `--state-root` to target a custom import and its separate
version directory. Each decision requires `sample_id`, `action`, `actor`,
`reason`; `RELABEL` also requires integer `new_label`.

## CIFAR-10N

Download `CIFAR-10_human.pt` from the [official UCSC-REAL data directory](https://github.com/UCSC-REAL/cifar-10-100n/tree/main/data)
to ignored `data/raw/CIFAR-10_human.pt`. The loader uses
`torch.load(weights_only=True)` with a narrow NumPy allowlist and rejects any
`clean_label` array that differs from local torchvision CIFAR-10 at any index.
Do not use the TensorFlow reordered file with torchvision image order.

```bash
python scripts/prepare_cifar10n.py --variant aggregate --run-name aggregate_smoke_10 --smoke-per-class 10
python scripts/run_cifar10n_smoke.py aggregate_smoke_10
```

Variants: `aggregate`, `worst`, `random1`, `random2`, `random3`. The full
40k/5k/5k split is recorded even for a small smoke audit. Visible samples
and images are in `artifacts/endsem/cifar10n/<run_name>/` and
`data/processed/endsem_cifar10n/<run_name>/`. Correct/reference labels and
issue flags are only in `data/evaluator_only/endsem/<run_name>_truth.parquet`.
Detectors read visible data; a separate evaluator joins truth by ID afterward.
Scripts refuse to overwrite an existing run.

## Comparisons and compute budget

```bash
python scripts/prepare_endsem_baselines.py
python scripts/run_review_budget_smoke.py
python scripts/run_ablation_smoke.py
python scripts/run_training_budget_smoke.py
```

The default baseline command uses the historical saved Mid-Sem version as
an automatic selection input and writes new baseline states under
`artifacts/endsem/baselines/midsem_saved_smoke/`. Random and Cleanlab-only
remove the same count **per observed class**. Cleanlab ranks by lowest
out-of-fold self-confidence. Neither selection reads evaluator truth.

`TrainingBudget(optimizer_updates=...)` ensures each condition/seed executes
the same number of optimizer steps. Validation is logged at fixed update
intervals and the test set is evaluated once at the end. Per-seed metrics,
predictions, checkpoints, logs and confusion plots are written before mean
and sample-SD aggregation. Single-seed SD is undefined. A final comparison
uses the predeclared `configs/endsem_final.yaml` budget and three paired seeds;
the two-update smoke is only an execution check.

Review-budget and ablation scripts use hidden issue flags **only inside
evaluator scripts**. Historical smoke outputs concern the frozen 5,250-entry
synthetic audit. The final synthetic reports use the fresh 42,000-entry run.

## Final mixed-issue benchmark

Use a new run name for a new scientific protocol. These stages refuse to
overwrite saved outputs; the frozen Mid-Sem run is never an output target.

```bash
python scripts/run_endsem_final.py --stage preflight --run-name mixed_issues_v1
python scripts/run_endsem_final.py --stage prepare --run-name mixed_issues_v1
python scripts/run_endsem_final.py --stage detect --run-name mixed_issues_v1
python scripts/run_endsem_final.py --stage version --run-name mixed_issues_v1
python scripts/run_endsem_final.py --stage metrics --run-name mixed_issues_v1
python scripts/prepare_endsem_baselines.py --run artifacts/endsem/final/mixed_issues_v1 --automatic-version midsem_v1 --output artifacts/endsem/final/mixed_issues_v1/baselines
python scripts/run_oracle_review.py --run-name mixed_issues_v1 --budget 100
python scripts/run_final_review_studies.py --run-name mixed_issues_v1
python scripts/run_budget_downstream.py --budget 25
python scripts/run_budget_downstream.py --budget 50
python scripts/run_budget_downstream.py --budget 100
python scripts/run_budget_downstream.py --budget 250
python scripts/run_budget_downstream.py --budget 500
python scripts/run_budget_downstream.py --aggregate
```

The preparation uses 40,000 audit-source images, 5,000 separate detector
development images, 5,000 model-validation images, and the untouched official
10,000-image test set. Controlled copies increase the observable audit to
42,000 entries. The source split indices, visible records, and isolated
evaluator truth are saved separately. Detection reads only visible records.
The final automatic version starts from those records and excludes exact
redundant occurrences without silently changing labels.

`run_oracle_review.py` creates an **evaluator-assisted simulation**, not human
review. It uses isolated truth to relabel reference-confirmed injected flips
within a predeclared queue, records every action, and defers other selected
candidates. It must never be presented as a human-reviewed result. For actual
human decisions, choose **Final CIFAR-10 benchmark** in the Streamlit Audit
Workspace, start from **Automatic selection**, inspect images, enter the
reviewer name and reason, and save a separate version. The observable
[`top-100 handoff`](../review_assets/endsem/top100_human_review_queue.csv)
contains no evaluator answers.

The five budget-specific downstream runs are **exploratory**, using one paired
seed (42), the same 800-update training recipe and evaluator-confirmed label
corrections within each fixed queue. They are not a human-review study or a
three-seed significance result. Their state snapshots and correction events
are saved separately from the main reviewed version.

Train each of the six conditions with seeds `42`, `123`, and `777` using the
same predeclared 800 optimizer updates, SmallCNN, normalization, validation
membership, and official test set. For example:

```bash
python scripts/train_endsem_final.py --run-name mixed_issues_v1 --condition observed --seed 42
python scripts/train_endsem_final.py --run-name mixed_issues_v1 --aggregate
```

The remaining condition names are `clean_reference`, `random_matched`,
`cleanlab_only`, `dataguard_automatic`, and `oracle_assisted_reviewed`.
Aggregation refuses incomplete sets and checks prediction-derived metrics,
paired seeds, architecture, preprocessing, update budget, split identity, and
per-class matched exclusions. Complete per-seed outputs are validated and
reused on retry; partial outputs are preserved for investigation.

## Full CIFAR-10N human-label evaluation

The five variants use the same deterministic 40,000-image audit split, but
each has independent noisy labels, OOF label analysis and evaluator metrics.
The official label file must pass image-order alignment. Embeddings can be
reused only after ordered sample IDs and content hashes match; the cache also
checks its extractor input hash.

```bash
python scripts/prepare_cifar10n.py --group final --variant aggregate --run-name aggregate
python scripts/run_cifar10n_smoke.py aggregate --group final
python scripts/prepare_cifar10n.py --group final --variant worst --run-name worst --reuse-images-from aggregate
python scripts/run_cifar10n_smoke.py worst --group final --reuse-embeddings-from aggregate
```

Repeat the last two commands with `random1`, `random2`, and `random3`. The
`run_cifar10n_smoke.py` filename predates full runs; `--group final` plus a
40,000-entry input writes a `final_full_audit` report under
`artifacts/endsem/cifar10n/final/<variant>/`. Correct labels remain under
`data/evaluator_only/endsem/final_<variant>_truth.parquet`.

## Package and validate final results

After all 18 paired model runs and five CIFAR-10N variants complete:

```bash
python scripts/build_endsem_report.py
python scripts/validate_endsem_final.py
python -m pytest -q
```

`artifacts/endsem/final/report/` contains measured JSON/CSV outputs, source
hashes, plots and a machine-readable validation record. Generated data,
model weights and artifacts are ignored by Git; preserve the local artifact
bundle or regenerate it before opening final result panels on another host.
The report labels the budget-specific curve as exploratory and records the
lack of a human-reviewed version, component-specific downstream models, and
a significance test.
