# DataGuard ML: final product UX rebuild

## Why the interface changed

The earlier Streamlit navigation presented dataset context, evidence, versions, review and benchmark analysis as peer-level research pages. A first-time user had to infer the order of operations and could mistake the saved CIFAR-10 benchmark for a result on an uploaded dataset. The current interface starts with a concrete task: check an image dataset, preview safe changes, and download a separate version. Research remains accessible but is explicitly secondary.

The original UX rebuild was a frontend and UI-test change. The later product-completion pass extended only the truth-free custom-upload audit and importer behavior. Saved benchmark predictions, training, metrics, truth separation and frozen artifacts remain unchanged.

## Product mental model and normal journey

The primary navigation is **Home → My Dataset → Data Check → Clean & Review → Downloads**. **History & Help** supports reopening and restoring versions. **Research & Validation** contains controlled experiments and technical explanations.

1. **Home:** the main action is **Audit My Dataset**. The page explains the six-step journey and source preservation. The demo/research link is secondary; no benchmark accuracy appears here.
2. **My Dataset:** the user uploads one dataset ZIP or opens a saved dataset. Class folders, embedded CSV/TSV labels, an optional external CSV and unlabeled images are supported by the later smart importer; see [Smart dataset import](SMART_DATASET_IMPORT.md). The UI normalizes the selected interpretation to the existing import contract (`relative_path,observed_label`). Import validation is atomic: a bad path, image, or reused dataset ID stops the import and shows a correction message; there is no partial accepted set. Only selected images are imported. The source ZIP is not edited.
3. **Data Check:** a new upload receives exact-byte duplicate and image-quality checks, then attempts frozen ResNet-18 features, visual similarity, PCA/Isolation Forest unusualness, visual context and grouped out-of-fold logistic-regression/Cleanlab label checks. Each check's availability is recorded. The page reports real findings, distinguishes them from confirmed errors, and offers a single next step. Uploaded data has no hidden ground truth or classifier result.
4. **Clean & Review:** **Safe fixes** previews the before/after selection and exact-copy removal. For custom uploads, the UI proposes only byte-identical, same-label copies, keeps a matching copy, and respects the backend's 10% per-class exclusion safeguard. The version store revalidates every decision. The demo opens its existing saved automatic version. An automatic version can be created without manual review when changes exist. **Optional review** shows the image, observed class, model suggestion if available, evidence, priority, matching or similar images, and a separate human decision. Review priority is an inspection order, not an error probability. Relabel reveals a new-class field only when selected. Decisions are persisted locally as drafts until the user creates a reviewed version. Skipping review downloads the active version, with an explicit warning if it is still the original.
5. **Downloads:** the page distinguishes original, automatic, reviewed and restored selections. It never calls an unchanged original “clean.” The user prepares and downloads a ZIP with selected images, numeric `labels.csv` for compatibility, human-readable `labels_readable.csv`, version manifest, `review_events.jsonl` and `audit_report.json`. A separate **Download Audit Report** action is available without preparing the ZIP. The page states retained, excluded and relabeled counts from the active version and warns that an uploaded dataset has no measured classifier accuracy.
6. **History & Help:** versions are listed in plain language with lineage and change counts. A restore operation creates a new version through the existing rollback API; it does not overwrite the original or an older version.

The dataset and version are also reflected in the page URL for refresh and direct-link recovery. Review drafts are saved atomically under ignored local `artifacts/endsem/review_drafts/`; creating a reviewed version persists its events in an immutable version and clears its draft. This local app has no user accounts, so clients opening the same dataset/version share a draft.

## Demo and research journey

**Try Demo Dataset** uses the saved CIFAR-10 final run and its measured audit; it does not retrain a model. **Research & Validation** separates the final three-seed benchmark, CIFAR-10N human-label-noise evaluation, review-budget study, evidence-component ablation, archived Mid-Sem experiment and technical method. The controlled final result is loaded from the saved aggregate: 57.48% observed mean test accuracy versus 59.32% automatic mean test accuracy, a descriptive +1.84 percentage-point difference. The 59.30% clean reference and 59.41% oracle-assisted simulation are labeled as separate research conditions. The oracle condition used evaluator-only reference answers and is not independent human review. The earlier Mid-Sem cleaned-model negative result remains visible in the archive. None of these accuracies is attributed to a custom upload or a new reviewer version.

## Navigation and terminology changes

| Earlier interface | Current location and wording |
| --- | --- |
| Dataset Overview | Home and My Dataset |
| Dataset import | My Dataset, with template and validation |
| Evidence Explorer | Data Check, with individual findings expanded on demand |
| Audit Workspace | Clean & Review, optional review after safe fixes |
| Versions Details | History & Help; research lineage in Research & Validation |
| Final Evaluation | Research & Validation only |

The old page wrappers and unused product context/rendering components were removed from navigation and source. Scientific modules remain intact. Internal sample IDs, score columns and version IDs are kept in technical details or exported manifests instead of normal-page headlines. The saved version store's internal `midsem_v1` ID is shown as the final demo's automatic clean selection; it is distinct from the archived Mid-Sem run.

## Visual QA

The browser journey was exercised on a fresh 26-image, two-class upload with one same-label exact copy per class. Validation accepted 26 images; the safe preview and created version retained 24. It continued through download preparation, optional review, saving a decision, creating a reviewed version and history. The research tabs and a 720-pixel view were also inspected; the narrow Home had no horizontal overflow. Screenshots are in [review_assets/product_ui](../review_assets/product_ui/):

| State | Screenshot |
| --- | --- |
| Landing and narrow layout | [Home](../review_assets/product_ui/product_home.png), [narrow](../review_assets/product_ui/narrow_home.png) |
| Upload and validation | [upload](../review_assets/product_ui/product_upload.png), [accepted](../review_assets/product_ui/product_validated.png), [rejected](../review_assets/product_ui/invalid_upload.png) |
| Completed check and safe changes | [findings](../review_assets/product_ui/product_audit_complete.png), [preview](../review_assets/product_ui/product_auto_preview.png) |
| Version and download | [clean version](../review_assets/product_ui/product_clean_success.png), [download](../review_assets/product_ui/product_download.png) |
| Optional review and history | [review](../review_assets/product_ui/product_review.png), [reviewed version](../review_assets/product_ui/product_reviewed_success.png), [history](../review_assets/product_ui/product_history.png) |
| Research | [final benchmark](../review_assets/product_ui/research_final.png), [CIFAR-10N](../review_assets/product_ui/research_human.png), [review study](../review_assets/product_ui/research_review_efficiency.png), [ablation](../review_assets/product_ui/research_signals.png), [Mid-Sem archive](../review_assets/product_ui/research_midsem.png), [methods](../review_assets/product_ui/research_methods.png) |

## Verification and limits

The full test suite passed: **56 tests**. `scripts/validate_endsem_final.py` passed, including **49 frozen Mid-Sem hashes**, 18 paired prediction/metric checks, five CIFAR-10N variants and truth-isolation checks. No tracked scientific artifact or model file changed. The interface was also exercised through a real browser with no Streamlit exceptions in the captured states. The [completion audit](FINAL_PRODUCT_COMPLETION_AUDIT.md) records the later custom full-audit, relabel, export and restore journeys with current screenshots.

Custom uploads have no independent correct-answer labels or test accuracy. Learned detectors may be unavailable on small or unsuitable datasets, and pretrained weights may need an initial download. The safe policy may leave a redundant copy in a small class because the 10% cap takes precedence. Review decisions require a person to inspect evidence; automatic relabeling is unavailable. Preparing a large ZIP can take time and server memory. The UI upload workflow supports ZIP plus CSV, not direct folder upload; this Streamlit installation accepts up to 200 MB per uploaded file. See [the completion audit](FINAL_PRODUCT_COMPLETION_AUDIT.md) for the final capability matrix and verification.
