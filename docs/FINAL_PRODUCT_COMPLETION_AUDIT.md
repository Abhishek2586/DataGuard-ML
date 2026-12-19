# DataGuard ML: final product completion audit

This record describes the current local `endsem-development` product and the final hardening pass. The saved Mid-Sem and End-Sem benchmark artifacts were read for verification, not regenerated. The ordinary user path is **Home → My Dataset → Data Check → Clean & Review → Downloads**; **History & Help** and **Research & Validation** remain secondary.

## Smart ZIP import extension

The custom-data entry point now requires only a ZIP. It previews a suggested editable title, supported image count, wrapper, recognized split folders, possible class folders and embedded label files before any dataset is written. A separate CSV/TSV is optional. Confident class folders, embedded metadata, explicit external CSV and unlabeled collections all normalize into the existing atomic custom importer; CSV/folder conflicts and ambiguous layouts require an explicit user choice. Training is the default when splits exist, and only one selected split is imported for a particular audit. Validation/test images are not silently combined with training. Selected split identity, label coverage and import decisions are saved in the manifest and included in the audit report. [The full import contract](SMART_DATASET_IMPORT.md) describes limits, ambiguity handling and export layout.

For unlabeled or partially labeled uploads, exact copies, image quality and feasible feature-based checks still run on the selected images. Label consistency is restricted to the labeled subset and records coverage, or is marked unavailable when no reliable grouped out-of-fold analysis can run. Review hides label suggestions and relabel actions for unlabeled samples. The exporter writes blank `labels.csv` values for those samples. No custom upload receives benchmark truth metrics.

## Capability audit

The synthetic and CIFAR-10N columns describe the saved controlled evaluation paths. The custom column describes what the current upload path actually runs. `Conditional` means an attempted detector can be recorded as unavailable or failed, with a reason, rather than reported as a zero finding.

| Capability | Final synthetic CIFAR-10 | CIFAR-10N | Custom labeled upload, before → now |
| --- | --- | --- | --- |
| File/label validation, stable IDs | Prepared manifest and split contract | Official annotation and image-order checks | Import validation and stable IDs → same, with unlisted ZIP metadata allowed |
| Decode/quality checks | Image-quality evidence | Image-quality evidence | Quality only → quality retained |
| Exact copies | Decoded-content groups | Decoded-content groups | SHA-256 file-byte groups → same, with explicit conflict handling |
| Frozen ResNet-18 embeddings | Saved | Saved detector runs | Absent → conditional; original image files preserved |
| Cosine visual neighbors | Saved | Saved detector runs | Absent → conditional; self-neighbor excluded |
| PCA/Isolation Forest unusualness | Saved | Saved detector runs | Absent → conditional, with a small-dataset guard |
| MiniBatchKMeans visual context | Saved | Saved detector runs | Absent → conditional, with a small-dataset guard |
| Grouped OOF logistic regression | Saved ten-class protocol | Saved ten-class detector protocol | Absent → conditional, dynamic class count; exact-byte copy family stays in one fold |
| Cleanlab label evidence | Saved from OOF probabilities | Saved from OOF probabilities | Absent → conditional from validated custom OOF probabilities |
| Consolidated evidence and review priority | Saved L/A/D/Q evidence | Saved L/A/D/Q evidence | D/Q only → all available evidence, with missing L/A weights renormalized |
| Safe automatic selection | Separate immutable selection | Separate detector evaluation | Same-label exact-copy removal only; class and representative safeguards retained |
| Human review, versions and ZIP export | Demo review/version path | Research evaluation separate from upload | Existing local version store, now with durable draft decisions and readable report/export |
| Precision, recall, F1 or CNN accuracy | Evaluator-only truth and official test set | Evaluator-only CIFAR reference | **Unavailable** without independent correct answers and a separate classifier evaluation |

The custom audit runs from `src/dataguard/data/custom_audit.py`. It uses the project's ResNet-18 preprocessing, cosine retrieval, PCA/Isolation Forest, MiniBatchKMeans, scaled logistic regression and Cleanlab routines. A custom run records dataset ID, source manifest hash, run date, per-check state, seed, config hash, feature model and artifact hashes in `audit_manifest.json`. It saves embeddings, OOF probabilities/provenance, evidence and scores under ignored `artifacts/endsem/custom/<dataset>/`. An earlier limited custom audit can be preserved while a full run is saved under `full_v2/`. The audit does not read evaluator-only truth. Saved CIFAR detector code and measured outputs were not changed.

For grouped OOF, each held-out sample is predicted by a model trained on other groups; all byte-identical copies share a group. At least two classes and three independent groups per class are required. The run checks finite, nonnegative probabilities, class order, row alignment and row sums before Cleanlab. Very small or imbalanced datasets may still fail a fold; that check is then marked unavailable or failed and the other evidence is kept. An unreadable image at feature time can fail the learned-feature stage; import already rejects unreadable listed images. Priorities rank review work and are not calibrated probabilities of error.

## Product-state corrections

| State | Current behavior |
| --- | --- |
| No dataset or direct page URL | Useful empty state or an upload prompt; no benchmark result inserted into a custom flow |
| Validated, not analyzed | Data Check offers the real audit and shows elapsed time and stage messages |
| Audit complete | Counts reflect available checks; missing checks say **Not available** or **Failed** with a reason |
| Original selection | Downloads says **Download Dataset** and states that no cleaning changes were applied; its preparation button says **Prepare Original Dataset Download** |
| Safe automatic selection | Only same-label, byte-identical redundant copies can be excluded, subject to a retained copy and the 10% per-class safeguard. The newly created version becomes active before Downloads opens |
| Optional review | The user sees the image, current label, available model suggestion, quality/unusualness and exact/visual neighbor evidence. A saved decision is an atomic local draft; it survives page navigation and refresh |
| Reviewed selection | Human relabel/exclusion choices are committed as an immutable child version; the active Downloads page shows effective counts and label changes |
| Restored selection | Restore creates a new version from an earlier selection. The source and previous versions remain available |

The UI requires safe fixes first when they exist, so review decisions attach to the correct parent version. Reapplying safe fixes to an already cleaned custom version cannot progressively remove another copy. Drafts are source-hash scoped under ignored `artifacts/endsem/review_drafts/`; committing a reviewed version clears that parent's draft. Since the app has no accounts, two clients opening the same local dataset/version share its draft.

The ZIP includes selected image bytes, numeric `labels.csv`, human-readable `labels_readable.csv`, `export_manifest.json`, lineage `review_events.jsonl` and `audit_report.json`. The report names the dataset, audit run/date, available or unavailable checks, findings, automatic exclusions, human decisions, final counts and the absence of upload-specific benchmark accuracy. The filename uses the human-readable dataset name and `original`, `cleaned` or `restored` state. Preparing ZIPs happens in the current Streamlit process and may consume substantial memory.

## Research boundary and lineage

The final controlled experiment is described as an **observed difference**: 57.48% mean test accuracy for observed noisy data and 59.32% for the automatically selected data, or +1.84 percentage points under three paired seeds. The interface does not call this a significance or generalization result. The 59.30% clean reference differs by less than observed run variation; it does not establish that DataGuard is better than clean data. The 59.41% oracle-assisted condition used evaluator-only answers and remains **RESEARCH ONLY**, separate from any human-reviewed upload. The oracle version record's `parent_id` is `midsem_v1` in the final run; that is the stored final automatic-selection version identifier, not the archived Mid-Sem experiment. The research page explains the lineage in human terms without changing measured metadata. The archived Mid-Sem 40.95% / 39.79% / 38.30% result remains visible and negative.

## Verification performed

| Check | Result |
| --- | --- |
| Full pytest suite | **56 passed** |
| Final artifact validator | Passed: **49/49 frozen Mid-Sem hashes**, 42,000 synthetic joins, 18 paired prediction/metric checks, five full CIFAR-10N variants, truth-isolation and oracle provenance |
| Real custom audit | 26 images, two classes and two same-label exact duplicate pairs; all seven custom checks recorded `AVAILABLE` with locally available ResNet-18 weights |
| Browser upload → check → safe preview → version | Validation accepted 26; safe version retained 24 and excluded exactly two byte-identical copies |
| Browser review/refresh | Saved KEEP draft remained after refresh; a RELABEL decision produced a child version with 24 retained, two excluded and one effective label change |
| Browser export inspection | Reviewed ZIP contained 24 image files, 24 readable-label rows and five manifest/report/label/event files. The report recorded two automatic exclusions and one human relabel; the source manifest remained unchanged |
| Browser restore | Reviewed version restored its earlier automatic selection into a **new** active version; prior versions remained present |
| Direct URLs and dataset separation | Six primary/secondary routes opened without a Streamlit exception in an empty browser context; direct links for two different custom datasets showed their own completed audits and no benchmark percentage. An automatic-version URL survived refresh |
| Invalid import and small-data cases | Tests cover missing/unsafe or duplicate paths, duplicate ZIP names, Unicode nested filenames, bad headers/labels, corrupt images, unlisted metadata, conflicting exact-copy labels, one-class/too-small OOF, learned-feature failure recovery and source-scoped drafts. The browser's missing-file submission shows a corrective message; not every invalid matrix case was replayed in a browser |

The frozen validator recomputed metrics from saved official-test predictions and checked evaluator-only truth separation. The final benchmark values and model checkpoints were not modified. Saved custom QA audits and versions are generated local data, outside Git.

## Screenshots inspected

The earlier [product UI gallery](../review_assets/product_ui/) contains first-use upload, validation, demo, research and narrow-window states. Current completion captures show [missing-file correction](../review_assets/product_completion/invalid_missing_files.png), [all custom checks](../review_assets/product_completion/custom_audit_complete.png), [exact-copy inspection](../review_assets/product_completion/custom_exact_copy.png), [safe preview](../review_assets/product_completion/custom_safe_preview.png), [custom review with rendered image](../review_assets/product_completion/custom_review_fixed.png), [draft before refresh](../review_assets/product_completion/persisted_review_before_refresh.png), [draft after refresh](../review_assets/product_completion/persisted_review_after_refresh.png), [saved relabel](../review_assets/product_completion/custom_label_decision.png), [original download](../review_assets/product_completion/original_download.png), [automatic download](../review_assets/product_completion/automatic_download.png), [reviewed download](../review_assets/product_completion/reviewed_download.png), [demo clean download](../review_assets/product_completion/demo_clean_download.png), [restored version](../review_assets/product_completion/restored_version.png) and [current research page](../review_assets/product_completion/research_final_current.png). These captures were checked for legibility and source/version context. The reviewed download shows the measured custom state: 24 retained, two excluded and one changed label.

## Failures found and corrected

- The custom upload previously stopped at exact copies and quality, leaving the normal product promise incomplete. It now attempts the feasible learned detectors and stores explicit failure/availability states.
- The importer rejected harmless unlisted ZIP metadata. It now ignores non-image files that are not referenced by the label CSV while continuing to validate every listed image and path.
- A repository-relative custom image reference was joined to the selected dataset root twice, so thumbnails failed. The image renderer now resolves the validated reference once and keeps it inside the selected dataset.
- Downloads could imply the unchanged original was clean. It now labels and packages original, automatic, reviewed and restored states distinctly.
- Review decisions could vanish with Streamlit session state. Drafts are persisted atomically, source-scoped and cleared only after a reviewed version is saved.
- Research copy could imply causal gain or human oracle review. It now uses descriptive language, warns about variation, and confines evaluator assistance to Research & Validation.

## Remaining limits

This is a local, synchronous application for image-classification datasets that pass the import contract; it is not a multi-user service and does not audit detection boxes or segmentation masks. Streamlit accepts at most 200 MB per uploaded file in this installation. The importer additionally caps file count, expanded ZIP bytes and individual image size. Feature extraction requires pretrained weights and can fail if they are unavailable; small, unlabeled or unsuitable datasets may lack reliable OOF, anomaly or clustering evidence. Exact copy means byte-identical for custom uploads, so differently encoded but visually identical files are only similarity candidates. Similarity, label disagreement, unusualness and quality warnings require human judgment. The app does not train/evaluate a CNN on an arbitrary upload, cannot claim its accuracy or detector precision without independent answers, and cannot claim broad generalization from the single CIFAR-10 benchmark architecture. Large audits and ZIP preparation can be slow or memory intensive. There is no authentication, isolated drafts, background queue or automatic retention policy.
