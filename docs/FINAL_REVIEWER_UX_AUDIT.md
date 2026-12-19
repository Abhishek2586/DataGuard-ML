# Final reviewer UX audit

This audit covers the saved final application on `endsem-development`, with the final CIFAR-10 synthetic benchmark selected by default. It was performed by reading the UI code and saved artifacts, running a fresh browser session, exercising a tiny imported dataset end to end, inspecting screenshots, and rerunning the automated checks. The audit found **28 actionable issues: 0 blockers, 4 high, 15 medium, and 9 low/polish**. All 28 listed issues were corrected. The count is based on observed behavior or specific source paths; it is not padded to 100.

## Issues and corrections

| ID | Severity | Page | Issue and reviewer impact | Correction |
| --- | --- | --- | --- | --- |
| 01 | HIGH | Dataset | A successful custom import left the built-in benchmark selected, so the user saw unrelated benchmark data beneath the success message. | Select the imported dataset and rerun into its own context. |
| 02 | HIGH | Dataset | A completed custom audit did not immediately refresh the page context and next step. | Rerun with an audit-complete message and available findings. |
| 03 | HIGH | Audit | Previous/Next wrote a selectbox key after widget creation, a Streamlit state-order failure. | Move selection changes to button callbacks. |
| 04 | HIGH | Review / History | Save and rollback actions did not present the newly selected version and durable confirmation together. | Select the saved version, rerun, and display a one-run success notice. |
| 05 | MEDIUM | Review | The queue had no direct Previous/Next route; reviewing several samples required reopening the selector. | Add adjacent-sample buttons. |
| 06 | MEDIUM | Review | A decision could be drafted without a visible reminder when returning to a sample. | Show the saved draft next to that sample's evidence. |
| 07 | MEDIUM | Review | Generic decision widgets could carry values between samples. | Use sample-specific widget keys and populate prior draft values. |
| 08 | MEDIUM | Review | Remove Redundant Copy was offered for a sample without an exact-copy group. | Offer that action only when group size exceeds one. |
| 09 | MEDIUM | Review | The evidence detail was separated from the decision form without a direct path. | Add Open full evidence in Audit while preserving the selected sample. |
| 10 | MEDIUM | Review | An Audit-selected sample outside the queue made progress look larger than the chosen budget. | Distinguish the external focus sample and count progress against the queue itself. |
| 11 | MEDIUM | Results | Notices for the selected Original and oracle conditions embedded literal accuracies. | Read their mean accuracy from the saved aggregate metrics. |
| 12 | MEDIUM | Results | A custom dataset before audit could be described as having audit evidence. | Show a run-audit action until the custom audit exists. |
| 13 | MEDIUM | Audit | A custom audit showed unusualness as zero even though anomaly detection is unavailable there. | Mark the check N/A for custom data. |
| 14 | MEDIUM | Audit | Long “Unavailable” metric values clipped in the five-card layout. | Use N/A and explain it below the cards. |
| 15 | MEDIUM | Home | The final measured result was below the first screen, weakening the answer to “which result is final?” | Put the artifact-driven final comparison above workspace details. |
| 16 | MEDIUM | History | The version table required horizontal scrolling to see retention and evaluation status. | Show five decision-relevant columns and keep the full record in an expander. |
| 17 | MEDIUM | History | The Mid-Sem archive appeared even while a custom dataset was selected. | Show the frozen historical benchmark section in the final benchmark context. |
| 18 | MEDIUM | History | The archive was labeled as an earlier milestone without the exact separation and training protocol. | Label **EARLIER MID-SEM EXPERIMENT** and state 5,250 entries, one seed, five epochs and the separate final protocol. |
| 19 | MEDIUM | Results / History | “Oracle simulation” was shorter than the provenance needed for a quick faculty scan. | Label **ORACLE-ASSISTED RESEARCH SIMULATION** and state evaluator-only reference involvement. |
| 20 | LOW | Dataset | ZIP/CSV mapping and accepted image types were hard to discover. | Add a concrete CSV example and validation rules next to import. |
| 21 | LOW | Home | Input, output, and the boundary between recommendations and human decisions were implicit. | Add a concise input/output and responsibility line. |
| 22 | LOW | Audit | The page opened with findings before saying what action a user should take. | Add a one-line purpose and route to Review. |
| 23 | LOW | Dataset | Five CIFAR-10N variants were named without plain-language meaning. | Explain aggregate, worst, and random annotator variants. |
| 24 | LOW | Dataset | The 42,000-entry and 40,000-distinct-image counts could look contradictory. | Explain that controlled duplicate copies add 2,000 entries. |
| 25 | LOW | History | Faculty-facing method details were too generic to answer algorithm questions from the UI. | Add a compact technical path for exact matching, ResNet-18, out-of-fold logistic regression, Cleanlab, PCA/Isolation Forest and cosine similarity. |
| 26 | LOW | History | Event history opened the first record rather than the active saved version. | Default the selector to the current version when available. |
| 27 | LOW | Narrow screens | The always-expanded sidebar covered the main content at 720 px. | Let Streamlit choose its responsive collapsed state. |
| 28 | LOW | CIFAR-10N Results | Saved metric field names appeared as `known_label_issues` and `average_precision` in a user-facing table. | Render readable column labels while preserving artifact values. |

## Navigation before and after

| Before | After |
| --- | --- |
| Six visible pages, but importing and auditing custom data did not reliably advance the active context. | **Home → Dataset → Audit → Review → Results → History & Methods** forms one continuous path with active-context handoffs. |
| Review used sample selection without adjacent navigation or an obvious return to full evidence. | Adjacent sample buttons and an Audit evidence link preserve the chosen sample. |
| History showed a wide technical table and the archived benchmark even during custom-data work. | A concise version table leads to full records; the Mid-Sem experiment sits only in the final benchmark's History archive. |

The six-page primary navigation itself was retained because it already avoided duplicate visible workflows. The default dataset is **CIFAR-10 Synthetic Benchmark**, run **Final synthetic audit · mixed_issues_v1**, version **Automatic DataGuard v1**.

## What the browser journey established

With no README open, Home explains the product input, evidence and reversible output; the sidebar names dataset, run and version; and the first screen shows the final measured comparison. Dataset shows the benchmark split and a separate import path. Audit presents warnings as evidence, not confirmed errors. Review presents the system recommendation beside a human decision form. Results keeps the 42,000-entry three-seed final classifier comparison separate from CIFAR-10N detector metrics and custom-data findings. History separates saved versions from the earlier negative Mid-Sem result.

For the live custom journey, a six-image, two-class ZIP/CSV dataset was imported, audited, inspected, reviewed with a reason, navigated forward and back, saved as a new version, prepared for download, and restored as another version. The active dataset and version changed in the sidebar; no classifier accuracy was invented for it. The test dataset lives only in ignored local data/artifact directories and is not project evidence.

The final comparison is read from saved metrics: **Observed Data 57.48%**, **DataGuard Automatic 59.32%**, a descriptive **+1.84 percentage-point** difference across three paired seeds and matched optimizer updates. The same results view shows accuracy standard deviation. **Clean Reference 59.30%** is context, not evidence that DataGuard beats clean data. **Oracle-Assisted Research Simulation 59.41%** uses evaluator information and is not independent human review. The archived Mid-Sem cleaned selection fell to **38.30%** versus **39.79%** observed in its separate preliminary run. The UI keeps that negative result visible in History.

## Visual evidence and verification

Final browser captures: [Home](../review_assets/final_ui/18_home_reviewed.png), [Dataset](../review_assets/final_ui/19_dataset_reviewed.png), [Audit](../review_assets/final_ui/20_audit_reviewed.png), [Review](../review_assets/final_ui/21_review_reviewed.png), [Results](../review_assets/final_ui/22_results_reviewed.png), [History](../review_assets/final_ui/23_history_reviewed.png), [archived Mid-Sem](../review_assets/final_ui/24_archived_midsem_reviewed.png), [archived negative-result detail](../review_assets/final_ui/27_archived_midsem_detail.png), [CIFAR-10N](../review_assets/final_ui/25_cifar10n_reviewed.png), and [custom dataset](../review_assets/final_ui/26_custom_state_reviewed.png). These captures were inspected at a 1440×900 browser viewport. Results was also inspected at 1920×1080, 1366×768, 900×800 and 720×800; the page had no body-level horizontal overflow and the 720 px sidebar collapsed.

The full suite passed **47 tests** after adapting UI assertions and adding a regression check for Audit and Review sample navigation. `scripts/validate_endsem_final.py` passed, including **49 frozen Mid-Sem hashes**, 42,000 aligned final entries, evaluator-truth isolation, 18 paired prediction/metric checks, five CIFAR-10N variants and saved report references. The UI reads final metrics from `artifacts/endsem/final/mixed_issues_v1/downstream/metrics/aggregate.json`; no scientific logic or measured artifacts were changed.

## Remaining limitations

The custom-data audit currently supports exact-copy and image-quality evidence; label-model, anomaly and classifier evaluation are not available for arbitrary uploads. A newly saved reviewer version does not inherit the automatic version's CNN result; it needs separate training. The three-seed accuracy difference is descriptive and has no formal significance test. The oracle condition is evaluator-assisted research. The earlier negative Mid-Sem result remains frozen. Version IDs and full event records still use technical names and timestamps in History; the primary table is simplified, but those details remain for reproducibility.
