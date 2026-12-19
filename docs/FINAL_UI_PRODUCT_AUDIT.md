# DataGuard ML final product UI audit

The application now opens on the final synthetic CIFAR-10 benchmark and uses one six-page flow: **Home → Dataset → Audit → Review → Results → History & Methods**. The default active context is **CIFAR-10 Synthetic Benchmark / Final synthetic audit `mixed_issues_v1` / Automatic DataGuard v1**. Every page shows the selected dataset, run, version, benchmark/custom type and evaluation status in the sidebar. The dataset and version selectors persist across pages.

## Source audit and old UX problem

Before this change, Overview, Dataset, Inspect Samples, Review & Clean, Model Results and Versions & Details called `app/components/dashboard.py` and defaulted to `artifacts/midsem/demo_run/` (5,250 entries and the negative 38.30% selected-model result). Audit Workspace called `app/components/endsem_workspace.py` for custom import and persistent review over Mid-Sem, final synthetic or custom runs. Benchmark Evaluation called `app/components/final_evaluation.py` for the 42,000-entry final run, CIFAR-10N, review budgets and the 59.32% automatic-model result. Those pages placed two datasets and two training protocols in one navigation without a shared active context.

The code and artifacts used by the new product pages map as follows:

| UI data | Saved source | Usage |
| --- | --- | --- |
| Frozen Mid-Sem | `artifacts/midsem/demo_run/` | Archived experiment in History & Methods only |
| Final synthetic benchmark | `artifacts/endsem/final/mixed_issues_v1/` | Default dataset, audit, automatic version and paired classifier results |
| CIFAR-10N variants | `artifacts/endsem/cifar10n/final/<variant>/` | Separate human-label audit and label-disagreement detector metrics |
| Custom datasets | `data/imported/<dataset>/`, `artifacts/endsem/custom/<dataset>/` | Validated import and available exact-copy/image-quality audit |
| Human review and versions | Each dataset's `endsem_versions/` store | Decision events, previews, immutable versions and rollback |

Evaluator-only benchmark truth remains outside detector and review input. Results reads saved evaluator **metrics**, while Audit and Review use only observable samples, evidence and scores. A custom dataset cannot display benchmark precision, recall or CNN accuracy. CIFAR-10N displays label-disagreement detector results separately from the synthetic classifier comparison.

## Page mapping and interaction

| New page | Earlier surfaces consolidated | Current role |
| --- | --- | --- |
| Home | Overview | Plain-language five-step explanation, active workspace and final comparison |
| Dataset | Dataset, Audit Workspace import | Dataset selection and validated custom ZIP/CSV import |
| Audit | Inspect Samples, finding summaries | Findings, filters, sample navigation and grouped observable evidence |
| Review | Review & Clean, Audit Workspace review | One persistent human-decision draft, safeguards, preview and immutable save |
| Results | Model Results, Benchmark Evaluation | Final three-seed comparison, review efficiency, CIFAR-10N and ablations |
| History & Methods | Versions & Details, benchmark version tab | Lineage, events, rollback, archived Mid-Sem and methods |

The two old top-level page wrappers (`3_Review_and_Repair.py`, `4_Experiment_Comparison.py`) were removed. Their scientific data and historical result parsers remain available in source and archives; they no longer create competing product workflows. The current six pages call `product_pages.py`, which uses `product_context.py` for consistent selection and terminology.

The persistent review action is recorded only when a user provides both an actor name and reason and saves a new version. The system recommendation and human decision are separate fields. `RELABEL`, `DEDUPLICATE`, `QUARANTINE`, `KEEP`, `DEFER` and `RESTORE` are the actual backend actions. A draft is previewed with the backend class-retention and safe-deduplication rules before saving. A newly saved human version is marked **not evaluated** until it has its own classifier run.

## Terms and provenance

`product_context.TERMS` centralizes **Training sample, Current label, Model suggestion, Label disagreement, Exact copy, Similar image, Unusualness, Image quality, Review priority, System recommendation, Human decision, Dataset version, Dataset health / audit index** and **Needs Review**. Exact decoded-content copies are separated from embedding-neighbor similarity. Review priority is stated as a ranking score, not an error probability.

The final `oracle_assisted_top100` version is marked **ORACLE SIMULATION** in selection, Results and History. It used evaluator-only reference answers and is not an independently human-reviewed dataset. Clean Reference is a contextual condition; the UI does not claim the automatic version outperformed clean data. Results gives the measured +1.84 percentage-point automatic-versus-observed difference as descriptive, without a significance claim.

The frozen Mid-Sem run remains unchanged under **History & Methods → Archived Experiments → Mid-Sem Frozen Run**. It shows 5,250 analyzed entries, 5,000 selected and the original 40.95% / 39.79% / 38.30% comparison, including the negative result. The later final protocol is explicitly identified as larger and paired across three seeds with matched optimizer updates, so the two experiments are not treated as direct before/after conditions.

## Screenshot QA

The current captures are in `review_assets/final_ui/`:

| State | Screenshot |
| --- | --- |
| Home | `09_home_final.png` |
| Dataset | `10_dataset_final.png` |
| Audit | `11_audit_final.png` |
| Review | `12_review_final.png` |
| Results | `13_results_final.png` |
| History & Methods | `14_history_final.png` |
| Archived Mid-Sem expanded | `15_archived_midsem.png` |
| CIFAR-10N aggregate | `16_cifar10n.png` |
| Custom dataset Results | `17_custom_state.png` |

The earlier `01`–`08` captures are retained as historical Mid-Sem review assets; README now points to the current application captures. Visual checks covered navigation, context text, benchmark separation, archived result placement and oracle labels.

## Verification and remaining limits

At this earlier UI checkpoint, `tests/test_product_ui.py` exercised the six-page default context, context persistence, archived Mid-Sem isolation, custom-data metric exclusion, CIFAR-10N separation, review reason/draft behavior, version lineage and oracle provenance. The suite then passed **46 tests**; `scripts/validate_endsem_final.py` passed all **49 frozen Mid-Sem hashes**, 42,000 synthetic joins, 18 prediction-derived metric checks and five full CIFAR-10N variants. The later [completion audit](FINAL_PRODUCT_COMPLETION_AUDIT.md) records the current test count and expanded custom pipeline.

The app still relies on local generated artifacts, which are intentionally ignored by Git. At this earlier checkpoint, custom audits provided exact-byte copy and image-quality evidence only; the later completion pass added conditional learned-feature, anomaly and label checks. The final oracle-assisted version is a research simulation; no independent human-reviewed final version or its classifier evaluation has been recorded.
