# DataGuard ML — System Architecture

## 1. Overview

DataGuard ML is an evidence-guided, reversible image dataset auditing and safe-repair system. With the **Predictive Safe-Repair Intelligence Engine** upgrade, the system transitions from post-hoc flagging and basic deduplication to **pre-modification consequence simulation, rare visual pattern protection, uncertainty-aware abstention, and auditable Repair Evidence Certificates**.

## 2. End-to-End Architecture Diagram

```mermaid
flowchart TD
    A["Raw / Uploaded Dataset (ZIP, CSV, CIFAR-10, CIFAR-10N)"] --> B["Ingestion & Validation\n(smart_import.py / import_custom.py / final_synthetic.py)"]
    B --> C["Observable Sample Contract\n(samples.parquet — no evaluator truth)"]
    B -.->|"Isolated benchmark truth only"| T["data/evaluator_only/\n(Evaluation Modules Only)"]

    C --> D["Frozen ResNet-18 Feature Extractor\n(embeddings.py -> 512-d vectors)"]
    C --> E["Exact Byte / RGB Hash Grouping\n(exact_duplicates.py)"]
    C --> F["Image Quality Signals\n(Laplacian blur, brightness, decode check)"]

    D --> G["Cosine Top-K Neighbors\n(similarity.py)"]
    D --> H["PCA + Isolation Forest\n(anomaly.py)"]
    D --> I["MiniBatchKMeans Context\n(clustering.py)"]
    D --> J["Duplicate-Safe Grouped OOF Logistic Regression\n(oof_predictions.py -> Cleanlab)"]

    E & F & G & H & I & J --> K["Consolidated Evidence & Priority Scoring\n(build_evidence.py, priority_score.py)"]

    K & D & J --> L["Predictive Safe-Repair Intelligence Engine"]

    subgraph PSR["Predictive Safe-Repair Intelligence Engine (src/dataguard/repair/)"]
        L1["1. Rare Visual Pattern Analyzer\n(rare_pattern_analyzer.py)"]
        L2["2. Uncertainty & Action Risk/Benefit Estimator\n(repair_risk_metrics.py)"]
        L3["3. Uncertainty-Aware Decision Engine\n(repair_decision_engine.py)"]
        L4["4. Counterfactual Repair Simulator\n(counterfactual_simulator.py)"]
        L5["5. Repair Evidence Certificate Builder\n(repair_certificate.py)"]
        L1 --> L2 --> L3
        L1 & L2 & L3 --> L4
        L1 & L2 & L3 --> L5
    end

    L --> M["Streamlit Product & Research UI\n(app/components/predictive_repair_ui.py)"]
    M --> N["Immutable Version Store & Rollback\n(versioning/store.py — overlays & review_events.jsonl)"]
    N --> O["Safe Selected Dataset Export (ZIP + JSON/CSV Certificates)"]
    N & T --> P["Reproducible Downstream & Safety Evaluation\n(evaluation/predictive_repair_experiments.py)"]
```

## 3. Core Subsystems

### 3.1 Data Contracts & Truth Isolation (`src/dataguard/contracts/`)
- `schemas.py` & `validators.py` enforce `SAMPLE_COLUMNS` (`sample_id`, `source_index`, `observed_label`, `split`, `relative_path_or_source_ref`, `content_hash`) and reject any table containing `FORBIDDEN` evaluator-only fields (`reference_label`, `original_label`, `corruption_type`, `issue_types`, `was_corrupted`, `injected_family_id`, `source_sample_id`, `corruption_parameters`).
- All joins across pipeline stages use `sample_id` (`validate="one_to_one"`), ensuring row ordering or shuffling cannot misalign predictions, scores, or repairs.

### 3.2 Feature Extraction & Multi-Signal Evidence (`features/`, `detection/`, `evidence/`, `scoring/`)
- **Features**: Frozen ImageNet-pretrained ResNet-18 (`512`-dimensional embeddings), cached by content hash and preprocessing signature.
- **Detection**:
  - Exact pixel/file SHA-256 duplicate grouping (`duplicate_group_id`, `representative_id`, `duplicate_conflict`).
  - Chunked L2-normalized cosine top-$k$ visual similarity.
  - PCA + Isolation Forest anomaly severity (`[0, 1]`).
  - MiniBatchKMeans visual clustering context.
  - Duplicate-group-aware `StratifiedGroupKFold` out-of-fold Logistic Regression + Cleanlab `self_confidence` label quality scores.
- **Scoring**: Transparent weighted heuristic priority $R = 100 \cdot (0.45L + 0.25A + 0.15D + 0.15Q)$ with explicit renormalization when any signal is unavailable.

### 3.3 Predictive Safe-Repair Intelligence Engine (`src/dataguard/repair/`)
Configured via `configs/predictive_repair.yaml`:
1. **`rare_pattern_analyzer.py`**: Computes intra-class cosine density, centroid distance, sub-cluster minority share, duplicate-group uniqueness, and cross-class consensus modulation to assign `rare_pattern_score` $\in [0, 1]$ and `rare_pattern_protected`. Prevents valid minority sub-modes from being treated as errors.
2. **`repair_risk_metrics.py`**: Computes normalized OOF predictive entropy, top-2 probability margin, missing-signal epistemic penalty, neighbor-consensus conflict, and per-action `(predicted_benefit, predicted_risk)` across all 4 actions (`KEEP`, `REMOVE`, `RELABEL`, `QUARANTINE`).
3. **`repair_decision_engine.py`**: Routes each sample using configurable safety thresholds (`auto_repair_confidence_min`, `auto_repair_risk_max`, `max_entropy_for_auto`, `relabel_prob_min`, `relabel_prob_margin_min`, `max_class_loss_fraction`). Supports automatic safe deduplication, decode-failure quarantine, strict high-confidence relabeling, rare-pattern protection overrides, and explicit abstention (`needs_human_review = True`, `abstained = True`) preserving original data when evidence is insufficient.
4. **`counterfactual_simulator.py`**: Pre-modification forecast at both dataset-scenario level (`KEEP_ORIGINAL`, `REMOVE_ALL_SUSPICIOUS`, `RELABEL_ALL_SUSPICIOUS`, `QUARANTINE_ALL_SUSPICIOUS`, `PREDICTIVE_SAFE_REPAIR`) and single-sample 4-action level. Explicitly tags simulated performance deltas as `SIMULATED_ESTIMATE`.
5. **`repair_certificate.py`**: Generates tamper-evident, schema-validated Repair Evidence Certificates per decision and exports them to JSON and CSV with restoration metadata.
6. **`predictive_repair.py`**: Orchestrates the engine, maps decisions safely into version-store events (`DEDUPLICATE`, `RELABEL`, `QUARANTINE`, `DEFER`, `KEEP`, `RESTORE`), and persists isolated artifacts.

### 3.4 Reversible Version Store & Export (`src/dataguard/versioning/`)
- `store.py` stores immutable snapshots (`effective_state.parquet`, `class_retention.parquet`, `selected_samples.parquet`, `review_events.jsonl`, `dataset_version.json`) under `endsem_versions/` without ever modifying original image bytes or `samples.parquet`.
- `compare_versions()` provides non-destructive before-and-after dataset diffs; `rollback_version()` creates a new version matching any prior snapshot (`observed_v0` or any intermediate version).

### 3.5 Streamlit Application (`app/`)
- Preserves the 7-view guided workflow (`Home`, `My Dataset`, `Data Check`, `Clean & Review`, `Downloads`, `Research & Validation`, `History & Help`).
- Adds **Predictive Safe-Repair Intelligence** inside `Clean & Review` (`app/components/predictive_repair_ui.py`), **Before-and-After Version Comparison** + explicit restore confirmation in `History & Help`, and **Predictive Safe-Repair** experimental tab in `Research & Validation`.

