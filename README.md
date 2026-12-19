# DataGuard ML — Evidence-Guided Image Dataset Auditing & Reversible Safe-Repair

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.11%E2%80%933.13-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Cleanlab](https://img.shields.io/badge/Cleanlab-2.6%2B-0F766E?style=flat-square)](https://cleanlab.ai/)

**Audit image-classification datasets, protect rare valid visual patterns, simulate repair consequences before modifying data, and export reversible dataset versions with auditable Repair Evidence Certificates.**

[Features](#-features) · [Architecture](#-architecture) · [Visual Overview](#-visual-overview) · [Quick Start](#-installation--quick-start) · [Benchmarks](#-measured-benchmarks) · [Testing](#-testing--verification) · [Limitations](#-limitations--future-work)

</div>

---

## 📋 Overview

**DataGuard ML** is an end-to-end, evidence-guided image dataset auditing and reversible repair platform developed by **Group A2 (B.Tech CSE AI & ML, VIT Pune)**.

Mislabeled images, byte-identical duplicates, and degraded pixels distort what classifiers learn—yet blindly deleting every flagged outlier risks discarding valid minority sub-modes and harming class diversity. DataGuard ML solves this by separating **observable evidence** from **isolated evaluator truth**, combining multi-signal detection with a **Predictive Safe-Repair Intelligence Engine**, and persisting every change as a non-destructive, rollback-capable dataset version.

Original images and supplied labels are never overwritten in place. Every decision is backed by sample-ID-joined evidence and exportable JSON/CSV Repair Evidence Certificates.

---

## 🎯 Problem Statement & Solution

| Conventional Data Cleaning | DataGuard ML Approach |
| :--- | :--- |
| **Hard-threshold pruning** deletes unusual samples, erasing valid rare visual modes. | **Rare Visual Pattern Analyzer** separates isolated intra-class modes from cross-class label consensus errors (`rare_pattern_protected`). |
| **Single-signal filtering** ignores interactions between duplicates, blur, and label noise. | **Multi-signal evidence** fuses frozen ResNet-18 embeddings, SHA-256 exact-copy groups, cosine neighbors, PCA/Isolation Forest, MiniBatchKMeans, grouped OOF Logistic Regression, Cleanlab, and image quality. |
| **Blind modification** gives no visibility into class-balance or diversity loss beforehand. | **Counterfactual Repair Simulator** forecasts class balance, sub-cluster diversity, and safeguard impacts across `KEEP`, `REMOVE`, `RELABEL`, and `QUARANTINE` *before* committing (`SIMULATED_ESTIMATE`). |
| **Destructive in-place edits** leave no audit trail or recovery path. | **Immutable Version Store** saves overlays and `review_events.jsonl` with before/after diffing (`compare_versions`) and lossless rollback (`rollback_version`). |

---

## ✨ Features

### 1. Multi-Signal Dataset Auditing (`features/`, `detection/`, `evidence/`, `scoring/`)
- **Truth Isolation by Contract**: `src/dataguard/contracts/schemas.py` and `validators.py` enforce `SAMPLE_COLUMNS` and reject any table containing `FORBIDDEN` evaluator-only fields (`reference_label`, `corruption_type`, `was_corrupted`, etc.). All cross-stage joins use `sample_id` (`validate="one_to_one"`).
- **Duplicate-Safe Out-of-Fold Label Checks**: Exact SHA-256 byte/RGB duplicate families are kept in a single `StratifiedGroupKFold` fold so a classifier never validates on an exact copy of a training image.
- **Multi-Modal Visual & Quality Signals**: Frozen ImageNet ResNet-18 (`512`-d embeddings), chunked cosine top-$k$ neighbors, PCA + Isolation Forest anomaly severity, MiniBatchKMeans clustering, Laplacian blur/brightness/decode checks, and Cleanlab `self_confidence`.
- **Transparent Priority Scoring**: Weighted heuristic priority $R = 100 \cdot (0.45L + 0.25A + 0.15D + 0.15Q)$ with automatic weight renormalization when any signal is unavailable on custom uploads.

### 2. Predictive Safe-Repair Intelligence Engine (`src/dataguard/repair/`, `configs/predictive_repair.yaml`)
- **Rare Visual Pattern Preservation** (`rare_pattern_analyzer.py`): Combines intra-class $k$-NN cosine density, centroid distance, sub-cluster scarcity, and duplicate uniqueness modulated by cross-class consensus.
- **Uncertainty & Action Risk Estimator** (`repair_risk_metrics.py`): Quantifies normalized OOF entropy, top-2 probability margin, missing-signal epistemic penalties, and per-action `(predicted_benefit, predicted_risk)` across `KEEP`, `REMOVE`, `RELABEL`, and `QUARANTINE`.
- **Uncertainty-Aware Decision Engine** (`repair_decision_engine.py`): Auto-repairs only high-confidence, low-risk cases within per-class retention caps (`max_class_loss_fraction = 0.10`), while explicitly abstaining (`abstained = True`, `needs_human_review = True`) on ambiguous or conflicting samples.
- **Counterfactual Repair Simulator** (`counterfactual_simulator.py`): Simulates dataset-level and single-sample consequences prior to modification (explicitly tagged `SIMULATED_ESTIMATE`).
- **Repair Evidence Certificates** (`repair_certificate.py`): Deterministic JSON and CSV certificates per suspicious/repaired sample with version hashes and restoration metadata.

### 3. Guided Streamlit Application (`app/`)
- **5-Step Primary Workflow**: `Home` → `Upload Dataset` → `Analyze Dataset` → `Review & Clean` → `Results & Export`.
- **Smart ZIP Importer** (`src/dataguard/data/smart_import.py`): Supports class-folder ZIPs, embedded CSV/TSV manifests, external CSVs, and unlabeled image collections (running non-label duplicate/quality/anomaly checks).
- **Advanced Pages**: `Research & Validation` (saved 42k End-Sem, CIFAR-10N, Predictive Safe-Repair, and archived Mid-Sem studies) and `History & Help` (before-and-after version diffing and confirmation-gated rollback).
- **Experimental Backend Adapters** (`src/dataguard/multiformat/`): Modular text, tabular, and mixed-modality ZIP inspection adapters (backend-only, tested via `pytest`; not yet wired into the Streamlit UI).

---

## 🏗️ Architecture

```mermaid
flowchart TD
    A["Raw / Uploaded Dataset (ZIP, CSV, CIFAR-10, CIFAR-10N)"] --> B["Ingestion & Validation\n(smart_import.py / import_custom.py / final_synthetic.py)"]
    B --> C["Observable Sample Contract\n(samples.parquet — no evaluator truth)"]
    B -.->|"Isolated benchmark truth only"| T["data/evaluator_only/\n(Evaluation Modules Only)"]

    C --> D["Frozen ResNet-18 Embeddings\n(embeddings.py -> 512-d vectors)"]
    C --> E["Exact Byte / RGB Hash Grouping\n(exact_duplicates.py)"]
    C --> F["Image Quality Signals\n(Laplacian blur, brightness, decode)"]

    D --> G["Cosine Top-K Neighbors\n(similarity.py)"]
    D --> H["PCA + Isolation Forest\n(anomaly.py)"]
    D --> I["MiniBatchKMeans Context\n(clustering.py)"]
    D --> J["Duplicate-Safe Grouped OOF LogReg\n(oof_predictions.py -> Cleanlab)"]

    E & F & G & H & I & J --> K["Evidence Joins & Priority Scoring\n(build_evidence.py, priority_score.py)"]
    K & D & J --> L

    subgraph L["Predictive Safe-Repair Intelligence Engine (src/dataguard/repair/)"]
        L1["Rare Visual Pattern Analyzer"] --> L2["Uncertainty & Risk/Benefit Estimator"]
        L2 --> L3["Uncertainty-Aware Decision Engine"]
        L1 & L2 & L3 --> L4["Counterfactual Repair Simulator"]
        L1 & L2 & L3 --> L5["Repair Evidence Certificate Builder"]
    end

    L --> M["Streamlit Product & Research UI\n(app/Home.py & components/)"]
    M --> N["Immutable Version Store & Rollback\n(versioning/store.py — overlays & review_events.jsonl)"]
    N --> O["Clean Dataset ZIP + JSON/CSV Certificates"]
    N & T --> P["Reproducible Benchmark Evaluation\n(evaluation/predictive_repair_experiments.py)"]
```

For subsystem details, data contracts, and scoring equations, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/DATA_CONTRACT.md](docs/DATA_CONTRACT.md).

---

## 🖼️ Visual Overview

| Home & Guided Workflow | Custom Dataset Review & Model Evidence |
| :---: | :---: |
| ![DataGuard ML Home](review_assets/product_ui/product_home.png) | ![Custom dataset review](review_assets/product_completion/custom_review_fixed.png) |

| End-Sem 42k Benchmark | Safe Repair Preview | Review Evidence Queue |
| :---: | :---: | :---: |
| ![End-Sem Benchmark](paper_screenshots/01_endsem_benchmark.png) | ![Safe Repair Preview](paper_screenshots/02_safe_repair_preview.png) | ![Review Evidence](paper_screenshots/03_review_evidence.png) |

Additional product, smart-import, and research captures are stored under `review_assets/product_ui/`, `review_assets/product_completion/`, `review_assets/smart_import/`, and `paper_screenshots/`.

---

## 🛠️ Technology Stack

| Layer | Technologies Used | Purpose |
| :--- | :--- | :--- |
| **Core Language & Data** | Python 3.11–3.13, NumPy, pandas, PyArrow / Parquet | Tabular manifests, contract validation, artifact storage |
| **Deep Learning & Features** | PyTorch, torchvision, frozen ImageNet ResNet-18, `SmallCNN` | 512-d visual embeddings and downstream CIFAR-10 evaluation |
| **Detection & Auditing** | scikit-learn (PCA, IsolationForest, MiniBatchKMeans, StratifiedGroupKFold, LogisticRegression), Cleanlab | Anomaly scoring, visual context, duplicate-safe OOF label checks |
| **Image Processing** | Pillow, OpenCV | Image decoding, blur/brightness quality metrics, ZIP validation |
| **Application & Visualization** | Streamlit, Plotly, matplotlib | 7-view guided UI, interactive inspection, training/safety plots |
| **Config & Persistence** | PyYAML, Joblib, JSON/JSONL, SHA-256 | Reproducible configs, cached models, immutable version overlays |
| **Verification** | pytest, Streamlit `AppTest` | Integrity, truth-isolation, pipeline, and UI integration tests |

*Note: No paid LLM API, external database, or vector database is required. `pydantic` is listed in `requirements.txt` but unused by the active runtime.*

---

## 📁 Repository Structure

```text
DataGuard-ML/
├── .github/workflows/ci.yml        # GitHub Actions source-only CI verification
├── .streamlit/config.toml          # Light-themed Streamlit UI configuration
├── app/
│   ├── Home.py                     # Streamlit navigation entrypoint (Workflow + Advanced)
│   ├── views/                      # 7 guided pages (1_Start .. 7_History_and_Help)
│   └── components/                 # Product UI, Predictive Safe-Repair UI, research views
├── configs/                        # YAML configs (predictive_repair, endsem_final, midsem, smoke)
├── docs/                           # Architecture, results, novelty, setup, QA & verification docs
├── paper_screenshots/              # Annotated captures for paper/report figures
├── review_assets/                  # UI screenshots, Mid-Sem figures, top-100 review queue CSV
├── scripts/                        # Pipeline runners, experiment scripts, and integrity validators
├── src/dataguard/
│   ├── contracts/                  # Observable schemas & forbidden-truth validators
│   ├── data/                       # CIFAR-10/10N prep, synthetic corruption, smart ZIP importer
│   ├── detection/                  # Exact duplicates, similarity, anomaly, clustering, OOF, Cleanlab
│   ├── evaluation/                 # SmallCNN training, metrics, baselines, ablations, experiments
│   ├── evidence/                   # Sample-ID-joined evidence builder
│   ├── features/                   # Frozen ResNet-18 embedding extractor & hash cache
│   ├── multiformat/                # Experimental backend-only text/tabular/mixed ZIP adapters
│   ├── repair/                     # Predictive Safe-Repair Engine (simulator, rare patterns, certificates)
│   ├── review/                     # Budgeted review queue & local draft persistence
│   ├── scoring/                    # Heuristic priority score & dataset audit index
│   ├── utils/                      # Config, hashing, paths, seeding, demo verification
│   └── versioning/                 # Immutable snapshot overlays, diffing, rollback & ZIP export
├── tests/                          # Automated unit, integrity, pipeline, and Streamlit AppTest suites
├── tools/report_generation/        # Optional faculty-handbook build & claim verification helpers
├── .env.example                    # Safe environment configuration template
├── pyproject.toml                  # Package metadata & pytest configuration
├── requirements.txt                # Portable Python dependencies
├── requirements-lock.txt           # Pinned environment lockfile
├── Setup.ps1                       # Windows .venv setup & asset/hash validator
└── Start-DataGuard.ps1             # Windows preflight & Streamlit launcher
```

*Local `data/` and `artifacts/` directories are excluded from Git via `.gitignore`.*

---

## ⚙️ Prerequisites

- **Python**: 64-bit Python `3.11`–`3.13` (verified on Python `3.11.0` / `3.11.9`).
- **OS**: Windows 10/11 (PowerShell scripts provided) or Linux/macOS.
- **Hardware**: Runs on CPU out of the box (no GPU or external cloud APIs required).

---

## 🚀 Installation & Quick Start

### Option A — Source-Only GitHub Clone (Portable)

```bash
git clone https://github.com/Abhishek2586/DataGuard-ML.git
cd DataGuard-ML
python -m venv .venv
```

Activate the virtual environment:
- **Windows PowerShell:** `.\.venv\Scripts\Activate.ps1`
- **Linux/macOS:** `source .venv/bin/activate`

Install dependencies and the editable package:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

Launch the Streamlit app directly for custom dataset uploads:

```bash
python -m streamlit run app/Home.py
```

> **Note on Research & Demo Artifacts:** A source-only Git clone does not include the gitignored `data/` and `artifacts/` directories (~1.2 GB of CIFAR-10 images, ResNet-18 weights, and 18+ saved SmallCNN checkpoints). Custom dataset upload and auditing work immediately; to populate local Mid-Sem demo artifacts from scratch, run `python scripts/run_midsem_all.py` (downloads CIFAR-10 and ResNet-18 weights on first run). See [docs/INSTALLATION_AND_EXECUTION.md](docs/INSTALLATION_AND_EXECUTION.md) for full details.

### Option B — Windows Complete Package (With Bundled `data/` & `artifacts/`)

```powershell
.\Setup.ps1
.\Start-DataGuard.ps1
```

`Setup.ps1` creates `.venv`, installs `requirements-lock.txt`, and runs `validate_portable_package.py`, `check_demo.py`, and `validate_endsem_final.py`. `Start-DataGuard.ps1` verifies bundled inputs and launches the app at `http://127.0.0.1:8501` (supports `-CheckOnly`, `-NoBrowser`, `-Port 8502`).

---

## 🔧 Environment Variables & Configuration

No API keys or secrets are required. Copy `.env.example` to `.env` only if you want to override the default frozen artifact directory:

| Variable | Purpose | Required | Example |
| :--- | :--- | :--- | :--- |
| `DATAGUARD_RUN` | Override default frozen artifact directory for the dashboard | No | `artifacts/midsem/demo_run` |

Engine thresholds (`suspicious_priority_threshold`, `rare_protection_threshold`, `auto_repair_confidence_min`, `max_class_loss_fraction`, etc.) are configured in [configs/predictive_repair.yaml](configs/predictive_repair.yaml).

---

## 📊 Measured Benchmarks

### 1. End-Sem 42,000-Entry Synthetic Benchmark & Predictive Safe-Repair (`mixed_issues_v1`)

Protocol: 40,000 CIFAR-10 source images (~10% label flips, ~5% image degradation) + 2,000 appended exact-byte duplicates = **42,000 observed entries**; isolated 5,000-image validation set; untouched 10,000-image official test set; `SmallCNN` (160,202 params), Adam (`lr=0.001`), **800 optimizer updates**, paired seeds `[42, 123, 777]`.

| Condition | Training Entries | Test Accuracy (Mean ± SD) | Macro F1 (Mean ± SD) | Provenance |
| :--- | ---: | ---: | ---: | :--- |
| Clean reference | 40,000 | 59.30% ± 0.73% | 59.18% ± 0.38% | Measured (Real CNN) |
| Observed corrupted (`observed`) | 42,000 | 57.48% ± 0.82% | 56.67% ± 1.34% | Measured (Real CNN) |
| Class-matched random removal | 40,000 | 57.71% ± 0.89% | 56.85% ± 0.86% | Measured (Real CNN) |
| Cleanlab-only removal | 40,000 | 58.27% ± 0.30% | 57.34% ± 0.52% | Measured (Real CNN) |
| DataGuard automatic | 40,000 | **59.32%** ± 1.88% | **58.89%** ± 1.54% | Measured (Real CNN) |
| **Predictive Safe-Repair** | 40,000 | **59.17%** ± 1.27% | **58.88%** ± 0.89% | Measured (Real CNN) |
| Oracle-assisted simulation | 40,000 | 59.41% ± 0.89% | 58.97% ± 0.62% | Oracle Simulation (not human review) |

**Predictive Safe-Repair Safety & Calibration (42,000 entries, 12,168 suspicious):**
- **Safe Automatic Repair Rate:** **96.56%** (`3,455 / 3,578` auto-repairs: `2,000` duplicate removals + `1,578` auto-relabels; `3.44%` harmful repair rate vs `80.40%` for random removal).
- **Rare-Pattern Retention:** **100.00%** (`373 / 373` protected samples); retained pool clean-label rate improved from `90.00%` to **93.35%**.
- **Human-Review Routing:** `8,590` uncertain/conflicting samples explicitly abstained and deferred.
- **Calibration (Suspicious Set):** `82.45%` decision accuracy, `ECE = 0.1600`, `Brier = 0.1894`.
- **Restoration Round-Trip:** `PASSED` (`12,168` events rolled back cleanly to `observed_v0`).

### 2. Official CIFAR-10N Human-Label Evaluation (40,000 images)

Against evaluator-only CIFAR reference labels: `aggregate` (54.3% precision / 61.2% recall), `worst` (85.4% / 75.5%), and `random1`–`random3` (71.6–72.6% / 73.9–75.0%).

### 3. Archived Frozen Mid-Sem Run (`midsem_v1`, 5,000 base / 5,250 observed)

Seed 42, 5 epochs, unmatched optimizer steps (200 vs 210): Original `40.95%`, Corrupted `39.79%`, Selected v1 `38.30%`. This preliminary negative result is preserved transparently in [docs/MIDSEM_RESULTS.md](docs/MIDSEM_RESULTS.md).

Full per-seed tables, counterfactual simulation disclosures, and plots are in [docs/EXPERIMENTAL_RESULTS.md](docs/EXPERIMENTAL_RESULTS.md) and [docs/ENDSEM_RESULTS.md](docs/ENDSEM_RESULTS.md).

---

## 🧪 Testing & Verification

Run the full automated test suite (requires local `data/` and `artifacts/` for measured/UI tests; source-only unit tests run independently):

```bash
python -m pytest -q
```

Run source-only unit tests (as executed in GitHub Actions CI):

```bash
python -m pytest -q tests/test_integrity.py tests/test_endsem_foundations.py tests/test_multiformat_adapters.py tests/test_smart_import.py
```

Run package and artifact integrity validators (when local `data/` and `artifacts/` are present):

```bash
python scripts/check_demo.py
python scripts/validate_portable_package.py
python scripts/validate_endsem_final.py
```

---

## ⚠️ Limitations & Future Work

- **Scope & Statistical Power**: Evaluated on CIFAR-10 with `SmallCNN` across 3 paired seeds; differences among `dataguard_automatic`, `predictive_safe_repair`, and `oracle_assisted_reviewed` fall within cross-seed SD (`0.89%–1.88%`) and do not establish statistical significance.
- **Harmful Relabel Tail**: `123` of `1,578` auto-relabels (`3.44%`) disagreed with reference truth, underscoring the need for certificates and rollback.
- **Simulated vs. Measured Deltas**: Counterfactual simulator accuracy/F1 deltas are heuristic `SIMULATED_ESTIMATE` forecasts, not measured CNN results.
- **Custom Upload Boundaries**: Uploaded datasets have no ground-truth labels, so no benchmark precision/recall/accuracy is assigned to custom uploads. Streamlit upload limit is 200 MB (`25,000` files / `512 MiB` expanded ZIP cap).
- **Planned Work**: Execute a human-review pilot on the [top-100 review queue](review_assets/endsem/top100_human_review_queue.csv), evaluate additional datasets/backbones, calibrate `ECE` on a held-out split, and integrate the `multiformat/` adapters into the UI.

---

## 👥 Team & Module Responsibilities

| Member | Primary Modules (`src/dataguard/` & `app/`) |
| :--- | :--- |
| **Pranav Bhandare** | `data/`, `contracts/`, dataset manifests & validation |
| **Sanskar Bhandari** | `features/`, `detection/`, `evidence/` |
| **Abhishek Bhangdiya** | `scoring/`, `repair/` (Predictive Safe-Repair Intelligence Engine) |
| **Krushnmegh Chakke** | `evaluation/`, `pipeline.py`, `app/` (Streamlit UI) |

---

## 📄 License

No open-source `LICENSE` file has been added to this repository yet. All rights are reserved by the authors until a license is explicitly chosen and committed.
