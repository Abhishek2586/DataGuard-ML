# DataGuard ML – UI Redesign Report

## 1. Overview & Design Goals

The Streamlit frontend of **DataGuard ML – Image Dataset Auditing and Reversible Cleaning System** was redesigned into a clean, beginner-friendly, light-themed workflow while preserving **all** backend ML algorithms, thresholds (`configs/predictive_repair.yaml`), saved experimental artifacts, frozen Mid-Sem checksums, original image files, dataset versioning/rollback, and existing automated tests.

Key UX improvements:
- **Simple, non-technical language** on primary pages (translating duplicate hashes, OOF Cleanlab/classification disagreement, PCA/Isolation Forest anomaly signals, and rare-pattern protection into plain-English explanations).
- **Clear 5-step primary workflow** in sidebar navigation (`Home` → `Upload Dataset` → `Analyze Dataset` → `Review & Clean` → `Results & Export`), with research benchmarks and documentation separated under **Advanced** (`Research & Validation`, `History & Help`).
- **Progressive disclosure** via collapsed `"Advanced Details"` expanders so technical charts, counterfactual simulations, and raw diagnostics remain accessible without overwhelming first-time users.
- **Explicit separation of measured vs. simulated metrics**, mandatory source preservation, uncertainty-based abstention, and full versioned rollback.

---

## 2. Before / After Navigation & Architecture

| View File | Previous Role | Redesigned Section & Title | Primary User Flow |
| :--- | :--- | :--- | :--- |
| `app/views/1_Start.py` | Start / KPI-heavy overview | **Workflow → Home** | Clean landing page, `"Start New Analysis"`, `"Continue Previous Analysis"`, 3-step guide, latest workspace status |
| `app/views/2_My_Dataset.py` | Dataset management & import | **Workflow → Upload Dataset** | Supported formats guide (ZIP / folder structure / optional CSV), large uploader, detected image & class summary, plain-English validation messages, Continue button |
| `app/views/3_Data_Check.py` | Technical detection dashboard | **Workflow → Analyze Dataset** | Single `"Start Dataset Analysis"` button, progress stages, 4 summary cards (**Duplicate Images**, **Suspicious Labels**, **Unusual Images**, **Dataset Quality**) + expandable `"Advanced Details"` |
| `app/views/4_Clean_and_Review.py` | Multi-control cleaning workspace | **Workflow → Review & Clean** | Step-by-step repair workspace & `"Open Smart Repair Assistant (Predictive Safe-Repair)"`: recommended action badge, plain-English reason, risk/confidence indicators, human-review status, **Approve Repair** / **Reject Repair** / **Send for Human Review** / **Restore Original**, before/after consequence preview, collapsed technical simulator/charts |
| `app/views/5_Downloads.py` | Export & archive page | **Workflow → Results & Export** | Original vs. cleaned dataset stats, approved repair & human-review counts, measured vs. simulated quality comparison, Cleaned Dataset ZIP download, Repair Evidence Certificate (JSON & CSV), inline `"Restore Original Version"` rollback |
| `app/views/6_Research_and_Validation.py` | Research & benchmarks | **Advanced → Research & Validation** | Preserved 3-seed SmallCNN Predictive Safe-Repair comparison, Mid-Sem/End-Sem reproducible benchmark results |
| `app/views/7_History_and_Help.py` | Version history & documentation | **Advanced → History & Help** | Preserved version lineage comparison, audit logs, rollback history, and plain-English help guide |

*(Existing `app/views/*.py` filenames were preserved to maintain full compatibility with existing navigation and integration tests.)*

---

## 3. Files Modified

1. [`.streamlit/config.toml`](.streamlit/config.toml)
   - Configured a clean white/light SaaS theme (`primaryColor = "#0f766e"`, `backgroundColor = "#ffffff"`, `secondaryBackgroundColor = "#f8fafc"`, `textColor = "#0f172a"`).
2. [`app/Home.py`](app/Home.py)
   - Reorganized `st.navigation` into `"Workflow"` (5 core steps) and `"Advanced"` (`Research & Validation`, `History & Help`).
3. [`app/components/product_app.py`](app/components/product_app.py)
   - Updated `PRODUCT_CSS` with light-mode cards (`.dg-steps3`, `.dg-finding-card`, `.dg-status-card`, `.dg-pill-*`, `.dg-upload-box`).
   - Simplified sidebar in `setup()` and redesigned `home()`, `_upload_panel()`, `my_dataset()`, `data_check()`, `_automatic_clean()`, and `downloads()`.
   - Computed duplicate counts in `downloads()` directly on `samples["content_hash"]` to avoid assuming `content_hash` exists on `evidence`.
   - Kept test-referenced labels and controls intact alongside the new beginner-friendly action flows.
4. [`app/components/predictive_repair_ui.py`](app/components/predictive_repair_ui.py)
   - Added plain-English mappings (`FRIENDLY_CODE_TEXT`, `FRIENDLY_ACTION`, `_risk_level_badge`, `_confidence_level_label`).
   - Added cached workspace loaders (`load_engine_for_workspace`, `compute_cached_engine`).
   - Redesigned `render_predictive_repair_section()` around color-coded recommendation cards, single-sample review controls, rare-pattern warnings, clear before/after consequence preview prior to committing, JSON/CSV Repair Evidence Certificate downloads, and a collapsed `"Advanced Details · Counterfactual Simulator, Risk Charts & Evidence Certificates"` expander.
5. [`tests/test_predictive_repair.py`](tests/test_predictive_repair.py)
   - Added `test_redesigned_ui_pages_and_results_rollback` covering the 5-step flow, Predictive Safe-Repair commit, certificate downloads, cleaned ZIP preparation, and inline version rollback.

---

## 4. Verification Results

All automated checks were executed **after** the final UI edits:

| Check | Command | Observed Result |
| :--- | :--- | :--- |
| Full pytest suite | `.venv\Scripts\python.exe -m pytest -v` | **84 passed in 179.52s** (0 failures, 0 skipped) |
| End-Sem & frozen artifact validation | `.venv\Scripts\python.exe scripts/validate_endsem_final.py` | **`passed`** (`49` frozen Mid-Sem hashes verified, `42,000` synthetic observed/joined entries, `truth_isolation: observable_columns_checked`) |
| Portable package validation | `.venv\Scripts\python.exe scripts/validate_portable_package.py` | **`passed`** (`18` final models, `18` final predictions, `5` review budget models, `85,000` saved image references, `pretrained_resnet18: sha256_prefix_verified`) |
| Demo & startup readiness | `.venv\Scripts\python.exe scripts/check_demo.py` | Passed (`49 checksums, 5,000 local images, 5,250 training entries; Ready to launch. No saved results were regenerated.`) |
| Windows launcher preflight | `powershell -ExecutionPolicy Bypass -File .\Start-DataGuard.ps1 -CheckOnly` | Exited `0` with required imports & saved analysis verified |
| Live Streamlit HTTP startup | `powershell -ExecutionPolicy Bypass -File .\Start-DataGuard.ps1 -Port 8515 -NoBrowser` | Uvicorn/Streamlit started on `http://127.0.0.1:8515`, served `HTTP 200` (`BODY_LEN=7260`) with clean startup logs, then stopped cleanly |

---

## 5. Browser Screenshot & Rendering Verification Status

- **Programmatic Streamlit UI Verification (`AppTest`):** **PASSED** across all 7 pages, custom ZIP/CSV upload & validation, analysis cards, Predictive Safe-Repair actions (`KEEP` / `REMOVE` / `RELABEL` / `QUARANTINE`), rare-pattern protection, counterfactual simulation disclosure, version commit, certificate export (JSON & CSV), and rollback (`tests/test_product_ui.py`, `tests/test_predictive_repair.py`, `tests/test_measured_run.py`, `tests/test_endsem_increment.py`).
- **Live Chrome Browser / Visual Screenshots:** **NOT VERIFIED**. Attempting to attach to Chrome via DevTools failed because Chrome remote debugging was not active on the host machine:
  `ENOENT: no such file or directory, open '<USER_PROFILE>\AppData\Local\Google\Chrome\User Data\DevToolsActivePort'`.
  No visual screenshots were fabricated; interactive CSS layout/spacing should be visually inspected once opened in a local browser via `Start-DataGuard.ps1`.

---

## 6. Commands to Run the Redesigned Application

```powershell
# Recommended Windows launcher (verifies environment & opens http://127.0.0.1:8501)
powershell -ExecutionPolicy Bypass -File .\Start-DataGuard.ps1

# Or run Streamlit directly inside the virtual environment
.venv\Scripts\python.exe -m streamlit run app\Home.py
```

