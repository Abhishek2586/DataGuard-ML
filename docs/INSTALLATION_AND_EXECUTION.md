# Installation and Execution Guide (Windows & Portable)

## 1. System Requirements

- **OS:** Windows 10 / 11 (64-bit) — also compatible with Linux/macOS Python environments.
- **Python:** 64-bit Python `3.11`–`3.13` (tested on Python `3.11.9`).
- **Hardware:** CPU execution is supported out of the box (no paid GPU, cloud API, or external database required).

---

## 2. Environment Setup

### Option A — Windows PowerShell Automated Setup (Existing `.venv` or Fresh Setup)

From the repository root (`DataGuard-ML`):

```powershell
.\Setup.ps1
```

To verify an existing environment without reinstalling packages:

```powershell
.\Setup.ps1 -CheckOnly
```

### Option B — Manual Virtual Environment Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
```

*(On Linux/macOS, activate with `source .venv/bin/activate`.)*

---

## 3. Verifying the Saved Assets & Integrity

Run the preflight and package checks:

```powershell
.venv\Scripts\python.exe scripts/validate_portable_package.py
.venv\Scripts\python.exe scripts/check_demo.py
.venv\Scripts\python.exe scripts/validate_endsem_final.py
```

---

## 4. Running the Predictive Safe-Repair Experiments

All thresholds for the Predictive Safe-Repair Intelligence Engine are configured in `configs/predictive_repair.yaml`.

### Fast Verification (Safety, Rare-Pattern Retention, Calibration & Restoration Only)

```powershell
.venv\Scripts\python.exe scripts/run_predictive_repair_experiments.py --skip-downstream
```

### Full Reproducible Experiment (Includes 3-Seed Downstream SmallCNN Training on 42,000 Benchmark)

```powershell
.venv\Scripts\python.exe scripts/run_predictive_repair_experiments.py --seeds 42 123 777
```

Outputs are written to `artifacts/predictive_repair/`:
- `artifacts/predictive_repair/experiment_results.json`
- `artifacts/predictive_repair/engine/` (`decisions.parquet`, `rare_patterns.parquet`, `risk_metrics.parquet`, `counterfactual_scenarios.json`, `repair_certificates.json`, `repair_certificates.csv`, `summary.json`)
- `artifacts/predictive_repair/downstream/` (per-seed SmallCNN checkpoints, logs, predictions, confusion matrices, metrics)

---

## 5. Launching the Streamlit Dashboard

### Windows One-Command Launcher

```powershell
.\Start-DataGuard.ps1
```

Optional flags:
- `.\Start-DataGuard.ps1 -CheckOnly` — verify environment and demo checksums without starting the browser
- `.\Start-DataGuard.ps1 -Port 8502` — run on a custom port

### Portable Direct Launch

```powershell
.venv\Scripts\python.exe -m streamlit run app/Home.py
```

Once open in the browser:
1. Open **My Dataset** (`Try Demo Dataset` or upload your own dataset ZIP).
2. Run/view **Data Check**.
3. Open **Clean & Review** and select **Predictive Safe-Repair Intelligence** to inspect suspicious images, compare counterfactual `KEEP / REMOVE / RELABEL / QUARANTINE` impacts, review rare-pattern warnings, approve/reject/quarantine/restore actions, export JSON/CSV Repair Evidence Certificates, and commit reversible dataset versions.
4. Open **Research & Validation → Predictive Safe-Repair** to view measured experimental comparisons.
5. Open **History & Help** for before-and-after version diffing and lossless rollback.

---

## 6. Running the Automated Test Suite

```powershell
.venv\Scripts\python.exe -m pytest -q
```

To run only the Predictive Safe-Repair test suite:

```powershell
.venv\Scripts\python.exe -m pytest tests/test_predictive_repair.py -v
```

