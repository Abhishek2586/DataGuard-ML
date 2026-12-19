# Start DataGuard ML on Windows

Install **64-bit Python 3.11, 3.12 or 3.13** first. During Python installation, enable the Windows launcher (`py`) or add Python to PATH. Keep an internet connection for the first setup so Python packages can be installed. The saved datasets, model weights and research artifacts are already in this ZIP.

## First time

Extract the complete ZIP. Open PowerShell in the extracted `DataGuard-ML` folder and run:

```powershell
.\Setup.ps1
```

Setup creates `.venv`, installs the locked dependencies, checks the bundled data and pretrained weights, validates the demo, and verifies the saved End-Sem results and all 49 frozen Mid-Sem hashes. A clear success message appears when it finishes. It does not rerun training or change measured results.

## Every next time

From the same folder run:

```powershell
.\Start-DataGuard.ps1
```

The app opens at `http://127.0.0.1:8501`. Keep the PowerShell window open while using the app; press Ctrl+C there to stop it. If the browser does not open, enter that local address manually. To use another port, run `.\Start-DataGuard.ps1 -Port 8502`.

If PowerShell blocks local scripts, use this **for the current PowerShell window only** and retry:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\Setup.ps1
```

If setup reports that Python is missing, install a supported 64-bit Python and reopen PowerShell. If pip reports a download error, reconnect to the internet and rerun setup; the existing `.venv` will be reused. If an artifact check fails, re-extract the complete ZIP rather than regenerating or replacing a saved result. The old `Start-Demo.ps1` command remains as an alias; `Start-DataGuard.ps1` is the main launcher.

Optional checks after setup:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\validate_endsem_final.py
```

The current research and demo pages use the saved artifacts included here. Custom dataset upload and its audit run locally; a newly uploaded dataset has no known correct-answer labels or benchmark accuracy. Source code and more detail are in [README.md](README.md).
