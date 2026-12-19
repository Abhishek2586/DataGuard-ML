# Mid-Sem is built and measured

1. Run `Start-Demo.ps1` from this folder (prepared environment on this machine), or open http://127.0.0.1:8501 while the local server is running.
2. Follow `docs/MIDSEM_DEMO_SCRIPT.md` and show the frozen run.
3. Read `docs/MIDSEM_RESULTS.md` for actual results and `docs/MIDSEM_PROGRESS_REPORT.md` for a progress-report draft.
4. Use `review_assets/midsem/` for faculty review images and `docs/VIVA_PREPARATION.md` for team preparation.
5. For a fresh computer, install Python 3.11+, run `Setup.ps1`, then `Start-Demo.ps1`. The portable ZIP includes processed images and frozen measured artifacts; it omits the large raw CIFAR archive and downloaded ResNet weights. Regeneration downloads these again.

24 tests passed. The full pipeline and cached one-command replay passed. Source data and observed labels are preserved. Cleaning did not improve accuracy in the preliminary one-seed experiment; the report states this plainly.
