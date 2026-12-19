param(
    [ValidateRange(1024, 65535)][int]$Port = 8501,
    [switch]$NoBrowser,
    [switch]$CheckOnly
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$runtime = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $runtime)) { throw 'Run .\Setup.ps1 first.' }
& $runtime scripts/validate_portable_package.py
if ($LASTEXITCODE -ne 0) { throw 'Required bundled files are missing. Re-extract the package or rerun setup.' }
& $runtime scripts/check_demo.py
if ($LASTEXITCODE -ne 0) { throw 'The saved demo failed its startup check. Rerun .\Setup.ps1.' }
if ($CheckOnly) { Write-Host '[APP] Ready to launch. No saved results were regenerated.'; return }
$headless = if ($NoBrowser) { 'true' } else { 'false' }
Write-Host "[APP] Opening DataGuard ML at http://127.0.0.1:$Port"
Write-Host '[APP] Press Ctrl+C in this window to stop the application.'
& $runtime -m streamlit run app/Home.py --server.address 127.0.0.1 --server.port $Port --server.headless $headless --browser.gatherUsageStats false
if ($LASTEXITCODE -ne 0) { throw "The app stopped with exit code $LASTEXITCODE. Check whether port $Port is available." }
