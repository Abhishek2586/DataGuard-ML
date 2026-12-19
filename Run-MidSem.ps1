$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$localPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $localPython)) { throw 'Run Setup.ps1 first to create the Python environment.' }
& $localPython scripts/run_midsem_all.py @args
exit $LASTEXITCODE
