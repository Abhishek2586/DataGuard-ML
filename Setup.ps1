param(
    [switch]$CheckOnly,
    [string]$PythonExecutable
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$runtime = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'

if (-not $CheckOnly -and -not (Test-Path -LiteralPath $runtime)) {
    $selectedPython = $null
    $selectedArgs = @()
    if ($PythonExecutable) {
        if (-not (Test-Path -LiteralPath $PythonExecutable)) { throw "Python was not found: $PythonExecutable" }
        $selectedPython = (Resolve-Path -LiteralPath $PythonExecutable).Path
    } else {
        $candidates = @()
        if (Get-Command py -ErrorAction SilentlyContinue) {
            foreach ($ver in @('3.11', '3.12', '3.13')) { $candidates += @{ cmd = 'py'; args = @("-$ver") } }
        }
        if (Get-Command python -ErrorAction SilentlyContinue) {
            $candidates += @{ cmd = 'python'; args = @() }
        }
        if (Get-Command py -ErrorAction SilentlyContinue) {
            $candidates += @{ cmd = 'py'; args = @('-3') }
        }
        foreach ($c in $candidates) {
            try {
                $check = & $c.cmd @($c.args) -c "import sys; sys.exit(0 if (3,11) <= sys.version_info[:2] <= (3,13) and sys.maxsize > 2**32 else 1)" 2>$null
                if ($LASTEXITCODE -eq 0) {
                    $selectedPython = $c.cmd
                    $selectedArgs = $c.args
                    break
                }
            } catch {}
        }
    }
    if (-not $selectedPython) {
        throw 'A compatible 64-bit Python 3.11–3.13 installation was not found. Install Python 3.11–3.13 from python.org, then rerun Setup.ps1.'
    }
    $basePython = $selectedPython
    $pythonArgs = $selectedArgs
    & $basePython @pythonArgs -c "import sys; print('Python ' + sys.version.split()[0])"
    Write-Host '[SETUP] Creating a project-local virtual environment.'
    & $basePython @pythonArgs -m venv .venv
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $runtime)) { throw 'Could not create .venv. Check Python and folder permissions.' }
}

if (-not (Test-Path -LiteralPath $runtime)) { throw 'The project environment is missing. Run .\Setup.ps1 first.' }
& $runtime -c "import sys; print('Python ' + sys.version.split()[0]); sys.exit(0 if (3,11) <= sys.version_info[:2] <= (3,13) and sys.maxsize > 2**32 else 1)"
if ($LASTEXITCODE -ne 0) { throw 'The project environment needs 64-bit Python 3.11–3.13. Remove .venv and rerun setup with a compatible Python.' }

if (-not $CheckOnly) {
    Write-Host '[SETUP] Installing the saved dependency versions. Internet access is required for Python packages.'
    & $runtime -m pip install -r requirements-lock.txt
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. Check internet access and the pip error above, then rerun Setup.ps1.' }
    & $runtime -m pip install --no-deps -e .
    if ($LASTEXITCODE -ne 0) { throw 'Project installation failed. Check the pip error above.' }
}

Write-Host '[SETUP] Checking bundled data, model weights and saved analysis.'
& $runtime scripts/validate_portable_package.py
if ($LASTEXITCODE -ne 0) { throw 'Portable package validation failed. Re-extract the complete ZIP.' }
& $runtime scripts/check_demo.py
if ($LASTEXITCODE -ne 0) { throw 'The frozen Mid-Sem demo or its image references failed validation.' }
& $runtime scripts/validate_endsem_final.py
if ($LASTEXITCODE -ne 0) { throw 'The saved End-Sem results or frozen Mid-Sem hashes failed validation.' }
Write-Host '[SETUP] Success. Run .\Start-DataGuard.ps1 to open DataGuard ML.'
