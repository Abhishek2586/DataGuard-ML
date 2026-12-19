param(
    [ValidateRange(1024, 65535)][int]$Port = 8501,
    [switch]$NoBrowser,
    [switch]$CheckOnly
)

& (Join-Path $PSScriptRoot 'Start-DataGuard.ps1') -Port $Port -NoBrowser:$NoBrowser -CheckOnly:$CheckOnly
exit $LASTEXITCODE
