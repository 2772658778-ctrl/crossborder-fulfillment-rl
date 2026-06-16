#!/usr/bin/env pwsh
$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Host "=== CrossBorder-Fulfillment-RL Startup ==="
Write-Host "Working directory: $(Get-Location)"

# Run unified verification
python scripts/verify_repo.py
$ExitCode = $LASTEXITCODE

if ($ExitCode -eq 0) {
    Write-Host ""
    Write-Host "=== Startup OK ==="
} else {
    Write-Host ""
    Write-Host "=== Startup FAILED (exit code $ExitCode) ==="
    Write-Host "Fix verification errors before proceeding."
}

exit $ExitCode
