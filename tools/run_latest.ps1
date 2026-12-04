# Start the newest Cardiac CTA Workbench straight from GitHub source (for the tune-up phase).
# Pulls main, reinstalls only when dependencies changed, then launches the GUI. No installer rebuild needed.
#   powershell -ExecutionPolicy Bypass -File tools\run_latest.ps1
param([string]$Repo = (Split-Path -Parent $PSScriptRoot))
$ErrorActionPreference = "Stop"
Set-Location $Repo
# Prefer the GPU (CUDA) environment when it exists; it falls back to the CPU by itself.
$venv = if (Test-Path (Join-Path $Repo ".venv-gpu\Scripts\python.exe")) { ".venv-gpu" } else { ".venv" }
$py = Join-Path $Repo "$venv\Scripts\python.exe"
$pyw = Join-Path $Repo "$venv\Scripts\pythonw.exe"
if (-not (Test-Path $py)) { $py = "python"; $pyw = "pythonw" }

$before = (git rev-parse HEAD).Trim()
git fetch --quiet origin main
git merge --ff-only --quiet origin/main
$after = (git rev-parse HEAD).Trim()
if ($before -ne $after) {
    $changed = git diff --name-only $before $after
    if ($changed -match "requirements.txt|pyproject.toml") {
        Write-Host "Dependencies changed: updating the environment..."
        & $py -m pip install --quiet -r requirements.txt
        & $py -m pip install --quiet -e . --no-deps
    }
}
$short = $after.Substring(0, 7)
Write-Host "Starting Cardiac CTA Workbench from source at $short ($venv)"
Start-Process -FilePath $pyw -ArgumentList "-m", "cardiac_cta" -WorkingDirectory $Repo
