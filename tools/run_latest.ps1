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

git fetch --quiet origin main
git merge --ff-only --quiet origin/main
$after = (git rev-parse HEAD).Trim()
# Reinstall when requirements.txt / pyproject.toml differ from what this environment was last set up with
# (a hash stamp in the venv), whoever pulled the code. torch is left alone so the CUDA build is never replaced.
$hash = (Get-FileHash requirements.txt -Algorithm SHA256).Hash + (Get-FileHash pyproject.toml -Algorithm SHA256).Hash
$stamp = Join-Path $Repo "$venv\.deps_stamp"
$old = if (Test-Path $stamp) { (Get-Content $stamp -Raw).Trim() } else { "" }
if ($old -ne $hash) {
    Write-Host "Dependencies changed: updating the environment..."
    $req = Join-Path $env:TEMP "cctawb_requirements_no_torch.txt"
    Get-Content requirements.txt | Where-Object { $_ -notmatch "^\s*torch" } | Set-Content $req
    & $py -m pip install --quiet -r $req
    & $py -m pip install --quiet -e . --no-deps
    if ($LASTEXITCODE -eq 0) { Set-Content -Path $stamp -Value $hash }
}
$short = $after.Substring(0, 7)
Write-Host "Starting Cardiac CTA Workbench from source at $short ($venv)"
Start-Process -FilePath $pyw -ArgumentList "-m", "cardiac_cta" -WorkingDirectory $Repo
