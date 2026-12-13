param(
  [string]$ForecastSource = "opendata",
  [string]$InitUtc = "",
  [string]$TargetStart = "",
  [string]$TargetEnd = "",
  [string]$Aggregation = "custom",
  [string]$OpenDataSource = "google",
  [switch]$Deterministic,
  [switch]$AllowFallbackSolver
)

# Version 2026-12-13: los pasos del modelo viven en scripts\run_pipeline.py, que es el mismo
# orquestador que usa GitHub Actions. Este script solo prepara el entorno de la PC.

$ErrorActionPreference = "Stop"
if (Get-Variable PSNativeCommandUseErrorActionPreference -ErrorAction SilentlyContinue) {
  $PSNativeCommandUseErrorActionPreference = $false
}
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

# Bloqueo exclusivo compartido entre el boton "Correr modelo" y la tarea programada.
# Windows libera el handle al terminar el proceso.
New-Item -ItemType Directory -Force -Path (Join-Path $Root "work") | Out-Null
$LockPath = Join-Path $Root "work\actualizacion.lock"
try {
  $LockHandle = [System.IO.File]::Open($LockPath, [System.IO.FileMode]::OpenOrCreate, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
} catch {
  Write-Host "Ya hay una actualizacion en curso (bloqueo: $LockPath). Se cancela esta ejecucion."
  exit 3
}

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
  throw "No se encontro Python en PATH. Instala Python 3.10+ y marca 'Add python.exe to PATH'."
}

if (-not (Test-Path ".venv")) {
  python -m venv .venv
}

$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
& $VenvPython -m pip install --upgrade pip
& $VenvPython -m pip install -r requirements.txt

$env:MPLCONFIGDIR = Join-Path $Root "work\matplotlib"
$env:XDG_DATA_HOME = Join-Path $Root "work\xdg"
$env:TQDM_DISABLE = "1"
$env:PYTHONIOENCODING = "utf-8"
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }

$PipelineArgs = @(
  "scripts\run_pipeline.py",
  "--environment", "local",
  "--forecast-source", $ForecastSource,
  "--aggregation", $Aggregation,
  "--opendata-source", $OpenDataSource
)
if ($InitUtc) { $PipelineArgs += @("--init-utc", $InitUtc) }
if ($TargetStart) { $PipelineArgs += @("--target-start", $TargetStart) }
if ($TargetEnd) { $PipelineArgs += @("--target-end", $TargetEnd) }
if ($Deterministic) { $PipelineArgs += "--deterministic" }
if ($AllowFallbackSolver) { $PipelineArgs += "--allow-fallback-solver" }

$ErrorActionPreference = "Continue"
& $VenvPython @PipelineArgs
$Code = $LASTEXITCODE

Write-Host ""
Write-Host "Abre: local\vp200_argentina_diario.html"
exit $Code
