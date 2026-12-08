<#
.SYNOPSIS
    Train and audit the K-member NEUBAY Hydraulic World Model (source-agnostic across Visualizer, SproFiler, GaggiMate, and Gaggiuino).

.EXAMPLE
    # Train directly from packed corpus cache (recommended)
    .\scripts\training\run_world_model.ps1 -SkipFetch

.EXAMPLE
    # Rebuild binary cache from all local/community shot folders + train + audit
    .\scripts\training\run_world_model.ps1 -SkipFetch -RebuildCache

.EXAMPLE
    # Include a local GaggiMate export folder at full trust
    .\scripts\training\run_world_model.ps1 -SkipFetch -LocalGaggiMateDir "data\local_gaggimate"
#>
param(
    [int]$Limit = 25,
    [double]$DelaySeconds = 1.0,
    [int]$PerPage = 100,
    [int]$Epochs = 12,
    [int]$BatchSize = 64,
    [int]$HiddenDim = 48,
    [int]$EnsembleSize = 100,
    [int]$EnsemblePoolSize = 128,
    [int]$EarlyStoppingPatience = 5,
    [double]$PriorAnchorWeight = 0.001,
    [double]$ModalityDropout = 0.5,
    [double]$ScheduledSamplingProb = 0.75,
    [double]$LowPressureLossBoost = 3.0,
    [string]$ModelOut = "",
    [double]$ValFraction = 0.15,
    [double]$TestFraction = 0.15,
    [string]$Device = "auto",
    [int]$MaxEpisodes = 0,
    [switch]$RebuildCache,
    [switch]$UseCpuVenv,
    [switch]$SkipFetch,
    [switch]$SkipTrain,
    [switch]$SkipAudit,
    [switch]$SkipSproFiler,
    [switch]$SkipVisualizer,
    [switch]$ResetState,
    [switch]$MyShots,
    [string]$LocalGaggiMateDir = "",
    [string]$SproFilerDir = "",
    [string]$GaggiuinoDir = ""
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$DataScriptsDir = Join-Path $RepoRoot "scripts\data"
$RocmPython = Join-Path $RepoRoot ".venv-rocm\Scripts\python.exe"
$CpuPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$Python = if (-not $UseCpuVenv -and (Test-Path $RocmPython)) { $RocmPython } else { $CpuPython }
if (-not (Test-Path $Python)) {
    throw "Virtualenv Python not found at $Python"
}

$VisualizerDir = Join-Path $RepoRoot "data\visualizer_shots"
$VisualizerRatedDir = Join-Path $RepoRoot "data\visualizer_rated_shots"
$DefaultSproFilerDir = Join-Path $RepoRoot "data\sprofiler_shots"
$EffectiveSproFilerDir = if ($SproFilerDir) { $SproFilerDir } else { $DefaultSproFilerDir }
$PackedCachePath = Join-Path $RepoRoot "data\cache\hydraulic_corpus_v1.npz"
$ResolvedModelOut = if ($ModelOut) {
    if ([System.IO.Path]::IsPathRooted($ModelOut)) { $ModelOut } else { Join-Path $RepoRoot $ModelOut }
} elseif ($EnsembleSize -eq 100) {
    Join-Path $RepoRoot "data\models\hydraulic_world_model_k100.json"
} else {
    Join-Path $RepoRoot "data\models\hydraulic_world_model.json"
}

if (-not $SkipFetch -and -not $SkipVisualizer) {
    $fetchArgs = @(
        (Join-Path $DataScriptsDir "fetch_visualizer_shots.py"),
        "--out-dir", $VisualizerDir,
        "--limit", $Limit,
        "--per-page", $PerPage,
        "--delay-s", $DelaySeconds
    )
    if ($ResetState) { $fetchArgs += "--reset-state" }
    if ($MyShots) { $fetchArgs += "--my-shots" }

    Write-Host "=== Fetching Visualizer shots (limit=$Limit, delay=${DelaySeconds}s) ==="
    & $Python @fetchArgs
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

if (-not $SkipTrain) {
    $useCache = (-not $SkipVisualizer -and -not $SkipSproFiler -and -not $GaggiuinoDir -and (Test-Path $PackedCachePath) -and -not $RebuildCache)
    if ($RebuildCache) {
        $cacheArgs = @(
            (Join-Path $DataScriptsDir "build_hydraulic_cache.py"),
            "--out", $PackedCachePath
        )
        if (-not $SkipVisualizer -and (Test-Path $VisualizerDir)) { $cacheArgs += @("--visualizer-exports", $VisualizerDir) }
        if (-not $SkipVisualizer -and (Test-Path $VisualizerRatedDir)) { $cacheArgs += @("--visualizer-exports", $VisualizerRatedDir) }
        if (-not $SkipSproFiler -and (Test-Path $EffectiveSproFilerDir)) { $cacheArgs += @("--gaggiuino-exports", $EffectiveSproFilerDir) }
        if ($LocalGaggiMateDir) { $cacheArgs += @("--local-gaggimate-exports", $LocalGaggiMateDir) }
        if ($GaggiuinoDir) { $cacheArgs += @("--gaggiuino-exports", $GaggiuinoDir) }
        Write-Host "=== Building packed ragged binary hydraulic cache ($PackedCachePath) ==="
        & $Python @cacheArgs
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        $useCache = $true
    }

    $trainArgs = @(
        (Join-Path $PSScriptRoot "train_hydraulic_world_model.py"),
        "--out", $ResolvedModelOut,
        "--epochs", $Epochs,
        "--batch-size", $BatchSize,
        "--hidden-dim", $HiddenDim,
        "--ensemble-size", $EnsembleSize,
        "--ensemble-pool-size", $EnsemblePoolSize,
        "--early-stopping-patience", $EarlyStoppingPatience,
        "--prior-anchor-weight", $PriorAnchorWeight,
        "--modality-dropout", $ModalityDropout,
        "--scheduled-sampling-prob", $ScheduledSamplingProb,
        "--low-pressure-loss-boost", $LowPressureLossBoost,
        "--val-fraction", $ValFraction,
        "--test-fraction", $TestFraction,
        "--device", $Device,
        "--verbose"
    )
    if ($MaxEpisodes -gt 0) {
        $trainArgs += @("--max-episodes", $MaxEpisodes)
    }
    if (-not $SkipAudit) {
        $trainArgs += "--run-audit"
    }
    if ($useCache) {
        $trainArgs += @("--packed-cache", $PackedCachePath)
        if ($LocalGaggiMateDir -and -not $RebuildCache) {
            $trainArgs += @("--local-gaggimate-exports", $LocalGaggiMateDir)
        }
    } else {
        if (-not $SkipVisualizer -and (Test-Path $VisualizerDir)) {
            $trainArgs += @("--visualizer-exports", $VisualizerDir)
        }
        if (-not $SkipVisualizer -and (Test-Path $VisualizerRatedDir)) {
            $trainArgs += @("--visualizer-exports", $VisualizerRatedDir)
        }
        if (-not $SkipSproFiler -and (Test-Path $EffectiveSproFilerDir)) {
            $trainArgs += @("--gaggiuino-exports", $EffectiveSproFilerDir)
        }
        if ($LocalGaggiMateDir) {
            $trainArgs += @("--local-gaggimate-exports", $LocalGaggiMateDir)
        }
        if ($GaggiuinoDir) {
            $trainArgs += @("--gaggiuino-exports", $GaggiuinoDir)
        }
    }

    Write-Host "=== Training NEUBAY hydraulic world model (K=$EnsembleSize, epochs=$Epochs, batch=$BatchSize, device=$Device, python=$Python) ==="
    & $Python @trainArgs
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}
