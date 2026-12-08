<#
.SYNOPSIS
    Train, cross-validate, and audit the H3 History-Conditioned Preference Reward Model.

.EXAMPLE
    # Train from cached rated preference corpus
    .\scripts\training\run_preference_reward.ps1

.EXAMPLE
    # Force rebuild of packed rated preference cache from raw JSONs
    .\scripts\training\run_preference_reward.ps1 -RebuildCache
#>
param(
    [int]$Epochs = 60,
    [int]$BatchSize = 512,
    [int]$HiddenDim = 64,
    [int]$EmbDim = 32,
    [int]$MaxHistoryPairs = 10,
    [int]$CvFolds = 5,
    [double]$LearningRate = 0.003,
    [double]$WeightDecay = 0.03,
    [string]$Device = "auto",
    [switch]$RebuildCache,
    [switch]$SkipAudit,
    [switch]$UseCpuVenv
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$RocmPython = Join-Path $RepoRoot ".venv-rocm\Scripts\python.exe"
$CpuPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$Python = if (-not $UseCpuVenv -and (Test-Path $RocmPython)) { $RocmPython } else { $CpuPython }
if (-not (Test-Path $Python)) {
    throw "Virtualenv Python not found at $Python"
}

$RatedDir = Join-Path $RepoRoot "data\visualizer_rated_shots"
$CachePath = Join-Path $RepoRoot "data\cache\rated_preference_corpus_v1.npz"
$ModelOut = Join-Path $RepoRoot "data\models\preference_reward_h3.json"

$trainArgs = @(
    (Join-Path $PSScriptRoot "train_preference_reward.py"),
    "--out", $ModelOut,
    "--epochs", $Epochs,
    "--batch-size", $BatchSize,
    "--hidden-dim", $HiddenDim,
    "--emb-dim", $EmbDim,
    "--max-history-pairs", $MaxHistoryPairs,
    "--cv-folds", $CvFolds,
    "--lr", $LearningRate,
    "--weight-decay", $WeightDecay,
    "--device", $Device,
    "--verbose"
)
if (-not $SkipAudit) {
    $trainArgs += "--run-audit"
}

if ((Test-Path $CachePath) -and -not $RebuildCache) {
    $trainArgs += @("--packed-cache", $CachePath)
} else {
    if (-not (Test-Path $RatedDir)) {
        throw "Rated Visualizer shots directory not found at $RatedDir"
    }
    $trainArgs += @("--visualizer-rated", $RatedDir, "--save-cache", $CachePath)
}

Write-Host "=== Training H3 Preference Reward Model (epochs=$Epochs, cv=$CvFolds, device=$Device, python=$Python) ==="
& $Python @trainArgs
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
