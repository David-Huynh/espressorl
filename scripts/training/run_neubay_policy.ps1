<#
.SYNOPSIS
    Train and audit the Step 3 Closed-Loop Recurrent REDQ NEUBAY Actor-Critic policy.

.EXAMPLE
    .\scripts\training\run_neubay_policy.ps1 -Iterations 500 -SkipBeanContext -MinYieldMult 0.65 -MaxYieldMult 1.45 -OutFile data\models\neubay_actor_v3.json
#>
param(
    [int]$Iterations = 150,
    [int]$UpdatesPerIter = 10,
    [int]$RolloutBatchSize = 64,
    [int]$TrainBatchSize = 32,
    [int]$RnnHiddenDim = 128,
    [int]$MlpHiddenDim = 128,
    [int]$CriticEnsembleSize = 10,
    [double]$RealDataRatio = 0.5,
    [double]$TdLambda = 0.95,
    [double]$RnnLr = 3e-5,
    [double]$AlphaLr = 1e-3,
    [double]$InitialAlpha = 0.01,
    [double]$RewardScale = 10.0,
    [int]$EvalEpisodes = 256,
    [int]$EvalEvery = 100,
    [double]$HistorySampleProb = -1.0,
    [double]$SoupSampleProb = -1.0,
    [double]$StyleRandomizationProb = 0.35,
    [string]$HistoryEncodingMode = "legacy_mean_diff",
    [double]$BracketedHistoryProb = 0.0,
    [double]$MinYieldMult = -1.0,
    [double]$MaxYieldMult = -1.0,
    [double]$OuRhoPressure = 0.97,
    [double]$OuRhoFlow = 0.97,
    [double]$OuRhoYield = 0.995,
    [double]$OuRhoMode = 0.985,
    [switch]$SkipBeanContext,
    [switch]$DualLimit,
    [switch]$ActorOwnsYield,
    [switch]$SkipAudit,
    [string]$OutFile = "data\models\neubay_actor_v1.json",
    [string]$Device = "auto",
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

$HydraulicCache = Join-Path $RepoRoot "data\cache\hydraulic_corpus_v1.npz"
$RatedCache = Join-Path $RepoRoot "data\cache\rated_preference_corpus_v1.npz"
$WorldModel = Join-Path $RepoRoot "data\models\hydraulic_world_model_k100.json"
$RewardModel = Join-Path $RepoRoot "data\models\preference_reward_h3.json"
$PolicyOut = if ([System.IO.Path]::IsPathRooted($OutFile)) { $OutFile } else { Join-Path $RepoRoot $OutFile }

$trainArgs = @(
    (Join-Path $PSScriptRoot "train_neubay_policy.py"),
    "--hydraulic-cache", $HydraulicCache,
    "--rated-cache", $RatedCache,
    "--world-model", $WorldModel,
    "--reward-model", $RewardModel,
    "--out", $PolicyOut,
    "--iterations", $Iterations,
    "--updates-per-iter", $UpdatesPerIter,
    "--rollout-batch-size", $RolloutBatchSize,
    "--train-batch-size", $TrainBatchSize,
    "--rnn-hidden-dim", $RnnHiddenDim,
    "--mlp-hidden-dim", $MlpHiddenDim,
    "--critic-ensemble-size", $CriticEnsembleSize,
    "--rnn-lr", $RnnLr,
    "--alpha-lr", $AlphaLr,
    "--initial-alpha", $InitialAlpha,
    "--reward-scale", $RewardScale,
    "--real-data-ratio", $RealDataRatio,
    "--td-lambda", $TdLambda,
    "--eval-episodes", $EvalEpisodes,
    "--eval-every", $EvalEvery,
    "--ou-rho-pressure", $OuRhoPressure,
    "--ou-rho-flow", $OuRhoFlow,
    "--ou-rho-yield", $OuRhoYield,
    "--ou-rho-mode", $OuRhoMode,
    "--style-randomization-prob", $StyleRandomizationProb,
    "--history-encoding-mode", $HistoryEncodingMode,
    "--bracketed-history-prob", $BracketedHistoryProb,
    "--device", $Device,
    "--verbose"
)
if ($HistorySampleProb -ge 0.0) {
    $trainArgs += @("--history-sample-prob", $HistorySampleProb)
}
if ($SoupSampleProb -ge 0.0) {
    $trainArgs += @("--soup-sample-prob", $SoupSampleProb)
}
if ($MinYieldMult -gt 0.0) {
    $trainArgs += @("--min-yield-mult", $MinYieldMult)
}
if ($MaxYieldMult -gt 0.0) {
    $trainArgs += @("--max-yield-mult", $MaxYieldMult)
}
if ($SkipBeanContext) {
    $trainArgs += "--skip-bean-context"
}
if ($DualLimit) {
    $trainArgs += "--dual-limit"
}
if ($ActorOwnsYield) {
    $trainArgs += "--actor-owns-yield"
}
if (-not $SkipAudit) {
    $trainArgs += "--run-audit"
}

Write-Host "=== Training Step 3 Recurrent REDQ NEUBAY Policy (iters=$Iterations, E_Q=$CriticEnsembleSize, kappa=$RealDataRatio, device=$Device) ==="
& $Python @trainArgs
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
