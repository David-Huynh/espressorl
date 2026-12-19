<#
.SYNOPSIS
    Run the productionized EspressoRL Model Audit & Release-Gate Suite.

.EXAMPLE
    .\scripts\evaluation\run_model_audit.ps1 -Policy data\models\neubay_actor_v3.json
    .\scripts\evaluation\run_model_audit.ps1 -All -StrictGates
#>
param(
    [string]$WorldModel = "",
    [string]$RewardModel = "",
    [string]$SequenceReward = "",
    [string]$Policy = "",
    [switch]$All,
    [switch]$UnifiedBenchmark,
    [string]$UnifiedModes = "adaptive",
    [int]$UnifiedBags = 12,
    [switch]$RunH3Cv,
    [switch]$ActorOwnsYield,
    [switch]$StrictGates,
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

function Resolve-RepoPath([string]$p) {
    if ([string]::IsNullOrWhiteSpace($p)) { return "" }
    if ([System.IO.Path]::IsPathRooted($p)) { return $p }
    return (Join-Path $RepoRoot $p)
}

$auditArgs = @(
    (Join-Path $PSScriptRoot "audit_models.py"),
    "--hydraulic-cache", (Join-Path $RepoRoot "data\cache\hydraulic_corpus_v1.npz"),
    "--rated-cache", (Join-Path $RepoRoot "data\cache\rated_preference_corpus_v2.npz"),
    "--device", $Device
)
if ($All) {
    $auditArgs += "--all"
}
if ($UnifiedBenchmark) {
    $auditArgs += @("--unified-benchmark", "--unified-modes", $UnifiedModes, "--unified-bags", "$UnifiedBags")
}
if (-not [string]::IsNullOrWhiteSpace($WorldModel)) {
    $auditArgs += @("--world-model", (Resolve-RepoPath $WorldModel))
}
if (-not [string]::IsNullOrWhiteSpace($RewardModel)) {
    $auditArgs += @("--reward-model", (Resolve-RepoPath $RewardModel))
}
if (-not [string]::IsNullOrWhiteSpace($SequenceReward)) {
    $auditArgs += @("--sequence-reward", (Resolve-RepoPath $SequenceReward))
}
if (-not [string]::IsNullOrWhiteSpace($Policy)) {
    $auditArgs += @("--policy", (Resolve-RepoPath $Policy))
}
if ($RunH3Cv) {
    $auditArgs += "--run-h3-cv"
}
if ($ActorOwnsYield) {
    $auditArgs += "--actor-owns-yield"
}
if ($StrictGates) {
    $auditArgs += "--strict-gates"
}

Write-Host "=== Running EspressoRL Production Model Audit Suite (device=$Device) ==="
& $Python @auditArgs
exit $LASTEXITCODE
