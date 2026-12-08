<#
.SYNOPSIS
    Filter and fetch rated Visualizer.coffee espresso shots into a dedicated folder
    (data\visualizer_rated_shots) and run Per-User JND ETP1 trajectory prior training.

.DESCRIPTION
    Uses Visualizer.coffee's documented REST API filters (`community=true&full=true&min_enjoyment=1`)
    so only rated espresso shots with real bean identity, dry dose, and scale telemetry are saved.
    Automatically reuses any already-downloaded rated shots from `data\visualizer_shots` before making
    network requests.

    Default DelaySeconds is 3.1s to stay safely under Visualizer's 200 req / 10 min rolling API limit.

    When you upgrade to a Visualizer Premium trial (unlocking full community history beyond 30 days),
    either set environment variables in your terminal before running:
        $env:VISUALIZER_EMAIL = "you@example.com"
        $env:VISUALIZER_PASSWORD = "your-password"
        .\scripts\run_visualizer_rated_prior.ps1 -Limit 500 -RequireAuth
    or pass `-PromptAuth` to enter credentials securely without saving them in shell history.

.EXAMPLE
    # Offline only: harvest rated valid shots already in data\visualizer_shots + train ETP1 prior
    .\scripts\run_visualizer_rated_prior.ps1 -LocalOnly

.EXAMPLE
    # Pull 150 newly rated shots from Visualizer (recent ~30d without Premium) + evaluate ETP1 prior
    .\scripts\run_visualizer_rated_prior.ps1 -Limit 150

.EXAMPLE
    # Pull 1000 rated shots using your Premium trial account (prompts securely for login)
    .\scripts\run_visualizer_rated_prior.ps1 -Limit 1000 -PromptAuth -RequireAuth

.EXAMPLE
    # 2-stage diverse-user harvest: discover new historical users and pull only intact high-contrast bags
    .\scripts\run_visualizer_rated_prior.ps1 -DiverseUsers -Limit 5000 -PromptAuth -RequireAuth -SkipSeed -SkipTrain
#>
param(
    [int]$Limit = 150,
    [double]$DelaySeconds = 3.1,
    [int]$PerPage = 100,
    [int]$StartPage = 0,
    [int]$MinEnjoyment = 1,
    [int]$MaxEnjoyment = 100,
    [switch]$DiverseUsers,
    [int]$MinShotsPerBag = 2,
    [int]$MaxShotsPerBag = 20,
    [int]$MaxBagsPerUser = 5,
    [int]$MinExistingUserShots = 25,
    [int]$DiscoveryStartPage = 300,
    [int]$DiscoveryPageStride = 25,
    [double]$JndWinZ = 0.65,
    [double]$JndTieZ = 0.25,
    [double]$JndTrustWeight = 0.15,
    [int]$MinComparisons = 20,
    [int]$MinInstalls = 3,
    [switch]$LocalOnly,
    [switch]$SkipSeed,
    [switch]$SkipFetch,
    [switch]$SkipTrain,
    [switch]$ResetState,
    [switch]$ResetDiscoveryCursor,
    [switch]$RequireAuth,
    [switch]$PromptAuth,
    [string]$RatedDir = "",
    [string]$ReuseDir = ""
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$DataScriptsDir = Join-Path $RepoRoot "scripts\data"
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    throw "Virtualenv Python not found at $Python"
}

$EffectiveRatedDir = if ($RatedDir) { $RatedDir } else { Join-Path $RepoRoot "data\visualizer_rated_shots" }
$EffectiveReuseDir = if ($ReuseDir) { $ReuseDir } else { Join-Path $RepoRoot "data\visualizer_shots" }
$PriorBinOut = Join-Path $RepoRoot "data\models\visualizer_jnd_prior.etp1"
$PriorJsonOut = Join-Path $RepoRoot "data\models\visualizer_jnd_prior.json"

$promptedCreds = $false
$prevEmail = $env:VISUALIZER_EMAIL
$prevPassword = $env:VISUALIZER_PASSWORD

try {
    if ($PromptAuth -and -not $LocalOnly -and -not $SkipFetch) {
        $emailInput = Read-Host "Visualizer account email"
        $secPwd = Read-Host "Visualizer account password" -AsSecureString
        $bstr = [System.Runtime.InteropServices.Marshal]::SecureStringToBSTR($secPwd)
        try {
            $plainPwd = [System.Runtime.InteropServices.Marshal]::PtrToStringAuto($bstr)
        } finally {
            [System.Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
        }
        $env:VISUALIZER_EMAIL = $emailInput
        $env:VISUALIZER_PASSWORD = $plainPwd
        $promptedCreds = $true
        $RequireAuth = $true
    }

    if (-not $SkipSeed -and (Test-Path $EffectiveReuseDir)) {
        $seedArgs = @(
            (Join-Path $DataScriptsDir "fetch_visualizer_shots.py"),
            "--seed-only",
            "--rated-prior-only",
            "--out-dir", $EffectiveRatedDir,
            "--reuse-dir", $EffectiveReuseDir,
            "--min-enjoyment", $MinEnjoyment,
            "--max-enjoyment", $MaxEnjoyment
        )
        Write-Host "=== Seeding rated valid espresso shots from $EffectiveReuseDir ==="
        & $Python @seedArgs
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
    }

    if (-not $LocalOnly -and -not $SkipFetch) {
        if ($DiverseUsers) {
            $fetchArgs = @(
                (Join-Path $DataScriptsDir "fetch_visualizer_shots.py"),
                "--diverse-users",
                "--out-dir", $EffectiveRatedDir,
                "--limit", $Limit,
                "--delay-s", $DelaySeconds,
                "--min-enjoyment", $MinEnjoyment,
                "--max-enjoyment", $MaxEnjoyment,
                "--min-shots-per-bag", $MinShotsPerBag,
                "--max-shots-per-bag", $MaxShotsPerBag,
                "--max-bags-per-user", $MaxBagsPerUser,
                "--min-existing-user-shots", $MinExistingUserShots,
                "--discovery-start-page", $DiscoveryStartPage,
                "--discovery-page-stride", $DiscoveryPageStride
            )
            if (Test-Path $EffectiveReuseDir) {
                $fetchArgs += @("--reuse-dir", $EffectiveReuseDir)
            }
            if ($ResetState) { $fetchArgs += "--reset-state" }
            if ($ResetDiscoveryCursor) { $fetchArgs += "--reset-discovery-cursor" }
            if ($RequireAuth) { $fetchArgs += "--require-auth" }

            Write-Host "=== Diverse-user harvest into $EffectiveRatedDir (limit=$Limit, startPage=$DiscoveryStartPage, stride=$DiscoveryPageStride, bags/user=$MaxBagsPerUser, shots/bag=${MinShotsPerBag}..${MaxShotsPerBag}) ==="
        } else {
            $fetchArgs = @(
                (Join-Path $DataScriptsDir "fetch_visualizer_shots.py"),
                "--rated-prior-only",
                "--out-dir", $EffectiveRatedDir,
                "--limit", $Limit,
                "--per-page", $PerPage,
                "--delay-s", $DelaySeconds,
                "--min-enjoyment", $MinEnjoyment,
                "--max-enjoyment", $MaxEnjoyment
            )
            if (Test-Path $EffectiveReuseDir) {
                $fetchArgs += @("--reuse-dir", $EffectiveReuseDir)
            }
            if ($StartPage -gt 0) { $fetchArgs += @("--start-page", $StartPage) }
            if ($ResetState) { $fetchArgs += "--reset-state" }
            if ($ResetDiscoveryCursor) { $fetchArgs += "--reset-discovery-cursor" }
            if ($RequireAuth) { $fetchArgs += "--require-auth" }

            Write-Host "=== Fetching rated Visualizer shots into $EffectiveRatedDir (limit=$Limit, delay=${DelaySeconds}s) ==="
        }
        & $Python @fetchArgs
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
    }

    if (-not $SkipTrain) {
        $trainArgs = @(
            (Join-Path $PSScriptRoot "train_trajectory_prior.py"),
            "--visualizer-dir", $EffectiveRatedDir,
            "--jnd-win-z", $JndWinZ,
            "--jnd-tie-z", $JndTieZ,
            "--jnd-trust-weight", $JndTrustWeight,
            "--min-comparisons", $MinComparisons,
            "--min-installs", $MinInstalls,
            "--out-bin", $PriorBinOut,
            "--out-json", $PriorJsonOut
        )
        Write-Host "=== Evaluating & training Per-User JND ETP1 prior from $EffectiveRatedDir ==="
        & $Python @trainArgs
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
    }
} finally {
    if ($promptedCreds) {
        $env:VISUALIZER_EMAIL = $prevEmail
        $env:VISUALIZER_PASSWORD = $prevPassword
    }
}
