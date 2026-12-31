# Build the Tempest NSIS installer.
# PowerShell 5.1 compatible: use ';' as the statement separator.
#
# Builds tempest-ctl, stages it as a Tauri externalBin sidecar only for this
# build, and bundles with a temporary --config override so that
# desktop/src-tauri/tauri.conf.json stays clean and `cargo build --bins`
# keeps working with no pre-staged sidecars in dev.

$ErrorActionPreference = 'Stop'

function Find-Tool {
    param(
        [Parameter(Mandatory = $true)][string[]]$Names,
        [string[]]$FallbackPaths = @()
    )
    foreach ($name in $Names) {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue
        if ($null -ne $cmd -and -not [string]::IsNullOrEmpty($cmd.Source)) {
            return $cmd.Source
        }
    }
    foreach ($candidate in $FallbackPaths) {
        if (Test-Path $candidate -PathType Leaf) {
            return $candidate
        }
    }
    return $null
}

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if ([string]::IsNullOrEmpty($scriptDir)) {
    $scriptDir = (Get-Location).Path
}
$repoRoot = (Resolve-Path (Join-Path $scriptDir '..\..')).Path
$tauriDir = Join-Path $repoRoot 'desktop\src-tauri'

$cargoPath = Find-Tool -Names @('cargo.exe', 'cargo') -FallbackPaths @(
    (Join-Path $env:USERPROFILE '.cargo\bin\cargo.exe')
)
$cargoTauriPath = Find-Tool -Names @('cargo-tauri.exe', 'cargo-tauri') -FallbackPaths @(
    (Join-Path $env:USERPROFILE '.cargo\bin\cargo-tauri.exe')
)
$makensisPath = Find-Tool -Names @('makensis.exe', 'makensis') -FallbackPaths @(
    'C:\Program Files (x86)\NSIS\makensis.exe',
    'C:\Program Files\NSIS\makensis.exe'
)

$missing = @()
if ([string]::IsNullOrEmpty($cargoPath)) { $missing += 'cargo' }
if ([string]::IsNullOrEmpty($cargoTauriPath)) { $missing += 'cargo-tauri' }
if ([string]::IsNullOrEmpty($makensisPath)) { $missing += 'makensis' }
if ($missing.Count -gt 0) {
    Write-Host 'Missing required tool(s):' -ForegroundColor Red
    foreach ($tool in $missing) { Write-Host ('  - ' + $tool) -ForegroundColor Red }
    Write-Host ''
    Write-Host 'Install the missing tool(s) and re-run this script:'
    Write-Host '  cargo install tauri-cli'
    Write-Host '  winget install NSIS.NSIS'
    Write-Host '  (cargo comes with Rust; see https://rustup.rs/ if it is also missing.)'
    exit 1
}

$releaseDir = Join-Path $tauriDir 'target\release'
$ctlSource = Join-Path $releaseDir 'tempest-ctl.exe'
$binariesDir = Join-Path $tauriDir 'binaries'
$ctlStaged = Join-Path $binariesDir 'tempest-ctl-x86_64-pc-windows-msvc.exe'
$overridePath = Join-Path ([System.IO.Path]::GetTempPath()) ('tempest-tauri-nsis-' + [guid]::NewGuid().ToString() + '.json')
$exitCode = 0

Push-Location $tauriDir
try {
    Write-Host 'Building tempest-ctl (release)...'
    & $cargoPath build --release --bin tempest-ctl
    if ($LASTEXITCODE -ne 0) {
        throw ('cargo build --release --bin tempest-ctl failed with exit code ' + $LASTEXITCODE)
    }
    if (-not (Test-Path $ctlSource -PathType Leaf)) {
        throw ('Expected build output not found: ' + $ctlSource)
    }

    Write-Host 'Staging tempest-ctl as an externalBin sidecar for this build only...'
    New-Item -ItemType Directory -Path $binariesDir -Force | Out-Null
    Copy-Item -Path $ctlSource -Destination $ctlStaged -Force

    $overrideJson = '{"bundle": {"externalBin": ["binaries/tempest-ctl"]}}'
    [System.IO.File]::WriteAllText($overridePath, $overrideJson)

    Write-Host 'Building NSIS bundle...'
    & $cargoPath tauri build --bundles nsis --config $overridePath
    if ($LASTEXITCODE -ne 0) {
        throw ('cargo tauri build --bundles nsis failed with exit code ' + $LASTEXITCODE)
    }

    $installerDir = Join-Path $releaseDir 'bundle\nsis'
    $installer = Get-ChildItem -Path $installerDir -Filter '*.exe' -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1
    if ($null -eq $installer) {
        throw ('No NSIS installer (.exe) found in ' + $installerDir)
    }
    $sizeMb = $installer.Length / 1MB
    Write-Host ('Installer: ' + $installer.FullName)
    Write-Host ('Size: {0:N2} MB' -f $sizeMb)
} catch {
    $exitCode = 1
    Write-Host ('Error: ' + $_.Exception.Message) -ForegroundColor Red
} finally {
    if (Test-Path $overridePath -PathType Leaf) {
        Remove-Item -Path $overridePath -Force -ErrorAction SilentlyContinue
    }
    Pop-Location
}

exit $exitCode
