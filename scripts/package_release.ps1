param(
  [string]$Version = "v0.1.0",
  [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot),
  [string]$RocmRoot = (Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) ".rocm-win"),
  [string]$OutDir = (Join-Path (Split-Path -Parent $PSScriptRoot) "dist")
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$stageName = "tempest-$Version-windows-rdna4"
$stageDir = Join-Path $OutDir $stageName
$zipPath = Join-Path $OutDir "$stageName.zip"

$tempestExe = Join-Path $RepoRoot "bin\tempest.exe"
$desktopExe = Join-Path $RepoRoot "desktop\src-tauri\target\release\tempest-desktop.exe"

foreach ($req in @($tempestExe, $desktopExe, (Join-Path $RepoRoot "README.md"), (Join-Path $RepoRoot "LICENSE"))) {
  if (-not (Test-Path $req)) { throw "Missing required file: $req" }
}

if (Test-Path $stageDir) { Remove-Item -Recurse -Force $stageDir }
if (Test-Path $zipPath) { Remove-Item -Force $zipPath }
New-Item -ItemType Directory -Force -Path (Join-Path $stageDir "bin") | Out-Null

Copy-Item -Force $tempestExe (Join-Path $stageDir "bin\tempest.exe")
Copy-Item -Force $desktopExe (Join-Path $stageDir "tempest-desktop.exe")
Copy-Item -Force (Join-Path $RepoRoot "README.md") (Join-Path $stageDir "README.md")
Copy-Item -Force (Join-Path $RepoRoot "LICENSE") (Join-Path $stageDir "LICENSE")

# Bundle required ROCm/HIP runtime DLLs alongside bin/tempest.exe
$rocmBinDirs = @(
  (Join-Path $RocmRoot "Lib\site-packages\_rocm_sdk_core\bin"),
  (Join-Path $RocmRoot "Lib\site-packages\_rocm_sdk_libraries\bin"),
  (Join-Path $RocmRoot "Lib\site-packages\_rocm_sdk_libraries_custom\bin"),
  (Join-Path $RocmRoot "Lib\site-packages\_rocm_sdk_devel\bin")
) | Where-Object { Test-Path $_ }

$dllNames = @(
  "amdhip64_7.dll",
  "rocm_kpack.dll",
  "amd_comgr.dll",
  "hipblas.dll",
  "libhipblaslt.dll",
  "libtensilelite-host.dll",
  "origami.dll",
  "rocblas.dll",
  "rocsolver.dll"
)

$copied = @()
foreach ($dll in $dllNames) {
  foreach ($dir in $rocmBinDirs) {
    $cand = Join-Path $dir $dll
    if (Test-Path $cand) {
      Copy-Item -Force $cand (Join-Path $stageDir "bin\$dll")
      $copied += $dll
      break
    }
  }
}

foreach ($must in @("amdhip64_7.dll", "hipblas.dll", "libhipblaslt.dll")) {
  if ($copied -notcontains $must) {
    throw "Required runtime DLL not found in $RocmRoot : $must"
  }
}

Write-Host ("Bundled {0} ROCm/HIP DLLs: {1}" -f $copied.Count, ($copied -join ", "))
Compress-Archive -Path (Join-Path $stageDir "*") -DestinationPath $zipPath -CompressionLevel Optimal
$sizeMb = [math]::Round((Get-Item $zipPath).Length / 1MB, 1)
Write-Host ("Created {0} ({1} MiB)" -f $zipPath, $sizeMb)
