param(
  [string]$Version = "v0.1.1",
  [ValidateSet("rdna4", "rdna3")]
  [string]$Arch = "rdna4",
  [string]$EngineExe = "",
  [string]$DesktopExe = "",
  [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot),
  [string]$RocmRoot = (Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) ".rocm-win"),
  [string]$TensileRoot = "",
  [string]$OutDir = (Join-Path (Split-Path -Parent $PSScriptRoot) "dist"),
  [switch]$NoTensile
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$stageName = "tempest-$Version-windows-$Arch"
$stageDir = Join-Path $OutDir $stageName
$zipPath = Join-Path $OutDir "$stageName.zip"

if (-not $EngineExe) {
  $EngineExe = Join-Path $RepoRoot "bin\tempest.exe"
}
if (-not $DesktopExe) {
  $DesktopExe = Join-Path $RepoRoot "desktop\src-tauri\target\release\tempest-desktop.exe"
}

$profilesSrc = Join-Path $RepoRoot "data\profiles"
$serveSrc = Join-Path $RepoRoot "serve"
foreach ($req in @(
  $EngineExe,
  $DesktopExe,
  (Join-Path $RepoRoot "README.md"),
  (Join-Path $RepoRoot "LICENSE"),
  (Join-Path $profilesSrc "qwen4exp-40x256.prof"),
  (Join-Path $serveSrc "server.py")
)) {
  if (-not (Test-Path $req)) { throw "Missing required file: $req" }
}

if (Test-Path $stageDir) { Remove-Item -Recurse -Force $stageDir }
if (Test-Path $zipPath) { Remove-Item -Force $zipPath }
New-Item -ItemType Directory -Force -Path (Join-Path $stageDir "bin") | Out-Null

# Core binaries and docs
Copy-Item -Force $EngineExe (Join-Path $stageDir "bin\tempest.exe")
Copy-Item -Force $DesktopExe (Join-Path $stageDir "tempest-desktop.exe")
Copy-Item -Force (Join-Path $RepoRoot "README.md") (Join-Path $stageDir "README.md")
Copy-Item -Force (Join-Path $RepoRoot "LICENSE") (Join-Path $stageDir "LICENSE")

# Bundle expert profiles (tempest.exe resolves <install_root>/data/profiles relative to bin/)
$profilesDst = Join-Path $stageDir "data\profiles"
New-Item -ItemType Directory -Force -Path $profilesDst | Out-Null
Copy-Item -Force (Join-Path $profilesSrc "*.prof") $profilesDst
$profileCount = (Get-ChildItem $profilesDst -Filter "*.prof").Count
Write-Host ("Bundled {0} expert profile(s) in data\profiles\" -f $profileCount)

# Bundle serve/ Python package and its required tools/*.py helpers + requirements.txt
$serveDst = Join-Path $stageDir "serve"
Get-ChildItem $serveSrc -Recurse -File | Where-Object {
  $_.FullName -notmatch '\\__pycache__\\' -and $_.Extension -ne ".pyc"
} | ForEach-Object {
  $rel = $_.FullName.Substring($serveSrc.Length).TrimStart('\', '/')
  $dst = Join-Path $serveDst $rel
  $dstDir = Split-Path -Parent $dst
  if (-not (Test-Path $dstDir)) { New-Item -ItemType Directory -Force -Path $dstDir | Out-Null }
  Copy-Item -Force $_.FullName $dst
}
foreach ($relTool in @("tools\tokenizer.py", "tools\model_file.py", "tools\migrations\config_v1_to_v2.py")) {
  $srcTool = Join-Path $RepoRoot $relTool
  if (-not (Test-Path $srcTool)) { throw "Missing required helper: $srcTool" }
  $dstTool = Join-Path $stageDir $relTool
  $dstToolDir = Split-Path -Parent $dstTool
  if (-not (Test-Path $dstToolDir)) { New-Item -ItemType Directory -Force -Path $dstToolDir | Out-Null }
  Copy-Item -Force $srcTool $dstTool
}
Copy-Item -Force (Join-Path $RepoRoot "requirements.txt") (Join-Path $stageDir "requirements.txt")
$serveSizeMb = ((Get-ChildItem $serveDst -Recurse -File | Measure-Object Length -Sum).Sum) / 1MB
Write-Host ("Bundled serve\ ({0:N2} MiB) + tools\{{tokenizer,model_file,config_v1_to_v2}}.py + requirements.txt" -f $serveSizeMb)

# Bundle docs\ markdown for the Salty console assistant (/api/docs/search and
# /api/docs/read read ROOT/docs beside serve/). Mirrors serve/docs_api.py SKIP:
# only the top-level community/, img/ and assets/ directories are web-only;
# nested directories with those names and top-level *.md files are kept.
$docsSrc = Join-Path $RepoRoot "docs"
if (-not (Test-Path $docsSrc)) { throw "Missing required directory: $docsSrc" }
$docsDst = Join-Path $stageDir "docs"
$docsSkip = @("community", "img", "assets")
$docsFiles = Get-ChildItem $docsSrc -Recurse -File -Filter "*.md" | Where-Object {
  $relParts = $_.FullName.Substring($docsSrc.Length).TrimStart('\', '/') -split '\\|/'
  -not ($relParts.Count -gt 1 -and $docsSkip -contains $relParts[0])
}
foreach ($f in $docsFiles) {
  $rel = $f.FullName.Substring($docsSrc.Length).TrimStart('\', '/')
  $dst = Join-Path $docsDst $rel
  $dstDir = Split-Path -Parent $dst
  if (-not (Test-Path $dstDir)) { New-Item -ItemType Directory -Force -Path $dstDir | Out-Null }
  Copy-Item -Force $f.FullName $dst
}
Write-Host ("Bundled docs\ ({0} markdown file(s)) for /api/docs/*" -f $docsFiles.Count)

# Bundle required ROCm/HIP runtime DLLs alongside bin\tempest.exe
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

# Bundle matching Tensile libraries (auto-discovered relative to bin\libhipblaslt.dll & bin\rocblas.dll)
if (-not $NoTensile) {
  $targetArches = if ($Arch -eq "rdna4") { @("gfx1201", "gfx1200") } else { @("gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1151") }
  $tensileBinDirs = @()
  if ($TensileRoot) { $tensileBinDirs += $TensileRoot }
  $tensileBinDirs += (Join-Path $RocmRoot "Lib\site-packages\_rocm_sdk_libraries\bin")
  $rocmParent = Split-Path -Parent $RocmRoot
  $tensileBinDirs += (Join-Path $rocmParent ".rocm-win-rdna3-tensile\_rocm_sdk_libraries_gfx110X_all\bin")
  $tensileBinDirs = $tensileBinDirs | Where-Object { $_ -and (Test-Path $_) }

  $bundledLt = @()
  $missingLt = @()
  foreach ($a in $targetArches) {
    $found = $false
    foreach ($tBin in $tensileBinDirs) {
      $archDir = Join-Path $tBin "hipblaslt\library\$a"
      if (Test-Path $archDir) {
        $dst = Join-Path $stageDir "bin\hipblaslt\library\$a"
        New-Item -ItemType Directory -Force -Path $dst | Out-Null
        Copy-Item -Force (Join-Path $archDir "*") $dst
        $bundledLt += $a
        $found = $true
        break
      }
    }
    if (-not $found) {
      $missingLt += $a
    }
  }
  if ($bundledLt.Count -gt 0) {
    $ltSum = ((Get-ChildItem (Join-Path $stageDir "bin\hipblaslt\library") -Recurse -File | Measure-Object Length -Sum).Sum) / 1MB
    Write-Host ("Bundled hipblaslt\library for [{0}] ({1:N2} MiB)" -f ($bundledLt -join ", "), $ltSum)
  }
  if ($missingLt.Count -gt 0) {
    Write-Host ("NOTE: hipblaslt\library missing locally for [{0}] — users on those GPUs need ROCm Tensile libs or HIPBLASLT_TENSILE_LIBPATH." -f ($missingLt -join ", ")) -ForegroundColor Yellow
  }

  $bundledRb = @()
  foreach ($a in $targetArches) {
    foreach ($tBin in $tensileBinDirs) {
      $rocBlasSrc = Join-Path $tBin "rocblas\library"
      $hits = Get-ChildItem $rocBlasSrc -File -Filter "*$a*" -ErrorAction SilentlyContinue
      if ($hits -and $hits.Count -gt 0) {
        $dst = Join-Path $stageDir "bin\rocblas\library"
        if (-not (Test-Path $dst)) { New-Item -ItemType Directory -Force -Path $dst | Out-Null }
        $hits | Copy-Item -Force -Destination $dst
        $bundledRb += $a
        break
      }
    }
  }
  if ($bundledRb.Count -gt 0) {
    $rbSum = ((Get-ChildItem (Join-Path $stageDir "bin\rocblas\library") -Recurse -File | Measure-Object Length -Sum).Sum) / 1MB
    Write-Host ("Bundled rocblas\library for [{0}] ({1:N2} MiB)" -f ($bundledRb -join ", "), $rbSum)
  }
}

# Build zip with System.IO.Compression (faster & avoids Compress-Archive quirks)
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory(
  (Resolve-Path $stageDir).Path,
  (Join-Path (Resolve-Path $OutDir).Path "$stageName.zip"),
  [System.IO.Compression.CompressionLevel]::Optimal,
  $false
)

$z = Get-Item $zipPath
$e = Get-Item (Join-Path $stageDir "bin\tempest.exe")
Write-Host ("EXE: {0} bytes ({1:N2} MiB)" -f $e.Length, ($e.Length / 1MB))
Write-Host ("ZIP: {0} bytes ({1:N2} MiB) -> {2}" -f $z.Length, ($z.Length / 1MB), $z.FullName)
