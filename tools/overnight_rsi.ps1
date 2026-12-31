<#
.SYNOPSIS
    Unattended overnight RSI launcher for Tempest (PowerShell 5.1 compatible).

.DESCRIPTION
    Keeps the PC awake while allowing monitor sleep, closes non-essential windowed
    user apps and known tray VRAM hogs, turns off the display, runs tools\rsi_loop.py
    with output teed to tools\overnight_rsi.log, and cleanly restores power state
    (optionally shutting down the PC when -ShutdownWhenDone is passed).
#>
param(
  [ValidateSet("api", "pi")]
  [string]$Proposer = "pi",

  [ValidateSet("qwen", "muse")]
  [string]$Preset = "muse",

  [int]$MaxIters = 20,

  [string]$Campaign = "",

  [int]$PlateauLimit = 8,

  [switch]$SkipCleanup,

  [switch]$SkipDisplayOff,

  [switch]$ShutdownWhenDone
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$rsiScript = Join-Path $PSScriptRoot "rsi_loop.py"
$logPath = Join-Path $PSScriptRoot "overnight_rsi.log"

if (-not (Test-Path $rsiScript)) {
  throw "Missing required script: $rsiScript"
}

# Win32 P/Invoke helpers for keep-awake and display power off.
if (-not ("TempestPowerNative" -as [type])) {
  Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;

public static class TempestPowerNative {
  public const uint ES_CONTINUOUS = 0x80000000;
  public const uint ES_SYSTEM_REQUIRED = 0x00000001;
  public const uint WM_SYSCOMMAND = 0x0112;
  public const int SC_MONITORPOWER = 0xF170;

  [DllImport("kernel32.dll", SetLastError = true)]
  public static extern uint SetThreadExecutionState(uint esFlags);

  [DllImport("user32.dll", SetLastError = true)]
  public static extern bool PostMessage(IntPtr hWnd, uint Msg, IntPtr wParam, IntPtr lParam);
}
"@
}

$keepList = @(
  "Antigravity",
  "powershell",
  "pwsh",
  "WindowsTerminal",
  "conhost",
  "OpenConsole",
  "explorer",
  "TextInputHost",
  "ApplicationFrameHost",
  "ShellExperienceHost",
  "StartMenuExperienceHost"
)

$trayHogs = @(
  "tempest",
  "tempestd",
  "paseo",
  "chrome",
  "msedge",
  "firefox",
  "Discord",
  "Spotify",
  "steam"
)

function Write-Log([string]$Message) {
  $line = "[overnight {0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
  Write-Host $line
  Add-Content -Path $logPath -Value $line -Encoding UTF8
}

function Close-NonEssentialApps {
  $keepSet = New-Object "System.Collections.Generic.HashSet[string]" ([System.StringComparer]::OrdinalIgnoreCase)
  foreach ($k in $keepList) { [void]$keepSet.Add($k) }

  $hogSet = New-Object "System.Collections.Generic.HashSet[string]" ([System.StringComparer]::OrdinalIgnoreCase)
  foreach ($h in $trayHogs) { [void]$hogSet.Add($h) }

  $currentSessionId = (Get-Process -Id $PID).SessionId

  # 1. Close windowed user apps in the current interactive session not in keep-list.
  $windowed = Get-Process | Where-Object {
    $_.Id -ne $PID -and
    $_.SessionId -eq $currentSessionId -and
    $_.MainWindowHandle -ne [IntPtr]::Zero -and
    (-not $keepSet.Contains($_.ProcessName))
  }

  foreach ($p in $windowed) {
    try {
      Write-Log ("Closing windowed app: {0} (pid={1})" -f $p.ProcessName, $p.Id)
      [void]$p.CloseMainWindow()
    } catch {
      Write-Log ("  warn: CloseMainWindow failed for {0} (pid={1}): {2}" -f $p.ProcessName, $p.Id, $_.Exception.Message)
    }
  }

  if ($windowed -and $windowed.Count -gt 0) {
    Start-Sleep -Seconds 3
  }

  foreach ($p in $windowed) {
    try {
      if (-not $p.HasExited) {
        Write-Log ("Stopping remaining windowed app: {0} (pid={1})" -f $p.ProcessName, $p.Id)
        Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
      }
    } catch {
      # Process may have already exited.
    }
  }

  # 2. Stop known tray VRAM/GPU hogs in the current session (never touch system/driver/SSH processes).
  $hogs = Get-Process | Where-Object {
    $_.Id -ne $PID -and
    $_.SessionId -eq $currentSessionId -and
    $hogSet.Contains($_.ProcessName)
  }

  foreach ($p in $hogs) {
    try {
      Write-Log ("Stopping tray app: {0} (pid={1})" -f $p.ProcessName, $p.Id)
      Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
    } catch {
      # Process may have already exited.
    }
  }
}

$pushed = $false
$exitCode = 1

try {
  if (Test-Path $logPath) {
    Clear-Content -Path $logPath -ErrorAction SilentlyContinue
  }

  Write-Log ("Starting overnight RSI: proposer={0} preset={1} max_iters={2} campaign='{3}' plateau_limit={4} skip_cleanup={5} skip_display_off={6} shutdown={7}" -f $Proposer, $Preset, $MaxIters, $Campaign, $PlateauLimit, $SkipCleanup.IsPresent, $SkipDisplayOff.IsPresent, $ShutdownWhenDone.IsPresent)

  # Prevent system sleep while allowing the monitor to sleep.
  $execFlags = [TempestPowerNative]::ES_CONTINUOUS -bor [TempestPowerNative]::ES_SYSTEM_REQUIRED
  [void][TempestPowerNative]::SetThreadExecutionState($execFlags)
  Write-Log "Execution state set: ES_CONTINUOUS | ES_SYSTEM_REQUIRED"

  if (-not $SkipCleanup) {
    Close-NonEssentialApps
  } else {
    Write-Log "Skipping app cleanup (-SkipCleanup)."
  }

  if (-not $SkipDisplayOff) {
    Write-Log "Turning off display in 3 seconds..."
    for ($i = 3; $i -ge 1; $i--) {
      Write-Log ("  {0}..." -f $i)
      Start-Sleep -Seconds 1
    }
    [void][TempestPowerNative]::PostMessage(
      [IntPtr]0xFFFF,
      [TempestPowerNative]::WM_SYSCOMMAND,
      [IntPtr][TempestPowerNative]::SC_MONITORPOWER,
      [IntPtr]2
    )
  } else {
    Write-Log "Skipping display off (-SkipDisplayOff)."
  }

  Push-Location $repoRoot
  $pushed = $true

  $rocmPy = Join-Path (Split-Path -Parent $repoRoot) ".rocm-win\Scripts\python.exe"
  $pyExe = if (Test-Path $rocmPy) { $rocmPy } else { "python" }

  $pyArgs = @(
    "-u",
    "tools\rsi_loop.py",
    "--proposer", $Proposer,
    "--preset", $Preset,
    "--max-iters", [string]$MaxIters,
    "--plateau-limit", [string]$PlateauLimit
  )
  if (-not [string]::IsNullOrWhiteSpace($Campaign)) {
    $pyArgs += @("--campaign", $Campaign)
  }
  Write-Log ("Running: {0} {1}" -f $pyExe, ($pyArgs -join " "))

  # PowerShell 5.1 turns native stderr lines into terminating NativeCommandError when
  # $ErrorActionPreference = "Stop", swallowing Python tracebacks and exit codes.
  $prevEap = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  try {
    & $pyExe @pyArgs 2>&1 | ForEach-Object {
      $s = "$_"
      Write-Host $s
      Add-Content -Path $logPath -Value $s -Encoding UTF8
    }
    $exitCode = $LASTEXITCODE
  } finally {
    $ErrorActionPreference = $prevEap
  }
  Write-Log ("rsi_loop.py exited with code {0}" -f $exitCode)
} finally {
  if ($pushed) {
    Pop-Location
  }

  # Ensure no lingering tempest.exe keeps VRAM occupied.
  $lingering = Get-Process -Name "tempest" -ErrorAction SilentlyContinue
  if ($lingering) {
    foreach ($p in $lingering) {
      Write-Log ("Stopping lingering tempest.exe (pid={0})" -f $p.Id)
      Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
    }
  }

  # Restore normal sleep behavior.
  [void][TempestPowerNative]::SetThreadExecutionState([TempestPowerNative]::ES_CONTINUOUS)
  Write-Log "Execution state restored: ES_CONTINUOUS"

  if ($ShutdownWhenDone) {
    Write-Log "ShutdownWhenDone set: shutting down PC."
    Stop-Computer -Force
  }
}

exit $exitCode
