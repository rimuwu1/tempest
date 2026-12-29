//! Interactive VRAM App Closer — lists GPU-memory-holding processes, marks
//! critical/protected apps, closes user-selected apps directly, and outputs
//! an exact copy-paste Admin PowerShell command for any elevated process.

use serde::Deserialize;
use std::collections::HashSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProcTier {
    Normal,
    AdminRestartable,
    Critical,
}

#[derive(Debug, Clone)]
pub struct VramProcess {
    pub pid: u32,
    pub name: String,
    pub vram_mib: u64,
    pub tier: ProcTier,
    pub selected: bool,
}

#[derive(Debug, Clone)]
pub struct SystemSnapshot {
    pub processes: Vec<VramProcess>,
    pub ram_used_gib: f64,
    pub ram_total_gib: f64,
    pub adapter_vram_mib: u64,
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct CloseResult {
    pub closed: Vec<String>,
    pub failed_elevated: Vec<(u32, String)>,
    pub admin_command: Option<String>,
}

const CRITICAL_NAMES: &[&str] = &[
    "csrss",
    "wininit",
    "winlogon",
    "system",
    "lsass",
    "services",
    "smss",
    "tempest",
    "basalt",
    "strata",
    "strata-glimmer",
    "llama-server",
];

const ADMIN_RESTARTABLE_NAMES: &[&str] = &["dwm", "amdrsserv", "explorer", "radeonsoftware"];

pub fn classify_process(name: &str) -> ProcTier {
    let lower = name.to_ascii_lowercase();
    if CRITICAL_NAMES.iter().any(|p| *p == lower) {
        ProcTier::Critical
    } else if ADMIN_RESTARTABLE_NAMES.iter().any(|p| *p == lower) {
        ProcTier::AdminRestartable
    } else {
        ProcTier::Normal
    }
}

pub fn admin_reset_command(proc_item: &VramProcess) -> String {
    if proc_item.name.eq_ignore_ascii_case("explorer") {
        format!(
            "Stop-Process -Id {} -Force; Start-Process explorer",
            proc_item.pid
        )
    } else {
        format!("Stop-Process -Id {} -Force", proc_item.pid)
    }
}

#[derive(Deserialize)]
struct RawSnapshot {
    #[serde(default)]
    adapter_mib: u64,
    #[serde(default)]
    ram_used_gib: f64,
    #[serde(default)]
    ram_total_gib: f64,
    #[serde(default)]
    procs: Vec<RawProc>,
}

#[derive(Deserialize)]
struct RawProc {
    pid: u32,
    name: String,
    mib: u64,
}

pub fn query_vram_snapshot(keep_selected: &HashSet<u32>) -> SystemSnapshot {
    let ps = r#"
$ErrorActionPreference = 'SilentlyContinue'
$os = Get-CimInstance Win32_OperatingSystem
$ramTotal = [math]::Round($os.TotalVisibleMemorySize / 1MB, 2)
$ramUsed = [math]::Round(($os.TotalVisibleMemorySize - $os.FreePhysicalMemory) / 1MB, 2)
$ad = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage').CounterSamples | Sort-Object CookedValue -Descending | Select-Object -First 1
$adMib = if ($ad -and $ad.CookedValue -gt 0) { [int][math]::Round($ad.CookedValue / 1MB) } else { 0 }
$samples = (Get-Counter '\GPU Process Memory(*)\Dedicated Usage').CounterSamples
$byPid = @{}
foreach ($s in $samples) {
  if ($s.CookedValue -le 0) { continue }
  if ($s.InstanceName -match '^pid_(\d+)_') {
    $id = [int]$Matches[1]
    if ($byPid.ContainsKey($id)) { $byPid[$id] += $s.CookedValue } else { $byPid[$id] = $s.CookedValue }
  }
}
$list = @()
foreach ($kv in $byPid.GetEnumerator()) {
  $mib = [int][math]::Round($kv.Value / 1MB)
  if ($mib -lt 10) { continue }
  $p = Get-Process -Id $kv.Key
  $nm = if ($p) { $p.Name } else { 'exited' }
  if ($nm -eq 'exited') { continue }
  $list += [pscustomobject]@{ pid = $kv.Key; name = $nm; mib = $mib }
}
$list = @($list | Sort-Object mib -Descending)
[pscustomobject]@{ adapter_mib = $adMib; ram_used_gib = $ramUsed; ram_total_gib = $ramTotal; procs = $list } | ConvertTo-Json -Depth 4 -Compress
"#;

    let out = crate::win_proc::hidden_cmd("powershell")
        .args(["-NoProfile", "-Command", ps])
        .output();

    let Ok(output) = out else {
        return SystemSnapshot {
            processes: vec![],
            ram_used_gib: 0.0,
            ram_total_gib: 0.0,
            adapter_vram_mib: 0,
            error: Some("Failed to run PowerShell PDH query".into()),
        };
    };

    let txt = String::from_utf8_lossy(&output.stdout);
    let parsed: Result<RawSnapshot, _> = serde_json::from_str(txt.trim());
    match parsed {
        Ok(raw) => {
            let processes = raw
                .procs
                .into_iter()
                .map(|r| {
                    let tier = classify_process(&r.name);
                    VramProcess {
                        pid: r.pid,
                        name: r.name,
                        vram_mib: r.mib,
                        tier,
                        selected: tier == ProcTier::Normal && keep_selected.contains(&r.pid),
                    }
                })
                .collect();
            SystemSnapshot {
                processes,
                ram_used_gib: raw.ram_used_gib,
                ram_total_gib: raw.ram_total_gib,
                adapter_vram_mib: raw.adapter_mib,
                error: None,
            }
        }
        Err(e) => SystemSnapshot {
            processes: vec![],
            ram_used_gib: 0.0,
            ram_total_gib: 0.0,
            adapter_vram_mib: 0,
            error: Some(format!("Snapshot parse error: {e}")),
        },
    }
}

pub fn build_close_command(pid: u32, name: &str) -> String {
    let tier = classify_process(name);
    if tier == ProcTier::Normal && !name.trim().is_empty() {
        // Multi-process apps (Firefox, Chrome, Discord, Electron, etc.) only expose their
        // GPU subprocess in PDH counters; killing only that PID makes the parent respawn it.
        // Closing by process name terminates the main process and all helper subprocesses.
        let safe_name = name.replace('\'', "''");
        format!(
            "try {{ $ps = Get-Process -Name '{safe_name}' -ErrorAction Stop; $ps | Stop-Process -Force -ErrorAction Stop; Write-Output 'OK' }} catch {{ Write-Output ('ERR:' + $_.Exception.Message) }}"
        )
    } else {
        format!(
            "try {{ Stop-Process -Id {pid} -Force -ErrorAction Stop; Write-Output 'OK' }} catch {{ Write-Output ('ERR:' + $_.Exception.Message) }}"
        )
    }
}

pub fn close_selected(targets: &[(u32, String)]) -> CloseResult {
    let mut closed = Vec::new();
    let mut failed_elevated = Vec::new();
    let mut seen_names = HashSet::new();

    for (pid, name) in targets {
        let tier = classify_process(name);
        if tier == ProcTier::Critical {
            continue;
        }
        // Avoid running redundant Stop-Process -Name calls when multiple GPU PIDs share a name.
        if tier == ProcTier::Normal && !seen_names.insert(name.to_ascii_lowercase()) {
            continue;
        }
        let cmd = build_close_command(*pid, name);
        match crate::win_proc::hidden_cmd("powershell")
            .args(["-NoProfile", "-Command", &cmd])
            .output()
        {
            Ok(out) => {
                let s = String::from_utf8_lossy(&out.stdout);
                if s.trim() == "OK" {
                    if tier == ProcTier::Normal {
                        closed.push(format!("{name} (all processes)"));
                    } else {
                        closed.push(format!("{name} (pid {pid})"));
                    }
                } else {
                    failed_elevated.push((*pid, name.clone()));
                }
            }
            Err(_) => failed_elevated.push((*pid, name.clone())),
        }
    }

    let admin_command = if failed_elevated.is_empty() {
        None
    } else {
        let cmds: Vec<String> = failed_elevated
            .iter()
            .map(|(pid, name)| {
                if classify_process(name) == ProcTier::Normal {
                    format!("Stop-Process -Name '{}' -Force", name.replace('\'', "''"))
                } else {
                    format!("Stop-Process -Id {pid} -Force")
                }
            })
            .collect();
        Some(cmds.join("; "))
    };

    CloseResult {
        closed,
        failed_elevated,
        admin_command,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_critical_admin_and_normal_processes() {
        assert_eq!(classify_process("csrss"), ProcTier::Critical);
        assert_eq!(classify_process("basalt"), ProcTier::Critical);
        assert_eq!(classify_process("tempest"), ProcTier::Critical);
        assert_eq!(classify_process("dwm"), ProcTier::AdminRestartable);
        assert_eq!(classify_process("AMDRSServ"), ProcTier::AdminRestartable);
        assert_eq!(classify_process("explorer"), ProcTier::AdminRestartable);
        assert_eq!(classify_process("Playnite.DesktopApp"), ProcTier::Normal);
        assert_eq!(classify_process("wallpaper32"), ProcTier::Normal);
        assert_eq!(classify_process("firefox"), ProcTier::Normal);
    }

    #[test]
    fn closes_normal_apps_by_name_so_gpu_subprocess_does_not_respawn() {
        let cmd = build_close_command(1234, "firefox");
        assert!(cmd.contains("Get-Process -Name 'firefox'"));
        assert!(cmd.contains("Stop-Process -Force"));
        assert!(!cmd.contains("-Id 1234"));
    }

    #[test]
    fn escapes_single_quotes_in_process_name() {
        let cmd = build_close_command(42, "app'name");
        assert!(cmd.contains("Get-Process -Name 'app''name'"));
    }

    #[test]
    fn closes_admin_restartable_by_pid() {
        let cmd = build_close_command(999, "dwm");
        assert!(cmd.contains("Stop-Process -Id 999 -Force"));
        assert!(!cmd.contains("Get-Process -Name"));
    }
}
