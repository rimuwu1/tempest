//! Unified hardware, ROCm, Node/Paseo, runtime, and model environment probe.

use crate::core::catalog::{self, ModelFit, RegisteredModel};
use crate::core::config::{load_config, TempestConfig};
use crate::core::hardware_presets;
use crate::core::home::TempestHome;
use crate::core::paseo::{self, PaseoProbe};
use crate::core::runtime::{self, RuntimeStatus};
use crate::core::win_proc;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProbe {
    pub gpu_name: String,
    pub gpu_arch: String,
    pub arch_family: String, // "rdna4" | "rdna3" | "unsupported"
    pub vram_mib: u64,
    pub vram_gib: u32,
    pub ram_total_mib: u64,
    pub ram_usable_mib: u64,
    pub ram_gib: u32,
    pub matched_preset_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeReport {
    pub tempest_home: String,
    pub hardware: HardwareProbe,
    pub system_rocm_path: Option<String>,
    pub runtime: RuntimeStatus,
    pub paseo: PaseoProbe,
    pub registered_models: Vec<RegisteredModel>,
    pub recommendations: Vec<ModelFit>,
    pub config: TempestConfig,
}

/// Maps a GPU marketing name (or gfx target string) to `(gpu_arch, arch_family)`.
pub fn classify_gpu_arch(gpu_name: &str) -> (&'static str, &'static str) {
    let lower = gpu_name.to_ascii_lowercase();
    if lower.contains("gfx1201") || lower.contains("9070") || lower.contains("r9700") {
        return ("gfx1201", "rdna4");
    }
    if lower.contains("gfx1200") || lower.contains("9060") {
        return ("gfx1200", "rdna4");
    }
    if lower.contains("gfx12") {
        return ("gfx120x", "rdna4");
    }
    if lower.contains("gfx1100") || lower.contains("7900") {
        return ("gfx1100", "rdna3");
    }
    if lower.contains("gfx1101") || lower.contains("7800") || lower.contains("7700") {
        return ("gfx1101", "rdna3");
    }
    if lower.contains("gfx1102") || lower.contains("7600") {
        return ("gfx1102", "rdna3");
    }
    if lower.contains("gfx11")
        || lower.contains("radeon 780m")
        || lower.contains("890m")
        || lower.contains("8060s")
    {
        return ("gfx110x", "rdna3");
    }
    ("unsupported", "unsupported")
}

#[cfg(windows)]
fn query_memory_mib() -> (u64, u64) {
    let script = "$os = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue; if ($os) { Write-Output ('{0}|{1}' -f [math]::Round($os.TotalVisibleMemorySize / 1024), [math]::Round($os.FreePhysicalMemory / 1024)) }";
    if let Ok(out) = win_proc::hidden_cmd("powershell")
        .args(["-NoProfile", "-Command", script])
        .output()
    {
        let line = String::from_utf8_lossy(&out.stdout);
        let mut parts = line.trim().split('|');
        if let (Some(tot), Some(free)) = (
            parts.next().and_then(|s| s.trim().parse::<u64>().ok()),
            parts.next().and_then(|s| s.trim().parse::<u64>().ok()),
        ) {
            return (tot, free);
        }
    }
    (0, 0)
}

#[cfg(not(windows))]
fn query_memory_mib() -> (u64, u64) {
    (0, 0)
}

#[cfg(windows)]
fn query_vram_mib() -> (String, u64) {
    let script = r#"
$vmap = Get-ItemProperty "HKLM:\HARDWARE\DEVICEMAP\VIDEO" -ErrorAction SilentlyContinue
$best = $null
if ($vmap) {
  $best = $vmap.PSObject.Properties |
    Where-Object { $_.Name -match '^\\Device\\Video\d+$' } |
    ForEach-Object {
      $p = $_.Value -replace '^\\Registry\\Machine\\','HKLM:\'
      Get-ItemProperty $p -ErrorAction SilentlyContinue
    } |
    Where-Object { $_.DriverDesc -match 'Radeon|AMD' -and $_.DriverDesc -notmatch 'Radeon\(TM\) Graphics' -and $_.'HardwareInformation.qwMemorySize' -gt 0 } |
    Sort-Object { [uint64]$_.'HardwareInformation.qwMemorySize' } -Descending |
    Select-Object -First 1
}
if ($best) {
  $mib = [math]::Round([uint64]$best.'HardwareInformation.qwMemorySize' / 1MB)
  Write-Output "$($best.DriverDesc)|$mib"
} else {
  Write-Output "Unknown GPU|0"
}
"#;
    if let Ok(out) = win_proc::hidden_cmd("powershell")
        .args(["-NoProfile", "-Command", script])
        .output()
    {
        let line = String::from_utf8_lossy(&out.stdout);
        let mut parts = line.trim().split('|');
        if let (Some(name), Some(mib)) = (
            parts.next().map(|s| s.trim().to_string()),
            parts.next().and_then(|s| s.trim().parse::<u64>().ok()),
        ) {
            return (name, mib);
        }
    }
    ("Unknown GPU".into(), 0)
}

#[cfg(not(windows))]
fn query_vram_mib() -> (String, u64) {
    ("Unknown GPU".into(), 0)
}

pub fn run_probe(home: &TempestHome) -> Result<ProbeReport, String> {
    let cfg = load_config(home)?;
    let (gpu_name, vram_mib) = query_vram_mib();
    let (ram_total_mib, ram_usable_mib) = query_memory_mib();
    let vram_gib = ((vram_mib as f64) / 1024.0).round() as u32;
    let ram_gib = ((ram_total_mib as f64) / 1024.0).round() as u32;
    let (gpu_arch, arch_family) = classify_gpu_arch(&gpu_name);
    let preset = hardware_presets::match_preset(&gpu_name, vram_gib, ram_gib);

    let hardware = HardwareProbe {
        gpu_name,
        gpu_arch: gpu_arch.into(),
        arch_family: arch_family.into(),
        vram_mib,
        vram_gib,
        ram_total_mib,
        ram_usable_mib,
        ram_gib,
        matched_preset_id: preset.id,
    };

    let rt = runtime::inspect_runtime(home, &cfg.rocm_mode);
    let paseo = paseo::inspect_paseo(home);
    let registered_models = catalog::load_registry(home).unwrap_or_default();
    // Pass configured model_dirs (ui_state.json / settings.json) explicitly so
    // catalog rows match .basalt/.caldera files in external folders too.
    let model_dirs = catalog::configured_model_dirs(home);
    let recommendations =
        catalog::recommend_models_with_dirs(home, arch_family, vram_gib, ram_gib, &model_dirs)?;

    Ok(ProbeReport {
        tempest_home: home.root().to_string_lossy().to_string(),
        hardware,
        system_rocm_path: runtime::find_system_rocm_path(),
        runtime: rt,
        paseo,
        registered_models,
        recommendations,
        config: cfg,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_rdna4_rdna3_and_unsupported() {
        assert_eq!(
            classify_gpu_arch("AMD Radeon RX 9070 XT"),
            ("gfx1201", "rdna4")
        );
        assert_eq!(
            classify_gpu_arch("AMD Radeon RX 9060 XT"),
            ("gfx1200", "rdna4")
        );
        assert_eq!(
            classify_gpu_arch("AMD Radeon RX 7900 XTX"),
            ("gfx1100", "rdna3")
        );
        assert_eq!(
            classify_gpu_arch("AMD Radeon RX 7800 XT"),
            ("gfx1101", "rdna3")
        );
        assert_eq!(
            classify_gpu_arch("AMD Radeon RX 7600"),
            ("gfx1102", "rdna3")
        );
        assert_eq!(
            classify_gpu_arch("NVIDIA GeForce RTX 4090"),
            ("unsupported", "unsupported")
        );
    }
}
