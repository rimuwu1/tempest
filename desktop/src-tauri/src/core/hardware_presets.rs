//! Hardware auto-detection and calibrated preset recipes for RDNA 4 & RDNA 3.
//! Aligns with Batch P dynamic VRAM sizing (`--kv-disk auto`, `--kv-resident auto`,
//! and automatic `Muse-Glimmer` reserve — zero manual `--vram-reserve-mib` overrides).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GpuPreset {
    pub id: String,
    pub label: String,
    pub arch: String,
    pub vram_gib: u32,
    pub ram_gib: u32,
    pub recommended_ctx: u64,
    pub kv_format: String,
    pub kv_disk: String,
    pub kv_resident: String,
    pub resident_budget_gib: u32,
    pub spec_qwen: u32,
    pub spec_glimmer: u32,
    pub vision_mode: String,
    pub recommended_model: String,
    pub notes: String,
}

#[derive(Debug, Clone, Default)]
pub struct DetectedHardware {
    pub gpu_name: String,
    pub vram_gib: u32,
    pub ram_gib: u32,
    pub matched_preset_id: String,
}

pub fn preset_table() -> Vec<GpuPreset> {
    vec![
        GpuPreset {
            id: "rdna4-16g-32g".into(),
            label: "RDNA 4 · 16 GB VRAM / 32 GB RAM (RX 9070 XT / 9060 XT)".into(),
            arch: "gfx1201;gfx1200".into(),
            vram_gib: 16,
            ram_gib: 32,
            recommended_ctx: 262_144,
            kv_format: "nvfp4".into(),
            kv_disk: "auto".into(),
            kv_resident: "auto".into(),
            resident_budget_gib: 10,
            spec_qwen: 8,
            spec_glimmer: 16,
            vision_mode: "dynamic".into(),
            recommended_model: "Swift-Qwen4-35B-A3B-NVFP4.basalt".into(),
            notes: "First-class Tempest target. Pure-VRAM nvfp4 at 256K (6,917 t/s pp); switch to q4_0 + --kv-disk auto for 512K.".into(),
        },
        GpuPreset {
            id: "rdna4-16g-16g".into(),
            label: "RDNA 4 · 16 GB VRAM / 16 GB RAM".into(),
            arch: "gfx1201;gfx1200".into(),
            vram_gib: 16,
            ram_gib: 16,
            recommended_ctx: 131_072,
            kv_format: "q4_0".into(),
            kv_disk: "auto".into(),
            kv_resident: "auto".into(),
            resident_budget_gib: 6,
            spec_qwen: 8,
            spec_glimmer: 16,
            vision_mode: "dynamic".into(),
            recommended_model: "Qwen4-35B-A3B-STQ-3.000bpw-16GB.caldera".into(),
            notes: "Auto NVMe KV sizing keeps host RAM pressure low on 16 GB systems.".into(),
        },
        GpuPreset {
            id: "rdna4-12g-32g".into(),
            label: "RDNA 4 · 12 GB VRAM / 32 GB RAM (RX 9070 GRE)".into(),
            arch: "gfx1201;gfx1200".into(),
            vram_gib: 12,
            ram_gib: 32,
            recommended_ctx: 262_144,
            kv_format: "q4_0".into(),
            kv_disk: "auto".into(),
            kv_resident: "auto".into(),
            resident_budget_gib: 8,
            spec_qwen: 8,
            spec_glimmer: 16,
            vision_mode: "dynamic".into(),
            recommended_model: "Swift-Qwen4-35B-A3B-NVFP4.basalt".into(),
            notes: "Auto --kv-disk engages under VRAM pressure; stays 100% VRAM when full KV fits.".into(),
        },
        GpuPreset {
            id: "rdna4-8g-32g".into(),
            label: "RDNA 4 · 8 GB VRAM / 32 GB RAM".into(),
            arch: "gfx1200".into(),
            vram_gib: 8,
            ram_gib: 32,
            recommended_ctx: 65_536,
            kv_format: "q4_0".into(),
            kv_disk: "auto".into(),
            kv_resident: "auto".into(),
            resident_budget_gib: 4,
            spec_qwen: 4,
            spec_glimmer: 8,
            vision_mode: "cpu".into(),
            recommended_model: "Qwen4-35B-A3B-STQ-3.000bpw-16GB.caldera".into(),
            notes: "Streams cold experts from 32 GB DDR5; --kv-disk auto and CPU vision preserve VRAM headroom.".into(),
        },
        GpuPreset {
            id: "rdna3-24g-32g".into(),
            label: "RDNA 3 · 24 GB VRAM / 32 GB RAM (RX 7900 XTX)".into(),
            arch: "gfx1100".into(),
            vram_gib: 24,
            ram_gib: 32,
            recommended_ctx: 262_144,
            kv_format: "int8".into(),
            kv_disk: "auto".into(),
            kv_resident: "auto".into(),
            resident_budget_gib: 14,
            spec_qwen: 8,
            spec_glimmer: 16,
            vision_mode: "dynamic".into(),
            recommended_model: "Swift-Qwen4-35B-A3B-NVFP4.basalt".into(),
            notes: "Auto stays 100% VRAM at 256K INT8 KV with zero NVMe spill.".into(),
        },
        GpuPreset {
            id: "rdna3-16g-32g".into(),
            label: "RDNA 3 · 16 GB VRAM / 32 GB RAM (RX 7800 XT / 7900 GRE)".into(),
            arch: "gfx1101;gfx1102".into(),
            vram_gib: 16,
            ram_gib: 32,
            recommended_ctx: 262_144,
            kv_format: "q4_0".into(),
            kv_disk: "auto".into(),
            kv_resident: "auto".into(),
            resident_budget_gib: 8,
            spec_qwen: 8,
            spec_glimmer: 16,
            vision_mode: "dynamic".into(),
            recommended_model: "Swift-Qwen4-35B-A3B-NVFP4.basalt".into(),
            notes: "Disable BASALT_KRATER_MOE (gfx12 only); uses standard HIP WMMA paths with auto KV sizing.".into(),
        },
        GpuPreset {
            id: "rdna3-12g-32g".into(),
            label: "RDNA 3 · 12 GB VRAM / 32 GB RAM (RX 7700 XT)".into(),
            arch: "gfx1101".into(),
            vram_gib: 12,
            ram_gib: 32,
            recommended_ctx: 131_072,
            kv_format: "q4_0".into(),
            kv_disk: "auto".into(),
            kv_resident: "auto".into(),
            resident_budget_gib: 6,
            spec_qwen: 6,
            spec_glimmer: 8,
            vision_mode: "cpu".into(),
            recommended_model: "Qwen4-35B-A3B-STQ-3.000bpw-16GB.caldera".into(),
            notes: "128K ctx with --kv-disk auto keeps expert cache healthy with zero WDDM spill.".into(),
        },
        GpuPreset {
            id: "rdna3-8g-32g".into(),
            label: "RDNA 3 · 8 GB VRAM / 32 GB RAM (RX 7600)".into(),
            arch: "gfx1102".into(),
            vram_gib: 8,
            ram_gib: 32,
            recommended_ctx: 65_536,
            kv_format: "q4_0".into(),
            kv_disk: "auto".into(),
            kv_resident: "auto".into(),
            resident_budget_gib: 4,
            spec_qwen: 4,
            spec_glimmer: 8,
            vision_mode: "cpu".into(),
            recommended_model: "Qwen4-35B-A3B-STQ-3.000bpw-16GB.caldera".into(),
            notes: "64K ctx + CPU vision + --kv-disk auto recommended; offload cold experts to system RAM.".into(),
        },
    ]
}

pub fn match_preset(gpu_name: &str, vram_gib: u32, ram_gib: u32) -> GpuPreset {
    let lower = gpu_name.to_ascii_lowercase();
    let is_rdna4 = lower.contains("9070") || lower.contains("9060") || lower.contains("r9700");
    let presets = preset_table();
    let id = if is_rdna4 {
        if vram_gib >= 14 && ram_gib >= 24 {
            "rdna4-16g-32g"
        } else if vram_gib >= 14 {
            "rdna4-16g-16g"
        } else if vram_gib >= 10 {
            "rdna4-12g-32g"
        } else {
            "rdna4-8g-32g"
        }
    } else if vram_gib >= 20 {
        "rdna3-24g-32g"
    } else if vram_gib >= 14 {
        "rdna3-16g-32g"
    } else if vram_gib >= 10 {
        "rdna3-12g-32g"
    } else {
        "rdna3-8g-32g"
    };
    presets
        .into_iter()
        .find(|p| p.id == id)
        .unwrap_or_else(|| preset_table().remove(0))
}

#[cfg(windows)]
pub fn detect_hardware() -> DetectedHardware {
    let script = r#"
$gpu = Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'Radeon|AMD' } | Sort-Object AdapterRAM -Descending | Select-Object -First 1
$os = Get-CimInstance Win32_OperatingSystem
$vram = if ($gpu -and $gpu.AdapterRAM -gt 0) { [math]::Round($gpu.AdapterRAM / 1GB) } else { 16 }
$ram = if ($os) { [math]::Round($os.TotalVisibleMemorySize / 1MB) } else { 32 }
$name = if ($gpu) { $gpu.Name } else { 'AMD Radeon GPU' }
Write-Output "$name|$vram|$ram"
"#;
    let out = crate::win_proc::hidden_cmd("powershell")
        .args(["-NoProfile", "-Command", script])
        .output();
    if let Ok(o) = out {
        let s = String::from_utf8_lossy(&o.stdout);
        let line = s.lines().rev().find(|l| l.contains('|')).unwrap_or("");
        let parts: Vec<&str> = line.split('|').collect();
        if parts.len() == 3 {
            let gpu_name = parts[0].trim().to_string();
            let vram_gib = parts[1].trim().parse::<u32>().unwrap_or(16);
            let ram_gib = parts[2].trim().parse::<u32>().unwrap_or(32);
            let matched = match_preset(&gpu_name, vram_gib, ram_gib);
            return DetectedHardware {
                gpu_name,
                vram_gib,
                ram_gib,
                matched_preset_id: matched.id,
            };
        }
    }
    DetectedHardware {
        gpu_name: "AMD Radeon RX 9070 XT".into(),
        vram_gib: 16,
        ram_gib: 32,
        matched_preset_id: "rdna4-16g-32g".into(),
    }
}

#[cfg(not(windows))]
pub fn detect_hardware() -> DetectedHardware {
    DetectedHardware {
        gpu_name: "AMD Radeon GPU".into(),
        vram_gib: 16,
        ram_gib: 32,
        matched_preset_id: "rdna4-16g-32g".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_rdna4_12g_rx_9070_gre() {
        let p = match_preset("AMD Radeon RX 9070 GRE", 12, 32);
        assert_eq!(p.id, "rdna4-12g-32g");
        assert_eq!(p.kv_disk, "auto");
        assert_eq!(p.kv_resident, "auto");
    }

    #[test]
    fn rdna4_16g_32g_defaults_to_nvfp4_at_256k() {
        let p = match_preset("AMD Radeon RX 9070 XT", 16, 32);
        assert_eq!(p.id, "rdna4-16g-32g");
        assert_eq!(p.recommended_ctx, 262_144);
        assert_eq!(p.kv_format, "nvfp4");
        assert_eq!(p.spec_qwen, 8);
    }

    #[test]
    fn all_presets_use_auto_kv_and_no_manual_vram_reserve() {
        for p in preset_table() {
            assert_eq!(p.kv_disk, "auto", "preset {} must use kv_disk=auto", p.id);
            assert_eq!(
                p.kv_resident, "auto",
                "preset {} must use kv_resident=auto",
                p.id
            );
            assert!(
                !p.notes.contains("--vram-reserve-mib"),
                "preset {} must not hardcode --vram-reserve-mib",
                p.id
            );
        }
    }
}
