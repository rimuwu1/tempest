//! Installed model scanner + curated recommended models catalog.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct InstalledModel {
    pub id: String,
    pub display_name: String,
    pub file_name: String,
    pub path: String,
    pub size_gib: f64,
    pub config_path: Option<String>,
    pub port: u16,
    pub default_spec: u32,
}

impl fmt::Display for InstalledModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.display_name)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecommendedModel {
    pub name: String,
    pub role: String,
    pub vram_tier: String,
    pub quant: String,
    pub size_note: String,
    pub speed_note: String,
    pub url: String,
}

pub fn recommended_catalog() -> Vec<RecommendedModel> {
    vec![
        RecommendedModel {
            name: "Swift-Qwen4-35B-A3B-NVFP4".into(),
            role: "Coding · Specs · Audits".into(),
            vram_tier: "16 GB VRAM / 32 GB RAM".into(),
            quant: "NVFP4 (.basalt)".into(),
            size_note: "~32 GiB on SSD (19.6 GiB loaded)".into(),
            speed_note: "~128–280 t/s decode · ~6,000 t/s prefill @ 72K".into(),
            url: "https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-NVFP4-Basalt".into(),
        },
        RecommendedModel {
            name: "Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50".into(),
            role: "Creative · Vision · 256K".into(),
            vram_tier: "16 GB VRAM".into(),
            quant: "STQ 3.00 bpw (.basalt)".into(),
            size_note: "~12.2 GiB loaded (with dynamic vision)".into(),
            speed_note: "~108–236 t/s decode · ~1,075+ t/s prefill".into(),
            url: "https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt".into(),
        },
        RecommendedModel {
            name: "Qwen4-35B-A3B-STQ-3.000bpw-16GB".into(),
            role: "All-in-VRAM Fast Alternative".into(),
            vram_tier: "16 GB VRAM / 16 GB RAM".into(),
            quant: "STQ 3.00 bpw (.basalt)".into(),
            size_note: "~14.1 GiB loaded".into(),
            speed_note: "~139–330 t/s decode · ~2,440 t/s prefill".into(),
            url: "https://huggingface.co/yassinsolim/Qwen4-35B-A3B-STQ-3.000bpw-16GB".into(),
        },
        RecommendedModel {
            name: "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS".into(),
            role: "Strata / GGUF Alternative (RDNA3 & RDNA4)".into(),
            vram_tier: "16 GB VRAM".into(),
            quant: "IQ3_XXS (.gguf)".into(),
            size_note: "~11.8 GiB + DFlash-2 + mmproj".into(),
            speed_note: "~69–186 t/s decode on Strata".into(),
            url: "https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS".into(),
        },
    ]
}

pub fn slugify_model_id(file_name: &str) -> String {
    let stem = Path::new(file_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(file_name);
    let mut slug = String::new();
    let mut prev_dash = false;
    for ch in stem.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !slug.is_empty() && !prev_dash {
            slug.push('-');
            prev_dash = true;
        }
    }
    let slug = slug.trim_matches('-').to_string();
    if slug.is_empty() {
        "model".into()
    } else {
        slug
    }
}

pub fn scan_installed_models(dirs_to_scan: &[PathBuf]) -> Vec<InstalledModel> {
    let mut files = Vec::new();
    for dir in dirs_to_scan {
        if !dir.is_dir() {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            let ext = p
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if ext != "basalt" && ext != "caldera" && ext != "gguf" {
                continue;
            }
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            let file_name = entry.file_name().to_string_lossy().to_string();
            files.push((dir.clone(), p, meta.len(), file_name));
        }
    }
    // Sort deterministically before assigning sequential custom ports (11437, 11438, ...).
    files.sort_by_key(|a| a.3.to_ascii_lowercase());

    let mut next_custom_port: u16 = 11437;
    let mut out = Vec::new();
    for (dir, p, len_bytes, file_name) in files {
        let lower = file_name.to_ascii_lowercase();
        let (id, display_name, cfg_name, port, default_spec) = if lower.contains("qwen4") {
            (
                "qwen4-35b-a3b".to_string(),
                "Swift-Qwen4-35B-A3B NVFP4".to_string(),
                Some("swift-nvfp4.json"),
                11435,
                8,
            )
        } else if lower.contains("glimmer") && lower.contains("unbound") {
            (
                "muse-glimmer-1.5-30b".to_string(),
                "Muse-Glimmer 1.5 30B (Unbound STQ-3.00)".to_string(),
                Some("glimmer-unbound-stq30.json"),
                11436,
                16,
            )
        } else if lower.contains("glimmer") {
            (
                "muse-glimmer-1.5-30b".to_string(),
                "Muse-Glimmer 1.5 30B (Base STQ-3.00)".to_string(),
                Some("glimmer-stq30.json"),
                11436,
                16,
            )
        } else {
            let port = next_custom_port;
            next_custom_port = next_custom_port.saturating_add(1);
            let stem = Path::new(&file_name)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(&file_name)
                .to_string();
            (slugify_model_id(&file_name), stem, None, port, 8)
        };
        let config_path = cfg_name
            .map(|c| dir.join(c))
            .filter(|cp: &PathBuf| Path::exists(cp))
            .map(|cp| cp.to_string_lossy().to_string());
        out.push(InstalledModel {
            id,
            display_name,
            file_name,
            path: p.to_string_lossy().to_string(),
            size_gib: len_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            config_path,
            port,
            default_spec,
        });
    }
    out.sort_by(|a, b| a.display_name.cmp(&b.display_name));
    out
}

pub fn default_model_dirs() -> Vec<PathBuf> {
    vec![crate::core::home::TempestHome::from_env_or_default().models_dir()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scans_basalt_and_caldera_extensions() {
        let dir = std::env::temp_dir().join(format!("tempest_scan_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("Swift-Qwen4-35B-A3B-NVFP4.basalt"), b"x").unwrap();
        std::fs::write(dir.join("Qwen4-35B-A3B-STQ-3.000bpw-16GB.caldera"), b"y").unwrap();
        std::fs::write(dir.join("ignore.txt"), b"z").unwrap();

        let found = scan_installed_models(std::slice::from_ref(&dir));
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(found.len(), 2);
        let names: Vec<&str> = found.iter().map(|m| m.file_name.as_str()).collect();
        assert!(names.contains(&"Swift-Qwen4-35B-A3B-NVFP4.basalt"));
        assert!(names.contains(&"Qwen4-35B-A3B-STQ-3.000bpw-16GB.caldera"));
    }

    #[test]
    fn custom_models_get_slug_ids_and_unique_sequential_ports() {
        assert_eq!(
            slugify_model_id("DeepSeek_R1 14B (Q4_K_M).basalt"),
            "deepseek-r1-14b-q4-k-m"
        );
        let dir = std::env::temp_dir().join(format!("tempest_custom_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("Alpha_7B.basalt"), b"a").unwrap();
        std::fs::write(dir.join("Beta 12B.caldera"), b"b").unwrap();

        let found = scan_installed_models(std::slice::from_ref(&dir));
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(found.len(), 2);
        assert_eq!(found[0].id, "alpha-7b");
        assert_eq!(found[0].port, 11437);
        assert_eq!(found[1].id, "beta-12b");
        assert_eq!(found[1].port, 11438);
    }

    #[test]
    fn default_model_dirs_uses_tempest_home_models_dir() {
        let expected = crate::core::home::TempestHome::from_env_or_default().models_dir();
        assert_eq!(default_model_dirs(), vec![expected]);
    }
}
