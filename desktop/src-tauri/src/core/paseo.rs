//! Paseo bootstrapper with pure decision tree (existing paseo vs system npm >= 20 vs portable Node fallback).

use crate::core::catalog::{download_with_resume, sha256_file_hex};
use crate::core::home::TempestHome;
use crate::core::runtime::extract_zip_strip_root;
use crate::core::win_proc;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const MIN_NODE_MAJOR: u32 = 20;
pub const PASEO_NPM_PACKAGE: &str = "@getpaseo/cli";
pub const DEFAULT_PORTABLE_NODE_URL: &str =
    "https://nodejs.org/dist/v22.14.0/node-v22.14.0-win-x64.zip";

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PaseoInstallStrategy {
    AlreadyInstalled,
    UseSystemNpm,
    InstallPortableNode,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PaseoProbe {
    pub installed: bool,
    pub paseo_binary: Option<String>,
    pub isolated_paseo: bool,
    pub system_node_version: Option<String>,
    pub system_node_major: Option<u32>,
    pub system_npm_available: bool,
    pub portable_node_binary: Option<String>,
    pub strategy: PaseoInstallStrategy,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PaseoInstallResult {
    pub dry_run: bool,
    pub strategy: PaseoInstallStrategy,
    pub commands: Vec<String>,
    pub target_dir: String,
    pub node_dir: Option<String>,
    pub installed_binary: Option<String>,
    pub note: String,
}

pub fn parse_node_major(version_output: &str) -> Option<u32> {
    let trimmed = version_output.trim();
    let no_v = trimmed.strip_prefix('v').or_else(|| trimmed.strip_prefix('V')).unwrap_or(trimmed);
    no_v.split('.').next()?.parse::<u32>().ok()
}

/// Pure decision tree for Paseo installation.
pub fn plan_paseo_strategy(
    has_paseo: bool,
    system_node_major: Option<u32>,
    system_npm_available: bool,
    has_portable_node: bool,
) -> PaseoInstallStrategy {
    if has_paseo {
        return PaseoInstallStrategy::AlreadyInstalled;
    }
    if system_npm_available && system_node_major.unwrap_or(0) >= MIN_NODE_MAJOR {
        return PaseoInstallStrategy::UseSystemNpm;
    }
    if has_portable_node {
        return PaseoInstallStrategy::UseSystemNpm;
    }
    PaseoInstallStrategy::InstallPortableNode
}

fn find_on_path(names: &[&str]) -> Option<String> {
    let path = std::env::var("PATH").ok()?;
    for name in names {
        for dir in std::env::split_paths(&path) {
            let p = dir.join(name);
            if p.is_file() {
                return Some(p.to_string_lossy().to_string());
            }
        }
    }
    None
}

pub fn locate_isolated_paseo(home: &TempestHome) -> Option<PathBuf> {
    let d = home.paseo_dir();
    let candidates = [
        d.join("node_modules").join(".bin").join("paseo.cmd"),
        d.join("node_modules").join(".bin").join("paseo"),
        d.join("paseo.cmd"),
        d.join("paseo"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

pub fn locate_portable_node(home: &TempestHome) -> Option<PathBuf> {
    let d = home.node_dir();
    let candidates = [d.join("node.exe"), d.join("bin").join("node")];
    candidates.into_iter().find(|p| p.is_file())
}

fn query_node_version() -> Option<String> {
    let out = win_proc::hidden_cmd("node").arg("--version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() { None } else { Some(s) }
}

fn has_system_npm() -> bool {
    if cfg!(windows) {
        find_on_path(&["npm.cmd", "npm.exe", "npm"]).is_some()
    } else {
        find_on_path(&["npm"]).is_some()
    }
}

pub fn inspect_paseo(home: &TempestHome) -> PaseoProbe {
    let iso_paseo = locate_isolated_paseo(home);
    let sys_paseo = if cfg!(windows) {
        find_on_path(&["paseo.cmd", "paseo.exe", "paseo"])
    } else {
        find_on_path(&["paseo"])
    };
    let (paseo_binary, isolated_paseo) = if let Some(p) = iso_paseo {
        (Some(p.to_string_lossy().to_string()), true)
    } else {
        (sys_paseo, false)
    };
    let sys_node_ver = query_node_version();
    let sys_node_major = sys_node_ver.as_deref().and_then(parse_node_major);
    let npm_ok = has_system_npm();
    let portable = locate_portable_node(home);
    let strategy = plan_paseo_strategy(paseo_binary.is_some(), sys_node_major, npm_ok, portable.is_some());
    PaseoProbe {
        installed: paseo_binary.is_some(),
        paseo_binary,
        isolated_paseo,
        system_node_version: sys_node_ver,
        system_node_major: sys_node_major,
        system_npm_available: npm_ok,
        portable_node_binary: portable.map(|p| p.to_string_lossy().to_string()),
        strategy,
    }
}

pub async fn install_paseo(
    home: &TempestHome,
    dry_run: bool,
    node_source: Option<&str>,
    node_sha256: Option<&str>,
) -> Result<PaseoInstallResult, String> {
    let probe = inspect_paseo(home);
    let paseo_dir = home.paseo_dir();
    let node_dir = home.node_dir();
    let node_src = node_source
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_PORTABLE_NODE_URL);

    let mut commands = Vec::new();
    let note: String;
    match probe.strategy {
        PaseoInstallStrategy::AlreadyInstalled => {
            note = format!(
                "Paseo already available at {}",
                probe.paseo_binary.as_deref().unwrap_or("paseo")
            );
            return Ok(PaseoInstallResult {
                dry_run,
                strategy: probe.strategy,
                commands,
                target_dir: paseo_dir.to_string_lossy().to_string(),
                node_dir: probe.portable_node_binary.map(|_| node_dir.to_string_lossy().to_string()),
                installed_binary: probe.paseo_binary,
                note,
            });
        }
        PaseoInstallStrategy::UseSystemNpm => {
            let npm_bin = if probe.portable_node_binary.is_some()
                && probe.system_node_major.unwrap_or(0) < MIN_NODE_MAJOR
            {
                node_dir.join(if cfg!(windows) { "npm.cmd" } else { "bin/npm" })
                    .to_string_lossy()
                    .to_string()
            } else if cfg!(windows) {
                "npm.cmd".into()
            } else {
                "npm".into()
            };
            commands.push(format!(
                "{npm_bin} install --prefix \"{}\" --no-save {PASEO_NPM_PACKAGE}",
                paseo_dir.display()
            ));
            if dry_run {
                return Ok(PaseoInstallResult {
                    dry_run: true,
                    strategy: probe.strategy,
                    commands,
                    target_dir: paseo_dir.to_string_lossy().to_string(),
                    node_dir: None,
                    installed_binary: None,
                    note: "Would install Paseo into isolated tools/paseo using existing Node/npm >= v20".into(),
                });
            }
            std::fs::create_dir_all(&paseo_dir)
                .map_err(|e| format!("Failed creating {}: {e}", paseo_dir.display()))?;
            let out = win_proc::hidden_cmd(&npm_bin)
                .args([
                    "install",
                    "--prefix",
                    &paseo_dir.to_string_lossy(),
                    "--no-save",
                    PASEO_NPM_PACKAGE,
                ])
                .output()
                .map_err(|e| format!("Failed invoking {npm_bin}: {e}"))?;
            if !out.status.success() {
                let err = String::from_utf8_lossy(&out.stderr);
                return Err(format!("npm install Paseo failed: {}", err.trim()));
            }
            note = "Installed Paseo into isolated tools/paseo".into();
        }
        PaseoInstallStrategy::InstallPortableNode => {
            commands.push(format!("download {node_src} -> {}", node_dir.display()));
            commands.push(format!(
                "npm install --prefix \"{}\" --no-save {PASEO_NPM_PACKAGE}",
                paseo_dir.display()
            ));
            if dry_run {
                return Ok(PaseoInstallResult {
                    dry_run: true,
                    strategy: probe.strategy,
                    commands,
                    target_dir: paseo_dir.to_string_lossy().to_string(),
                    node_dir: Some(node_dir.to_string_lossy().to_string()),
                    installed_binary: None,
                    note: "System Node >= v20 not found; would bootstrap portable Node into tools/node then install Paseo into tools/paseo".into(),
                });
            }
            home.ensure_layout()?;
            let zip_path = if node_src.starts_with("http://") || node_src.starts_with("https://") {
                let dl = download_with_resume(
                    node_src,
                    &home.cache_dir().join("portable-node.zip"),
                    node_sha256,
                )
                .await?;
                PathBuf::from(dl.dest)
            } else {
                let p = PathBuf::from(node_src);
                if !p.is_file() {
                    return Err(format!("Portable Node zip not found: {}", p.display()));
                }
                if let Some(exp) = node_sha256.map(str::trim).filter(|s| !s.is_empty()) {
                    let act = sha256_file_hex(&p)?;
                    if !act.eq_ignore_ascii_case(exp) {
                        return Err(format!("Portable Node SHA256 mismatch: expected {exp}, got {act}"));
                    }
                }
                p
            };
            extract_zip_strip_root(&zip_path, &node_dir)?;
            let npm_path = node_dir.join(if cfg!(windows) { "npm.cmd" } else { "bin/npm" });
            if !npm_path.is_file() {
                return Err(format!(
                    "Portable Node unpacked into {} but npm was not found",
                    node_dir.display()
                ));
            }
            std::fs::create_dir_all(&paseo_dir)
                .map_err(|e| format!("Failed creating {}: {e}", paseo_dir.display()))?;
            let path_env = format!(
                "{}{}{}",
                node_dir.display(),
                if cfg!(windows) { ";" } else { ":" },
                std::env::var("PATH").unwrap_or_default()
            );
            let out = win_proc::hidden_cmd(&npm_path.to_string_lossy())
                .args([
                    "install",
                    "--prefix",
                    &paseo_dir.to_string_lossy(),
                    "--no-save",
                    PASEO_NPM_PACKAGE,
                ])
                .env("PATH", path_env)
                .output()
                .map_err(|e| format!("Failed invoking portable npm: {e}"))?;
            if !out.status.success() {
                let err = String::from_utf8_lossy(&out.stderr);
                return Err(format!("Portable npm install Paseo failed: {}", err.trim()));
            }
            note = "Bootstrapped portable Node and installed Paseo into isolated tools/paseo".into();
        }
    }

    let final_bin = locate_isolated_paseo(home).map(|p| p.to_string_lossy().to_string());
    Ok(PaseoInstallResult {
        dry_run: false,
        strategy: probe.strategy,
        commands,
        target_dir: paseo_dir.to_string_lossy().to_string(),
        node_dir: locate_portable_node(home).map(|_| node_dir.to_string_lossy().to_string()),
        installed_binary: final_bin,
        note,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_node_major_versions() {
        assert_eq!(parse_node_major("v22.14.0"), Some(22));
        assert_eq!(parse_node_major("v18.19.1\r\n"), Some(18));
        assert_eq!(parse_node_major("20.0.0"), Some(20));
        assert_eq!(parse_node_major("invalid"), None);
    }

    #[test]
    fn decision_tree_covers_all_paseo_paths() {
        assert_eq!(
            plan_paseo_strategy(true, None, false, false),
            PaseoInstallStrategy::AlreadyInstalled
        );
        assert_eq!(
            plan_paseo_strategy(false, Some(22), true, false),
            PaseoInstallStrategy::UseSystemNpm
        );
        assert_eq!(
            plan_paseo_strategy(false, Some(20), true, false),
            PaseoInstallStrategy::UseSystemNpm
        );
        assert_eq!(
            plan_paseo_strategy(false, Some(18), true, false),
            PaseoInstallStrategy::InstallPortableNode
        );
        assert_eq!(
            plan_paseo_strategy(false, Some(22), false, false),
            PaseoInstallStrategy::InstallPortableNode
        );
        assert_eq!(
            plan_paseo_strategy(false, None, false, true),
            PaseoInstallStrategy::UseSystemNpm
        );
    }
}
