//! Isolated ROCm / Tempest runtime manager (`<TEMPEST_HOME>\runtime\`).
//! Never modifies global `PATH`.

use crate::core::catalog::{download_with_resume, sha256_file_hex};
use crate::core::home::TempestHome;
use serde::{Deserialize, Serialize};
use std::io;
use std::path::{Component, Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RuntimeManifest {
    pub version: String,
    pub arch: String,
    pub rocm_mode: String,
    pub source: String,
    pub sha256: String,
    pub exe_rel: String,
    pub dll_count: usize,
    pub installed_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RuntimeStatus {
    pub installed: bool,
    pub runtime_dir: String,
    pub exe_path: Option<String>,
    pub arch: Option<String>,
    pub rocm_mode: String,
    pub version: Option<String>,
    pub dll_count: usize,
    pub has_serve_dir: bool,
    pub sha256: Option<String>,
    pub system_rocm_path: Option<String>,
}

pub fn find_system_rocm_path() -> Option<String> {
    for key in ["HIP_PATH", "ROCM_PATH"] {
        if let Ok(val) = std::env::var(key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() && Path::new(trimmed).is_dir() {
                return Some(trimmed.to_string());
            }
        }
    }
    if let Ok(path) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path) {
            if dir.join("hipcc.exe").is_file() || dir.join("hipcc").is_file() {
                return dir.parent().map(|p| p.to_string_lossy().to_string());
            }
        }
    }
    None
}

pub fn locate_runtime_exe(runtime_dir: &Path) -> Option<PathBuf> {
    let candidates = [
        runtime_dir.join("bin").join("tempest.exe"),
        runtime_dir.join("tempest.exe"),
        runtime_dir.join("bin").join("tempest"),
        runtime_dir.join("tempest"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

fn count_dlls(dir: &Path) -> usize {
    let mut n = 0usize;
    for sub in [dir.to_path_buf(), dir.join("bin")] {
        if let Ok(entries) = std::fs::read_dir(&sub) {
            for e in entries.flatten() {
                let p = e.path();
                if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
                    if ext.eq_ignore_ascii_case("dll") || ext.eq_ignore_ascii_case("so") {
                        n += 1;
                    }
                }
            }
        }
    }
    n
}

pub fn inspect_runtime(home: &TempestHome, rocm_mode: &str) -> RuntimeStatus {
    let rt_dir = home.runtime_dir();
    let exe = locate_runtime_exe(&rt_dir);
    let manifest: Option<RuntimeManifest> = std::fs::read_to_string(home.runtime_manifest_file())
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok());
    let dll_count = count_dlls(&rt_dir);
    let has_serve_dir = rt_dir.join("serve").is_dir();
    let installed = exe.is_some();
    RuntimeStatus {
        installed,
        runtime_dir: rt_dir.to_string_lossy().to_string(),
        exe_path: exe.map(|p| p.to_string_lossy().to_string()),
        arch: manifest.as_ref().map(|m| m.arch.clone()),
        rocm_mode: rocm_mode.to_string(),
        version: manifest.as_ref().map(|m| m.version.clone()),
        dll_count,
        has_serve_dir,
        sha256: manifest.as_ref().map(|m| m.sha256.clone()),
        system_rocm_path: find_system_rocm_path(),
    }
}

/// Safe zip extractor that blocks zip-slip (`..` / absolute paths) and strips a single top-level wrapper folder.
pub fn extract_zip_strip_root(zip_path: &Path, dest_dir: &Path) -> Result<usize, String> {
    let f = std::fs::File::open(zip_path)
        .map_err(|e| format!("Failed to open zip {}: {e}", zip_path.display()))?;
    let mut archive = zip::ZipArchive::new(f)
        .map_err(|e| format!("Failed to read zip archive {}: {e}", zip_path.display()))?;

    // Validate every entry path BEFORE stripping any wrapper folder, and never strip `..`/`.`/drive prefixes.
    let mut first_roots: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut has_root_file = false;
    for i in 0..archive.len() {
        let entry = archive
            .by_index(i)
            .map_err(|e| format!("zip entry {i} error: {e}"))?;
        let name = entry.name().replace('\\', "/");
        if name.is_empty() {
            continue;
        }
        let check_path = Path::new(&name);
        if check_path.is_absolute()
            || check_path
                .components()
                .any(|c| matches!(c, Component::ParentDir | Component::Prefix(_)))
        {
            return Err(format!("Unsafe zip path rejected: {}", entry.name()));
        }
        let parts: Vec<&str> = name.split('/').filter(|s| !s.is_empty()).collect();
        if parts.len() == 1 && !entry.is_dir() {
            has_root_file = true;
        }
        if let Some(r) = parts.first() {
            if *r != "." && *r != ".." {
                first_roots.insert((*r).to_string());
            }
        }
    }
    let strip_prefix = if !has_root_file && first_roots.len() == 1 {
        first_roots.into_iter().next()
    } else {
        None
    };

    std::fs::create_dir_all(dest_dir)
        .map_err(|e| format!("Failed to create {}: {e}", dest_dir.display()))?;

    let mut extracted = 0usize;
    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| format!("zip entry {i} error: {e}"))?;
        let raw_name = entry.name().replace('\\', "/");
        let rel_str = if let Some(ref pfx) = strip_prefix {
            match raw_name.strip_prefix(&format!("{pfx}/")) {
                Some(rest) => rest,
                None if raw_name.trim_end_matches('/') == pfx => continue,
                None => &raw_name,
            }
        } else {
            &raw_name
        };
        if rel_str.is_empty() {
            continue;
        }
        let rel_path = Path::new(rel_str);
        if rel_path.is_absolute()
            || rel_path
                .components()
                .any(|c| matches!(c, Component::ParentDir | Component::Prefix(_)))
        {
            return Err(format!("Unsafe zip path rejected: {}", entry.name()));
        }
        let out_path = dest_dir.join(rel_path);
        if entry.is_dir() {
            std::fs::create_dir_all(&out_path)
                .map_err(|e| format!("Failed mkdir {}: {e}", out_path.display()))?;
        } else {
            if let Some(parent) = out_path.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed mkdir {}: {e}", parent.display()))?;
            }
            let mut out_f = std::fs::File::create(&out_path)
                .map_err(|e| format!("Failed creating {}: {e}", out_path.display()))?;
            io::copy(&mut entry, &mut out_f)
                .map_err(|e| format!("Failed extracting {}: {e}", out_path.display()))?;
            extracted += 1;
        }
    }
    Ok(extracted)
}

pub fn resolve_runtime_arch(requested: &str, detected_arch_family: &str) -> Result<String, String> {
    match requested.trim().to_ascii_lowercase().as_str() {
        "auto" | "" => match detected_arch_family {
            "rdna4" => Ok("rdna4".into()),
            "rdna3" => Ok("rdna3".into()),
            _ => Err("Auto arch detection found unsupported GPU; specify --arch rdna4|rdna3".into()),
        },
        "rdna4" | "gfx1201" | "gfx1200" => Ok("rdna4".into()),
        "rdna3" | "gfx1100" | "gfx1101" | "gfx1102" => Ok("rdna3".into()),
        other => Err(format!(
            "Invalid runtime arch '{other}' (expected auto|rdna4|rdna3)"
        )),
    }
}

pub async fn install_runtime(
    home: &TempestHome,
    arch: &str,
    rocm_mode: &str,
    source: &str,
    expected_sha256: Option<&str>,
) -> Result<RuntimeStatus, String> {
    if rocm_mode != "isolated" && rocm_mode != "system" {
        return Err(format!(
            "Invalid rocm_mode '{rocm_mode}' (expected isolated|system)"
        ));
    }
    home.ensure_layout()?;

    let is_url = source.starts_with("http://") || source.starts_with("https://");
    let (zip_path, actual_sha) = if is_url {
        let dl_dest = home.cache_dir().join("runtime-download.zip");
        let dl = download_with_resume(source, &dl_dest, expected_sha256).await?;
        (PathBuf::from(dl.dest), dl.sha256)
    } else {
        let p = PathBuf::from(source);
        if !p.is_file() {
            return Err(format!("Runtime zip source not found: {}", p.display()));
        }
        let actual = sha256_file_hex(&p)?;
        if let Some(exp) = expected_sha256.map(str::trim).filter(|s| !s.is_empty()) {
            if !actual.eq_ignore_ascii_case(exp) {
                return Err(format!(
                    "Runtime zip SHA256 mismatch: expected {exp}, got {actual}"
                ));
            }
        }
        (p, actual)
    };

    let rt_dir = home.runtime_dir();
    let staging = home.cache_dir().join("runtime-staging");
    let _ = std::fs::remove_dir_all(&staging);
    extract_zip_strip_root(&zip_path, &staging)?;

    // Swap staged runtime into <home>\runtime\.
    if rt_dir.exists() {
        let _ = std::fs::remove_dir_all(&rt_dir);
    }
    std::fs::rename(&staging, &rt_dir).or_else(|_| {
        // Fallback if cross-volume or transient lock
        std::fs::create_dir_all(&rt_dir)
            .map_err(|e| format!("Failed creating runtime dir: {e}"))?;
        copy_dir_recursive(&staging, &rt_dir)?;
        let _ = std::fs::remove_dir_all(&staging);
        Ok::<(), String>(())
    })?;

    let exe = locate_runtime_exe(&rt_dir).ok_or_else(|| {
        format!(
            "Extracted runtime under {} does not contain tempest.exe",
            rt_dir.display()
        )
    })?;
    let exe_rel = exe
        .strip_prefix(&rt_dir)
        .unwrap_or(&exe)
        .to_string_lossy()
        .replace('\\', "/");

    let manifest = RuntimeManifest {
        version: infer_version_from_source(source),
        arch: arch.to_string(),
        rocm_mode: rocm_mode.to_string(),
        source: source.to_string(),
        sha256: actual_sha,
        exe_rel,
        dll_count: count_dlls(&rt_dir),
        installed_at: format!("{}", now_unix_secs()),
    };
    let text = serde_json::to_string_pretty(&manifest)
        .map_err(|e| format!("Failed to serialize runtime manifest: {e}"))?;
    std::fs::write(home.runtime_manifest_file(), text)
        .map_err(|e| format!("Failed to write runtime manifest: {e}"))?;
    Ok(inspect_runtime(home, rocm_mode))
}

fn infer_version_from_source(source: &str) -> String {
    let name = Path::new(source)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(source);
    for tok in name.split('-') {
        if tok.starts_with('v') && tok.len() >= 2 && tok.as_bytes()[1].is_ascii_digit() {
            return tok.to_string();
        }
    }
    "custom".into()
}

fn now_unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dst)
        .map_err(|e| format!("Failed creating {}: {e}", dst.display()))?;
    for entry in std::fs::read_dir(src)
        .map_err(|e| format!("Failed reading {}: {e}", src.display()))?
    {
        let entry = entry.map_err(|e| format!("dir entry error: {e}"))?;
        let sp = entry.path();
        let dp = dst.join(entry.file_name());
        if sp.is_dir() {
            copy_dir_recursive(&sp, &dp)?;
        } else {
            std::fs::copy(&sp, &dp)
                .map_err(|e| format!("Failed copying {} -> {}: {e}", sp.display(), dp.display()))?;
        }
    }
    Ok(())
}

/// Computes process-local environment overrides for launching `tempest.exe`.
/// Never modifies global/user `PATH`.
pub fn resolve_runtime_env(
    home: &TempestHome,
    rocm_mode: &str,
    base_path: &str,
    system_rocm: Option<&str>,
) -> Vec<(String, String)> {
    let rt_dir = home.runtime_dir();
    let sep = if cfg!(windows) { ";" } else { ":" };
    let mut prefix: Vec<String> = Vec::new();
    let bin_dir = rt_dir.join("bin");
    if bin_dir.is_dir() {
        prefix.push(bin_dir.to_string_lossy().to_string());
    }
    if rt_dir.is_dir() {
        prefix.push(rt_dir.to_string_lossy().to_string());
    }
    if rocm_mode == "system" {
        if let Some(sys) = system_rocm.filter(|s| !s.is_empty()) {
            let sys_bin = Path::new(sys).join("bin");
            if sys_bin.is_dir() {
                prefix.push(sys_bin.to_string_lossy().to_string());
            }
        }
    }
    let path_val = if prefix.is_empty() {
        base_path.to_string()
    } else if base_path.is_empty() {
        prefix.join(sep)
    } else {
        format!("{}{sep}{base_path}", prefix.join(sep))
    };

    let mut env = vec![
        ("PATH".into(), path_val),
        ("TEMPEST_ROCM_MODE".into(), rocm_mode.to_string()),
    ];
    if rt_dir.join("serve").is_dir() {
        env.push(("PYTHONPATH".into(), rt_dir.to_string_lossy().to_string()));
    }
    env
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn make_fake_runtime_zip(path: &Path, wrap_root: bool) {
        let f = std::fs::File::create(path).unwrap();
        let mut zw = zip::ZipWriter::new(f);
        let opts = zip::write::SimpleFileOptions::default();
        let pfx = if wrap_root { "tempest-v0.1.2-windows-rdna4/" } else { "" };
        zw.start_file(format!("{pfx}bin/tempest.exe"), opts).unwrap();
        zw.write_all(b"MZ-fake-tempest").unwrap();
        zw.start_file(format!("{pfx}bin/amdhip64_6.dll"), opts).unwrap();
        zw.write_all(b"fake-dll").unwrap();
        zw.start_file(format!("{pfx}serve/service.py"), opts).unwrap();
        zw.write_all(b"# serve").unwrap();
        zw.finish().unwrap();
    }

    #[tokio::test]
    async fn runtime_install_unpacks_verifies_sha_and_resolves_modes() {
        let tmp = std::env::temp_dir().join(format!("tempest_rt_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let home = TempestHome::from_override(Some(&tmp.join("home")));
        let zip_path = tmp.join("tempest-v0.1.2-windows-rdna4.zip");
        make_fake_runtime_zip(&zip_path, true);
        let sha = sha256_file_hex(&zip_path).unwrap();

        // Wrong SHA must fail.
        assert!(install_runtime(&home, "rdna4", "isolated", zip_path.to_str().unwrap(), Some("deadbeef")).await.is_err());

        // Right SHA installs cleanly and strips wrapper folder.
        let st = install_runtime(&home, "rdna4", "isolated", zip_path.to_str().unwrap(), Some(&sha))
            .await
            .unwrap();
        assert!(st.installed);
        assert_eq!(st.arch.as_deref(), Some("rdna4"));
        assert_eq!(st.version.as_deref(), Some("v0.1.2"));
        assert_eq!(st.dll_count, 1);
        assert!(st.has_serve_dir);
        assert_eq!(st.sha256.as_deref(), Some(sha.as_str()));

        // isolated vs system env resolution
        let iso_env = resolve_runtime_env(&home, "isolated", "C:\\Windows\\System32", Some("C:\\ROCm"));
        let iso_path = &iso_env.iter().find(|(k, _)| k == "PATH").unwrap().1;
        assert!(iso_path.contains("runtime"));
        assert!(!iso_path.contains("C:\\ROCm"));

        let sys_env = resolve_runtime_env(&home, "system", "C:\\Windows\\System32", Some(&tmp.to_string_lossy()));
        let sys_mode = &sys_env.iter().find(|(k, _)| k == "TEMPEST_ROCM_MODE").unwrap().1;
        assert_eq!(sys_mode, "system");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn runtime_zip_rejects_zip_slip() {
        let tmp = std::env::temp_dir().join(format!("tempest_zipslip_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let zp = tmp.join("evil.zip");
        let f = std::fs::File::create(&zp).unwrap();
        let mut zw = zip::ZipWriter::new(f);
        zw.start_file("../escape.txt", zip::write::SimpleFileOptions::default()).unwrap();
        zw.write_all(b"boom").unwrap();
        zw.finish().unwrap();
        assert!(extract_zip_strip_root(&zp, &tmp.join("out")).is_err());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
