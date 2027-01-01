//! Isolated ROCm / Tempest runtime manager (`<TEMPEST_HOME>\runtime\`).
//! Never modifies global `PATH`.

use crate::core::catalog::{download_with_resume, sha256_file_hex};
use crate::core::home::TempestHome;
use crate::core::python_env;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

/// GitHub latest-release API used to resolve the default Tempest runtime asset.
pub const LATEST_RELEASE_API: &str = "https://api.github.com/repos/rimuwu1/tempest/releases/latest";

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
    pub python_installed: bool,
    pub python_exe: Option<String>,
    pub python_version: Option<String>,
    pub requirements_installed: bool,
}

/// One resolved GitHub release asset (from `releases/latest` JSON).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReleaseAsset {
    pub name: String,
    pub url: String,
    pub sha256: Option<String>,
}

/// Pure helper: picks the `tempest*-windows-{arch}.zip` asset from a GitHub
/// `releases/latest` JSON payload and extracts its `sha256:...` digest.
pub fn resolve_release_asset(json: &str, arch: &str) -> Result<ReleaseAsset, String> {
    let arch = arch.trim().to_ascii_lowercase();
    if arch != "rdna4" && arch != "rdna3" {
        return Err(format!(
            "Invalid runtime arch '{arch}' (expected rdna4|rdna3)"
        ));
    }
    let v: Value = serde_json::from_str(json)
        .map_err(|e| format!("Failed to parse GitHub release JSON: {e}"))?;
    let assets = v
        .get("assets")
        .and_then(|a| a.as_array())
        .ok_or_else(|| "GitHub release JSON has no 'assets' array".to_string())?;
    let suffix = format!("windows-{arch}.zip");
    for a in assets {
        let name = a.get("name").and_then(|n| n.as_str()).unwrap_or("");
        let lower = name.to_ascii_lowercase();
        if lower.ends_with(&suffix) && lower.starts_with("tempest") {
            let url = a
                .get("browser_download_url")
                .and_then(|u| u.as_str())
                .ok_or_else(|| format!("Asset '{name}' has no browser_download_url"))?;
            let digest = a.get("digest").and_then(|d| d.as_str()).unwrap_or("");
            let sha256 = digest
                .strip_prefix("sha256:")
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty());
            return Ok(ReleaseAsset {
                name: name.to_string(),
                url: url.to_string(),
                sha256,
            });
        }
    }
    Err(format!(
        "No '{suffix}' asset found in the latest Tempest release"
    ))
}

fn release_http_client() -> Result<&'static reqwest::Client, String> {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    if let Some(c) = CLIENT.get() {
        return Ok(c);
    }
    let built = reqwest::Client::builder()
        .user_agent("tempest-ctl")
        .timeout(Duration::from_secs(20))
        .build()
        .map_err(|e| format!("Failed to build HTTP client: {e}"))?;
    Ok(CLIENT.get_or_init(|| built))
}

/// Fetches the latest Tempest GitHub release and resolves the runtime asset
/// for `arch`. Errors clearly when offline so callers can fall back to `--source`.
pub async fn fetch_latest_release_asset(arch: &str) -> Result<ReleaseAsset, String> {
    let client = release_http_client()?;
    let resp = client
        .get(LATEST_RELEASE_API)
        .send()
        .await
        .map_err(|e| {
            format!(
                "GitHub release API unreachable ({LATEST_RELEASE_API}): {e}. Retry, or pass --source <zip-or-url> explicitly."
            )
        })?;
    if !resp.status().is_success() {
        return Err(format!(
            "GitHub release API returned HTTP {} from {LATEST_RELEASE_API}; pass --source <zip-or-url> explicitly.",
            resp.status()
        ));
    }
    let text = resp
        .text()
        .await
        .map_err(|e| format!("Failed reading GitHub release JSON: {e}"))?;
    resolve_release_asset(&text, arch)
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
    let py = python_env::inspect_python(home);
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
        python_installed: py.python_installed,
        python_exe: py.python_exe,
        python_version: py.python_version,
        requirements_installed: py.requirements_installed,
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
            _ => {
                Err("Auto arch detection found unsupported GPU; specify --arch rdna4|rdna3".into())
            }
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
        let dl = match download_with_resume(source, &dl_dest, expected_sha256).await {
            Ok(dl) => dl,
            Err(e) if e.contains("SHA256 mismatch") => {
                // download_with_resume already drops .part; also drop the
                // final file so a retry cannot mistake a bad zip for fresh.
                let _ = std::fs::remove_file(&dl_dest);
                let _ = std::fs::remove_file(crate::core::catalog::part_path_for(&dl_dest));
                return Err(e);
            }
            Err(e) => return Err(e),
        };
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
    if let Err(e) = extract_zip_strip_root(&zip_path, &staging) {
        // Partial extraction must not linger (next install would reuse it via
        // rename) and must not touch an already-working runtime\ directory.
        let _ = std::fs::remove_dir_all(&staging);
        return Err(e);
    }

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

pub fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dst).map_err(|e| format!("Failed creating {}: {e}", dst.display()))?;
    for entry in
        std::fs::read_dir(src).map_err(|e| format!("Failed reading {}: {e}", src.display()))?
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

/// Returns true when a single `PATH` entry belongs to a system/external ROCm,
/// TheRock, or HIP SDK installation that must not bleed into `isolated` mode.
pub fn is_rocm_path_entry(entry: &str) -> bool {
    // Quoted PATH entries ("C:\Program Files\AMD\ROCm\6.2\bin") and
    // trailing backslashes must not bypass detection.
    let trimmed = entry.trim();
    let unquoted = trimmed
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(trimmed);
    let norm = unquoted.replace('\\', "/").to_ascii_lowercase();
    if norm.is_empty() {
        return false;
    }
    if norm.contains("rocm") || norm.contains("therock") || norm.contains("_rocm_sdk") {
        return true;
    }
    // Segment-exact match for `hip` / `hip<digit>` (avoids matching `shipping`, `chip`, etc.).
    norm.split('/').any(|seg| {
        seg == "hip"
            || (seg.starts_with("hip") && seg.len() > 3 && seg.as_bytes()[3].is_ascii_digit())
            || seg.starts_with("hipblas")
            || seg.starts_with("rocblas")
    })
}

/// Strips external ROCm/TheRock/HIP entries from a `PATH` string while preserving
/// every other entry in its original order.
pub fn strip_rocm_from_path(base_path: &str, sep: &str) -> String {
    base_path
        .split(sep)
        .filter(|entry| {
            let trimmed = entry.trim();
            !trimmed.is_empty() && !is_rocm_path_entry(trimmed)
        })
        .collect::<Vec<_>>()
        .join(sep)
}

/// Returns true for environment variables that redirect ROCm/HIP resolution away
/// from the isolated runtime directory.
pub fn should_unset_in_isolated_mode(key: &str) -> bool {
    let upper = key.trim().to_ascii_uppercase();
    matches!(
        upper.as_str(),
        "ROCM_PATH"
            | "ROCM_HOME"
            | "ROCM_DIR"
            | "HIP_PATH"
            | "HIP_CLANG_PATH"
            | "HIPBLASLT_TENSILE_LIBPATH"
            | "ROCBLAS_TENSILE_LIBPATH"
            // Inherited device/arch selection would override the isolated
            // runtime's own GPU detection (wrong gfx arch / hidden device).
            | "HSA_OVERRIDE_GFX_VERSION"
            | "HIP_PLATFORM"
            | "HIP_DEVICE_ORDINAL"
            | "HIP_VISIBLE_DEVICES"
            | "ROCR_VISIBLE_DEVICES"
            | "CUDA_VISIBLE_DEVICES"
            // Poisoned interpreter search paths break the bundled Python
            // and any `serve/` import, even when no serve dir is present.
            | "PYTHONHOME"
            | "PYTHONPATH"
    ) || upper.starts_with("HIP_PATH_")
        || upper.starts_with("MIOPEN_")
}

/// Computes the deduplicated list of env var names to remove from child processes
/// when `rocm_mode == "isolated"`. Always includes `ROCM_PATH` and `HIP_PATH`.
pub fn isolated_rocm_unset_vars(inherited_keys: impl IntoIterator<Item = String>) -> Vec<String> {
    // Seed every fixed-name leak unconditionally so callers do not depend
    // on enumerating the parent environment to drop a poisoned variable.
    let mut keys: Vec<String> = [
        "ROCM_PATH",
        "HIP_PATH",
        "HSA_OVERRIDE_GFX_VERSION",
        "HIP_PLATFORM",
        "HIP_DEVICE_ORDINAL",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "PYTHONHOME",
        "PYTHONPATH",
    ]
    .into_iter()
    .map(str::to_string)
    .collect();
    for k in inherited_keys {
        if should_unset_in_isolated_mode(&k) && !keys.iter().any(|x| x.eq_ignore_ascii_case(&k)) {
            keys.push(k);
        }
    }
    keys.sort();
    keys
}

/// Computes process-local environment overrides for launching `tempest.exe`.
/// In `isolated` mode, strips pre-existing ROCm/TheRock/HIP entries from `base_path`
/// before prepending the isolated runtime directories. Never modifies global/user `PATH`.
pub fn resolve_runtime_env(
    home: &TempestHome,
    rocm_mode: &str,
    base_path: &str,
    system_rocm: Option<&str>,
) -> Vec<(String, String)> {
    let rt_dir = home.runtime_dir();
    let sep = if cfg!(windows) { ";" } else { ":" };
    let mut prefix: Vec<String> = Vec::new();
    // Isolated embeddable Python first so `serve/` picks it up without touching global PATH.
    let py_exe = python_env::find_python_exe(&home.python_dir());
    if let Some(ref exe) = py_exe {
        if let Some(parent) = exe.parent() {
            prefix.push(parent.to_string_lossy().to_string());
        }
    }
    let bin_dir = rt_dir.join("bin");
    if bin_dir.is_dir() {
        prefix.push(bin_dir.to_string_lossy().to_string());
    }
    if rt_dir.is_dir() {
        prefix.push(rt_dir.to_string_lossy().to_string());
    }
    let cleaned_base = if rocm_mode == "isolated" {
        strip_rocm_from_path(base_path, sep)
    } else {
        if let Some(sys) = system_rocm.filter(|s| !s.is_empty()) {
            let sys_bin = Path::new(sys).join("bin");
            if sys_bin.is_dir() {
                prefix.push(sys_bin.to_string_lossy().to_string());
            }
        }
        base_path.to_string()
    };
    let path_val = if prefix.is_empty() {
        cleaned_base
    } else if cleaned_base.is_empty() {
        prefix.join(sep)
    } else {
        format!("{}{sep}{cleaned_base}", prefix.join(sep))
    };

    let mut env = vec![
        ("PATH".into(), path_val),
        ("TEMPEST_ROCM_MODE".into(), rocm_mode.to_string()),
    ];
    if let Some(exe) = py_exe {
        env.push(("PYTHON".into(), exe.to_string_lossy().to_string()));
    }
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
        let pfx = if wrap_root {
            "tempest-v0.1.2-windows-rdna4/"
        } else {
            ""
        };
        zw.start_file(format!("{pfx}bin/tempest.exe"), opts)
            .unwrap();
        zw.write_all(b"MZ-fake-tempest").unwrap();
        zw.start_file(format!("{pfx}bin/amdhip64_6.dll"), opts)
            .unwrap();
        zw.write_all(b"fake-dll").unwrap();
        zw.start_file(format!("{pfx}serve/service.py"), opts)
            .unwrap();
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
        assert!(install_runtime(
            &home,
            "rdna4",
            "isolated",
            zip_path.to_str().unwrap(),
            Some("deadbeef")
        )
        .await
        .is_err());

        // Right SHA installs cleanly and strips wrapper folder.
        let st = install_runtime(
            &home,
            "rdna4",
            "isolated",
            zip_path.to_str().unwrap(),
            Some(&sha),
        )
        .await
        .unwrap();
        assert!(st.installed);
        assert_eq!(st.arch.as_deref(), Some("rdna4"));
        assert_eq!(st.version.as_deref(), Some("v0.1.2"));
        assert_eq!(st.dll_count, 1);
        assert!(st.has_serve_dir);
        assert_eq!(st.sha256.as_deref(), Some(sha.as_str()));

        // isolated vs system env resolution (including stripping inherited ROCm/TheRock PATH entries)
        let dirty_path = "C:\\Windows\\System32;C:\\Program Files\\AMD\\ROCm\\6.2\\bin;C:\\TheRock\\bin;C:\\dev\\.rocm-win\\Lib\\site-packages\\_rocm_sdk_core\\bin;C:\\AMD\\HIP\\bin;C:\\tools\\shipping";
        let iso_env = resolve_runtime_env(&home, "isolated", dirty_path, Some("C:\\ROCm"));
        let iso_path = &iso_env.iter().find(|(k, _)| k == "PATH").unwrap().1;
        assert!(iso_path.contains("runtime"));
        assert!(iso_path.contains("C:\\Windows\\System32"));
        assert!(iso_path.contains("C:\\tools\\shipping"));
        assert!(!iso_path.contains("C:\\ROCm"));
        assert!(!iso_path.contains("ROCm\\6.2"));
        assert!(!iso_path.contains("TheRock"));
        assert!(!iso_path.contains("_rocm_sdk_core"));
        assert!(!iso_path.contains("C:\\AMD\\HIP\\bin"));

        let unset = isolated_rocm_unset_vars(
            [
                "ROCM_PATH",
                "HIP_PATH",
                "HIP_PATH_64",
                "HIPBLASLT_TENSILE_LIBPATH",
                "ROCBLAS_TENSILE_LIBPATH",
                "PATH",
                "HOME",
            ]
            .into_iter()
            .map(String::from),
        );
        for must_unset in [
            "ROCM_PATH",
            "HIP_PATH",
            "HIP_PATH_64",
            "HIPBLASLT_TENSILE_LIBPATH",
            "ROCBLAS_TENSILE_LIBPATH",
        ] {
            assert!(
                unset.iter().any(|k| k == must_unset),
                "missing {must_unset} in {unset:?}"
            );
        }
        assert!(!unset.iter().any(|k| k == "PATH" || k == "HOME"));

        let sys_env = resolve_runtime_env(
            &home,
            "system",
            "C:\\Windows\\System32",
            Some(&tmp.to_string_lossy()),
        );
        let sys_mode = &sys_env
            .iter()
            .find(|(k, _)| k == "TEMPEST_ROCM_MODE")
            .unwrap()
            .1;
        assert_eq!(sys_mode, "system");

        // Isolated python under tools\python is prepended and exported as PYTHON.
        let py_dir = tmp.join("home").join("tools").join("python");
        std::fs::create_dir_all(&py_dir).unwrap();
        std::fs::write(py_dir.join("python.exe"), b"MZ-fake").unwrap();
        let py_env = resolve_runtime_env(&home, "isolated", "C:\\Windows\\System32", None);
        let py_path = &py_env.iter().find(|(k, _)| k == "PATH").unwrap().1;
        assert!(py_path.starts_with(&py_dir.to_string_lossy().to_string()));
        let python_var = &py_env.iter().find(|(k, _)| k == "PYTHON").unwrap().1;
        assert!(python_var.ends_with("python.exe"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn install_runtime_extract_failure_preserves_working_runtime() {
        let tmp =
            std::env::temp_dir().join(format!("tempest_rt_extract_fail_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let home = TempestHome::from_override(Some(&tmp.join("home")));
        let good = tmp.join("good.zip");
        make_fake_runtime_zip(&good, true);
        let sha = sha256_file_hex(&good).unwrap();
        install_runtime(
            &home,
            "rdna4",
            "isolated",
            good.to_str().unwrap(),
            Some(&sha),
        )
        .await
        .unwrap();
        assert!(home.runtime_dir().join("bin").join("tempest.exe").is_file());
        let bad = tmp.join("bad.zip");
        std::fs::write(&bad, b"not a zip").unwrap();
        assert!(
            install_runtime(&home, "rdna4", "isolated", bad.to_str().unwrap(), None)
                .await
                .is_err()
        );
        assert!(
            home.runtime_dir().join("bin").join("tempest.exe").is_file(),
            "working runtime must survive failed extract"
        );
        assert!(
            !home.cache_dir().join("runtime-staging").exists(),
            "staging must be cleaned up"
        );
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
        zw.start_file("../escape.txt", zip::write::SimpleFileOptions::default())
            .unwrap();
        zw.write_all(b"boom").unwrap();
        zw.finish().unwrap();
        assert!(extract_zip_strip_root(&zp, &tmp.join("out")).is_err());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    const SAMPLE_RELEASE_JSON: &str = r#"{
      "tag_name": "v0.1.2",
      "assets": [
        {
          "name": "tempest-v0.1.2-windows-rdna4.zip",
          "browser_download_url": "https://github.com/rimuwu1/tempest/releases/download/v0.1.2/tempest-v0.1.2-windows-rdna4.zip",
          "digest": "sha256:04ec1a423f28098832d5c21bf19982580178a85a8ac5438e726a1ab51893ad41"
        },
        {
          "name": "tempest-v0.1.2-windows-rdna3.zip",
          "browser_download_url": "https://github.com/rimuwu1/tempest/releases/download/v0.1.2/tempest-v0.1.2-windows-rdna3.zip",
          "digest": "sha256:f705d0a2a61a70bc2c0a730e9d32ebee42a9b24852dc7221046be62b9fc341ed"
        }
      ]
    }"#;

    #[test]
    fn resolve_release_asset_picks_arch_and_digest() {
        let r4 = resolve_release_asset(SAMPLE_RELEASE_JSON, "rdna4").unwrap();
        assert_eq!(r4.name, "tempest-v0.1.2-windows-rdna4.zip");
        assert!(r4.url.ends_with("tempest-v0.1.2-windows-rdna4.zip"));
        assert_eq!(
            r4.sha256.as_deref(),
            Some("04ec1a423f28098832d5c21bf19982580178a85a8ac5438e726a1ab51893ad41")
        );
        let r3 = resolve_release_asset(SAMPLE_RELEASE_JSON, "rdna3").unwrap();
        assert_eq!(
            r3.sha256.as_deref(),
            Some("f705d0a2a61a70bc2c0a730e9d32ebee42a9b24852dc7221046be62b9fc341ed")
        );
        // Case-insensitive arch.
        assert!(resolve_release_asset(SAMPLE_RELEASE_JSON, "RDNA4").is_ok());
        // Unknown arch / malformed JSON / missing asset all error clearly.
        assert!(resolve_release_asset(SAMPLE_RELEASE_JSON, "rdna5").is_err());
        assert!(resolve_release_asset("not json", "rdna4").is_err());
        assert!(resolve_release_asset(r#"{"assets": []}"#, "rdna4").is_err());
        assert!(resolve_release_asset("{}", "rdna4").is_err());
    }

    #[test]
    fn isolated_unset_covers_hsa_miopen_python_and_device_vars() {
        for must in [
            "HSA_OVERRIDE_GFX_VERSION",
            "MIOPEN_CACHE_DIR",
            "miopen_config",
            "PYTHONHOME",
            "PYTHONPATH",
            "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES",
            "HIP_PLATFORM",
            "HIP_DEVICE_ORDINAL",
            "HIP_PATH_64",
            "ROCM_PATH",
        ] {
            assert!(
                should_unset_in_isolated_mode(must),
                "{must} should be unset"
            );
        }
        // Diagnostic / perf tuning only: not a functional redirect.
        assert!(!should_unset_in_isolated_mode("AMD_LOG_LEVEL"));
        assert!(!should_unset_in_isolated_mode("HSA_ENABLE_SDMA"));
        assert!(!should_unset_in_isolated_mode("PATH"));
        assert!(!should_unset_in_isolated_mode("HOME"));
        // Fixed names are seeded even when the caller enumerates nothing.
        let seeded = isolated_rocm_unset_vars(std::iter::empty());
        for must in [
            "PYTHONPATH",
            "PYTHONHOME",
            "HSA_OVERRIDE_GFX_VERSION",
            "HIP_VISIBLE_DEVICES",
        ] {
            assert!(
                seeded.iter().any(|k| k == must),
                "missing {must} in {seeded:?}"
            );
        }
        // Prefix-only leaks are picked up from the inherited enumeration.
        let with_miopen = isolated_rocm_unset_vars(["MIOPEN_CACHE_DIR".to_string()]);
        assert!(with_miopen.iter().any(|k| k == "MIOPEN_CACHE_DIR"));
    }

    #[test]
    fn strip_rocm_from_path_handles_quoted_trailing_and_mixed_case() {
        let dirty = "\"C:\\Program Files\\AMD\\ROCm\\6.2\\bin\";C:\\AMD\\HIP\\bin\\;c:\\therock\\bin;C:\\Windows\\System32;\"C:\\dev\\shipping\"";
        let cleaned = strip_rocm_from_path(dirty, ";");
        assert!(!cleaned.to_ascii_lowercase().contains("rocm"), "{cleaned}");
        assert!(
            !cleaned.to_ascii_lowercase().contains("therock"),
            "{cleaned}"
        );
        assert!(!cleaned.contains("\\HIP\\"), "{cleaned}");
        assert!(cleaned.contains("C:\\Windows\\System32"), "{cleaned}");
        assert!(cleaned.contains("shipping"), "{cleaned}");
        assert!(is_rocm_path_entry("\"C:\\AMD\\HIP\\bin\""));
        assert!(is_rocm_path_entry("C:\\AMD\\HIP\\bin\\"));
        assert!(!is_rocm_path_entry("C:\\tools\\shipping"));
    }

    #[test]
    fn resolve_release_asset_handles_missing_digest() {
        let json = r#"{"assets": [{"name": "tempest-v9.9.9-windows-rdna4.zip", "browser_download_url": "https://x/y.zip"}]}"#;
        let a = resolve_release_asset(json, "rdna4").unwrap();
        assert_eq!(a.sha256, None);
    }
}
