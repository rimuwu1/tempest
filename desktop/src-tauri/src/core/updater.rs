//! GitHub Releases update checker and 1-click NSIS installer launcher.

use crate::core::catalog::sha256_file_hex;
use crate::core::runtime::LATEST_RELEASE_API;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UpdateAsset {
    pub name: String,
    pub url: String,
    pub size: u64,
    pub sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UpdateCheckResult {
    pub current_version: String,
    pub latest_version: String,
    pub update_available: bool,
    pub release_url: String,
    pub release_notes: String,
    pub installer_asset: Option<UpdateAsset>,
    pub runtime_asset: Option<UpdateAsset>,
}

/// Parses a `major.minor.patch` semver string (with optional leading `v`/`V`).
/// Returns `None` on malformed tags so callers fail safe.
pub fn parse_semver(raw: &str) -> Option<(u64, u64, u64)> {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed);
    let mut parts = stripped.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next()?.parse::<u64>().ok()?;
    let patch = parts.next()?.parse::<u64>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor, patch))
}

/// Returns `true` strictly when both `latest` and `current` parse as valid semver
/// and `latest > current`. Invalid tags fail safe (`false`).
pub fn is_newer(latest: &str, current: &str) -> bool {
    match (parse_semver(latest), parse_semver(current)) {
        (Some(l), Some(c)) => l > c,
        _ => false,
    }
}

fn parse_asset(a: &Value) -> Option<UpdateAsset> {
    let name = a.get("name")?.as_str()?.trim();
    let url = a.get("browser_download_url")?.as_str()?.trim();
    if name.is_empty() || url.is_empty() {
        return None;
    }
    let size = a.get("size").and_then(|s| s.as_u64()).unwrap_or(0);
    let sha256 = a
        .get("digest")
        .and_then(|d| d.as_str())
        .and_then(|d| d.strip_prefix("sha256:"))
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    Some(UpdateAsset {
        name: name.to_string(),
        url: url.to_string(),
        size,
        sha256,
    })
}

fn trim_release_notes(raw: &str, max_chars: usize) -> String {
    let trimmed = raw.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let mut out: String = trimmed.chars().take(max_chars).collect();
    out.push('…');
    out
}

/// Pure parser for a GitHub `releases/latest` JSON payload.
pub fn parse_release_json(
    json: &str,
    current_version: &str,
    arch_hint: Option<&str>,
) -> Result<UpdateCheckResult, String> {
    let v: Value = serde_json::from_str(json)
        .map_err(|e| format!("Failed to parse GitHub release JSON: {e}"))?;
    let latest_version = v
        .get("tag_name")
        .and_then(|t| t.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "GitHub release JSON missing 'tag_name'".to_string())?
        .to_string();
    let release_url = v
        .get("html_url")
        .and_then(|u| u.as_str())
        .unwrap_or("https://github.com/rimuwu1/tempest/releases/latest")
        .to_string();
    let release_notes =
        trim_release_notes(v.get("body").and_then(|b| b.as_str()).unwrap_or(""), 600);

    let arch_suffix = arch_hint
        .map(|a| a.trim().to_ascii_lowercase())
        .filter(|a| a == "rdna4" || a == "rdna3")
        .map(|a| format!("windows-{a}.zip"));

    let mut installer_asset = None;
    let mut runtime_asset = None;
    if let Some(assets) = v.get("assets").and_then(|a| a.as_array()) {
        for a in assets {
            let Some(parsed) = parse_asset(a) else {
                continue;
            };
            let lower = parsed.name.to_ascii_lowercase();
            if installer_asset.is_none()
                && lower.starts_with("tempest_")
                && lower.ends_with("_x64-setup.exe")
            {
                installer_asset = Some(parsed.clone());
            }
            if runtime_asset.is_none() {
                if let Some(ref suffix) = arch_suffix {
                    if lower.starts_with("tempest") && lower.ends_with(suffix) {
                        runtime_asset = Some(parsed);
                    }
                }
            }
        }
    }

    let update_available = is_newer(&latest_version, current_version);
    Ok(UpdateCheckResult {
        current_version: current_version.to_string(),
        latest_version,
        update_available,
        release_url,
        release_notes,
        installer_asset,
        runtime_asset,
    })
}

fn updater_http_client() -> Result<&'static reqwest::Client, String> {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    if let Some(c) = CLIENT.get() {
        return Ok(c);
    }
    let built = reqwest::Client::builder()
        .timeout(Duration::from_secs(300))
        .build()
        .map_err(|e| format!("Failed to build HTTP client: {e}"))?;
    Ok(CLIENT.get_or_init(|| built))
}

/// Checks GitHub Releases (`LATEST_RELEASE_API`) for a newer Tempest release.
pub async fn check_for_updates(
    current_version: &str,
    arch_hint: Option<&str>,
) -> Result<UpdateCheckResult, String> {
    let client = updater_http_client()?;
    let ua = format!("tempest-desktop/{current_version}");
    let resp = client
        .get(LATEST_RELEASE_API)
        .header(reqwest::header::USER_AGENT, ua)
        .header(reqwest::header::ACCEPT, "application/vnd.github+json")
        .send()
        .await
        .map_err(|e| format!("Could not reach GitHub Releases: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!(
            "GitHub Releases returned HTTP {}",
            resp.status().as_u16()
        ));
    }
    let body = resp
        .text()
        .await
        .map_err(|e| format!("Failed reading GitHub Releases response: {e}"))?;
    parse_release_json(&body, current_version, arch_hint)
}

fn sanitize_version_for_filename(version: &str) -> String {
    let trimmed = version.trim();
    let stripped = trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed);
    let clean: String = stripped
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '.' || *c == '-')
        .collect();
    if clean.is_empty() {
        "latest".to_string()
    } else {
        clean
    }
}

/// Downloads the NSIS installer to `target_dir/Tempest_update_<ver>_x64-setup.exe`,
/// verifies `sha256` if provided (fail-closed + deletes temp file on mismatch),
/// and launches the installer detached.
pub async fn download_and_launch_installer(
    asset: &UpdateAsset,
    version: &str,
    target_dir: &Path,
) -> Result<PathBuf, String> {
    std::fs::create_dir_all(target_dir)
        .map_err(|e| format!("Failed creating update directory: {e}"))?;
    let ver = sanitize_version_for_filename(version);
    let dest = target_dir.join(format!("Tempest_update_{ver}_x64-setup.exe"));

    let client = updater_http_client()?;
    let mut resp = client
        .get(&asset.url)
        .header(
            reqwest::header::USER_AGENT,
            format!("tempest-desktop/{ver}"),
        )
        .send()
        .await
        .map_err(|e| format!("Failed downloading installer: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!(
            "Installer download failed with HTTP {}",
            resp.status().as_u16()
        ));
    }

    let mut file = std::fs::File::create(&dest)
        .map_err(|e| format!("Failed creating {}: {e}", dest.display()))?;
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| format!("Installer download interrupted: {e}"))?
    {
        if let Err(e) = file.write_all(&chunk) {
            let _ = std::fs::remove_file(&dest);
            return Err(format!("Failed writing installer: {e}"));
        }
    }
    drop(file);

    if let Some(expected) = asset
        .sha256
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let actual = sha256_file_hex(&dest)?;
        if !actual.eq_ignore_ascii_case(expected) {
            let _ = std::fs::remove_file(&dest);
            return Err(format!(
                "Installer SHA-256 mismatch (expected {expected}, got {actual}); deleted temp file."
            ));
        }
    }

    std::process::Command::new(&dest)
        .spawn()
        .map_err(|e| format!("Failed launching installer {}: {e}", dest.display()))?;
    Ok(dest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_comparison_handles_prefixes_multidigit_and_invalid() {
        assert_eq!(parse_semver("0.2.1"), Some((0, 2, 1)));
        assert_eq!(parse_semver("v0.2.10"), Some((0, 2, 10)));
        assert_eq!(parse_semver("V1.0.0"), Some((1, 0, 0)));
        assert_eq!(parse_semver("invalid"), None);
        assert_eq!(parse_semver("0.2"), None);
        assert_eq!(parse_semver("0.2.1.4"), None);
        assert_eq!(parse_semver("0.2.1-rc1"), None);

        assert!(is_newer("0.2.1", "0.2.0"));
        assert!(is_newer("v0.2.10", "0.2.2"));
        assert!(is_newer("1.0.0", "0.9.9"));
        assert!(!is_newer("v0.2.1", "0.2.1"));
        assert!(!is_newer("0.2.0", "0.2.1"));
        assert!(!is_newer("not-a-ver", "0.2.1"));
        assert!(!is_newer("0.2.2", "not-a-ver"));
    }

    #[test]
    fn parse_release_json_selects_installer_digest_and_runtime_zip() {
        let json = r#"{
            "tag_name": "v0.2.1",
            "html_url": "https://github.com/rimuwu1/tempest/releases/tag/v0.2.1",
            "body": "Bug fixes and Muse-Glimmer RDNA4 speedups.",
            "assets": [
                {
                    "name": "Tempest_0.2.1_x64-setup.exe",
                    "browser_download_url": "https://example.invalid/Tempest_0.2.1_x64-setup.exe",
                    "size": 5460000,
                    "digest": "sha256:ABCDEF1234567890"
                },
                {
                    "name": "tempest-v0.2.1-windows-rdna4.zip",
                    "browser_download_url": "https://example.invalid/tempest-v0.2.1-windows-rdna4.zip",
                    "size": 90000000,
                    "digest": "sha256:11223344"
                },
                {
                    "name": "tempest-v0.2.1-windows-rdna3.zip",
                    "browser_download_url": "https://example.invalid/tempest-v0.2.1-windows-rdna3.zip",
                    "size": 88000000
                }
            ]
        }"#;
        let res = parse_release_json(json, "0.2.0", Some("rdna4")).unwrap();
        assert_eq!(res.current_version, "0.2.0");
        assert_eq!(res.latest_version, "v0.2.1");
        assert!(res.update_available);
        assert_eq!(
            res.release_url,
            "https://github.com/rimuwu1/tempest/releases/tag/v0.2.1"
        );
        let inst = res.installer_asset.expect("installer asset");
        assert_eq!(inst.name, "Tempest_0.2.1_x64-setup.exe");
        assert_eq!(inst.size, 5460000);
        assert_eq!(inst.sha256.as_deref(), Some("abcdef1234567890"));
        let rt = res.runtime_asset.expect("runtime asset");
        assert_eq!(rt.name, "tempest-v0.2.1-windows-rdna4.zip");
        assert_eq!(rt.sha256.as_deref(), Some("11223344"));

        let same = parse_release_json(json, "0.2.1", Some("rdna3")).unwrap();
        assert!(!same.update_available);
        assert_eq!(
            same.runtime_asset.unwrap().name,
            "tempest-v0.2.1-windows-rdna3.zip"
        );
    }

    #[test]
    fn parse_release_json_handles_missing_installer_gracefully() {
        let json = r#"{
            "tag_name": "v0.2.2",
            "html_url": "https://github.com/rimuwu1/tempest/releases/tag/v0.2.2",
            "body": "Source only",
            "assets": []
        }"#;
        let res = parse_release_json(json, "0.2.1", None).unwrap();
        assert!(res.update_available);
        assert!(res.installer_asset.is_none());
        assert!(res.runtime_asset.is_none());
    }
}
