//! Zero-prereq Windows embeddable Python bootstrap (`<TEMPEST_HOME>\tools\python\`).
//!
//! Installs Python 3.12 embeddable, enables `import site` in `python312._pth`,
//! bootstraps pip via `get-pip.py` (only when absent), and installs
//! `runtime\requirements.txt` into the isolated interpreter. Never touches
//! the system Python or global `PATH`.

use crate::core::catalog::{download_with_resume, sha256_file_hex};
use crate::core::home::TempestHome;
use crate::core::runtime::extract_zip_strip_root;
use crate::core::win_proc;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const DEFAULT_PYTHON_SOURCE: &str =
    "https://www.python.org/ftp/python/3.12.8/python-3.12.8-embed-amd64.zip";
pub const GET_PIP_URL: &str = "https://bootstrap.pypa.io/get-pip.py";

/// Fallback requirements (repo root `requirements.txt`) used when the installed
/// runtime pack does not ship `runtime\requirements.txt`.
pub const BUNDLED_PY_REQUIREMENTS: &str = include_str!("../../../../requirements.txt");

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PythonManifest {
    pub version: String,
    pub source: String,
    pub sha256: Option<String>,
    pub requirements_file: String,
    pub requirements_installed: bool,
    pub installed_at: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PythonStatus {
    pub python_installed: bool,
    pub python_exe: Option<String>,
    pub python_version: Option<String>,
    pub requirements_installed: bool,
}

/// Locates `python.exe` inside the isolated tools dir.
pub fn find_python_exe(python_dir: &Path) -> Option<PathBuf> {
    let p = python_dir.join("python.exe");
    if p.is_file() {
        Some(p)
    } else {
        None
    }
}

/// Locates the embeddable `python*._pth` file (e.g. `python312._pth`).
pub fn find_pth_file(python_dir: &Path) -> Option<PathBuf> {
    let entries = std::fs::read_dir(python_dir).ok()?;
    for e in entries.flatten() {
        let p = e.path();
        let name = p.file_name()?.to_string_lossy().to_string();
        let lower = name.to_ascii_lowercase();
        // Note: `python312._pth`'s Path extension is `_pth`, so match the suffix.
        if lower.ends_with("._pth") && lower.starts_with("python") {
            return Some(p);
        }
    }
    None
}

/// Pure helper: enables `import site` and adds `..\..\runtime` in an embeddable
/// `._pth` file so `python.exe -m serve.server` finds `<TEMPEST_HOME>\runtime\serve\`
/// while keeping strict `._pth` isolation from poisoned host `PYTHONPATH`/`PYTHONHOME`.
/// Returns `true` when the file changed.
pub fn enable_import_site(pth_path: &Path) -> Result<bool, String> {
    const RUNTIME_REL: &str = "..\\..\\runtime";
    let raw = std::fs::read_to_string(pth_path)
        .map_err(|e| format!("Failed to read {}: {e}", pth_path.display()))?;
    let mut changed = false;
    let mut has_site = false;
    let mut has_runtime = false;
    let mut lines: Vec<String> = raw
        .lines()
        .map(|line| {
            let trimmed = line.trim();
            if trimmed == "#import site" {
                changed = true;
                has_site = true;
                "import site".to_string()
            } else {
                if trimmed == "import site" {
                    has_site = true;
                }
                if trimmed.eq_ignore_ascii_case(RUNTIME_REL)
                    || trimmed.eq_ignore_ascii_case("../../runtime")
                {
                    has_runtime = true;
                }
                line.to_string()
            }
        })
        .collect();
    if !has_runtime {
        // Insert before `import site` when present so `runtime\` is on `sys.path` before site hooks.
        let insert_at = lines
            .iter()
            .position(|l| l.trim() == "import site")
            .unwrap_or(lines.len());
        lines.insert(insert_at, RUNTIME_REL.to_string());
        changed = true;
    }
    if !has_site {
        lines.push("import site".to_string());
        changed = true;
    }
    if changed {
        let mut text = lines.join("\n");
        text.push('\n');
        std::fs::write(pth_path, text)
            .map_err(|e| format!("Failed to write {}: {e}", pth_path.display()))?;
    }
    Ok(changed)
}

/// Pure helper: parses `Python X.Y.Z[...]' from `python.exe -V` stdout.
pub fn parse_python_version(stdout: &str) -> Option<String> {
    let line = stdout.lines().next()?.trim();
    let rest = line.strip_prefix("Python ")?.trim();
    let mut parts = rest.split('.');
    let major = parts.next()?.trim();
    let minor = parts.next()?.trim();
    if major.is_empty() || minor.is_empty() {
        return None;
    }
    Some(format!("{major}.{minor}"))
}

/// Drops inherited interpreter search paths so the embeddable Python
/// (whose `._pth` file defines `sys.path`) is never redirected by a
/// poisoned `PYTHONPATH`/`PYTHONHOME` from the parent environment.
fn apply_isolated_python_env(cmd: &mut std::process::Command) -> &mut std::process::Command {
    cmd.env_remove("PYTHONPATH");
    cmd.env_remove("PYTHONHOME");
    cmd
}

fn query_python_version(python_exe: &Path) -> Option<String> {
    let out = apply_isolated_python_env(&mut win_proc::hidden_cmd(
        python_exe.to_string_lossy().as_ref(),
    ))
    .arg("-V")
    .output()
    .ok()?;
    parse_python_version(&String::from_utf8_lossy(&out.stdout))
}

pub fn inspect_python(home: &TempestHome) -> PythonStatus {
    let py_dir = home.python_dir();
    let Some(exe) = find_python_exe(&py_dir) else {
        return PythonStatus {
            python_installed: false,
            python_exe: None,
            python_version: None,
            requirements_installed: false,
        };
    };
    let manifest: Option<PythonManifest> = std::fs::read_to_string(home.python_manifest_file())
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok());
    let version = manifest
        .map(|m| m.version)
        .filter(|v| !v.is_empty())
        .or_else(|| query_python_version(&exe));
    let requirements_installed = home.python_requirements_marker().is_file();
    PythonStatus {
        python_installed: true,
        python_exe: Some(exe.to_string_lossy().to_string()),
        python_version: version,
        requirements_installed,
    }
}

fn now_unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn run_python(python_exe: &Path, args: &[&str], cwd: &Path) -> Result<(), String> {
    // `Command::args` (not a shell) keeps paths containing spaces intact.
    let out = apply_isolated_python_env(&mut win_proc::hidden_cmd(
        python_exe.to_string_lossy().as_ref(),
    ))
    .args(args)
    .current_dir(cwd)
    .output()
    .map_err(|e| format!("Failed to spawn {}: {e}", python_exe.display()))?;
    if out.status.success() {
        return Ok(());
    }
    let tail: String = String::from_utf8_lossy(&out.stderr)
        .lines()
        .rev()
        .take(5)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect::<Vec<_>>()
        .join(" | ");
    Err(format!(
        "{} exited with {}: {tail}",
        python_exe.display(),
        out.status
    ))
}

fn resolve_requirements_file(home: &TempestHome) -> Result<PathBuf, String> {
    let runtime_req = home.runtime_dir().join("requirements.txt");
    if runtime_req.is_file() {
        return Ok(runtime_req);
    }
    home.ensure_layout()?;
    let fallback = home.cache_dir().join("tempest-requirements.txt");
    std::fs::write(&fallback, BUNDLED_PY_REQUIREMENTS)
        .map_err(|e| format!("Failed to write {}: {e}", fallback.display()))?;
    Ok(fallback)
}

/// Installs the isolated embeddable Python + pip + requirements into
/// `<TEMPEST_HOME>\tools\python\`. `source` may be a zip path/URL
/// (defaults to the pinned Python 3.12.8 embeddable zip).
pub async fn install_python(
    home: &TempestHome,
    source: Option<&str>,
    expected_sha256: Option<&str>,
) -> Result<PythonStatus, String> {
    home.ensure_layout()?;
    let src = source.map(str::trim).filter(|s| !s.is_empty());
    let src = src.unwrap_or(DEFAULT_PYTHON_SOURCE);
    let is_url = src.starts_with("http://") || src.starts_with("https://");

    let (zip_path, actual_sha) = if is_url {
        let dl_dest = home.cache_dir().join("python-embed.zip");
        let dl = download_with_resume(src, &dl_dest, expected_sha256).await?;
        (PathBuf::from(dl.dest), dl.sha256)
    } else {
        let p = PathBuf::from(src);
        if !p.is_file() {
            return Err(format!("Python zip source not found: {}", p.display()));
        }
        let actual = sha256_file_hex(&p)?;
        if let Some(exp) = expected_sha256.map(str::trim).filter(|s| !s.is_empty()) {
            if !actual.eq_ignore_ascii_case(exp) {
                return Err(format!(
                    "Python zip SHA256 mismatch: expected {exp}, got {actual}"
                ));
            }
        }
        (p, actual)
    };

    let py_dir = home.python_dir();
    let staging = home.cache_dir().join("python-staging");
    let _ = std::fs::remove_dir_all(&staging);
    if let Err(e) = extract_zip_strip_root(&zip_path, &staging) {
        let _ = std::fs::remove_dir_all(&staging);
        return Err(e);
    }
    if py_dir.exists() {
        let _ = std::fs::remove_dir_all(&py_dir);
    }
    std::fs::rename(&staging, &py_dir).or_else(|_| {
        crate::core::runtime::copy_dir_recursive(&staging, &py_dir)?;
        let _ = std::fs::remove_dir_all(&staging);
        Ok::<(), String>(())
    })?;

    let exe = find_python_exe(&py_dir).ok_or_else(|| {
        format!(
            "Extracted Python under {} does not contain python.exe",
            py_dir.display()
        )
    })?;

    if let Some(pth) = find_pth_file(&py_dir) {
        enable_import_site(&pth)?;
    }

    // Bootstrap pip only when absent.
    let pip_present = py_dir
        .join("Lib")
        .join("site-packages")
        .join("pip")
        .is_dir();
    if !pip_present {
        let get_pip = py_dir.join("get-pip.py");
        download_with_resume(GET_PIP_URL, &get_pip, None).await?;
        run_python(
            &exe,
            &[
                get_pip.to_string_lossy().as_ref(),
                "--no-warn-script-location",
                "--disable-pip-version-check",
            ],
            &py_dir,
        )?;
    }

    let req_path = resolve_requirements_file(home)?;
    let req_str = req_path.to_string_lossy().to_string();
    run_python(
        &exe,
        &[
            "-m",
            "pip",
            "install",
            "--no-warn-script-location",
            "--disable-pip-version-check",
            "-r",
            req_str.as_str(),
        ],
        &py_dir,
    )?;
    std::fs::write(
        home.python_requirements_marker(),
        format!("requirements={req_str}\ninstalled_at={}\n", now_unix_secs()),
    )
    .map_err(|e| format!("Failed to write requirements marker: {e}"))?;

    let version = query_python_version(&exe).unwrap_or_else(|| "unknown".into());
    let manifest = PythonManifest {
        version,
        source: src.to_string(),
        sha256: Some(actual_sha),
        requirements_file: req_str,
        requirements_installed: true,
        installed_at: now_unix_secs(),
    };
    let text = serde_json::to_string_pretty(&manifest)
        .map_err(|e| format!("Failed to serialize python manifest: {e}"))?;
    std::fs::write(home.python_manifest_file(), text)
        .map_err(|e| format!("Failed to write python manifest: {e}"))?;
    Ok(inspect_python(home))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enable_import_site_uncomments_and_is_idempotent() {
        let tmp = std::env::temp_dir().join(format!("tempest_pth_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let pth = tmp.join("python312._pth");
        std::fs::write(&pth, "python312.zip\n.\n#import site\n").unwrap();

        assert!(enable_import_site(&pth).unwrap());
        let text = std::fs::read_to_string(&pth).unwrap();
        assert!(text.contains("..\\..\\runtime\nimport site\n"));
        assert!(!text.contains("#import site"));

        // Second run: already enabled -> no change.
        assert!(!enable_import_site(&pth).unwrap());
        assert_eq!(std::fs::read_to_string(&pth).unwrap(), text);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn enable_import_site_appends_when_missing() {
        let tmp = std::env::temp_dir().join(format!("tempest_pth_app_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let pth = tmp.join("python312._pth");
        std::fs::write(&pth, "python312.zip\n.\n").unwrap();
        assert!(enable_import_site(&pth).unwrap());
        assert!(std::fs::read_to_string(&pth)
            .unwrap()
            .contains("import site"));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(windows)]
    #[test]
    fn isolated_python_env_drops_poisoned_pythonpath_and_home() {
        // Seed a poisoned environment on the command, then prove the
        // helper strips both variables before the child sees them.
        // `cmd /c set NAME` prints nothing when the variable is unset.
        for (name, poison) in [
            ("PYTHONPATH", r"C:\dev\poison"),
            ("PYTHONHOME", r"C:\dev\poison-home"),
        ] {
            let mut cmd = std::process::Command::new("cmd");
            cmd.env(name, poison);
            apply_isolated_python_env(&mut cmd);
            let out = cmd.args(["/c", "set", name]).output().unwrap();
            assert!(
                String::from_utf8_lossy(&out.stdout).trim().is_empty(),
                "poisoned {name} leaked"
            );
        }
    }

    #[test]
    fn find_pth_and_exe_and_version_parsing() {
        let tmp = std::env::temp_dir().join(format!("tempest_pyenv_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        assert!(find_pth_file(&tmp).is_none());
        assert!(find_python_exe(&tmp).is_none());
        std::fs::write(tmp.join("python312._pth"), "python312.zip\n").unwrap();
        std::fs::write(tmp.join("python.exe"), b"MZ").unwrap();
        assert!(find_pth_file(&tmp).unwrap().ends_with("python312._pth"));
        assert!(find_python_exe(&tmp).is_some());

        assert_eq!(parse_python_version("Python 3.12.8"), Some("3.12".into()));
        assert_eq!(parse_python_version("Python 3.11.9\n"), Some("3.11".into()));
        assert_eq!(parse_python_version("garbage"), None);
        assert_eq!(parse_python_version(""), None);

        let home = TempestHome::from_override(Some(&tmp));
        let st = inspect_python(&home);
        // python.exe exists in tools/python? No: tmp IS the home root, python dir is tmp/tools/python.
        assert!(!st.python_installed);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
