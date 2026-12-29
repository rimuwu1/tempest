use serde::Serialize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

pub const DEFAULT_PASEO_PORT: u16 = 6767;

static PASEO_OWNED: AtomicBool = AtomicBool::new(false);
static PASEO_CHILD: Mutex<Option<std::process::Child>> = Mutex::new(None);

pub fn is_owned() -> bool {
    PASEO_OWNED.load(Ordering::SeqCst)
}

/// Merge Windows User, Machine, and current process PATH entries, preserving
/// order (User first so newly installed user CLIs win) and deduplicating.
pub fn merge_path_entries(user_path: &str, machine_path: &str, current_path: &str) -> String {
    let sep = if cfg!(windows) { ';' } else { ':' };
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for raw in [user_path, machine_path, current_path] {
        for part in raw.split(sep) {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                continue;
            }
            let key = trimmed.trim_end_matches(['\\', '/']).to_ascii_lowercase();
            if seen.insert(key) {
                out.push(trimmed.to_string());
            }
        }
    }
    out.join(&sep.to_string())
}

fn refreshed_launch_path() -> String {
    let current = std::env::var("PATH").unwrap_or_default();
    #[cfg(not(windows))]
    {
        current
    }
    #[cfg(windows)]
    {
        let script = "[Environment]::GetEnvironmentVariable('Path','User'); [Environment]::GetEnvironmentVariable('Path','Machine')";
        match crate::win_proc::hidden_cmd("powershell")
            .args(["-NoProfile", "-Command", script])
            .output()
        {
            Ok(out) if out.status.success() => {
                let text = String::from_utf8_lossy(&out.stdout);
                let mut lines = text.lines();
                let user = lines.next().unwrap_or("");
                let machine = lines.next().unwrap_or("");
                merge_path_entries(user, machine, &current)
            }
            Ok(out) => {
                let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
                eprintln!("Tempest Paseo: failed to refresh registry PATH: {err}");
                current
            }
            Err(e) => {
                eprintln!("Tempest Paseo: failed to run PowerShell for PATH refresh: {e}");
                current
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct PaseoStatus {
    pub installed: bool,
    pub binary: Option<String>,
    pub running: bool,
    pub port: u16,
    pub web_url: String,
    pub note: String,
}

pub fn detect_paseo_binary(candidates: &[&str]) -> Option<String> {
    for c in candidates {
        if std::path::Path::new(c).is_file() {
            return Some((*c).to_string());
        }
        if let Ok(path) = std::env::var("PATH") {
            for dir in std::env::split_paths(&path) {
                if dir.join(c).is_file() || dir.join(format!("{c}.exe")).is_file() {
                    return Some((*c).to_string());
                }
            }
        }
    }
    None
}

pub fn build_status(binary: Option<String>, running: bool, port: u16) -> PaseoStatus {
    let installed = binary.is_some();
    PaseoStatus {
        installed,
        binary,
        running,
        port,
        web_url: format!("http://127.0.0.1:{port}"),
        note: if running {
            "Paseo is running".into()
        } else if installed {
            "Paseo installed, not running".into()
        } else {
            "Paseo not found in PATH".into()
        },
    }
}

pub fn resolve_port() -> u16 {
    std::env::var("PASEO_PORT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_PASEO_PORT)
}

pub fn build_config_commands(binary: &str, port: u16) -> Vec<(String, Vec<String>)> {
    let sets = [
        ("daemon.listen", format!("127.0.0.1:{port}")),
        ("features.webUi.enabled", "true".to_string()),
    ];
    sets.into_iter()
        .map(|(k, v)| {
            #[cfg(windows)]
            if !binary.to_ascii_lowercase().ends_with(".exe") {
                return (
                    "cmd".into(),
                    vec![
                        "/C".into(),
                        binary.into(),
                        "daemon".into(),
                        "config".into(),
                        "set".into(),
                        k.into(),
                        v,
                    ],
                );
            }
            (
                binary.into(),
                vec!["daemon".into(), "config".into(), "set".into(), k.into(), v],
            )
        })
        .collect()
}

pub fn build_start_spec(binary: &str, _port: u16) -> (String, Vec<String>, Vec<(String, String)>) {
    let env = vec![("PASEO_WEB_UI_ENABLED".to_string(), "true".to_string())];
    #[cfg(windows)]
    if !binary.to_ascii_lowercase().ends_with(".exe") {
        return (
            "cmd".into(),
            vec!["/C".into(), binary.into(), "daemon".into(), "run".into()],
            env,
        );
    }
    (binary.into(), vec!["daemon".into(), "run".into()], env)
}

pub fn start_paseo() -> Result<PaseoStatus, String> {
    let port = resolve_port();
    if is_port_open(port) {
        // Externally running daemon: do NOT claim ownership so Quit won't kill it.
        return Ok(build_status(detect_paseo_binary(&["paseo"]), true, port));
    }
    let launch_path = refreshed_launch_path();
    let binary = detect_paseo_binary(&["paseo"])
        .ok_or_else(|| "Install Paseo first: npm install -g @getpaseo/cli".to_string())?;
    for (cfg_prog, cfg_args) in build_config_commands(&binary, port) {
        let mut cfg_cmd = crate::win_proc::hidden_cmd(&cfg_prog);
        cfg_cmd.args(&cfg_args).env("PATH", &launch_path);
        let out = cfg_cmd
            .output()
            .map_err(|e| format!("Failed to configure Paseo: {e}"))?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
            return Err(format!("Paseo config failed: {err}"));
        }
    }
    let (prog, args, env) = build_start_spec(&binary, port);
    let log_dir = crate::settings::tempest_log_dir();
    let _ = std::fs::create_dir_all(&log_dir);
    let err_path = log_dir.join("paseo.err");
    let err_file = std::fs::File::create(&err_path)
        .map(std::process::Stdio::from)
        .unwrap_or_else(|_| std::process::Stdio::null());
    let mut cmd = crate::win_proc::hidden_cmd(&prog);
    cmd.args(&args).env("PATH", &launch_path);
    for (k, v) in &env {
        cmd.env(k, v);
    }
    cmd.stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(err_file);
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to start Paseo: {e}"))?;
    #[cfg(windows)]
    if let Err(e) = crate::win_proc::attach_std_child_to_kill_job(&child) {
        let _ = child.kill();
        let _ = child.wait();
        return Err(format!(
            "Failed to attach Paseo process to Tempest job object: {e}"
        ));
    }
    for _ in 0..32 {
        if is_port_open(port) {
            PASEO_OWNED.store(true, Ordering::SeqCst);
            if let Ok(mut g) = PASEO_CHILD.lock() {
                *g = Some(child);
            }
            return Ok(build_status(Some(binary), true, port));
        }
        if let Ok(Some(status)) = child.try_wait() {
            let err = std::fs::read_to_string(&err_path).unwrap_or_default();
            let detail = err.lines().last().unwrap_or("").trim();
            return Err(if detail.is_empty() {
                format!("Paseo exited early ({status})")
            } else {
                format!("Paseo failed ({status}): {detail}")
            });
        }
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
    let _ = child.kill();
    let _ = child.wait();
    Err(format!(
        "Paseo did not bind 127.0.0.1:{port} within 8s (see {})",
        err_path.display()
    ))
}

fn is_port_open(port: u16) -> bool {
    std::net::TcpStream::connect_timeout(
        &format!("127.0.0.1:{port}").parse().unwrap(),
        std::time::Duration::from_millis(200),
    )
    .is_ok()
}

pub fn stop_paseo() -> Result<String, String> {
    let was_owned = PASEO_OWNED.swap(false, Ordering::SeqCst);
    #[cfg(windows)]
    let mut cmd = crate::win_proc::hidden_cmd("cmd");
    #[cfg(not(windows))]
    let mut cmd = crate::win_proc::hidden_cmd("paseo");
    #[cfg(windows)]
    cmd.args(["/C", "paseo", "daemon", "stop"]);
    #[cfg(not(windows))]
    cmd.args(["daemon", "stop"]);
    let out = cmd
        .output()
        .map_err(|e| format!("Failed to stop Paseo: {e}"))?;
    if let Ok(mut g) = PASEO_CHILD.lock() {
        if let Some(mut child) = g.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
    if out.status.success() {
        Ok("Paseo stopped".into())
    } else if was_owned {
        Ok("Paseo process terminated".into())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).trim().to_string())
    }
}

/// Stops Paseo on app quit only when this Tempest instance started it.
pub fn stop_if_owned() {
    if is_owned() {
        if let Err(e) = stop_paseo() {
            eprintln!("Tempest Paseo: stop_if_owned failed: {e}");
        }
    }
}

pub fn probe_status() -> PaseoStatus {
    let port = resolve_port();
    let binary = detect_paseo_binary(&["paseo"]);
    let running = std::net::TcpStream::connect_timeout(
        &format!("127.0.0.1:{port}").parse().unwrap(),
        std::time::Duration::from_millis(200),
    )
    .is_ok();
    build_status(binary, running, port)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn detect_returns_none_for_missing() {
        assert_eq!(
            detect_paseo_binary(&["tempest-nonexistent-binary-xyz"]),
            None
        );
    }
    #[test]
    fn build_status_sets_url_and_installed() {
        let s = build_status(Some("paseo".into()), true, DEFAULT_PASEO_PORT);
        assert!(s.installed && s.running && s.web_url == "http://127.0.0.1:6767");
        let s = build_status(None, false, DEFAULT_PASEO_PORT);
        assert!(!s.installed && !s.running);
    }
    #[test]
    fn default_port_is_6767() {
        assert_eq!(DEFAULT_PASEO_PORT, 6767);
    }
    #[test]
    fn merge_path_entries_puts_user_first_and_dedupes() {
        #[cfg(windows)]
        {
            let merged = merge_path_entries(
                r"C:\Tools\agy\bin;C:\Windows\System32\",
                r"C:\Windows\System32;C:\Program Files\nodejs",
                r"C:\Windows\System32;C:\Custom\bin",
            );
            assert_eq!(
                merged,
                r"C:\Tools\agy\bin;C:\Windows\System32\;C:\Program Files\nodejs;C:\Custom\bin"
            );
        }
        #[cfg(not(windows))]
        {
            let merged = merge_path_entries("/home/u/.local/bin:/usr/bin", "/usr/bin", "/opt/bin");
            assert_eq!(merged, "/home/u/.local/bin:/usr/bin:/opt/bin");
        }
    }
    #[test]
    fn build_start_spec_uses_daemon_run_without_removed_listen_flag() {
        let (prog, args, env) = build_start_spec("paseo", DEFAULT_PASEO_PORT);
        assert_eq!(
            env,
            vec![("PASEO_WEB_UI_ENABLED".to_string(), "true".to_string())]
        );
        assert!(args.contains(&"daemon".to_string()) && args.contains(&"run".to_string()));
        assert!(!args.iter().any(|a| a == "--listen"));
        let cfgs = build_config_commands("paseo", DEFAULT_PASEO_PORT);
        assert_eq!(cfgs.len(), 2);
        assert!(cfgs[0]
            .1
            .windows(2)
            .any(|w| w == ["daemon.listen", "127.0.0.1:6767"]));
        assert!(cfgs[1]
            .1
            .windows(2)
            .any(|w| w == ["features.webUi.enabled", "true"]));
        #[cfg(windows)]
        assert!(prog == "cmd" || prog.ends_with(".exe"));
        #[cfg(not(windows))]
        assert_eq!(prog, "paseo");
    }
}
