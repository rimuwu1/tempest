use serde::Serialize;

pub const DEFAULT_PASEO_PORT: u16 = 6767;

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

pub fn build_start_spec(binary: &str, port: u16) -> (String, Vec<String>, Vec<(String, String)>) {
    let env = vec![("PASEO_WEB_UI_ENABLED".to_string(), "true".to_string())];
    #[cfg(windows)]
    if !binary.to_ascii_lowercase().ends_with(".exe") {
        return (
            "cmd".into(),
            vec![
                "/C".into(),
                binary.into(),
                "daemon".into(),
                "run".into(),
                "--listen".into(),
                format!("127.0.0.1:{port}"),
            ],
            env,
        );
    }
    (
        binary.into(),
        vec![
            "daemon".into(),
            "run".into(),
            "--listen".into(),
            format!("127.0.0.1:{port}"),
        ],
        env,
    )
}

pub fn start_paseo() -> Result<PaseoStatus, String> {
    let port = resolve_port();
    if is_port_open(port) {
        return Ok(build_status(detect_paseo_binary(&["paseo"]), true, port));
    }
    let binary = detect_paseo_binary(&["paseo"])
        .ok_or_else(|| "Install Paseo first: npm install -g @getpaseo/cli".to_string())?;
    let (prog, args, env) = build_start_spec(&binary, port);
    let log_dir = crate::settings::tempest_log_dir();
    let _ = std::fs::create_dir_all(&log_dir);
    let err_path = log_dir.join("paseo.err");
    let err_file = std::fs::File::create(&err_path)
        .map(std::process::Stdio::from)
        .unwrap_or_else(|_| std::process::Stdio::null());
    let mut cmd = crate::win_proc::hidden_cmd(&prog);
    cmd.args(&args);
    for (k, v) in &env {
        cmd.env(k, v);
    }
    cmd.stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(err_file);
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to start Paseo: {e}"))?;
    for _ in 0..32 {
        if is_port_open(port) {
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
    if out.status.success() {
        Ok("Paseo stopped".into())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).trim().to_string())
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
    fn build_start_spec_sets_web_ui_env_and_listen_arg() {
        let (prog, args, env) = build_start_spec("paseo", DEFAULT_PASEO_PORT);
        assert_eq!(
            env,
            vec![("PASEO_WEB_UI_ENABLED".to_string(), "true".to_string())]
        );
        assert!(args.contains(&"daemon".to_string()) && args.contains(&"run".to_string()));
        assert!(args.windows(2).any(|w| w == ["--listen", "127.0.0.1:6767"]));
        #[cfg(windows)]
        assert!(prog == "cmd" || prog.ends_with(".exe"));
        #[cfg(not(windows))]
        assert_eq!(prog, "paseo");
    }
}
