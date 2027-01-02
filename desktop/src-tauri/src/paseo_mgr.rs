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

pub fn resolve_port_for(home: &crate::core::home::TempestHome, env_override: Option<&str>) -> u16 {
    if let Some(port) = env_override
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .and_then(|v| v.parse::<u16>().ok())
        .filter(|p| *p >= 1)
    {
        return port;
    }
    crate::core::paseo::resolve_paseo_port(home, None)
}

pub fn resolve_port() -> u16 {
    let env_val = std::env::var("PASEO_PORT").ok();
    resolve_port_for(&tempest_home(), env_val.as_deref())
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

/// The home used for isolated `tools/paseo` / `tools/node` resolution.
fn tempest_home() -> crate::core::home::TempestHome {
    crate::core::home::TempestHome::from_env_or_default()
}

/// Isolated-first binary resolution: `<TEMPEST_HOME>\tools\paseo` before
/// any `paseo` on `PATH` (delegates to `core::paseo::locate_paseo_binary`).
/// Returns the absolute binary path when found.
pub fn locate_paseo_binary(home: &crate::core::home::TempestHome) -> Option<std::path::PathBuf> {
    crate::core::paseo::locate_paseo_binary(home).0
}

/// Child `PATH` for a resolved binary: prepends `<TEMPEST_HOME>\tools\node`
/// only when `binary` is an isolated `tools/paseo` binary (delegates to
/// `core::paseo::build_paseo_child_path`).
pub fn child_path_for(
    home: &crate::core::home::TempestHome,
    binary: &std::path::Path,
    base_path: &str,
) -> String {
    crate::core::paseo::build_paseo_child_path(home, binary, base_path)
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
    let home = tempest_home();
    // Isolated <TEMPEST_HOME>\tools\paseo first, then PATH (never PATH-only).
    let (located_path, _isolated) = crate::core::paseo::locate_paseo_binary(&home);
    let binary = located_path
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned())
        .or_else(|| detect_paseo_binary(&["paseo"]));
    if is_port_open(port) {
        // Externally running daemon: do NOT claim ownership so Quit won't kill it.
        return Ok(build_status(binary, true, port));
    }
    let launch_path = refreshed_launch_path();
    let binary =
        binary.ok_or_else(|| "Install Paseo first: npm install -g @getpaseo/cli".to_string())?;
    // Isolated binaries need <TEMPEST_HOME>\tools\node first on PATH so
    // paseo.cmd (a Node shim) works with no Node/npm on the inherited PATH.
    let child_path = match &located_path {
        Some(p) => child_path_for(&home, p, &launch_path),
        None => launch_path.clone(),
    };
    for (cfg_prog, cfg_args) in build_config_commands(&binary, port) {
        let mut cfg_cmd = crate::win_proc::hidden_cmd(&cfg_prog);
        cfg_cmd.args(&cfg_args).env("PATH", &child_path);
        let out = cfg_cmd
            .output()
            .map_err(|e| format!("Failed to configure Paseo: {e}"))?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
            return Err(format!("Paseo config failed: {err}"));
        }
    }
    let (prog, args, env) = build_start_spec(&binary, port);
    let _ = std::fs::create_dir_all(home.logs_dir());
    let (_, err_path) = crate::core::paseo::paseo_log_paths(&home);
    let err_file = std::fs::File::create(&err_path)
        .map(std::process::Stdio::from)
        .unwrap_or_else(|_| std::process::Stdio::null());
    let mut cmd = crate::win_proc::hidden_cmd(&prog);
    cmd.args(&args).env("PATH", &child_path);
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
    // Resolve the same isolated-first binary as start/probe and prepend
    // <TEMPEST_HOME>\tools\node to the child PATH when isolated, instead
    // of hardcoding `cmd /C paseo daemon stop` with no PATH override.
    let home = tempest_home();
    let (located_path, _isolated) = crate::core::paseo::locate_paseo_binary(&home);
    let base_path = std::env::var("PATH").unwrap_or_default();
    let child_path = match &located_path {
        Some(p) => child_path_for(&home, p, &base_path),
        None => base_path.clone(),
    };
    let mut cmd = match &located_path {
        Some(p) if p.is_file() => {
            let p_str = p.to_string_lossy().into_owned();
            #[cfg(windows)]
            if !p_str.to_ascii_lowercase().ends_with(".exe") {
                let mut c = crate::win_proc::hidden_cmd("cmd");
                c.args(["/C", &p_str, "daemon", "stop"]);
                c
            } else {
                let mut c = crate::win_proc::hidden_cmd(&p_str);
                c.args(["daemon", "stop"]);
                c
            }
            #[cfg(not(windows))]
            {
                let mut c = crate::win_proc::hidden_cmd(&p_str);
                c.args(["daemon", "stop"]);
                c
            }
        }
        _ => {
            #[cfg(windows)]
            {
                let mut c = crate::win_proc::hidden_cmd("cmd");
                c.args(["/C", "paseo", "daemon", "stop"]);
                c
            }
            #[cfg(not(windows))]
            {
                let mut c = crate::win_proc::hidden_cmd("paseo");
                c.args(["daemon", "stop"]);
                c
            }
        }
    };
    cmd.env("PATH", &child_path);
    let out = cmd
        .output()
        .map_err(|e| format!("Failed to stop Paseo: {e}"))?;
    if let Ok(mut g) = PASEO_CHILD.lock() {
        if let Some(mut child) = g.take() {
            // On Windows, `child` is `cmd.exe /C paseo.cmd daemon run`, so
            // `child.kill()` alone orphans the child `node.exe` process tree.
            crate::core::paseo::kill_paseo_tree(child.id());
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
    // Isolated <TEMPEST_HOME>\tools\paseo first, then PATH-only detection.
    let binary = locate_paseo_binary(&tempest_home())
        .map(|p| p.to_string_lossy().into_owned())
        .or_else(|| detect_paseo_binary(&["paseo"]));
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
    fn resolve_port_for_uses_core_config_and_env_override() {
        let root = std::env::temp_dir().join(format!("tempest_paseo_port_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let home = crate::core::home::TempestHome::from_override(Some(&root));
        assert_eq!(resolve_port_for(&home, None), DEFAULT_PASEO_PORT);

        let mut cfg = crate::core::config::TempestConfig::default();
        cfg.paseo.port = 7878;
        crate::core::config::save_config(&home, &cfg).unwrap();

        assert_eq!(resolve_port_for(&home, None), 7878);
        assert_eq!(resolve_port_for(&home, Some("7979")), 7979);
        assert_eq!(resolve_port_for(&home, Some("0")), 7878);
        assert_eq!(resolve_port_for(&home, Some("bogus")), 7878);

        let _ = std::fs::remove_dir_all(&root);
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

    #[test]
    fn isolated_binary_resolution_prepends_portable_node_path() {
        // Fake isolated install: tools/node/node.exe + tools/paseo shims.
        let uniq = format!(
            "tempest_paseo_mgr_iso_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let root = std::env::temp_dir().join(uniq);
        let home = crate::core::home::TempestHome::from_override(Some(&root));
        let bin_dir = home.paseo_dir().join("node_modules").join(".bin");
        std::fs::create_dir_all(&bin_dir).unwrap();
        std::fs::create_dir_all(home.node_dir()).unwrap();
        let shim = bin_dir.join("paseo.cmd");
        std::fs::write(&shim, b"@echo off\r\n").unwrap();
        let node = home.node_dir().join("node.exe");
        std::fs::write(&node, b"MZ-fake").unwrap();

        // Isolated binary wins even though `paseo` is not on PATH.
        assert_eq!(locate_paseo_binary(&home).as_deref(), Some(shim.as_path()));
        assert_eq!(
            crate::core::paseo::locate_portable_node(&home).as_deref(),
            Some(node.as_path())
        );
        // Child PATH prepends tools/node only for isolated binaries.
        #[cfg(windows)]
        let base = r"C:\Windows\System32";
        #[cfg(not(windows))]
        let base = "/usr/bin";
        let sep = if cfg!(windows) { ';' } else { ':' };
        assert_eq!(
            child_path_for(&home, &shim, base),
            format!("{}{}{}", home.node_dir().display(), sep, base)
        );
        assert_eq!(
            child_path_for(&home, std::path::Path::new("paseo"), base),
            base
        );
        // Fallback shim directly under tools/paseo also resolves.
        let _ = std::fs::remove_file(&shim);
        let direct = home.paseo_dir().join("paseo.cmd");
        std::fs::write(&direct, b"@echo off\r\n").unwrap();
        assert_eq!(
            locate_paseo_binary(&home).as_deref(),
            Some(direct.as_path())
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    // Serializes env mutation (TEMPEST_HOME / PASEO_PORT / PATH) between
    // ignored live tests in this binary.
    static LIVE_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct LiveEnvGuard {
        saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
    }

    impl LiveEnvGuard {
        fn set(home: &std::path::Path, port: u16) -> Self {
            let mut saved = Vec::new();
            for key in ["TEMPEST_HOME", "PASEO_PORT", "PATH"] {
                saved.push((key, std::env::var_os(key)));
            }
            std::env::set_var("TEMPEST_HOME", home);
            std::env::set_var("PASEO_PORT", port.to_string());
            // Bare OS PATH: no Node/npm/paseo, so only the isolated
            // <TEMPEST_HOME>\tools\node prepend can make paseo.cmd work.
            #[cfg(windows)]
            std::env::set_var(
                "PATH",
                r"C:\Windows\System32;C:\Windows;C:\Windows\System32\WindowsPowerShell\v1.0",
            );
            #[cfg(not(windows))]
            std::env::set_var("PATH", "/usr/bin:/bin");
            Self { saved }
        }
    }

    impl Drop for LiveEnvGuard {
        fn drop(&mut self) {
            for (key, val) in &self.saved {
                match val {
                    Some(v) => std::env::set_var(key, v),
                    None => std::env::remove_var(key),
                }
            }
        }
    }

    fn free_port() -> u16 {
        std::net::TcpListener::bind(("127.0.0.1", 0))
            .unwrap()
            .local_addr()
            .unwrap()
            .port()
    }

    /// True when `GET /` on the port returns an HTTP 200 status line.
    fn http_200(port: u16) -> bool {
        let addr: std::net::SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
        let Ok(mut s) =
            std::net::TcpStream::connect_timeout(&addr, std::time::Duration::from_millis(500))
        else {
            return false;
        };
        let _ = s.set_read_timeout(Some(std::time::Duration::from_millis(1000)));
        let _ = s.set_write_timeout(Some(std::time::Duration::from_millis(500)));
        use std::io::{Read, Write};
        let _ = s.write_all(
            format!("GET / HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n")
                .as_bytes(),
        );
        let mut buf = [0u8; 256];
        matches!(s.read(&mut buf), Ok(n) if n > 0)
            && String::from_utf8_lossy(&buf[..]).starts_with("HTTP/")
            && String::from_utf8_lossy(&buf[..]).contains(" 200")
    }

    /// Live GUI-path check for `paseo_mgr` (Agents tab) using ONLY the
    /// isolated `<TEMPEST_HOME>\tools\paseo` + `<TEMPEST_HOME>\tools\node`
    /// install, with Node/npm/paseo absent from `PATH`.
    ///
    /// Usage: install Paseo into a disposable home first, e.g.
    /// `tempest-ctl --home <home> paseo install`, then:
    /// `TEMPEST_LIVE_PASEO_HOME=<home> cargo test --lib gui_paseo_mgr_live_isolated -- --ignored --nocapture`
    /// (`TEMPEST_HOME` is honoured when `TEMPEST_LIVE_PASEO_HOME` is unset.)
    /// Exercises probe_status() -> start_paseo() -> HTTP 200 on web_url ->
    /// stop_paseo() -> probe_status() (running: false). Never run against
    /// the real home.
    #[ignore]
    #[test]
    fn gui_paseo_mgr_live_isolated() {
        let _lock = LIVE_ENV_LOCK.lock().unwrap();
        let home_str = std::env::var("TEMPEST_LIVE_PASEO_HOME")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .or_else(|| std::env::var("TEMPEST_HOME").ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty()))
            .unwrap_or_else(|| panic!(
                "gui_paseo_mgr_live_isolated: set TEMPEST_LIVE_PASEO_HOME to a disposable home containing tools\\paseo and tools\\node (run `tempest-ctl --home <home> paseo install` first); TEMPEST_HOME is used as fallback"
            ));
        let home = std::path::PathBuf::from(&home_str);
        let home_obj = crate::core::home::TempestHome::from_override(Some(&home));
        assert!(locate_paseo_binary(&home_obj).is_some(), "no isolated paseo binary under {} (expected {} or {}); install with `tempest-ctl --home {} paseo install`", home.display(), home_obj.paseo_dir().join("node_modules").join(".bin").join("paseo.cmd").display(), home_obj.paseo_dir().join("paseo.cmd").display(), home.display());
        assert!(crate::core::paseo::locate_portable_node(&home_obj).is_some(), "no portable node under {} (expected {}/node.exe); install with `tempest-ctl --home {} paseo install`", home.display(), home_obj.node_dir().display(), home.display());
        let port = free_port();
        let _guard = LiveEnvGuard::set(&home, port);
        let outcome = (|| -> Result<(), String> {
            let before = probe_status();
            if !before.installed || before.running || before.port != port {
                return Err(format!("pre-start probe unexpected: {before:?}"));
            }
            let started = start_paseo()?;
            if !started.running
                || !started.installed
                || started.web_url != format!("http://127.0.0.1:{port}")
            {
                return Err(format!(
                    "start_paseo returned unexpected status: {started:?}"
                ));
            }
            for _ in 0..20 {
                if http_200(port) {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(500));
            }
            if !http_200(port) {
                return Err(format!("no HTTP 200 on {started:?} within 10s"));
            }
            stop_paseo().map_err(|e| format!("stop_paseo failed: {e}"))?;
            for _ in 0..20 {
                if !probe_status().running {
                    return Ok(());
                }
                std::thread::sleep(std::time::Duration::from_millis(250));
            }
            Err(format!(
                "probe_status still reports running after stop_paseo on port {port}"
            ))
        })();
        if let Err(e) = outcome {
            let _ = stop_paseo();
            panic!("gui_paseo_mgr_live_isolated failed: {e}");
        }
    }
}
