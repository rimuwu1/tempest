//! Paseo bootstrapper with pure decision tree (existing paseo vs system npm >= 20 vs portable Node fallback).

use crate::core::catalog::{download_with_resume, sha256_file_hex};
use crate::core::daemon_ctl::{pid_is_alive, tail_lines_from_file};
use crate::core::home::TempestHome;
use crate::core::runtime::extract_zip_strip_root;
use crate::core::win_proc;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

pub use crate::paseo_mgr::DEFAULT_PASEO_PORT;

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
    /// Managed daemon is alive according to `state/paseo.json` + `pid_is_alive`.
    pub running: bool,
    pub pid: Option<u32>,
    pub port: Option<u16>,
    pub web_url: Option<String>,
}

/// Persisted managed-daemon record written by [`start_paseo`] to
/// `<TEMPEST_HOME>\state\paseo.json` and consumed by [`stop_paseo`] /
/// [`inspect_paseo`]. Only this PID/tree is ever killed by `stop`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PaseoStateFile {
    pub pid: u32,
    pub port: u16,
    pub web_url: String,
    pub binary: String,
    pub log_out: String,
    pub log_err: String,
    pub started_at: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PaseoStartResult {
    pub running: bool,
    pub already_running: bool,
    pub pid: u32,
    pub port: u16,
    pub web_url: String,
    pub binary: String,
    pub log_out: String,
    pub log_err: String,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PaseoStopResult {
    pub ok: bool,
    pub running: bool,
    pub stopped: bool,
    pub pid: Option<u32>,
    pub port: Option<u16>,
    pub note: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartDecision {
    Start,
    AlreadyRunning,
    DifferentPortRunning,
}

pub fn paseo_state_file(home: &TempestHome) -> PathBuf {
    home.state_dir().join("paseo.json")
}

pub fn paseo_log_paths(home: &TempestHome) -> (PathBuf, PathBuf) {
    (
        home.logs_dir().join("paseo.out"),
        home.logs_dir().join("paseo.err"),
    )
}

pub fn web_url_for_port(port: u16) -> String {
    format!("http://127.0.0.1:{port}")
}

pub fn load_paseo_state(home: &TempestHome) -> Option<PaseoStateFile> {
    let raw = std::fs::read_to_string(paseo_state_file(home)).ok()?;
    serde_json::from_str(&raw).ok()
}

pub fn save_paseo_state(home: &TempestHome, st: &PaseoStateFile) -> Result<(), String> {
    home.ensure_layout()?;
    let text = serde_json::to_string_pretty(st)
        .map_err(|e| format!("Failed serializing paseo state: {e}"))?;
    std::fs::write(paseo_state_file(home), text)
        .map_err(|e| format!("Failed writing paseo state: {e}"))
}

/// Pure double-start guard: a live managed PID on the requested port means
/// `AlreadyRunning`; a live managed PID on a different port means the caller
/// must `paseo stop` first. Dead/absent state always allows a fresh start.
pub fn start_decision(
    existing: Option<&PaseoStateFile>,
    alive: bool,
    requested_port: u16,
) -> StartDecision {
    match existing {
        Some(st) if alive => {
            if st.port == requested_port {
                StartDecision::AlreadyRunning
            } else {
                StartDecision::DifferentPortRunning
            }
        }
        _ => StartDecision::Start,
    }
}

fn is_isolated_paseo_binary(home: &TempestHome, binary: &Path) -> bool {
    let base = home.paseo_dir().to_string_lossy().to_ascii_lowercase();
    let cand = binary.to_string_lossy().to_ascii_lowercase();
    if cand == base {
        return true;
    }
    match cand.strip_prefix(&base) {
        Some(rest) => rest.starts_with("\\") || rest.starts_with("/"),
        None => false,
    }
}

/// Prepend the portable Node dir (`<TEMPEST_HOME>\tools\node`) to `PATH`
/// when `binary` lives inside `<TEMPEST_HOME>\tools\paseo` so `paseo.cmd`
/// (a Node shim) works even with no Node/npm on the inherited `PATH`.
pub fn build_paseo_child_path(home: &TempestHome, binary: &Path, base_path: &str) -> String {
    if !is_isolated_paseo_binary(home, binary) {
        return base_path.to_string();
    }
    let sep = if cfg!(windows) { ';' } else { ':' };
    let node_dir = home.node_dir();
    if base_path.is_empty() {
        node_dir.to_string_lossy().into_owned()
    } else {
        format!("{}{}{}", node_dir.display(), sep, base_path)
    }
}

pub fn resolve_paseo_port(home: &TempestHome, requested: Option<u16>) -> u16 {
    if let Some(p) = requested.filter(|p| *p >= 1) {
        return p;
    }
    crate::core::config::load_config(home)
        .ok()
        .map(|cfg| cfg.paseo.port)
        .filter(|p| *p >= 1)
        .unwrap_or(crate::paseo_mgr::DEFAULT_PASEO_PORT)
}

/// `paseo daemon run` serves the web UI on the listen port, so poll
/// `GET http://127.0.0.1:<port>/` and accept any HTTP status line.
pub fn paseo_web_reachable(port: u16) -> bool {
    let addr: std::net::SocketAddr = match format!("127.0.0.1:{port}").parse() {
        Ok(a) => a,
        Err(_) => return false,
    };
    let mut stream = match std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(200)) {
        Ok(s) => s,
        Err(_) => return false,
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
    let req = format!("GET / HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = [0u8; 256];
    match stream.read(&mut buf) {
        Ok(n) if n > 0 => String::from_utf8_lossy(&buf[..n]).starts_with("HTTP/"),
        _ => false,
    }
}

#[cfg(windows)]
pub fn kill_paseo_tree(pid: u32) {
    let _ = win_proc::hidden_cmd("taskkill")
        .args(["/PID", &pid.to_string(), "/T"])
        .output();
    for _ in 0..10 {
        if !pid_is_alive(pid) {
            return;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    if pid_is_alive(pid) {
        let _ = win_proc::hidden_cmd("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .output();
    }
}

#[cfg(not(windows))]
pub fn kill_paseo_tree(pid: u32) {
    let _ = win_proc::hidden_cmd("kill")
        .args(["-TERM", &pid.to_string()])
        .output();
    for _ in 0..10 {
        if !pid_is_alive(pid) {
            return;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    if pid_is_alive(pid) {
        let _ = win_proc::hidden_cmd("kill")
            .args(["-KILL", &pid.to_string()])
            .output();
    }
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
    let no_v = trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed);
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
    let out = win_proc::hidden_cmd("node")
        .arg("--version")
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

fn has_system_npm() -> bool {
    if cfg!(windows) {
        find_on_path(&["npm.cmd", "npm.exe", "npm"]).is_some()
    } else {
        find_on_path(&["npm"]).is_some()
    }
}

/// Isolated `tools/paseo` binary first, then any `paseo` on `PATH`.
/// Returns `(path, isolated)`. Public so the GUI `paseo_mgr` path can reuse
/// the same isolated-first resolution instead of PATH-only detection.
pub fn locate_paseo_binary(home: &TempestHome) -> (Option<PathBuf>, bool) {
    if let Some(p) = locate_isolated_paseo(home) {
        return (Some(p), true);
    }
    let found = if cfg!(windows) {
        find_on_path(&["paseo.cmd", "paseo.exe", "paseo"])
    } else {
        find_on_path(&["paseo"])
    };
    (found.map(PathBuf::from), false)
}

pub fn inspect_paseo(home: &TempestHome) -> PaseoProbe {
    let (binary_path, isolated_paseo) = locate_paseo_binary(home);
    let paseo_binary = binary_path.map(|p| p.to_string_lossy().to_string());
    let sys_node_ver = query_node_version();
    let sys_node_major = sys_node_ver.as_deref().and_then(parse_node_major);
    let npm_ok = has_system_npm();
    let portable = locate_portable_node(home);
    let strategy = plan_paseo_strategy(
        paseo_binary.is_some(),
        sys_node_major,
        npm_ok,
        portable.is_some(),
    );
    // Managed-daemon liveness comes only from `state/paseo.json` + PID
    // liveness; a stale dead PID clears the file and reports not running.
    let (running, pid, port, web_url) = match load_paseo_state(home) {
        Some(st) if pid_is_alive(st.pid) => (true, Some(st.pid), Some(st.port), Some(st.web_url)),
        Some(_) => {
            let _ = std::fs::remove_file(paseo_state_file(home));
            (false, None, None, None)
        }
        None => (false, None, None, None),
    };
    PaseoProbe {
        installed: paseo_binary.is_some(),
        paseo_binary,
        isolated_paseo,
        system_node_version: sys_node_ver,
        system_node_major: sys_node_major,
        system_npm_available: npm_ok,
        portable_node_binary: portable.map(|p| p.to_string_lossy().to_string()),
        strategy,
        running,
        pid,
        port,
        web_url,
    }
}

/// Starts the managed Paseo daemon via the shared `paseo_mgr` spec
/// (`build_start_spec` + `build_config_commands`), detached with logs in
/// `<TEMPEST_HOME>\logs\paseo.{out,err}` and state in `state/paseo.json`.
pub fn start_paseo(
    home: &TempestHome,
    requested_port: Option<u16>,
) -> Result<PaseoStartResult, String> {
    home.ensure_layout()?;
    let port = resolve_paseo_port(home, requested_port);
    if let Some(existing) = load_paseo_state(home) {
        match start_decision(Some(&existing), pid_is_alive(existing.pid), port) {
            StartDecision::AlreadyRunning => {
                return Ok(PaseoStartResult {
                    running: true,
                    already_running: true,
                    pid: existing.pid,
                    port: existing.port,
                    web_url: existing.web_url,
                    binary: existing.binary,
                    log_out: existing.log_out,
                    log_err: existing.log_err,
                    note: "Paseo already running".into(),
                });
            }
            StartDecision::DifferentPortRunning => {
                return Err(format!(
                    "Paseo already running on port {} (pid={}); run `tempest-ctl paseo stop` first before starting on port {port}",
                    existing.port, existing.pid
                ));
            }
            StartDecision::Start => {
                let _ = std::fs::remove_file(paseo_state_file(home));
            }
        }
    }
    let (binary_path, _isolated) = locate_paseo_binary(home);
    let binary_path = binary_path
        .ok_or_else(|| "Paseo not installed; run `tempest-ctl paseo install` first".to_string())?;
    let binary = binary_path.to_string_lossy().to_string();
    let base_path = std::env::var("PATH").unwrap_or_default();
    let child_path = build_paseo_child_path(home, &binary_path, &base_path);
    // Port + web UI are configured via `paseo daemon config set` (the
    // `daemon run` spec itself takes no --listen flag).
    for (cfg_prog, cfg_args) in crate::paseo_mgr::build_config_commands(&binary, port) {
        let out = win_proc::hidden_cmd(&cfg_prog)
            .args(&cfg_args)
            .env("PATH", &child_path)
            .output()
            .map_err(|e| format!("Failed to configure Paseo: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "Paseo config failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
    }
    let (prog, args, env) = crate::paseo_mgr::build_start_spec(&binary, port);
    let (log_out, log_err) = paseo_log_paths(home);
    let out_f = std::fs::File::create(&log_out)
        .map_err(|e| format!("Failed creating {}: {e}", log_out.display()))?;
    let err_f = std::fs::File::create(&log_err)
        .map_err(|e| format!("Failed creating {}: {e}", log_err.display()))?;
    let mut cmd = win_proc::hidden_cmd(&prog);
    cmd.args(&args)
        .env("PATH", &child_path)
        .stdin(Stdio::null())
        .stdout(Stdio::from(out_f))
        .stderr(Stdio::from(err_f));
    for (k, v) in &env {
        cmd.env(k, v);
    }
    #[cfg(windows)]
    let mut child = {
        use std::ffi::c_void;
        use std::os::windows::process::CommandExt;
        // Same pipe-handle pattern as daemon_ctl::start_daemon: clear
        // HANDLE_FLAG_INHERIT on our std handles around spawn() so a
        // `capture_output=True` caller (e.g. Python subprocess) never
        // inherits a pipe the detached daemon would keep open.
        const STD_INPUT_HANDLE: u32 = (-10i32) as u32;
        const STD_OUTPUT_HANDLE: u32 = (-11i32) as u32;
        const STD_ERROR_HANDLE: u32 = (-12i32) as u32;
        const HANDLE_FLAG_INHERIT: u32 = 1;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        extern "system" {
            fn GetStdHandle(n_std_handle: u32) -> *mut c_void;
            fn GetHandleInformation(h: *mut c_void, lpdw_flags: *mut u32) -> i32;
            fn SetHandleInformation(h: *mut c_void, dw_mask: u32, dw_flags: u32) -> i32;
        }
        cmd.creation_flags(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP);
        let mut saved: Vec<(*mut c_void, u32)> = Vec::new();
        unsafe {
            for id in [STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE] {
                let h = GetStdHandle(id);
                if !h.is_null() && h != (-1isize) as *mut c_void {
                    let mut flags: u32 = 0;
                    if GetHandleInformation(h, &mut flags) != 0
                        && (flags & HANDLE_FLAG_INHERIT) != 0
                    {
                        let _ = SetHandleInformation(h, HANDLE_FLAG_INHERIT, 0);
                        saved.push((h, flags));
                    }
                }
            }
        }
        let res = cmd.spawn();
        unsafe {
            for (h, flags) in saved {
                let _ = SetHandleInformation(h, HANDLE_FLAG_INHERIT, flags & HANDLE_FLAG_INHERIT);
            }
        }
        res.map_err(|e| format!("Failed to start Paseo: {e}"))?
    };
    #[cfg(not(windows))]
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to start Paseo: {e}"))?;
    let pid = child.id();
    let web_url = web_url_for_port(port);
    let state = PaseoStateFile {
        pid,
        port,
        web_url: web_url.clone(),
        binary: binary.clone(),
        log_out: log_out.to_string_lossy().into_owned(),
        log_err: log_err.to_string_lossy().into_owned(),
        started_at: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
    };
    if let Err(e) = save_paseo_state(home, &state) {
        kill_paseo_tree(pid);
        let _ = child.wait();
        return Err(e);
    }
    let deadline = Instant::now() + Duration::from_secs(30);
    while Instant::now() < deadline {
        if let Ok(Some(exit)) = child.try_wait() {
            let _ = std::fs::remove_file(paseo_state_file(home));
            return Err(format!(
                "Paseo exited prematurely ({exit}). stderr: {} | stdout: {}",
                tail_lines_from_file(&log_err, 20),
                tail_lines_from_file(&log_out, 20)
            ));
        }
        if paseo_web_reachable(port) {
            return Ok(PaseoStartResult {
                running: true,
                already_running: false,
                pid,
                port,
                web_url,
                binary,
                log_out: state.log_out,
                log_err: state.log_err,
                note: "Paseo running".into(),
            });
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    kill_paseo_tree(pid);
    let _ = child.wait();
    let _ = std::fs::remove_file(paseo_state_file(home));
    Err(format!(
        "Paseo did not become reachable at {web_url} within 30s. stderr: {} | stdout: {}",
        tail_lines_from_file(&log_err, 20),
        tail_lines_from_file(&log_out, 20)
    ))
}

/// Stops ONLY the managed PID/tree recorded in `state/paseo.json`
/// (`taskkill /PID <pid> /T`, then `/T /F`). Never touches image-wide
/// kills (`/IM node.exe`) or unrelated processes. Idempotent.
pub fn stop_paseo(home: &TempestHome) -> PaseoStopResult {
    let Some(st) = load_paseo_state(home) else {
        return PaseoStopResult {
            ok: true,
            running: false,
            stopped: false,
            pid: None,
            port: None,
            note: "Paseo not running".into(),
        };
    };
    if !pid_is_alive(st.pid) {
        let _ = std::fs::remove_file(paseo_state_file(home));
        return PaseoStopResult {
            ok: true,
            running: false,
            stopped: false,
            pid: None,
            port: None,
            note: "Paseo not running (stale state cleared)".into(),
        };
    }
    let (pid, port) = (st.pid, st.port);
    kill_paseo_tree(pid);
    let _ = std::fs::remove_file(paseo_state_file(home));
    PaseoStopResult {
        ok: true,
        running: false,
        stopped: true,
        pid: Some(pid),
        port: Some(port),
        note: "Paseo stopped".into(),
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
    let note: String = match probe.strategy {
        PaseoInstallStrategy::AlreadyInstalled => {
            let note = format!(
                "Paseo already available at {}",
                probe.paseo_binary.as_deref().unwrap_or("paseo")
            );
            return Ok(PaseoInstallResult {
                dry_run,
                strategy: probe.strategy,
                commands,
                target_dir: paseo_dir.to_string_lossy().to_string(),
                node_dir: probe
                    .portable_node_binary
                    .map(|_| node_dir.to_string_lossy().to_string()),
                installed_binary: probe.paseo_binary,
                note,
            });
        }
        PaseoInstallStrategy::UseSystemNpm => {
            let npm_bin = if probe.portable_node_binary.is_some()
                && probe.system_node_major.unwrap_or(0) < MIN_NODE_MAJOR
            {
                node_dir
                    .join(if cfg!(windows) { "npm.cmd" } else { "bin/npm" })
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
            "Installed Paseo into isolated tools/paseo".into()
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
                        return Err(format!(
                            "Portable Node SHA256 mismatch: expected {exp}, got {act}"
                        ));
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
            "Bootstrapped portable Node and installed Paseo into isolated tools/paseo".into()
        }
    };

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

    fn test_home(tag: &str) -> TempestHome {
        let root = std::env::temp_dir().join(format!("tempest_paseo_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        TempestHome::from_override(Some(&root))
    }

    fn sample_state(pid: u32, port: u16) -> PaseoStateFile {
        PaseoStateFile {
            pid,
            port,
            web_url: web_url_for_port(port),
            binary: "paseo".into(),
            log_out: "logs/paseo.out".into(),
            log_err: "logs/paseo.err".into(),
            started_at: 1,
        }
    }

    #[test]
    fn state_json_roundtrip_and_stale_dead_pid_reports_not_running() {
        let home = test_home("roundtrip");
        let st = sample_state(u32::MAX, 6767); // dead PID
        save_paseo_state(&home, &st).unwrap();
        assert_eq!(load_paseo_state(&home), Some(st.clone()));
        let probe = inspect_paseo(&home);
        assert!(
            !probe.running
                && probe.pid.is_none()
                && probe.port.is_none()
                && probe.web_url.is_none()
        );
        assert!(
            !paseo_state_file(&home).is_file(),
            "stale paseo.json must be cleared"
        );
        let _ = std::fs::remove_dir_all(home.root());
    }

    #[test]
    fn start_decision_guards_same_port_diff_port_and_stopped() {
        let st = sample_state(1234, 6767);
        assert_eq!(start_decision(None, false, 6767), StartDecision::Start);
        assert_eq!(
            start_decision(Some(&st), true, 6767),
            StartDecision::AlreadyRunning
        );
        assert_eq!(
            start_decision(Some(&st), true, 7777),
            StartDecision::DifferentPortRunning
        );
        assert_eq!(start_decision(Some(&st), false, 6767), StartDecision::Start);
        assert_eq!(start_decision(Some(&st), false, 7777), StartDecision::Start);
    }

    #[test]
    fn stop_when_already_stopped_is_clean_noop() {
        let home = test_home("stopnoop");
        let res = stop_paseo(&home);
        assert!(res.ok && !res.running && !res.stopped && res.pid.is_none() && res.port.is_none());
        assert!(!paseo_state_file(&home).is_file());
        let _ = std::fs::remove_dir_all(home.root());
    }

    #[test]
    fn portable_node_dir_prepended_only_for_isolated_paseo_binary() {
        let home = test_home("childpath");
        let isolated = home
            .paseo_dir()
            .join("node_modules")
            .join(".bin")
            .join("paseo.cmd");
        #[cfg(windows)]
        let base = r"C:\Windows\System32";
        #[cfg(not(windows))]
        let base = "/usr/bin";
        let built = build_paseo_child_path(&home, &isolated, base);
        let sep = if cfg!(windows) { ';' } else { ':' };
        assert_eq!(
            built,
            format!("{}{}{}", home.node_dir().display(), sep, base)
        );
        assert_eq!(
            build_paseo_child_path(&home, Path::new("paseo"), base),
            base
        );
        let _ = std::fs::remove_dir_all(home.root());
    }
}
