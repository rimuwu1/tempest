//! Stateless CLI daemon lifecycle (`start`, `status`, `stop`) sharing `daemon::build_serve_args`
//! and isolated runtime DLL resolution from `core::runtime`.

use crate::core::catalog;
use crate::core::config::{self, TempestConfig};
use crate::core::daemon::{build_serve_args, LaunchRecipe};
use crate::core::home::TempestHome;
use crate::core::probe;
use crate::core::runtime;
use crate::core::win_proc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DaemonStateFile {
    pub pid: u32,
    pub port: u16,
    pub model_id: String,
    pub model_path: String,
    pub exe_path: String,
    pub rocm_mode: String,
    pub log_out: String,
    pub log_err: String,
    pub started_at: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonStatus {
    pub running: bool,
    pub healthy: bool,
    pub pid: Option<u32>,
    pub port: Option<u16>,
    pub model_id: Option<String>,
    pub model_path: Option<String>,
    pub exe_path: Option<String>,
    pub rocm_mode: Option<String>,
    pub health_url: Option<String>,
    pub log_out: Option<String>,
    pub log_err: Option<String>,
    /// Daemon PID + its descendant `tempest.exe` PIDs (from `daemon.json`).
    pub managed_pids: Vec<u32>,
    /// ONLY unmanaged `tempest.exe` PIDs not in `managed_pids`.
    pub orphan_tempest_pids: Vec<u32>,
}

/// Number of trailing log lines returned by [`read_daemon_logs`].
pub const DAEMON_LOG_TAIL_LINES: usize = 60;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DaemonLogs {
    pub stdout_tail: String,
    pub stderr_tail: String,
    pub log_out_path: String,
    pub log_err_path: String,
    pub gpu_name: String,
    pub gpu_arch: String,
    pub rocm_mode: String,
    pub summary: String,
}

/// Daemon log paths: `logs/daemon.out` and `logs/daemon.err` under the home.
pub fn daemon_log_paths(home: &TempestHome) -> (PathBuf, PathBuf) {
    (
        home.logs_dir().join("daemon.out"),
        home.logs_dir().join("daemon.err"),
    )
}

/// Last `max_lines` lines of `path`, joined with newlines. Empty when the
/// file is missing or unreadable.
pub fn tail_lines_from_file(path: &Path, max_lines: usize) -> String {
    if max_lines == 0 {
        return String::new();
    }
    let raw = std::fs::read_to_string(path).unwrap_or_default();
    let lines: Vec<&str> = raw.lines().collect();
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].join("\n")
}

/// Builds [`DaemonLogs`] from the log files, given already-resolved
/// GPU/arch/`rocm_mode` diagnostics.
pub fn read_daemon_logs_with(
    home: &TempestHome,
    gpu_name: String,
    gpu_arch: String,
    rocm_mode: String,
) -> DaemonLogs {
    let (log_out, log_err) = daemon_log_paths(home);
    let stdout_tail = tail_lines_from_file(&log_out, DAEMON_LOG_TAIL_LINES);
    let stderr_tail = tail_lines_from_file(&log_err, DAEMON_LOG_TAIL_LINES);
    let mut summary = format!(
        "GPU: {gpu_name} ({gpu_arch}) \u{00b7} rocm_mode: {rocm_mode} \u{00b7} log_out: {} \u{00b7} log_err: {}",
        log_out.display(),
        log_err.display()
    );
    if stdout_tail.is_empty() && stderr_tail.is_empty() {
        summary.push_str(" \u{00b7} no daemon logs yet");
    }
    DaemonLogs {
        stdout_tail,
        stderr_tail,
        log_out_path: log_out.to_string_lossy().into_owned(),
        log_err_path: log_err.to_string_lossy().into_owned(),
        gpu_name,
        gpu_arch,
        rocm_mode,
        summary,
    }
}

/// Best-effort daemon logs: tails plus GPU/arch from `core::probe` and
/// `rocm_mode` from `core::config` (falling back to `Unknown GPU` /
/// `unsupported` / `isolated` when probing fails). Never fails.
pub fn read_daemon_logs(home: &TempestHome) -> DaemonLogs {
    let fallback_rocm = config::load_config(home)
        .map(|cfg| cfg.rocm_mode)
        .unwrap_or_else(|_| "isolated".to_string());
    match probe::run_probe(home) {
        Ok(report) => read_daemon_logs_with(
            home,
            report.hardware.gpu_name,
            report.hardware.gpu_arch,
            report.config.rocm_mode,
        ),
        Err(_) => read_daemon_logs_with(
            home,
            "Unknown GPU".to_string(),
            "unsupported".to_string(),
            fallback_rocm,
        ),
    }
}

/// Pure helper: partitions all observed `tempest.exe` PIDs into managed
/// (root + descendants via `parent_of` child->parent map) and orphan PIDs.
/// Sorted + deduplicated; cycle-safe. Returns `(managed, orphans)`.
pub fn partition_tempest_pids(
    all_pids: &[u32],
    managed_root: Option<u32>,
    parent_of: &HashMap<u32, u32>,
) -> (Vec<u32>, Vec<u32>) {
    let mut managed: Vec<u32> = Vec::new();
    let mut orphans: Vec<u32> = Vec::new();
    let mut seen: HashSet<u32> = HashSet::new();
    let root = match managed_root {
        Some(r) if r != 0 => Some(r),
        _ => None,
    };
    for &pid in all_pids {
        if !seen.insert(pid) {
            continue;
        }
        let is_managed = match root {
            None => false,
            Some(root) => {
                let mut cur = pid;
                let mut walked: HashSet<u32> = HashSet::new();
                loop {
                    if cur == root {
                        break true;
                    }
                    if !walked.insert(cur) {
                        break false;
                    }
                    match parent_of.get(&cur) {
                        Some(&p) => cur = p,
                        None => break false,
                    }
                }
            }
        };
        if is_managed {
            managed.push(pid);
        } else {
            orphans.push(pid);
        }
    }
    managed.sort_unstable();
    orphans.sort_unstable();
    (managed, orphans)
}

/// Collects child->parent PIDs for all running processes so tree walks can
/// traverse intermediate helpers (e.g. `tempest.exe -> python.exe -> tempest.exe`).
/// Empty on non-Windows / when the query fails.
pub fn list_tempest_parent_map() -> HashMap<u32, u32> {
    let mut map = HashMap::new();
    #[cfg(windows)]
    {
        let script = "Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | ForEach-Object { \"$($_.ProcessId),$($_.ParentProcessId)\" }";
        if let Ok(out) = win_proc::hidden_cmd("powershell")
            .args(["-NoProfile", "-Command", script])
            .output()
        {
            for line in String::from_utf8_lossy(&out.stdout).lines() {
                let mut parts = line.trim().split(',');
                if let (Some(c), Some(p)) = (
                    parts.next().and_then(|s| s.trim().parse::<u32>().ok()),
                    parts.next().and_then(|s| s.trim().parse::<u32>().ok()),
                ) {
                    map.insert(c, p);
                }
            }
        }
    }
    map
}

fn health_client() -> Option<&'static reqwest::Client> {
    static CLIENT: OnceLock<Option<reqwest::Client>> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            reqwest::Client::builder()
                .timeout(Duration::from_millis(1200))
                .pool_max_idle_per_host(1)
                .build()
                .ok()
        })
        .as_ref()
}

pub fn load_state(home: &TempestHome) -> Option<DaemonStateFile> {
    let raw = std::fs::read_to_string(home.daemon_state_file()).ok()?;
    serde_json::from_str(&raw).ok()
}

pub fn save_state(home: &TempestHome, st: &DaemonStateFile) -> Result<(), String> {
    home.ensure_layout()?;
    let text = serde_json::to_string_pretty(st)
        .map_err(|e| format!("Failed serializing daemon state: {e}"))?;
    std::fs::write(home.daemon_state_file(), text)
        .map_err(|e| format!("Failed writing daemon state: {e}"))
}

pub fn list_running_tempest_pids() -> Vec<u32> {
    #[cfg(windows)]
    {
        let out = win_proc::hidden_cmd("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "Get-Process tempest -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id",
            ])
            .output();
        if let Ok(o) = out {
            return String::from_utf8_lossy(&o.stdout)
                .lines()
                .filter_map(|l| l.trim().parse::<u32>().ok())
                .collect();
        }
        Vec::new()
    }
    #[cfg(not(windows))]
    {
        let out = win_proc::hidden_cmd("pgrep")
            .args(["-x", "tempest"])
            .output();
        if let Ok(o) = out {
            return String::from_utf8_lossy(&o.stdout)
                .lines()
                .filter_map(|l| l.trim().parse::<u32>().ok())
                .collect();
        }
        Vec::new()
    }
}

pub fn pid_is_alive(pid: u32) -> bool {
    #[cfg(windows)]
    {
        let script = format!(
            "if (Get-Process -Id {pid} -ErrorAction SilentlyContinue) {{ Write-Output '1' }}"
        );
        win_proc::hidden_cmd("powershell")
            .args(["-NoProfile", "-Command", &script])
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim() == "1")
            .unwrap_or(false)
    }
    #[cfg(not(windows))]
    {
        win_proc::hidden_cmd("kill")
            .args(["-0", &pid.to_string()])
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }
}

/// Pure pre-flight: fails immediately when `port` is already bound by
/// another process (e.g. Ollama), instead of spawning `tempest.exe` into
/// a doomed bind and then reporting the wrong server as healthy.
pub fn check_port_available(port: u16) -> Result<(), String> {
    std::net::TcpListener::bind(("127.0.0.1", port))
        .map_err(|_| format!("Port {port} is already in use by another process"))?;
    Ok(())
}

#[cfg(windows)]
fn kill_child_tree(pid: u32) {
    let _ = win_proc::hidden_cmd("taskkill")
        .args(["/PID", &pid.to_string(), "/T", "/F"])
        .output();
}

pub async fn probe_health(port: u16) -> bool {
    let Some(client) = health_client() else {
        return false;
    };
    let url = format!("http://127.0.0.1:{port}/health");
    match client.get(&url).send().await {
        Ok(resp) => {
            if resp.status().as_u16() != 200 {
                return false;
            }
            if let Ok(body) = resp.json::<Value>().await {
                if body.get("loading").and_then(|v| v.as_bool()) == Some(true) {
                    return false;
                }
                if let Some(loaded) = body.get("loaded").and_then(|v| v.as_bool()) {
                    return loaded;
                }
            }
            true
        }
        Err(_) => false,
    }
}

pub async fn start_daemon(
    home: &TempestHome,
    cfg: &TempestConfig,
    timeout_secs: u64,
) -> Result<DaemonStatus, String> {
    home.ensure_layout()?;
    if let Some(existing) = load_state(home) {
        if pid_is_alive(existing.pid) {
            return Err(format!(
                "Daemon already running (pid={}, port={}); run `daemon stop` first",
                existing.pid, existing.port
            ));
        }
        let _ = std::fs::remove_file(home.daemon_state_file());
    }
    // Fail fast before spawning: a foreign server on cfg.port would
    // otherwise answer /health and be mistaken for a healthy Tempest.
    check_port_available(cfg.port)?;

    let rt = runtime::inspect_runtime(home, &cfg.rocm_mode);
    let exe_path = rt.exe_path.ok_or_else(|| {
        format!(
            "No runtime installed under {}. Run `tempest-ctl runtime install` first.",
            home.runtime_dir().display()
        )
    })?;

    let registry = catalog::load_registry(home)?;
    let model = match cfg.model.as_deref() {
        Some(id) => registry
            .iter()
            .find(|m| m.id == id || m.catalog_id.as_deref() == Some(id))
            .ok_or_else(|| format!("Configured model '{id}' is not registered in {}", home.models_registry_file().display()))?,
        None => registry
            .first()
            .ok_or_else(|| "No model configured or registered; run `tempest-ctl model register` or `model install`.".to_string())?,
    };
    if !PathBuf::from(&model.path).is_file() {
        return Err(format!("Model file missing: {}", model.path));
    }

    // Write v2 serve config JSON into <home>\state\tempest-serve.json
    let serve_cfg_path = home.daemon_serve_config_file();
    let serve_cfg = json!({
        "version": 2,
        "server": { "host": "127.0.0.1", "port": cfg.port },
        "models": [{
            "model": model.path,
            "alias": model.id,
            "max-context": cfg.context,
            "max-running": 1,
            "reasoning-effort": "high"
        }]
    });
    std::fs::write(
        &serve_cfg_path,
        serde_json::to_string_pretty(&serve_cfg).map_err(|e| format!("serve cfg json: {e}"))?,
    )
    .map_err(|e| format!("Failed writing {}: {e}", serve_cfg_path.display()))?;

    let mut extra_args = Vec::new();
    if let Some(cv) = cfg
        .control_vector
        .as_deref()
        .filter(|s| !s.trim().is_empty())
    {
        if cv.contains(':') {
            extra_args.push("--control-vector-scaled".into());
            extra_args.push(cv.to_string());
        } else {
            extra_args.push("--control-vector".into());
            extra_args.push(cv.to_string());
        }
    }

    let is_muse = model.family.as_deref() == Some("museglimmer")
        || model.id.to_ascii_lowercase().contains("glimmer");
    let recipe = LaunchRecipe {
        backend_exe: exe_path.clone(),
        backend_style: "basalt".into(),
        model_id: model.id.clone(),
        model_name: model.name.clone(),
        model_path: model.path.clone(),
        config_path: Some(serve_cfg_path.to_string_lossy().to_string()),
        ctx_tokens: cfg.context,
        kv_format: cfg.kv.clone(),
        budget_gib: cfg.resident_budget_gib.to_string(),
        vision_mode: if is_muse {
            "off".into()
        } else {
            cfg.vision.clone()
        },
        spec_tokens: cfg.spec,
        backend_port: cfg.port,
        pass_budget: !is_muse && cfg.resident_budget_gib > 0,
        env: std::collections::BTreeMap::new(),
        extra_args,
    };
    let args = build_serve_args(&recipe, cfg.port, Some(&serve_cfg_path.to_string_lossy()));

    let log_out = home.logs_dir().join("daemon.out");
    let log_err = home.logs_dir().join("daemon.err");
    let out_f = std::fs::File::create(&log_out)
        .map_err(|e| format!("Failed creating {}: {e}", log_out.display()))?;
    let err_f = std::fs::File::create(&log_err)
        .map_err(|e| format!("Failed creating {}: {e}", log_err.display()))?;

    let base_path = std::env::var("PATH").unwrap_or_default();
    let sys_rocm = runtime::find_system_rocm_path();
    let rt_env =
        runtime::resolve_runtime_env(home, &cfg.rocm_mode, &base_path, sys_rocm.as_deref());

    let mut cmd = win_proc::hidden_cmd(&exe_path);
    cmd.args(&args)
        .current_dir(home.runtime_dir())
        .stdin(Stdio::null())
        .stdout(Stdio::from(out_f))
        .stderr(Stdio::from(err_f));
    let rt_env_has_pythonpath = rt_env.iter().any(|(k, _)| k == "PYTHONPATH");
    for (k, v) in rt_env {
        cmd.env(k, v);
    }
    // When `serve/` is absent resolve_runtime_env sets no PYTHONPATH, so
    // drop a poisoned inherited one (and PYTHONHOME) in every mode.
    if !rt_env_has_pythonpath {
        cmd.env_remove("PYTHONPATH");
        cmd.env_remove("PYTHONHOME");
    }
    if cfg.rocm_mode == "isolated" {
        for key in runtime::isolated_rocm_unset_vars(std::env::vars().map(|(k, _)| k)) {
            cmd.env_remove(key);
        }
    }
    #[cfg(windows)]
    let mut child = {
        use std::ffi::c_void;
        use std::os::windows::process::CommandExt;
        // Temporarily clear HANDLE_FLAG_INHERIT on our own stdout/stderr so a detached child
        // (`tempest.exe`) never inherits caller-owned pipe handles (Python/Node/Tauri/PowerShell).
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
        res.map_err(|e| format!("Failed to spawn {}: {e}", exe_path))?
    };
    #[cfg(not(windows))]
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to spawn {}: {e}", exe_path))?;
    let pid = child.id();

    let state = DaemonStateFile {
        pid,
        port: cfg.port,
        model_id: model.id.clone(),
        model_path: model.path.clone(),
        exe_path,
        rocm_mode: cfg.rocm_mode.clone(),
        log_out: log_out.to_string_lossy().to_string(),
        log_err: log_err.to_string_lossy().to_string(),
        started_at: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
    };
    if let Err(e) = save_state(home, &state) {
        // Do not orphan a live child when state persistence fails.
        #[cfg(windows)]
        kill_child_tree(pid);
        #[cfg(not(windows))]
        let _ = child.kill();
        let _ = child.wait();
        return Err(e);
    }

    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    while Instant::now() < deadline {
        if let Ok(Some(exit)) = child.try_wait() {
            let _ = std::fs::remove_file(home.daemon_state_file());
            let err_tail = tail_file(&log_err, 20);
            let out_tail = tail_file(&log_out, 20);
            return Err(format!(
                "tempest.exe exited prematurely ({exit}). stderr: {err_tail} | stdout: {out_tail}"
            ));
        }
        if probe_health(cfg.port).await {
            return Ok(status_daemon(home).await);
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }

    // Kill the whole tree (descendants included), not just the root:
    // `Child::kill` alone leaves spawned children orphaned.
    #[cfg(windows)]
    kill_child_tree(pid);
    #[cfg(not(windows))]
    let _ = child.kill();
    let _ = child.wait();
    let _ = std::fs::remove_file(home.daemon_state_file());
    Err(format!(
        "Daemon failed to become healthy within {timeout_secs}s. stderr: {}",
        tail_file(&log_err, 20)
    ))
}

fn tail_file(path: &PathBuf, lines: usize) -> String {
    let raw = std::fs::read_to_string(path).unwrap_or_default();
    let all: Vec<&str> = raw.lines().collect();
    let start = all.len().saturating_sub(lines);
    all[start..].join(" | ")
}

pub async fn status_daemon(home: &TempestHome) -> DaemonStatus {
    let all_pids = list_running_tempest_pids();
    let parent_map = list_tempest_parent_map();
    let state = load_state(home);
    let (managed, orphans) =
        partition_tempest_pids(&all_pids, state.as_ref().map(|s| s.pid), &parent_map);
    let Some(st) = state else {
        return DaemonStatus {
            running: false,
            healthy: false,
            pid: None,
            port: None,
            model_id: None,
            model_path: None,
            exe_path: None,
            rocm_mode: None,
            health_url: None,
            log_out: None,
            log_err: None,
            managed_pids: managed,
            orphan_tempest_pids: orphans,
        };
    };
    let alive = pid_is_alive(st.pid);
    let healthy = if alive {
        probe_health(st.port).await
    } else {
        false
    };
    DaemonStatus {
        running: alive,
        healthy,
        pid: Some(st.pid),
        port: Some(st.port),
        model_id: Some(st.model_id),
        model_path: Some(st.model_path),
        exe_path: Some(st.exe_path),
        rocm_mode: Some(st.rocm_mode),
        health_url: Some(format!("http://127.0.0.1:{}/health", st.port)),
        log_out: Some(st.log_out),
        log_err: Some(st.log_err),
        managed_pids: managed,
        orphan_tempest_pids: orphans,
    }
}

pub async fn stop_daemon(home: &TempestHome) -> Result<DaemonStatus, String> {
    if let Some(st) = load_state(home) {
        let (managed_before, _) = partition_tempest_pids(
            &list_running_tempest_pids(),
            Some(st.pid),
            &list_tempest_parent_map(),
        );
        if pid_is_alive(st.pid) {
            #[cfg(windows)]
            {
                let _ = win_proc::hidden_cmd("taskkill")
                    .args(["/PID", &st.pid.to_string(), "/T"])
                    .output();
                for _ in 0..10 {
                    if !managed_before.iter().any(|&p| pid_is_alive(p)) && !pid_is_alive(st.pid) {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(250)).await;
                }
                if pid_is_alive(st.pid) {
                    let _ = win_proc::hidden_cmd("taskkill")
                        .args(["/PID", &st.pid.to_string(), "/T", "/F"])
                        .output();
                }
            }
            #[cfg(not(windows))]
            {
                let _ = win_proc::hidden_cmd("kill")
                    .args(["-TERM", &st.pid.to_string()])
                    .output();
                for _ in 0..10 {
                    if !pid_is_alive(st.pid) {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(250)).await;
                }
                if pid_is_alive(st.pid) {
                    let _ = win_proc::hidden_cmd("kill")
                        .args(["-KILL", &st.pid.to_string()])
                        .output();
                }
            }
        }
        // Force-stop any surviving managed descendant (e.g. engine child behind python.exe).
        for p in managed_before {
            if pid_is_alive(p) {
                #[cfg(windows)]
                let _ = win_proc::hidden_cmd("taskkill")
                    .args(["/PID", &p.to_string(), "/T", "/F"])
                    .output();
                #[cfg(not(windows))]
                let _ = win_proc::hidden_cmd("kill")
                    .args(["-KILL", &p.to_string()])
                    .output();
            }
        }
        let _ = std::fs::remove_file(home.daemon_state_file());
    }
    // Brief settle so Windows reaps exited handles cleanly.
    tokio::time::sleep(Duration::from_millis(500)).await;
    Ok(status_daemon(home).await)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_port_available_rejects_bound_port_and_accepts_free() {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let err = check_port_available(port).unwrap_err();
        assert_eq!(
            err,
            format!("Port {port} is already in use by another process")
        );
        drop(listener);
        assert!(check_port_available(port).is_ok());
    }

    #[test]
    fn partition_separates_managed_tree_from_orphans() {
        let mut parent_of = HashMap::new();
        parent_of.insert(101, 100); // 101 child of root 100
        parent_of.insert(102, 101); // 102 grandchild of root 100
        parent_of.insert(200, 1); // unrelated process tree

        let all = vec![100, 101, 102, 200];
        let (managed, orphans) = partition_tempest_pids(&all, Some(100), &parent_of);
        assert_eq!(managed, vec![100, 101, 102]);
        assert_eq!(orphans, vec![200]);
    }

    #[test]
    fn partition_without_root_marks_all_as_orphans() {
        let parent_of = HashMap::new();
        let all = vec![10, 20, 30];
        let (managed, orphans) = partition_tempest_pids(&all, None, &parent_of);
        assert!(managed.is_empty());
        assert_eq!(orphans, vec![10, 20, 30]);
    }

    #[test]
    fn partition_root_not_in_list_still_classifies_descendants() {
        let mut parent_of = HashMap::new();
        parent_of.insert(101, 100);
        let all = vec![101, 102];
        let (managed, orphans) = partition_tempest_pids(&all, Some(100), &parent_of);
        // 101 descends from root 100 (not itself listed) -> managed; 102 has no parent -> orphan.
        assert_eq!(managed, vec![101]);
        assert_eq!(orphans, vec![102]);
    }

    #[test]
    fn partition_dedupes_and_sorts() {
        let parent_of = HashMap::new();
        let all = vec![30, 10, 30, 10];
        let (managed, orphans) = partition_tempest_pids(&all, None, &parent_of);
        assert!(managed.is_empty());
        assert_eq!(orphans, vec![10, 30]);
    }

    #[test]
    fn partition_is_cycle_safe() {
        let mut parent_of = HashMap::new();
        parent_of.insert(1, 2);
        parent_of.insert(2, 1); // cycle 1 <-> 2
        let all = vec![1, 2, 3];
        let (managed, orphans) = partition_tempest_pids(&all, Some(99), &parent_of);
        assert!(managed.is_empty());
        assert_eq!(orphans, vec![1, 2, 3]);
    }

    #[test]
    fn partition_zero_root_treated_as_no_root() {
        let parent_of = HashMap::new();
        let all = vec![5];
        let (managed, orphans) = partition_tempest_pids(&all, Some(0), &parent_of);
        assert!(managed.is_empty());
        assert_eq!(orphans, vec![5]);
    }

    #[test]
    fn daemon_logs_missing_file_empty_and_truncates_to_last_60() {
        // Missing file -> empty tail via the file helper.
        let missing = std::env::temp_dir().join(format!(
            "tempest_daemon_logs_missing_{}_nope.log",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&missing);
        assert_eq!(tail_lines_from_file(&missing, DAEMON_LOG_TAIL_LINES), "");

        let root = std::env::temp_dir().join(format!("tempest_daemon_logs_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let home = TempestHome::from_override(Some(&root));
        home.ensure_layout().unwrap();
        let (log_out, log_err) = daemon_log_paths(&home);
        let out_lines: Vec<String> = (1..=65).map(|i| format!("line-{i}")).collect();
        std::fs::write(&log_out, out_lines.join("\n")).unwrap();
        std::fs::write(&log_err, "err-1\nerr-2\nerr-3\n").unwrap();

        // >60 lines keeps only the last 60.
        let tailed = tail_lines_from_file(&log_out, DAEMON_LOG_TAIL_LINES);
        assert_eq!(tailed.lines().count(), 60);
        assert_eq!(tailed.lines().next().unwrap(), "line-6");
        assert_eq!(tailed.lines().last().unwrap(), "line-65");

        let logs = read_daemon_logs_with(
            &home,
            "AMD Radeon RX 9070 XT".to_string(),
            "gfx1201".to_string(),
            "isolated".to_string(),
        );
        assert_eq!(logs.stdout_tail, tailed);
        assert_eq!(logs.stderr_tail, "err-1\nerr-2\nerr-3");
        assert_eq!(logs.log_out_path, log_out.to_string_lossy().into_owned());
        assert_eq!(logs.log_err_path, log_err.to_string_lossy().into_owned());
        assert_eq!(logs.gpu_name, "AMD Radeon RX 9070 XT");
        assert_eq!(logs.gpu_arch, "gfx1201");
        assert_eq!(logs.rocm_mode, "isolated");
        assert!(logs.summary.contains("gfx1201"));
        assert!(logs.summary.contains("isolated"));

        // Fresh home with no log files -> empty tails via read_daemon_logs.
        let empty_root =
            std::env::temp_dir().join(format!("tempest_daemon_logs_empty_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&empty_root);
        let empty_home = TempestHome::from_override(Some(&empty_root));
        let empty = read_daemon_logs(&empty_home);
        assert_eq!(empty.stdout_tail, "");
        assert_eq!(empty.stderr_tail, "");
        assert!(!empty.log_out_path.is_empty());
        assert!(!empty.log_err_path.is_empty());
        assert!(!empty.summary.is_empty());
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&empty_root);
    }
}
