//! Lazy-start / auto-wind-down reverse proxy daemon (`127.0.0.1:11435` -> internal `:11436`).
//! - Idles at 0 MiB VRAM (~6 MiB RAM) until any client talks to `:11435`.
//! - Lazily spawns the configured engine with `CREATE_NO_WINDOW` (zero terminal flash).
//! - Winds down automatically after `idle_timeout_secs` (default 300s = 5 min) of inactivity.

use crate::win_proc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{self, AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::process::Child;

pub const PUBLIC_PROXY_PORT: u16 = 11434;
pub const QWEN_PORT: u16 = 11435;
pub const GLIMMER_PORT: u16 = 11436;
pub const EMPTY_CATALOG_MSG: &str =
    "No models installed — add a .basalt or .caldera pack in Models";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DaemonPhase {
    Idle,
    Starting,
    Ready,
    Stopping,
}

#[derive(Debug, Clone)]
pub struct LaunchRecipe {
    pub backend_exe: String,
    pub backend_style: String, // "basalt" | "strata" | "llamacpp"
    pub model_id: String,
    pub model_name: String,
    pub model_path: String,
    pub config_path: Option<String>,
    pub ctx_tokens: u64,
    pub kv_format: String,
    pub budget_gib: String,
    pub vision_mode: String,
    pub spec_tokens: u32,
    pub backend_port: u16,
    pub pass_budget: bool,
    pub env: std::collections::BTreeMap<String, String>,
    pub extra_args: Vec<String>,
}

impl Default for LaunchRecipe {
    fn default() -> Self {
        Self {
            backend_exe: "tempest.exe".into(),
            backend_style: "basalt".into(),
            model_id: "qwen4-35b-a3b".into(),
            model_name: "Swift-Qwen4-35B-A3B NVFP4".into(),
            model_path: String::new(),
            config_path: None,
            ctx_tokens: 65_536,
            kv_format: "nvfp4".into(),
            budget_gib: "10".into(),
            vision_mode: "dynamic".into(),
            spec_tokens: 8,
            backend_port: QWEN_PORT,
            pass_budget: true,
            env: std::collections::BTreeMap::from([("BASALT_KRATER_MOE".into(), "1".into())]),
            extra_args: vec![],
        }
    }
}

#[derive(Debug, Clone)]
pub struct DaemonSnapshot {
    pub phase: DaemonPhase,
    pub active_requests: usize,
    pub active_pi_sessions: usize,
    pub idle_timeout_secs: u64,
    pub seconds_until_unload: Option<u64>,
    pub proxy_bound: bool,
    pub last_event: String,
    pub backend_port: u16,
    pub model_name: String,
}

struct DaemonInner {
    phase: DaemonPhase,
    active_requests: usize,
    active_pi_sessions: usize,
    idle_timeout_secs: u64,
    attach_model_to_app: bool,
    last_activity: Instant,
    proxy_port: u16,
    proxy_bound: bool,
    last_event: String,
    recipe: LaunchRecipe,
    catalog: Vec<LaunchRecipe>,
    show_requested: bool,
    child: Option<Child>,
}

#[derive(Clone)]
pub struct DaemonHandle {
    inner: Arc<Mutex<DaemonInner>>,
}

impl DaemonHandle {
    pub fn new(recipe: LaunchRecipe) -> Self {
        Self {
            inner: Arc::new(Mutex::new(DaemonInner {
                phase: DaemonPhase::Idle,
                active_requests: 0,
                active_pi_sessions: 0,
                idle_timeout_secs: 300, // 5 min default
                attach_model_to_app: true,
                last_activity: Instant::now(),
                proxy_port: PUBLIC_PROXY_PORT,
                proxy_bound: false,
                last_event: format!("Lazy router armed on :{PUBLIC_PROXY_PORT} (0 MiB VRAM)"),
                catalog: vec![recipe.clone()],
                show_requested: false,
                recipe,
                child: None,
            })),
        }
    }

    pub fn take_show_request(&self) -> bool {
        if let Ok(mut g) = self.inner.lock() {
            let v = g.show_requested;
            g.show_requested = false;
            v
        } else {
            false
        }
    }

    pub fn set_catalog(&self, recipes: Vec<LaunchRecipe>) {
        if let Ok(mut g) = self.inner.lock() {
            g.catalog = recipes;
        }
    }

    pub fn set_proxy_port(&self, port: u16) {
        let mut g = self.inner.lock().expect("DaemonHandle mutex poisoned");
        g.proxy_port = port;
        g.last_event = format!("Lazy router armed on :{port} (0 MiB VRAM)");
    }

    pub fn update_recipe(&self, recipe: LaunchRecipe) {
        if let Ok(mut g) = self.inner.lock() {
            g.recipe = recipe;
        }
    }

    pub fn set_idle_timeout(&self, secs: u64) {
        if let Ok(mut g) = self.inner.lock() {
            g.idle_timeout_secs = secs;
            g.last_activity = Instant::now();
            g.last_event = if secs == 0 {
                "Auto-unload disabled (Always On)".into()
            } else {
                format!("Idle wind-down set to {} min", secs / 60)
            };
        }
    }

    pub fn set_attach_model_to_app(&self, enabled: bool) {
        let mut g = self.inner.lock().expect("DaemonHandle mutex poisoned");
        g.attach_model_to_app = enabled;
    }

    pub fn attach_model_to_app(&self) -> bool {
        self.inner
            .lock()
            .expect("DaemonHandle mutex poisoned")
            .attach_model_to_app
    }

    pub fn set_active_pi_sessions(&self, count: usize) {
        if let Ok(mut g) = self.inner.lock() {
            g.active_pi_sessions = count;
            if count > 0 {
                g.last_activity = Instant::now();
            }
        }
    }

    pub fn snapshot(&self) -> DaemonSnapshot {
        let g = self.inner.lock().unwrap();
        let remaining = if g.phase == DaemonPhase::Ready
            && g.idle_timeout_secs > 0
            && g.active_requests == 0
            && g.active_pi_sessions == 0
        {
            let elapsed = g.last_activity.elapsed().as_secs();
            Some(g.idle_timeout_secs.saturating_sub(elapsed))
        } else {
            None
        };
        DaemonSnapshot {
            phase: g.phase,
            active_requests: g.active_requests,
            active_pi_sessions: g.active_pi_sessions,
            idle_timeout_secs: g.idle_timeout_secs,
            seconds_until_unload: remaining,
            proxy_bound: g.proxy_bound,
            last_event: g.last_event.clone(),
            backend_port: g.recipe.backend_port,
            model_name: g.recipe.model_name.clone(),
        }
    }

    /// Starts the background TCP lazy-proxy on `:11435` and the 5s inactivity watchdog.
    pub fn start_background_tasks(&self) {
        let proxy_handle = self.clone();
        tokio::spawn(async move {
            run_proxy_loop(proxy_handle).await;
        });

        let watch_handle = self.clone();
        tokio::spawn(async move {
            run_watchdog_loop(watch_handle).await;
        });
    }

    /// Manually wakes the backend engine immediately (e.g. clicking "Wake / Load").
    pub async fn ensure_ready(&self) -> Result<(), String> {
        let target_port = {
            let g = self.inner.lock().unwrap();
            g.recipe.backend_port
        };
        if matches!(backend_health_state(target_port).await, HealthState::Loaded) {
            if let Ok(mut g) = self.inner.lock() {
                g.phase = DaemonPhase::Ready;
                g.last_activity = Instant::now();
                if g.child.is_none() {
                    g.last_event = format!(
                        "Attached to running {} on :{}",
                        g.recipe.model_name, target_port
                    );
                }
            }
            return Ok(());
        }

        let recipe = {
            let mut g = self.inner.lock().unwrap();
            if g.phase == DaemonPhase::Starting {
                None
            } else {
                g.phase = DaemonPhase::Starting;
                g.last_event = format!("Checking VRAM & RAM headroom for {}…", g.recipe.model_name);
                Some(g.recipe.clone())
            }
        };

        // Double-Wake: a second caller while `Starting` must wait on the
        // owner's phase transition instead of polling /health (which can
        // still report a stale previous engine as Loaded) or resetting
        // the phase when its own 90s window expires.
        if recipe.is_none() {
            for _ in 0..180 {
                let phase = self.inner.lock().unwrap().phase;
                match phase {
                    DaemonPhase::Ready => return Ok(()),
                    DaemonPhase::Idle | DaemonPhase::Stopping => {
                        return Err("Backend start was cancelled or failed".into())
                    }
                    DaemonPhase::Starting => {}
                }
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
            return Err("Backend did not become healthy within 90s".into());
        }

        let mut headroom_note = String::new();
        if let Some(r) = recipe {
            let note = tokio::task::spawn_blocking({
                let r = r.clone();
                move || check_memory_headroom(&r)
            })
            .await
            .ok()
            .flatten();
            if let Some(n) = note {
                headroom_note = format!(" · {n}");
                if let Ok(mut g) = self.inner.lock() {
                    g.last_event = format!("Waking {} on :{} ({n})…", r.model_name, target_port);
                }
            } else if let Ok(mut g) = self.inner.lock() {
                g.last_event = format!("Waking {} on :{}…", r.model_name, target_port);
            }

            // One GPU holds one engine: stop any competing or stale engine on EITHER port
            // before spawning so two 30B+ models never coexist and spill to SSD.
            let any_port_busy =
                port_in_use(target_port) || port_in_use(QWEN_PORT) || port_in_use(GLIMMER_PORT);
            if any_port_busy {
                if let Ok(mut g) = self.inner.lock() {
                    g.last_event = format!(
                        "Stopping previous/stale engine before waking {}…",
                        r.model_name
                    );
                }
                win_proc::stop_engine_processes();
                for _ in 0..20 {
                    if !port_in_use(QWEN_PORT)
                        && !port_in_use(GLIMMER_PORT)
                        && !port_in_use(target_port)
                    {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(250)).await;
                }
                tokio::time::sleep(Duration::from_millis(400)).await;
            }

            // Close mid-Wake: `unload_now` may have run while we were
            // probing / clearing ports. Do not spawn after it.
            if self.inner.lock().unwrap().phase != DaemonPhase::Starting {
                return Err("Backend start was cancelled by unload".into());
            }

            match spawn_backend(&r, target_port) {
                Ok(mut child) => {
                    let attach = self
                        .inner
                        .lock()
                        .expect("DaemonHandle mutex poisoned")
                        .attach_model_to_app;
                    if attach {
                        if let Err(e) = win_proc::attach_child_to_kill_job(&child) {
                            let _ = child.kill().await;
                            let _ = child.wait().await;
                            let mut g = self.inner.lock().expect("DaemonHandle mutex poisoned");
                            g.phase = DaemonPhase::Idle;
                            g.last_event = format!("Job attach failed: {e}");
                            return Err(format!(
                                "Failed to attach model process to Tempest job object: {e}"
                            ));
                        }
                    }
                    // Re-check under the same lock that stores the child:
                    // an unload that slipped in after spawn must not leave
                    // an untracked (unkillable) child behind.
                    let mut orphaned = Some(child);
                    {
                        let mut g = self.inner.lock().expect("DaemonHandle mutex poisoned");
                        if g.phase == DaemonPhase::Starting {
                            g.child = orphaned.take();
                        }
                    }
                    if let Some(mut child) = orphaned {
                        let _ = child.kill().await;
                        let _ = child.wait().await;
                        win_proc::stop_engine_processes();
                        return Err("Backend start was cancelled by unload".into());
                    }
                }
                Err(e) => {
                    if let Ok(mut g) = self.inner.lock() {
                        g.phase = DaemonPhase::Idle;
                        g.last_event = format!("Spawn failed: {e}");
                    }
                    return Err(e);
                }
            }
        }

        // Poll internal /health up to 90 seconds while model loads
        for _ in 0..180 {
            let mut exited_msg: Option<String> = None;
            if let Ok(mut g) = self.inner.lock() {
                if let Some(child) = g.child.as_mut() {
                    if let Ok(Some(status)) = child.try_wait() {
                        g.child = None;
                        g.phase = DaemonPhase::Idle;
                        let detail = read_last_error_line()
                            .unwrap_or_else(|| format!("exited with status {status}"));
                        let msg = format!("Load failed: {detail}");
                        g.last_event = msg.clone();
                        exited_msg = Some(msg);
                    }
                }
            }
            if let Some(msg) = exited_msg {
                // Root is dead but descendants may survive: clean them.
                win_proc::stop_engine_processes();
                return Err(msg);
            }
            match backend_health_state(target_port).await {
                HealthState::Loaded => {
                    let recipe_for_spill = {
                        let mut g = self.inner.lock().unwrap();
                        g.phase = DaemonPhase::Ready;
                        g.last_activity = Instant::now();
                        g.last_event = format!(
                            "{} ready on :{}{} (checking VRAM spill…)",
                            g.recipe.model_name, target_port, headroom_note
                        );
                        g.recipe.clone()
                    };
                    let spill_note =
                        tokio::task::spawn_blocking(move || check_vram_spill(&recipe_for_spill))
                            .await
                            .ok()
                            .flatten();
                    if let Ok(mut g) = self.inner.lock() {
                        if g.phase == DaemonPhase::Ready {
                            let suffix = spill_note.map(|s| format!(" · {s}")).unwrap_or_default();
                            g.last_event = format!(
                                "{} ready on :{}{}",
                                g.recipe.model_name, target_port, suffix
                            );
                        }
                    }
                    return Ok(());
                }
                HealthState::Loading(msg) => {
                    if !msg.is_empty() {
                        if let Ok(mut g) = self.inner.lock() {
                            if g.phase == DaemonPhase::Starting {
                                g.last_event = format!("Loading {}: {msg}", g.recipe.model_name);
                            }
                        }
                    }
                }
                HealthState::Offline => {}
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }

        // Timeout must not leave a still-loading engine running: take
        // and kill the child (plus descendants), then go Idle.
        let taken = self.inner.lock().unwrap().child.take();
        if let Some(mut child) = taken {
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
        win_proc::stop_engine_processes();
        if let Ok(mut g) = self.inner.lock() {
            g.phase = DaemonPhase::Idle;
            g.last_event = "Backend startup timed out waiting for /health".into();
        }
        Err("Backend did not become healthy within 90s".into())
    }

    /// Unloads the backend engine immediately to reclaim 100% of VRAM and RAM.
    pub async fn unload_now(&self, reason: &str) {
        let mut child_opt = None;
        if let Ok(mut g) = self.inner.lock() {
            g.phase = DaemonPhase::Stopping;
            g.last_event = format!("Unloading engine ({reason})…");
            child_opt = g.child.take();
        }

        if let Some(mut child) = child_opt {
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
        win_proc::stop_engine_processes();

        if let Ok(mut g) = self.inner.lock() {
            g.phase = DaemonPhase::Idle;
            g.last_event = format!("Idle · 0 MiB VRAM ({reason})");
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum HealthState {
    Offline,
    Loading(String),
    Loaded,
}

fn parse_health_response(status_code: u16, body: Option<&serde_json::Value>) -> HealthState {
    if status_code == 503 {
        let msg = body
            .and_then(|v| v["message"].as_str())
            .unwrap_or("")
            .to_string();
        return HealthState::Loading(msg);
    }
    if !(200..300).contains(&status_code) {
        return HealthState::Offline;
    }
    if let Some(v) = body {
        if let Some(loaded) = v.get("loaded").and_then(|x| x.as_bool()) {
            if !loaded {
                let msg = v["message"].as_str().unwrap_or("").to_string();
                return HealthState::Loading(msg);
            }
        }
    }
    HealthState::Loaded
}

fn shared_health_client() -> Option<&'static reqwest::Client> {
    static CLIENT: std::sync::OnceLock<Option<reqwest::Client>> = std::sync::OnceLock::new();
    CLIENT
        .get_or_init(|| {
            reqwest::Client::builder()
                .timeout(Duration::from_millis(600))
                .pool_max_idle_per_host(2)
                .pool_idle_timeout(Duration::from_secs(30))
                .build()
                .ok()
        })
        .as_ref()
}

async fn backend_health_state(port: u16) -> HealthState {
    let Some(client) = shared_health_client() else {
        return HealthState::Offline;
    };
    let url = format!("http://127.0.0.1:{port}/health");
    let resp = match client.get(&url).send().await {
        Ok(r) => r,
        Err(_) => return HealthState::Offline,
    };
    let code = resp.status().as_u16();
    let body = resp.json::<serde_json::Value>().await.ok();
    parse_health_response(code, body.as_ref())
}

pub async fn probe_live_backend(ports: &[u16]) -> Option<(u16, String)> {
    let client = shared_health_client()?;
    for &port in ports {
        let url = format!("http://127.0.0.1:{port}/metrics");
        let resp = match client.get(&url).send().await {
            Ok(r) if r.status().is_success() => r,
            _ => continue,
        };
        let Ok(v) = resp.json::<serde_json::Value>().await else {
            continue;
        };
        let model = v["engine"]["model"]
            .as_str()
            .unwrap_or("")
            .trim()
            .to_string();
        return Some((port, model));
    }
    None
}

fn extract_last_error_line(content: &str) -> Option<String> {
    let line = content
        .lines()
        .rev()
        .find(|l| l.to_ascii_lowercase().contains("error:"))?;
    let trimmed = line
        .trim()
        .trim_start_matches("[server]")
        .trim()
        .trim_start_matches("error:")
        .trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn read_last_error_line() -> Option<String> {
    let log_dir = crate::settings::tempest_log_dir();
    for name in ["server.out", "server.err"] {
        let path = log_dir.join(name);
        if let Ok(content) = std::fs::read_to_string(&path) {
            if let Some(err) = extract_last_error_line(&content) {
                return Some(err);
            }
        }
    }
    None
}

fn rewrite_ctx_in_json(raw: &str, ctx_tokens: u64) -> Option<String> {
    if ctx_tokens == 0 {
        return None;
    }
    let mut val = serde_json::from_str::<serde_json::Value>(raw).ok()?;
    let current = val
        .get("models")
        .and_then(|m| m.get(0))
        .and_then(|m0| m0.get("max-context"))
        .and_then(|x| x.as_u64())?;
    if current == ctx_tokens {
        return None;
    }
    val.get_mut("models")?.get_mut(0)?["max-context"] = serde_json::json!(ctx_tokens);
    serde_json::to_string_pretty(&val).ok()
}

fn maybe_write_ctx_override_config(base_cfg: &str, ctx_tokens: u64) -> String {
    let Ok(raw) = std::fs::read_to_string(base_cfg) else {
        return base_cfg.to_string();
    };
    let Some(json) = rewrite_ctx_in_json(&raw, ctx_tokens) else {
        return base_cfg.to_string();
    };
    let log_dir = crate::settings::tempest_log_dir();
    let _ = std::fs::create_dir_all(&log_dir);
    let stem = std::path::Path::new(base_cfg)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let out_path = log_dir.join(format!("{stem}-runtime.json"));
    if std::fs::write(&out_path, json).is_ok() {
        out_path.to_string_lossy().to_string()
    } else {
        base_cfg.to_string()
    }
}

fn format_headroom_note(free_ram_gib: f64, other_vram_mib: f64, budget_gib: f64) -> String {
    let mut warns = Vec::new();
    if other_vram_mib >= 3072.0 {
        warns.push(format!(
            "VRAM tight: {:.1} GiB used by other apps",
            other_vram_mib / 1024.0
        ));
    }
    if free_ram_gib < budget_gib + 3.5 {
        warns.push(format!(
            "RAM tight: {free_ram_gib:.1} GiB free (want ~{:.1} GiB)",
            budget_gib + 3.5
        ));
    }
    if warns.is_empty() {
        format!(
            "headroom OK: {free_ram_gib:.1} GiB RAM free, {:.1} GiB other VRAM",
            other_vram_mib / 1024.0
        )
    } else {
        warns.join(" · ")
    }
}

fn format_spill_note(model_id: &str, over_mib: f64, eng_shared_mib: f64) -> Option<String> {
    let is_glimmer = model_id.to_ascii_lowercase().contains("glimmer");
    let warn_over: f64 = if is_glimmer { 512.0 } else { 1024.0 };
    // Only warn on actual WDDM dedicated VRAM overcommit across the adapter.
    // MoE models (like Qwen4 35B) intentionally place 8-12+ GiB of experts in system RAM.
    if over_mib >= warn_over {
        Some(format!(
            "VRAM SPILL ~{:.2} GiB overcommitted (close GPU apps)",
            over_mib / 1024.0
        ))
    } else if eng_shared_mib > 0.0 {
        Some(format!(
            "VRAM OK (~{:.2} GiB in RAM tier)",
            eng_shared_mib / 1024.0
        ))
    } else {
        None
    }
}

/// Pre-flight bind check: fails immediately when `port` is occupied by a
/// foreign server (e.g. Ollama) instead of spawning a doomed child.
/// Callers that attach to an already-`Loaded` backend return before
/// reaching `spawn_backend`, so this never blocks a legitimate attach.
fn check_port_available(port: u16) -> Result<(), String> {
    std::net::TcpListener::bind(("127.0.0.1", port))
        .map_err(|_| format!("Port {port} is already in use by another process"))?;
    Ok(())
}

fn port_in_use(port: u16) -> bool {
    use std::net::{SocketAddr, TcpStream as StdTcp};
    let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
    StdTcp::connect_timeout(&addr, Duration::from_millis(150)).is_ok()
}

pub fn build_serve_args(
    recipe: &LaunchRecipe,
    port: u16,
    effective_cfg: Option<&str>,
) -> Vec<String> {
    if recipe.backend_style == "llamacpp" {
        return vec![
            "-m".into(),
            recipe.model_path.clone(),
            "--host".into(),
            "127.0.0.1".into(),
            "--port".into(),
            port.to_string(),
            "-c".into(),
            recipe.ctx_tokens.to_string(),
        ];
    }
    let mut args = vec!["serve".to_string()];
    if let Some(cfg) = effective_cfg {
        args.extend(["--config".into(), cfg.to_string()]);
    } else {
        args.extend(["--model".into(), recipe.model_path.clone()]);
        if recipe.ctx_tokens > 0
            && !recipe
                .extra_args
                .iter()
                .any(|a| a == "--max-context" || a.starts_with("--max-context="))
        {
            args.extend(["--max-context".into(), recipe.ctx_tokens.to_string()]);
        }
    }
    args.extend([
        "--host".into(),
        "127.0.0.1".into(),
        "--port".into(),
        port.to_string(),
        "--health-loading".into(),
        "503".into(),
    ]);
    if recipe.vision_mode != "off" {
        let vis = if recipe.vision_mode == "cpu" {
            "cpu"
        } else {
            "dynamic"
        };
        args.extend(["--vision".into(), vis.into(), "--media-cache".into()]);
    }
    args.extend([
        "--fit-max-tokens".into(),
        "--kv".into(),
        recipe.kv_format.clone(),
        "--spec".into(),
        recipe.spec_tokens.to_string(),
    ]);
    if recipe.pass_budget && !recipe.budget_gib.trim().is_empty() {
        args.extend([
            "--resident-budget-gib".into(),
            recipe.budget_gib.trim().into(),
        ]);
    }
    args.extend(recipe.extra_args.iter().cloned());
    args
}

fn resolve_backend_env(recipe: &LaunchRecipe) -> Vec<(String, String)> {
    if recipe.backend_style == "llamacpp" {
        return Vec::new();
    }
    recipe
        .env
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

fn check_memory_headroom(recipe: &LaunchRecipe) -> Option<String> {
    #[cfg(not(windows))]
    {
        let _ = recipe;
        return None;
    }
    #[cfg(windows)]
    {
        let script = r#"
$os = Get-CimInstance Win32_OperatingSystem
$freeRam = [math]::Round($os.FreePhysicalMemory / 1MB, 1)
$otherMiB = 0.0
try {
  $skip = @('tempest','basalt','caldera','strata','strata-glimmer','strata-vision','llama-server')
  $samples = (Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction Stop).CounterSamples
  foreach ($s in $samples) {
    if ($s.CookedValue -le 0) { continue }
    if ($s.InstanceName -match '^pid_(\d+)_') {
      $p = Get-Process -Id ([int]$Matches[1]) -ErrorAction SilentlyContinue
      if ($p -and ($skip -contains $p.Name.ToLowerInvariant())) { continue }
      $otherMiB += $s.CookedValue / 1MB
    }
  }
} catch {}
Write-Output ("{0:F1}|{1:F0}" -f $freeRam, $otherMiB)
"#;
        let out = win_proc::hidden_cmd("powershell")
            .args(["-NoProfile", "-Command", script])
            .output()
            .ok()?;
        let line = String::from_utf8_lossy(&out.stdout).trim().to_string();
        let mut parts = line.split('|');
        let free_ram_gib: f64 = parts.next()?.parse().ok()?;
        let other_vram_mib: f64 = parts.next()?.parse().ok()?;
        let budget: f64 = recipe.budget_gib.trim().parse().unwrap_or(10.0);
        Some(format_headroom_note(free_ram_gib, other_vram_mib, budget))
    }
}

fn check_vram_spill(recipe: &LaunchRecipe) -> Option<String> {
    #[cfg(not(windows))]
    {
        let _ = recipe;
        return None;
    }
    #[cfg(windows)]
    {
        let script = r#"
try {
  $procDed = (Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction Stop).CounterSamples
  $adaptDed = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction Stop).CounterSamples
  $procShd = (Get-Counter '\GPU Process Memory(*)\Shared Usage' -ErrorAction Stop).CounterSamples
  $topAdapt = $adaptDed | Sort-Object CookedValue -Descending | Select-Object -First 1
  if (-not $topAdapt -or $topAdapt.CookedValue -le 0) { exit 0 }
  $luid = $topAdapt.InstanceName
  $adaptMiB = $topAdapt.CookedValue / 1MB
  $procSumMiB = (($procDed | Where-Object { $_.InstanceName -like "*$luid*" } | Measure-Object CookedValue -Sum).Sum) / 1MB
  $overMiB = [math]::Max(0, $procSumMiB - $adaptMiB)
  $engPids = @(Get-Process -Name tempest,basalt -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id)
  $engShdMiB = 0.0
  foreach ($s in $procShd) {
    if ($s.InstanceName -match '^pid_(\d+)_' -and $s.InstanceName -like "*$luid*") {
      if ($engPids -contains [int]$Matches[1]) { $engShdMiB += $s.CookedValue / 1MB }
    }
  }
  Write-Output ("{0:F0}|{1:F0}" -f $overMiB, $engShdMiB)
} catch {}
"#;
        let out = win_proc::hidden_cmd("powershell")
            .args(["-NoProfile", "-Command", script])
            .output()
            .ok()?;
        let line = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if line.is_empty() {
            return None;
        }
        let mut parts = line.split('|');
        let over_mib: f64 = parts.next()?.parse().ok()?;
        let eng_shared_mib: f64 = parts.next()?.parse().ok()?;
        format_spill_note(&recipe.model_id, over_mib, eng_shared_mib)
    }
}

fn rocm_path_prefix(backend_exe: &str) -> Option<String> {
    let mut candidates = Vec::new();
    let exe_path = std::path::Path::new(backend_exe);
    // e.g. ...\llm\caldera-tempest\bin\tempest.exe -> ...\llm\.rocm-win
    for anc in exe_path.ancestors().take(4) {
        let rocm = anc.join(".rocm-win");
        if rocm.is_dir() {
            candidates.push(rocm);
            break;
        }
    }
    if candidates.is_empty() {
        if let Some(env_rocm) = std::env::var_os("ROCM_PATH") {
            let p = std::path::PathBuf::from(env_rocm);
            if p.is_dir() {
                candidates.push(p);
            }
        }
    }
    let rocm_root = candidates.into_iter().next()?;
    let sp = rocm_root.join("Lib").join("site-packages");
    let dirs = [
        rocm_root.join("Scripts"),
        sp.join("_rocm_sdk_core").join("bin"),
        sp.join("_rocm_sdk_libraries").join("bin"),
        sp.join("_rocm_sdk_libraries_custom").join("bin"),
        sp.join("_rocm_sdk_devel").join("bin"),
    ];
    let existing: Vec<String> = dirs
        .into_iter()
        .filter(|d| d.is_dir())
        .map(|d| d.to_string_lossy().to_string())
        .collect();
    if existing.is_empty() {
        return None;
    }
    let sep = if cfg!(windows) { ";" } else { ":" };
    let current = std::env::var("PATH").unwrap_or_default();
    Some(format!("{}{sep}{current}", existing.join(sep)))
}

/// True when `dir` contains a sibling `amdhip64_*.dll` next to a backend exe.
pub fn has_amdhip_dll(dir: &std::path::Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|e| {
        let name = e.file_name().to_string_lossy().to_ascii_lowercase();
        name.starts_with("amdhip64_") && name.ends_with(".dll")
    })
}

/// Chooses the exe to spawn in `isolated` mode: the installed isolated
/// `<TEMPEST_HOME>\runtime\bin\tempest.exe` when present, else the recipe exe.
/// Errors clearly (instead of letting Windows pop a missing-DLL modal) when
/// neither an isolated runtime nor a sibling `amdhip64_*.dll` is available.
pub fn choose_backend_exe(
    home: &crate::core::home::TempestHome,
    rocm_mode: &str,
    recipe_exe: &str,
) -> Result<String, String> {
    if rocm_mode != "isolated" {
        return Ok(recipe_exe.to_string());
    }
    let status = crate::core::runtime::inspect_runtime(home, rocm_mode);
    if let Some(exe) = status
        .exe_path
        .filter(|p| std::path::Path::new(p).is_file())
    {
        return Ok(exe);
    }
    let exe_dir = std::path::Path::new(recipe_exe).parent();
    if exe_dir.map(has_amdhip_dll).unwrap_or(false) {
        return Ok(recipe_exe.to_string());
    }
    Err(format!(
        "No isolated runtime installed and no amdhip64_*.dll beside {recipe_exe}; install the isolated runtime (Settings > Setup Wizard) before Wake, otherwise Windows would show a missing-DLL System Error."
    ))
}

/// Computes `(unset_vars, env_entries)` for `spawn_backend` according to `rocm_mode`.
/// In `isolated` mode, delegates to `resolve_runtime_env` (which strips external
/// ROCm/TheRock/HIP from `PATH` and prepends `<home>\tools\python`,
/// `<home>\runtime\bin`, and `<home>\runtime`), ensures the chosen exe's
/// directory is on `PATH`, and unsets `ROCM_PATH`/`HIP_PATH*`/tensile/device
/// overrides (including `PYTHONHOME`/`PYTHONPATH` when no `serve\` dir exists).
fn resolve_spawn_rocm_env(
    home: &crate::core::home::TempestHome,
    backend_exe: &str,
    rocm_mode: &str,
    base_path: &str,
    inherited_keys: impl IntoIterator<Item = String>,
) -> (Vec<String>, Vec<(String, String)>) {
    if rocm_mode == "isolated" {
        let unset = crate::core::runtime::isolated_rocm_unset_vars(inherited_keys);
        let mut env_entries =
            crate::core::runtime::resolve_runtime_env(home, "isolated", base_path, None);
        // Ensure the chosen exe's directory is on PATH (runtime\bin already
        // is when resolve_runtime_env found it, but a fallback exe elsewhere
        // still needs its sibling DLL directory first).
        if let Some(exe_dir) = std::path::Path::new(backend_exe)
            .parent()
            .filter(|p| p.is_dir())
            .map(|p| p.to_string_lossy().to_string())
        {
            let sep = if cfg!(windows) { ";" } else { ":" };
            let norm = |s: &str| {
                s.trim()
                    .trim_matches('"')
                    .replace('\\', "/")
                    .to_ascii_lowercase()
            };
            let already = env_entries.iter().any(|(k, v)| {
                k == "PATH" && v.split(sep).any(|entry| norm(entry) == norm(&exe_dir))
            });
            if !already {
                match env_entries.iter_mut().find(|(k, _)| k == "PATH") {
                    Some((_, path)) => {
                        *path = if path.is_empty() {
                            exe_dir
                        } else {
                            format!("{exe_dir}{sep}{path}")
                        };
                    }
                    None => env_entries.insert(0, ("PATH".into(), exe_dir)),
                }
            }
        }
        return (unset, env_entries);
    }
    // Non-isolated: keep legacy .rocm-win PATH prefix, but still drop
    // poisoned interpreter search paths (recipe env may re-set them).
    let mut env_entries = Vec::new();
    if let Some(p) = rocm_path_prefix(backend_exe) {
        env_entries.push(("PATH".into(), p));
    }
    (
        vec!["PYTHONPATH".to_string(), "PYTHONHOME".to_string()],
        env_entries,
    )
}

fn spawn_backend(recipe: &LaunchRecipe, port: u16) -> Result<Child, String> {
    if recipe.model_path.trim().is_empty() && recipe.config_path.is_none() {
        return Err(EMPTY_CATALOG_MSG.into());
    }
    check_port_available(port)?;

    let home = crate::core::home::TempestHome::default();
    let rocm_mode = recipe
        .env
        .get("TEMPEST_ROCM_MODE")
        .cloned()
        .unwrap_or_else(|| {
            crate::core::config::load_config(&home)
                .map(|c| c.rocm_mode)
                .unwrap_or_else(|_| "isolated".into())
        });
    // Prefer the isolated runtime exe; fail readable instead of a missing-DLL modal.
    let backend_exe = choose_backend_exe(&home, &rocm_mode, &recipe.backend_exe)?;
    let mut cmd = win_proc::hidden_tokio_cmd(&backend_exe);

    let current_path = std::env::var("PATH").unwrap_or_default();
    let (unset_vars, env_entries) = resolve_spawn_rocm_env(
        &home,
        &backend_exe,
        &rocm_mode,
        &current_path,
        std::env::vars().map(|(k, _)| k),
    );
    for key in unset_vars {
        cmd.env_remove(key);
    }
    // Apply ALL runtime entries (PATH, PYTHON, PYTHONPATH when serve\ exists,
    // TEMPEST_ROCM_MODE) after the removals so they win over inherited leaks.
    for (k, v) in env_entries {
        cmd.env(k, v);
    }

    // Run from repo root when executable lives inside `<root>\bin\tempest.exe`.
    let exe_path = std::path::Path::new(&backend_exe);
    if let Some(parent) = exe_path.parent() {
        let workdir = if parent
            .file_name()
            .and_then(|n| n.to_str())
            .map(|n| n.eq_ignore_ascii_case("bin"))
            .unwrap_or(false)
        {
            parent.parent().unwrap_or(parent)
        } else {
            parent
        };
        if workdir.is_dir() {
            cmd.current_dir(workdir);
        }
    }

    // In non-isolated mode the unset list above already dropped poisoned
    // interpreter paths; in isolated mode resolve_runtime_env may have
    // legitimately re-set PYTHONPATH (serve\ present), so do not drop it.
    // Recipe env is applied last and may re-set them intentionally.
    for (k, v) in resolve_backend_env(recipe) {
        cmd.env(k, v);
    }

    let effective_cfg = recipe
        .config_path
        .as_deref()
        .map(|cfg| maybe_write_ctx_override_config(cfg, recipe.ctx_tokens));
    cmd.args(build_serve_args(recipe, port, effective_cfg.as_deref()));

    let log_dir = crate::settings::tempest_log_dir();
    let _ = std::fs::create_dir_all(&log_dir);
    let stdout_cfg = std::fs::File::create(log_dir.join("server.out"))
        .map(std::process::Stdio::from)
        .unwrap_or_else(|_| std::process::Stdio::null());
    let stderr_cfg = std::fs::File::create(log_dir.join("server.err"))
        .map(std::process::Stdio::from)
        .unwrap_or_else(|_| std::process::Stdio::null());

    cmd.stdin(std::process::Stdio::null())
        .stdout(stdout_cfg)
        .stderr(stderr_cfg)
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| format!("Could not launch {backend_exe}: {e}",))
}

fn dedupe_models_for_api(catalog: &[LaunchRecipe]) -> Vec<serde_json::Value> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for r in catalog {
        if seen.insert(r.model_id.to_ascii_lowercase()) {
            out.push(serde_json::json!({
                "id": r.model_id,
                "object": "model",
                "owned_by": "tempest",
                "port": r.backend_port,
            }));
        }
    }
    out
}

pub fn apply_cli_overrides(
    recipe: &mut LaunchRecipe,
    ctx: Option<&str>,
    kv: Option<&str>,
    budget: Option<&str>,
    vision: Option<&str>,
    spec: Option<u32>,
) {
    if let Some(c) = ctx {
        let t = c.trim().to_ascii_uppercase();
        if let Some(num) = t.strip_suffix('K') {
            if let Ok(k) = num.trim().parse::<u64>() {
                recipe.ctx_tokens = k * 1024;
            }
        } else if let Ok(v) = t.parse::<u64>() {
            recipe.ctx_tokens = v;
        }
    }
    if let Some(k) = kv {
        recipe.kv_format = k.trim().to_string();
    }
    if let Some(b) = budget {
        recipe.budget_gib = b.trim().to_string();
    }
    if let Some(v) = vision {
        recipe.vision_mode = v.trim().to_string();
    }
    if let Some(s) = spec {
        recipe.spec_tokens = s;
    }
}

/// Checks if another Tempest instance already owns `:11434`. If so, asks it to either
/// show its window or wake a model with CLI overrides, returning `true` if handled.
pub fn notify_existing_instance(cli: &crate::settings::CliArgs) -> bool {
    use std::io::{Read, Write};
    use std::net::{SocketAddr, TcpStream as StdTcp};

    let addr: SocketAddr = format!("127.0.0.1:{PUBLIC_PROXY_PORT}").parse().unwrap();
    let Ok(mut stream) = StdTcp::connect_timeout(&addr, Duration::from_millis(250)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));

    if stream
        .write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        .is_err()
    {
        return false;
    }
    let mut resp = String::new();
    let _ = stream.read_to_string(&mut resp);
    if !resp.contains("\"router\":true") && !resp.contains("\"router\": true") {
        return false;
    }

    if let Ok(mut s2) = StdTcp::connect_timeout(&addr, Duration::from_millis(400)) {
        if cli.has_wake_request() {
            let body = serde_json::json!({
                "model": cli.model,
                "ctx": cli.ctx,
                "kv": cli.kv,
                "budget": cli.budget,
                "vision": cli.vision,
                "spec": cli.spec,
            })
            .to_string();
            let req = format!(
                "POST /__tempest/wake HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = s2.write_all(req.as_bytes());
        } else if !cli.headless {
            let _ = s2.write_all(b"POST /__tempest/show HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        }
    }
    true
}

fn should_wake_for_request(method: &str, path: &str) -> bool {
    if method != "POST" {
        return false;
    }
    let clean = path.split('?').next().unwrap_or(path);
    matches!(
        clean,
        "/v1/chat/completions"
            | "/v1/completions"
            | "/v1/responses"
            | "/v1/messages"
            | "/chat/completions"
    )
}

fn extract_json_model(body: &[u8]) -> Option<String> {
    let val: serde_json::Value = serde_json::from_slice(body).ok()?;
    val.get("model")?.as_str().map(|s| s.to_string())
}

fn find_recipe_for_model(
    catalog: &[LaunchRecipe],
    current: &LaunchRecipe,
    model: Option<&str>,
) -> Result<LaunchRecipe, String> {
    if catalog.is_empty() {
        return Err(EMPTY_CATALOG_MSG.to_string());
    }
    let Some(m) = model.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(current.clone());
    };
    let lower = m.to_ascii_lowercase();
    if current.model_id.eq_ignore_ascii_case(m) || current.model_name.to_ascii_lowercase() == lower
    {
        return Ok(current.clone());
    }
    if let Some(hit) = catalog
        .iter()
        .find(|r| r.model_id.eq_ignore_ascii_case(m))
        .or_else(|| {
            catalog
                .iter()
                .find(|r| r.model_name.to_ascii_lowercase() == lower)
        })
        .or_else(|| {
            catalog
                .iter()
                .find(|r| r.model_name.to_ascii_lowercase().contains(&lower))
        })
    {
        return Ok(hit.clone());
    }
    let mut available: Vec<&str> = catalog.iter().map(|r| r.model_id.as_str()).collect();
    available.sort_unstable();
    available.dedup();
    Err(format!(
        "Model '{m}' is not in the loaded catalog (available: {}). Refusing to fall back to '{}'.",
        available.join(", "),
        current.model_id
    ))
}

fn needs_backend_switch(current: &LaunchRecipe, target: &LaunchRecipe) -> bool {
    current.backend_port != target.backend_port
        || (!current.model_path.is_empty()
            && !target.model_path.is_empty()
            && current.model_path != target.model_path)
}

fn parse_request_line_and_length(head: &str) -> (String, String, usize) {
    let mut lines = head.split("\r\n");
    let first = lines.next().unwrap_or("");
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("GET").to_string();
    let path = parts.next().unwrap_or("/").to_string();
    let mut content_length = 0usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }
    (method, path, content_length)
}

async fn read_http_request(
    stream: &mut TcpStream,
) -> io::Result<(Vec<u8>, Vec<u8>, String, String)> {
    let mut buf = Vec::with_capacity(8192);
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut chunk).await?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "client closed",
            ));
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
        if buf.len() > 64 * 1024 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "headers too large",
            ));
        }
    };
    let head_str = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let (method, path, content_length) = parse_request_line_and_length(&head_str);
    let mut body = buf[header_end..].to_vec();
    while body.len() < content_length {
        let n = stream.read(&mut chunk).await?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..n]);
    }
    let head = buf[..header_end].to_vec();
    Ok((head, body, method, path))
}

async fn send_json_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    value: serde_json::Value,
) {
    let body = serde_json::to_vec(&value).unwrap_or_else(|_| b"{}".to_vec());
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes()).await;
    let _ = stream.write_all(&body).await;
    let _ = stream.flush().await;
}

fn format_proxy_bind_error(port: u16, e: &io::Error) -> String {
    if e.kind() == io::ErrorKind::AddrInUse {
        format!(
            "Port {port} is already in use (e.g. by Ollama). Change it via TEMPEST_PORT or proxy_port in settings.json."
        )
    } else {
        format!("Failed to bind proxy port {port}: {e}")
    }
}

async fn run_proxy_loop(handle: DaemonHandle) {
    let proxy_port = {
        let g = handle.inner.lock().expect("DaemonHandle mutex poisoned");
        g.proxy_port
    };
    let addr = format!("127.0.0.1:{proxy_port}");
    let listener = match TcpListener::bind(&addr).await {
        Ok(l) => {
            if let Ok(mut g) = handle.inner.lock() {
                g.proxy_bound = true;
                g.last_event = format!("Lazy router listening on {addr} (idle · 0 MiB VRAM)");
            }
            l
        }
        Err(e) => {
            let msg = format_proxy_bind_error(proxy_port, &e);
            eprintln!("Tempest proxy: {msg}");
            if let Ok(mut g) = handle.inner.lock() {
                g.proxy_bound = false;
                g.last_event = msg;
            }
            return;
        }
    };

    loop {
        let Ok((mut client_stream, _)) = listener.accept().await else {
            continue;
        };
        let h = handle.clone();
        tokio::spawn(async move {
            let Ok((head, body, method, path)) = read_http_request(&mut client_stream).await else {
                return;
            };

            if method == "OPTIONS" {
                let resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                let _ = client_stream.write_all(resp.as_bytes()).await;
                return;
            }

            // Non-waking health endpoint
            if method == "GET" && path == "/health" {
                let (phase, active_id) = {
                    let g = h.inner.lock().unwrap();
                    (g.phase, g.recipe.model_id.clone())
                };
                let active = if phase == DaemonPhase::Ready {
                    vec![active_id]
                } else {
                    vec![]
                };
                send_json_response(
                    &mut client_stream,
                    200,
                    "OK",
                    serde_json::json!({ "status": "ok", "router": true, "active_models": active }),
                )
                .await;
                return;
            }

            // Non-waking model list endpoint (deduped by model_id)
            if method == "GET" && path == "/v1/models" {
                let data = {
                    let g = h.inner.lock().unwrap();
                    dedupe_models_for_api(&g.catalog)
                };
                send_json_response(
                    &mut client_stream,
                    200,
                    "OK",
                    serde_json::json!({ "object": "list", "data": data }),
                )
                .await;
                return;
            }

            // Single-instance IPC: restore/focus window
            if path == "/__tempest/show" {
                if let Ok(mut g) = h.inner.lock() {
                    g.show_requested = true;
                }
                send_json_response(
                    &mut client_stream,
                    200,
                    "OK",
                    serde_json::json!({ "ok": true }),
                )
                .await;
                return;
            }

            // Single-instance IPC: wake a model with optional CLI overrides
            if method == "POST" && path == "/__tempest/wake" {
                let val: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
                let req_model = val.get("model").and_then(|x| x.as_str());
                let target_res = {
                    let g = h.inner.lock().unwrap();
                    find_recipe_for_model(&g.catalog, &g.recipe, req_model)
                };
                let mut target_recipe = match target_res {
                    Ok(r) => r,
                    Err(msg) => {
                        send_json_response(
                            &mut client_stream,
                            404,
                            "Not Found",
                            serde_json::json!({
                                "error": { "message": msg, "type": "invalid_request_error", "code": "model_not_found" }
                            }),
                        )
                        .await;
                        return;
                    }
                };
                apply_cli_overrides(
                    &mut target_recipe,
                    val.get("ctx").and_then(|x| x.as_str()),
                    val.get("kv").and_then(|x| x.as_str()),
                    val.get("budget").and_then(|x| x.as_str()),
                    val.get("vision").and_then(|x| x.as_str()),
                    val.get("spec").and_then(|x| x.as_u64()).map(|n| n as u32),
                );
                let need_switch = {
                    let g = h.inner.lock().unwrap();
                    g.phase == DaemonPhase::Ready && needs_backend_switch(&g.recipe, &target_recipe)
                };
                if need_switch {
                    h.unload_now("switching model").await;
                }
                h.update_recipe(target_recipe);
                let h_bg = h.clone();
                tokio::spawn(async move {
                    let _ = h_bg.ensure_ready().await;
                });
                send_json_response(
                    &mut client_stream,
                    200,
                    "OK",
                    serde_json::json!({ "ok": true }),
                )
                .await;
                return;
            }

            // Non-waking guard: ONLY POST inference requests may lazily wake/switch the GPU.
            // Browser tabs polling GET /metrics, /, /favicon.ico, etc. must NEVER wake the model.
            if !should_wake_for_request(&method, &path) {
                let (phase, port) = {
                    let g = h.inner.lock().unwrap();
                    (g.phase, g.recipe.backend_port)
                };
                if phase == DaemonPhase::Ready || port_in_use(port) {
                    let upstream_addr = format!("127.0.0.1:{port}");
                    if let Ok(mut upstream) = TcpStream::connect(&upstream_addr).await {
                        if upstream.write_all(&head).await.is_ok()
                            && upstream.write_all(&body).await.is_ok()
                            && upstream.flush().await.is_ok()
                        {
                            let _ = io::copy_bidirectional(&mut client_stream, &mut upstream).await;
                            return;
                        }
                    }
                }
                send_json_response(
                    &mut client_stream,
                    503,
                    "Service Unavailable",
                    serde_json::json!({
                        "error": { "message": "No model loaded (non-inference requests do not wake the GPU).", "type": "model_idle" }
                    }),
                )
                .await;
                return;
            }

            let requested_model = extract_json_model(&body);

            let target_res = {
                let g = h.inner.lock().unwrap();
                find_recipe_for_model(&g.catalog, &g.recipe, requested_model.as_deref())
            };
            let target_recipe = match target_res {
                Ok(r) => r,
                Err(msg) => {
                    send_json_response(
                        &mut client_stream,
                        404,
                        "Not Found",
                        serde_json::json!({
                            "error": { "message": msg, "type": "invalid_request_error", "code": "model_not_found" }
                        }),
                    )
                    .await;
                    return;
                }
            };

            let need_switch = {
                let g = h.inner.lock().unwrap();
                g.phase == DaemonPhase::Ready && needs_backend_switch(&g.recipe, &target_recipe)
            };
            if need_switch {
                h.unload_now("switching model").await;
            }

            h.update_recipe(target_recipe.clone());

            {
                if let Ok(mut g) = h.inner.lock() {
                    g.active_requests += 1;
                    g.last_activity = Instant::now();
                }
            }

            match h.ensure_ready().await {
                Ok(()) => {
                    let upstream_addr = format!("127.0.0.1:{}", target_recipe.backend_port);
                    if let Ok(mut upstream) = TcpStream::connect(&upstream_addr).await {
                        if upstream.write_all(&head).await.is_ok()
                            && upstream.write_all(&body).await.is_ok()
                            && upstream.flush().await.is_ok()
                        {
                            let _ = io::copy_bidirectional(&mut client_stream, &mut upstream).await;
                        }
                    } else {
                        send_json_response(
                            &mut client_stream,
                            502,
                            "Bad Gateway",
                            serde_json::json!({
                                "error": { "message": format!("Failed to connect to backend on :{}.", target_recipe.backend_port), "type": "bad_gateway" }
                            }),
                        )
                        .await;
                    }
                }
                Err(err) => {
                    send_json_response(
                        &mut client_stream,
                        503,
                        "Service Unavailable",
                        serde_json::json!({
                            "error": { "message": err, "type": "model_start_failed", "code": "model_start_failed" }
                        }),
                    )
                    .await;
                }
            }

            if let Ok(mut g) = h.inner.lock() {
                g.active_requests = g.active_requests.saturating_sub(1);
                g.last_activity = Instant::now();
            }
        });
    }
}

async fn run_watchdog_loop(handle: DaemonHandle) {
    loop {
        tokio::time::sleep(Duration::from_secs(5)).await;
        let should_unload = {
            let mut g = handle.inner.lock().unwrap();
            if g.phase == DaemonPhase::Ready {
                if let Some(child) = g.child.as_mut() {
                    if let Ok(Some(status)) = child.try_wait() {
                        g.child = None;
                        g.phase = DaemonPhase::Idle;
                        let detail = read_last_error_line()
                            .unwrap_or_else(|| format!("exited with status {status}"));
                        g.last_event = format!("Backend stopped: {detail}");
                        continue;
                    }
                }
            }
            g.phase == DaemonPhase::Ready
                && g.idle_timeout_secs > 0
                && g.active_requests == 0
                && g.active_pi_sessions == 0
                && g.last_activity.elapsed() >= Duration::from_secs(g.idle_timeout_secs)
        };
        if should_unload {
            handle.unload_now("idle timeout").await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_port_available_rejects_bound_port_and_accepts_free() {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        assert_eq!(
            check_port_available(port).unwrap_err(),
            format!("Port {port} is already in use by another process")
        );
        drop(listener);
        assert!(check_port_available(port).is_ok());
    }

    #[test]
    fn only_post_inference_wakes_gpu() {
        assert!(should_wake_for_request("POST", "/v1/chat/completions"));
        assert!(should_wake_for_request("POST", "/v1/messages?stream=true"));
        assert!(!should_wake_for_request("GET", "/metrics"));
        assert!(!should_wake_for_request("GET", "/"));
        assert!(!should_wake_for_request("GET", "/health"));
        assert!(!should_wake_for_request("GET", "/v1/models"));
        assert!(!should_wake_for_request("GET", "/favicon.ico"));
    }

    #[test]
    fn dedupes_models_list_by_id() {
        let g1 = LaunchRecipe {
            model_id: "muse-glimmer-1.5-30b".into(),
            model_name: "Base".into(),
            backend_port: GLIMMER_PORT,
            ..Default::default()
        };
        let g2 = LaunchRecipe {
            model_id: "muse-glimmer-1.5-30b".into(),
            model_name: "Unbound".into(),
            backend_port: GLIMMER_PORT,
            ..Default::default()
        };
        let q = LaunchRecipe {
            model_id: "qwen4-35b-a3b".into(),
            model_name: "Qwen".into(),
            backend_port: QWEN_PORT,
            ..Default::default()
        };
        let list = dedupe_models_for_api(&[g1, g2, q]);
        assert_eq!(list.len(), 2);
        assert_eq!(list[0]["id"], "muse-glimmer-1.5-30b");
        assert_eq!(list[1]["id"], "qwen4-35b-a3b");
    }

    #[test]
    fn applies_cli_overrides_to_recipe() {
        let mut r = LaunchRecipe::default();
        apply_cli_overrides(
            &mut r,
            Some("128K"),
            Some("int8"),
            Some("8"),
            Some("cpu"),
            Some(32),
        );
        assert_eq!(r.ctx_tokens, 131_072);
        assert_eq!(r.kv_format, "int8");
        assert_eq!(r.budget_gib, "8");
        assert_eq!(r.vision_mode, "cpu");
        assert_eq!(r.spec_tokens, 32);
    }

    #[test]
    fn ports_do_not_collide_with_backends() {
        assert_eq!(PUBLIC_PROXY_PORT, 11434);
        assert_ne!(PUBLIC_PROXY_PORT, QWEN_PORT);
        assert_ne!(PUBLIC_PROXY_PORT, GLIMMER_PORT);
        assert_ne!(QWEN_PORT, GLIMMER_PORT);
        assert_eq!(QWEN_PORT, 11435);
        assert_eq!(GLIMMER_PORT, 11436);
    }

    #[test]
    fn parses_http_request_head_and_model_field() {
        let head = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:11434\r\nContent-Length: 42\r\n\r\n";
        let (method, path, len) = parse_request_line_and_length(head);
        assert_eq!(method, "POST");
        assert_eq!(path, "/v1/chat/completions");
        assert_eq!(len, 42);
        assert_eq!(
            extract_json_model(br#"{"model":"muse-glimmer-1.5-30b","messages":[]}"#).as_deref(),
            Some("muse-glimmer-1.5-30b")
        );
    }

    #[test]
    fn routes_requested_model_to_matching_recipe() {
        let qwen = LaunchRecipe {
            model_id: "qwen4-35b-a3b".into(),
            model_name: "Swift-Qwen4-35B-A3B NVFP4".into(),
            model_path: "qwen.basalt".into(),
            backend_port: QWEN_PORT,
            ..Default::default()
        };
        let glimmer_base = LaunchRecipe {
            model_id: "muse-glimmer-1.5-30b".into(),
            model_name: "Muse-Glimmer 1.5 30B (Base STQ-3.00)".into(),
            model_path: "glimmer-base.basalt".into(),
            backend_port: GLIMMER_PORT,
            ..Default::default()
        };
        let glimmer_unbound = LaunchRecipe {
            model_id: "muse-glimmer-1.5-30b".into(),
            model_name: "Muse-Glimmer 1.5 30B (Unbound STQ-3.00)".into(),
            model_path: "glimmer-unbound.basalt".into(),
            backend_port: GLIMMER_PORT,
            ..Default::default()
        };
        let catalog = vec![glimmer_base.clone(), glimmer_unbound.clone(), qwen.clone()];

        assert_eq!(
            find_recipe_for_model(&catalog, &glimmer_base, Some("qwen4-35b-a3b"))
                .unwrap()
                .backend_port,
            QWEN_PORT
        );
        assert_eq!(
            find_recipe_for_model(&catalog, &qwen, Some("muse-glimmer-1.5-30b"))
                .unwrap()
                .backend_port,
            GLIMMER_PORT
        );
        assert_eq!(
            find_recipe_for_model(&catalog, &glimmer_unbound, Some("muse-glimmer-1.5-30b"))
                .unwrap()
                .model_path,
            "glimmer-unbound.basalt"
        );
        assert_eq!(
            find_recipe_for_model(&catalog, &qwen, None)
                .unwrap()
                .backend_port,
            QWEN_PORT
        );

        let err = find_recipe_for_model(
            std::slice::from_ref(&glimmer_base),
            &glimmer_base,
            Some("qwen4-35b-a3b"),
        )
        .unwrap_err();
        assert!(err.contains("qwen4-35b-a3b"));
        assert!(err.contains("Refusing to fall back"));

        assert!(needs_backend_switch(&glimmer_base, &qwen));
        assert!(needs_backend_switch(&glimmer_base, &glimmer_unbound));
        assert!(!needs_backend_switch(&glimmer_base, &glimmer_base));

        let empty_err =
            find_recipe_for_model(&[], &LaunchRecipe::default(), Some("x")).unwrap_err();
        assert_eq!(empty_err, EMPTY_CATALOG_MSG);
        assert!(!empty_err.contains("qwen4"));

        let in_use = format_proxy_bind_error(
            11434,
            &io::Error::new(io::ErrorKind::AddrInUse, "address in use"),
        );
        assert!(in_use.contains("11434"));
        assert!(in_use.contains("TEMPEST_PORT"));
        assert!(in_use.contains("settings.json"));
        assert!(in_use.contains("Ollama"));
    }

    #[test]
    fn parses_health_states_accurately() {
        assert_eq!(
            parse_health_response(503, Some(&serde_json::json!({"message": "planning"}))),
            HealthState::Loading("planning".into())
        );
        assert_eq!(
            parse_health_response(
                200,
                Some(&serde_json::json!({"loaded": false, "message": "loading"}))
            ),
            HealthState::Loading("loading".into())
        );
        assert_eq!(
            parse_health_response(200, Some(&serde_json::json!({"loaded": true}))),
            HealthState::Loaded
        );
        assert_eq!(parse_health_response(200, None), HealthState::Loaded);
        assert_eq!(parse_health_response(500, None), HealthState::Offline);
    }

    #[test]
    fn extracts_last_error_line_from_server_log() {
        let log = "[server] ready\n[server] error: --max-context 262144 needs 3437 MiB, 1842 MiB available; lower --max-context\n[server] stopped\n";
        assert_eq!(
            extract_last_error_line(log).as_deref(),
            Some("--max-context 262144 needs 3437 MiB, 1842 MiB available; lower --max-context")
        );
        assert_eq!(
            extract_last_error_line("[server] ready\n[server] stopped\n"),
            None
        );
    }

    #[test]
    fn builds_basalt_serve_args_matching_engine_cli() {
        let qwen = LaunchRecipe::default();
        let qargs = build_serve_args(&qwen, QWEN_PORT, Some(r"C:\cfg\qwen.json"));
        assert_eq!(qargs[0], "serve");
        assert!(qargs
            .windows(2)
            .any(|w| w == ["--config", r"C:\cfg\qwen.json"]));
        assert!(qargs.windows(2).any(|w| w == ["--port", "11435"]));
        assert!(qargs.windows(2).any(|w| w == ["--health-loading", "503"]));
        assert!(qargs.windows(2).any(|w| w == ["--kv", "nvfp4"]));
        assert!(qargs.windows(2).any(|w| w == ["--vision", "dynamic"]));
        assert!(qargs
            .windows(2)
            .any(|w| w == ["--resident-budget-gib", "10"]));
        assert!(!qargs
            .iter()
            .any(|a| a == "--kv-format" || a == "--cpu-vision" || a == "--ctx"));

        let glimmer = LaunchRecipe {
            model_id: "muse-glimmer-1.5-30b".into(),
            backend_port: GLIMMER_PORT,
            spec_tokens: 16,
            pass_budget: false,
            ..Default::default()
        };
        let gargs = build_serve_args(&glimmer, GLIMMER_PORT, Some(r"C:\cfg\glimmer.json"));
        assert!(gargs.windows(2).any(|w| w == ["--port", "11436"]));
        assert!(gargs.windows(2).any(|w| w == ["--spec", "16"]));
        assert!(!gargs.iter().any(|a| a == "--resident-budget-gib"));
    }

    #[test]
    fn build_serve_args_respects_pass_budget_regardless_of_model() {
        let non_glimmer_no_budget = LaunchRecipe {
            pass_budget: false,
            ..Default::default()
        };
        assert!(!build_serve_args(&non_glimmer_no_budget, QWEN_PORT, None)
            .iter()
            .any(|a| a == "--resident-budget-gib"));
        let glimmer_with_budget = LaunchRecipe {
            model_id: "muse-glimmer-1.5-30b".into(),
            backend_port: GLIMMER_PORT,
            spec_tokens: 16,
            pass_budget: true,
            ..Default::default()
        };
        assert!(build_serve_args(&glimmer_with_budget, GLIMMER_PORT, None)
            .windows(2)
            .any(|w| w == ["--resident-budget-gib", "10"]));
    }

    #[test]
    fn build_serve_args_appends_extra_args_in_order() {
        let r = LaunchRecipe {
            extra_args: vec!["--foo".into(), "bar".into(), "--baz".into()],
            ..Default::default()
        };
        let args = build_serve_args(&r, QWEN_PORT, None);
        assert_eq!(&args[args.len() - 3..], &["--foo", "bar", "--baz"]);
    }

    #[test]
    fn build_serve_args_passes_max_context_on_model_launch_without_duplicating() {
        let recipe = LaunchRecipe {
            model_path: r"C:\models\qwen4.basalt".into(),
            ctx_tokens: 262_144,
            kv_format: "nvfp4".into(),
            spec_tokens: 8,
            ..Default::default()
        };
        let args = build_serve_args(&recipe, QWEN_PORT, None);
        assert!(args
            .windows(2)
            .any(|w| w == ["--model", r"C:\models\qwen4.basalt"]));
        assert!(args.windows(2).any(|w| w == ["--max-context", "262144"]));
        assert!(args.windows(2).any(|w| w == ["--kv", "nvfp4"]));
        assert!(args.windows(2).any(|w| w == ["--spec", "8"]));
        assert_eq!(
            args.iter()
                .filter(|a| *a == "--max-context" || a.starts_with("--max-context="))
                .count(),
            1
        );

        let with_extra = LaunchRecipe {
            extra_args: vec!["--max-context".into(), "131072".into()],
            ..recipe.clone()
        };
        let extra_args = build_serve_args(&with_extra, QWEN_PORT, None);
        assert!(extra_args
            .windows(2)
            .any(|w| w == ["--max-context", "131072"]));
        assert!(!extra_args
            .windows(2)
            .any(|w| w == ["--max-context", "262144"]));
        assert_eq!(
            extra_args
                .iter()
                .filter(|a| *a == "--max-context" || a.starts_with("--max-context="))
                .count(),
            1
        );

        let with_eq_extra = LaunchRecipe {
            extra_args: vec!["--max-context=65536".into()],
            ..recipe.clone()
        };
        let eq_args = build_serve_args(&with_eq_extra, QWEN_PORT, None);
        assert_eq!(
            eq_args
                .iter()
                .filter(|a| *a == "--max-context" || a.starts_with("--max-context="))
                .count(),
            1
        );

        let zero_ctx = LaunchRecipe {
            ctx_tokens: 0,
            ..recipe
        };
        let zero_args = build_serve_args(&zero_ctx, QWEN_PORT, None);
        assert!(!zero_args
            .iter()
            .any(|a| a == "--max-context" || a.starts_with("--max-context=")));
    }

    #[test]
    fn build_serve_args_config_mode_does_not_duplicate_max_context() {
        let recipe = LaunchRecipe {
            model_path: r"C:\models\qwen4.basalt".into(),
            ctx_tokens: 262_144,
            ..Default::default()
        };
        let args = build_serve_args(&recipe, QWEN_PORT, Some("cfg.json"));
        assert!(args.windows(2).any(|w| w == ["--config", "cfg.json"]));
        assert!(!args.iter().any(|a| a == "--model"));
        assert!(!args
            .iter()
            .any(|a| a == "--max-context" || a.starts_with("--max-context=")));
    }

    #[test]
    fn resolve_backend_env_returns_recipe_env_for_non_llamacpp_only() {
        let mut r = LaunchRecipe::default();
        r.env.insert("BASALT_KRATER_MOE".into(), "1".into());
        assert_eq!(
            resolve_backend_env(&r),
            vec![("BASALT_KRATER_MOE".to_string(), "1".to_string())]
        );
        r.backend_style = "llamacpp".into();
        assert!(resolve_backend_env(&r).is_empty());
    }

    #[test]
    fn spawn_rocm_env_isolated_strips_path_and_unsets_rocm_hip_vars() {
        let tmp = std::env::temp_dir().join(format!("tempest_daemon_iso_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let home = crate::core::home::TempestHome::from_override(Some(&tmp));
        std::fs::create_dir_all(home.runtime_dir().join("bin")).unwrap();
        std::fs::create_dir_all(home.python_dir()).unwrap();
        std::fs::write(home.python_dir().join("python.exe"), b"MZ-fake").unwrap();
        let dirty_path = if cfg!(windows) {
            "C:\\Windows\\System32;C:\\Program Files\\AMD\\ROCm\\6.2\\bin;C:\\TheRock\\bin;C:\\dev\\.rocm-win\\Lib\\site-packages\\_rocm_sdk_core\\bin;C:\\AMD\\HIP\\bin;C:\\tools\\shipping"
        } else {
            "/usr/bin:/opt/rocm/bin:/opt/therock/bin:/opt/hip/bin:/opt/shipping"
        };
        let keys = [
            "ROCM_PATH",
            "HIP_PATH",
            "HIP_PATH_64",
            "HIPBLASLT_TENSILE_LIBPATH",
            "HSA_OVERRIDE_GFX_VERSION",
            "MIOPEN_CACHE_DIR",
            "PYTHONPATH",
            "PYTHONHOME",
            "HIP_VISIBLE_DEVICES",
            "PATH",
            "HOME",
        ]
        .into_iter()
        .map(String::from);
        let (unset, env_entries) = resolve_spawn_rocm_env(
            &home,
            home.runtime_dir()
                .join("bin")
                .join("tempest.exe")
                .to_string_lossy()
                .as_ref(),
            "isolated",
            dirty_path,
            keys,
        );
        for must_unset in [
            "ROCM_PATH",
            "HIP_PATH",
            "HIP_PATH_64",
            "HIPBLASLT_TENSILE_LIBPATH",
            "HSA_OVERRIDE_GFX_VERSION",
            "MIOPEN_CACHE_DIR",
            "PYTHONPATH",
            "PYTHONHOME",
            "HIP_VISIBLE_DEVICES",
        ] {
            assert!(
                unset.iter().any(|k| k == must_unset),
                "missing {must_unset} in {unset:?}"
            );
        }
        let path = env_entries
            .iter()
            .find(|(k, _)| k == "PATH")
            .map(|(_, v)| v.clone())
            .expect("isolated mode should return PATH");
        assert!(
            !path.to_ascii_lowercase().contains("rocm"),
            "rocm leaked: {path}"
        );
        assert!(
            !path.to_ascii_lowercase().contains("therock"),
            "therock leaked: {path}"
        );
        assert!(path.contains("shipping"), "unrelated path stripped: {path}");
        assert!(
            path.contains(&home.runtime_dir().join("bin").to_string_lossy().to_string()),
            "runtime\\bin missing: {path}"
        );
        assert!(
            env_entries.iter().any(|(k, _)| k == "PYTHON"),
            "PYTHON entry missing: {env_entries:?}"
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn spawn_rocm_env_isolated_prepends_runtime_bin_and_unsets_rocm_path() {
        // Regression: isolated Wake must put <TEMPEST_HOME>\\runtime\\bin on PATH
        // (plus runtime\ and tools\python\), strip external ROCm/TheRock, and unset ROCM_PATH/HIP_PATH.
        let tmp =
            std::env::temp_dir().join(format!("tempest_daemon_iso_bin_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let home = crate::core::home::TempestHome::from_override(Some(&tmp));
        std::fs::create_dir_all(home.runtime_dir().join("bin")).unwrap();
        std::fs::create_dir_all(home.python_dir()).unwrap();
        std::fs::write(home.python_dir().join("python.exe"), b"MZ-fake").unwrap();
        let exe = home.runtime_dir().join("bin").join("tempest.exe");
        std::fs::write(&exe, b"MZ-fake").unwrap();
        let dirty = "C:\\Windows\\System32;C:\\Program Files\\AMD\\ROCm\\6.2\\bin;C:\\TheRock\\bin;C:\\tools\\shipping";
        let (unset, env_entries) = resolve_spawn_rocm_env(
            &home,
            exe.to_string_lossy().as_ref(),
            "isolated",
            dirty,
            ["ROCM_PATH", "HIP_PATH"].into_iter().map(String::from),
        );
        assert!(unset.iter().any(|k| k == "ROCM_PATH"));
        assert!(unset.iter().any(|k| k == "HIP_PATH"));
        let path = env_entries
            .iter()
            .find(|(k, _)| k == "PATH")
            .unwrap()
            .1
            .clone();
        assert!(path.contains(&home.runtime_dir().join("bin").to_string_lossy().to_string()));
        assert!(path.contains(&home.runtime_dir().to_string_lossy().to_string()));
        assert!(path.contains(&home.python_dir().to_string_lossy().to_string()));
        assert!(!path.to_ascii_lowercase().contains("rocm"));
        assert!(!path.to_ascii_lowercase().contains("therock"));
        // No serve\\ dir yet: PYTHONPATH must stay unset (no entry re-adding it).
        assert!(!env_entries.iter().any(|(k, _)| k == "PYTHONPATH"));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn choose_backend_exe_prefers_isolated_and_errors_without_dlls() {
        let tmp =
            std::env::temp_dir().join(format!("tempest_daemon_choose_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let home = crate::core::home::TempestHome::from_override(Some(&tmp));
        // No runtime, no sibling DLL: readable error, not a Windows modal.
        let err = choose_backend_exe(&home, "isolated", "C:\\nope\\tempest.exe").unwrap_err();
        assert!(err.contains("amdhip64"), "{err}");
        // Sibling DLL fallback is accepted.
        let bin = tmp.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        std::fs::write(bin.join("amdhip64_6.dll"), b"fake").unwrap();
        assert_eq!(
            choose_backend_exe(
                &home,
                "isolated",
                bin.join("tempest.exe").to_string_lossy().as_ref()
            )
            .unwrap(),
            bin.join("tempest.exe").to_string_lossy().to_string()
        );
        // Installed isolated runtime wins over the recipe exe.
        std::fs::create_dir_all(home.runtime_dir().join("bin")).unwrap();
        let iso = home.runtime_dir().join("bin").join("tempest.exe");
        std::fs::write(&iso, b"MZ-fake").unwrap();
        assert_eq!(
            choose_backend_exe(&home, "isolated", "C:\\nope\\tempest.exe").unwrap(),
            iso.to_string_lossy().to_string()
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn rewrites_ctx_only_when_different() {
        let raw = r#"{"models":[{"max-context":262144}]}"#;
        assert!(rewrite_ctx_in_json(raw, 262_144).is_none());
        let updated = rewrite_ctx_in_json(raw, 131_072).expect("should rewrite");
        let parsed: serde_json::Value = serde_json::from_str(&updated).unwrap();
        assert_eq!(parsed["models"][0]["max-context"], 131_072);
    }

    #[test]
    fn formats_headroom_and_spill_notes() {
        assert!(format_headroom_note(16.0, 1024.0, 10.0).starts_with("headroom OK"));
        let tight = format_headroom_note(11.0, 4096.0, 10.0);
        assert!(tight.contains("VRAM tight"));
        assert!(tight.contains("RAM tight"));

        assert!(format_spill_note("qwen4-35b-a3b", 0.0, 13_300.0)
            .unwrap()
            .starts_with("VRAM OK"));
        assert!(format_spill_note("muse-glimmer-1.5-30b", 0.0, 3550.0)
            .unwrap()
            .starts_with("VRAM OK"));
        assert!(format_spill_note("muse-glimmer-1.5-30b", 800.0, 3500.0)
            .unwrap()
            .starts_with("VRAM SPILL"));
        assert!(format_spill_note("qwen4-35b-a3b", 1200.0, 13_000.0)
            .unwrap()
            .starts_with("VRAM SPILL"));
    }

    // Serializes env mutation (TEMPEST_HOME / poisoned vars / PATH) between
    // ignored live tests in this binary.
    static LIVE_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct GuiDaemonLiveGuard {
        home_root: std::path::PathBuf,
        fake_rock: std::path::PathBuf,
        fake_py: std::path::PathBuf,
        saved_env: Vec<(&'static str, Option<std::ffi::OsString>)>,
    }

    impl Drop for GuiDaemonLiveGuard {
        fn drop(&mut self) {
            for (key, val) in &self.saved_env {
                match val {
                    Some(v) => std::env::set_var(key, v),
                    None => std::env::remove_var(key),
                }
            }
            let _ = std::fs::remove_dir_all(&self.fake_rock);
            let _ = std::fs::remove_dir_all(&self.fake_py);
            let _ = std::fs::remove_dir_all(&self.home_root);
        }
    }

    fn tempest_exe_paths_from_home(home: &std::path::Path) -> Vec<std::path::PathBuf> {
        let script = r#"Get-CimInstance Win32_Process -Filter "Name='tempest.exe'" -ErrorAction SilentlyContinue | ForEach-Object { $_.ExecutablePath }"#;
        let out = crate::win_proc::hidden_cmd("powershell")
            .args(["-NoProfile", "-Command", script])
            .output();
        let Ok(out) = out else { return Vec::new() };
        let home_norm = home
            .to_string_lossy()
            .replace('\\', "/")
            .to_ascii_lowercase();
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(std::path::PathBuf::from)
            .filter(|p| {
                p.to_string_lossy()
                    .replace('\\', "/")
                    .to_ascii_lowercase()
                    .starts_with(&home_norm)
            })
            .collect()
    }

    async fn post_chat(port: u16, model_id: &str) -> Result<String, String> {
        let body = serde_json::to_vec(&serde_json::json!({
            "model": model_id,
            "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
            "max_tokens": 32,
            "temperature": 0.0,
            "reasoning_effort": "none"
        })).map_err(|e| format!("serialize chat body: {e}"))?;
        let mut stream = tokio::time::timeout(
            Duration::from_secs(30),
            TcpStream::connect(format!("127.0.0.1:{port}")),
        )
        .await
        .map_err(|_| format!("connect to backend :{port} timed out"))?
        .map_err(|e| format!("connect to backend :{port}: {e}"))?;
        let mut req = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).into_bytes();
        req.extend_from_slice(&body);
        stream
            .write_all(&req)
            .await
            .map_err(|e| format!("write chat request: {e}"))?;
        let mut resp = Vec::new();
        let read_res = tokio::time::timeout(Duration::from_secs(120), async {
            let mut chunk = [0u8; 8192];
            loop {
                match stream.read(&mut chunk).await {
                    Ok(0) => break,
                    Ok(n) => resp.extend_from_slice(&chunk[..n]),
                    Err(e) => return Err(e),
                }
            }
            Ok::<(), std::io::Error>(())
        })
        .await
        .map_err(|_| "chat response timed out after 120s".to_string())?;
        read_res.map_err(|e| format!("read chat response: {e}"))?;
        Ok(String::from_utf8_lossy(&resp).into_owned())
    }

    /// Live GUI-path check for `DaemonHandle` (the Wake path `main.rs` uses),
    /// NOT `tempest-ctl`/`daemon_ctl`. Drives `ensure_ready()` -> chat ->
    /// `unload_now()` -> re-wake with `attach_model_to_app` -> tear down,
    /// under a poisoned environment with a fake `TheRock\\bin` at the front
    /// of `PATH`, using a fresh home with spaces in its path.
    ///
    /// Usage (Windows, GPU required):
    /// `TEMPEST_LIVE_MODEL=<path to .basalt> TEMPEST_LIVE_RUNTIME_DIR=<dir containing bin\\tempest.exe> cargo test --lib gui_daemon_live -- --ignored --nocapture`
    /// `TEMPEST_LIVE_RUNTIME_DIR` may point at an existing `<home>\\runtime`;
    /// it is copied into the fresh test home. Never run against the real home.
    #[ignore]
    // LIVE_ENV_LOCK intentionally serializes env mutation across the whole
    // live test (held until the guard restores env on drop), so holding it
    // across awaits is deliberate, not an accidental deadlock risk.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn gui_daemon_live() {
        if !cfg!(windows) {
            panic!("gui_daemon_live requires Windows (poisoned ROCm/TheRock env + process enumeration)");
        }
        let _lock = LIVE_ENV_LOCK.lock().unwrap();
        let model_path = std::env::var("TEMPEST_LIVE_MODEL")
            .ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
            .unwrap_or_else(|| panic!("gui_daemon_live: set TEMPEST_LIVE_MODEL to a local .basalt pack (e.g. the qwen4-35b-a3b pack) before running with -- --ignored"));
        let model_path = std::path::PathBuf::from(&model_path);
        assert!(
            model_path.is_file(),
            "TEMPEST_LIVE_MODEL not found: {}",
            model_path.display()
        );
        assert!(
            matches!(
                model_path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.to_ascii_lowercase())
                    .as_deref(),
                Some("basalt") | Some("caldera")
            ),
            "TEMPEST_LIVE_MODEL must be a .basalt/.caldera pack: {}",
            model_path.display()
        );
        // Runtime source: TEMPEST_LIVE_RUNTIME_DIR, else the pre-existing
        // TEMPEST_HOME\\runtime (captured before we override TEMPEST_HOME).
        let runtime_src = std::env::var("TEMPEST_LIVE_RUNTIME_DIR").ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from)
            .or_else(|| std::env::var("TEMPEST_HOME").ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty()).map(|h| std::path::PathBuf::from(h).join("runtime")))
            .unwrap_or_else(|| panic!("gui_daemon_live: set TEMPEST_LIVE_RUNTIME_DIR to a directory containing bin\\tempest.exe (e.g. an installed <home>\\runtime) before running with -- --ignored"));
        assert!(runtime_src.join("bin").join("tempest.exe").is_file(), "no isolated runtime at {} (expected {}/bin/tempest.exe); install it first (tempest-ctl runtime install --with-python)", runtime_src.display(), runtime_src.display());
        let uniq = format!(
            "Tempest GUI Daemon Live {} {}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let home_root = std::env::temp_dir().join(&uniq);
        let fake_rock =
            std::env::temp_dir().join(format!("Tempest GUI Fake TheRock {}", std::process::id()));
        let fake_py =
            std::env::temp_dir().join(format!("Tempest GUI Poison Py {}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home_root);
        let _ = std::fs::remove_dir_all(&fake_rock);
        let _ = std::fs::remove_dir_all(&fake_py);
        let home = crate::core::home::TempestHome::from_override(Some(&home_root));
        home.ensure_layout().unwrap();
        crate::core::runtime::copy_dir_recursive(&runtime_src, &home.runtime_dir()).unwrap_or_else(
            |e| {
                panic!(
                    "copy runtime {} -> {}: {e}",
                    runtime_src.display(),
                    home.runtime_dir().display()
                )
            },
        );
        // Also copy isolated embeddable Python when present (sibling tools\python or TEMPEST_LIVE_PYTHON_DIR).
        let py_src = std::env::var("TEMPEST_LIVE_PYTHON_DIR")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from)
            .or_else(|| runtime_src.parent().map(|p| p.join("tools").join("python")));
        if let Some(src) = py_src.filter(|p| p.join("python.exe").is_file()) {
            crate::core::runtime::copy_dir_recursive(&src, &home.python_dir()).unwrap_or_else(
                |e| {
                    panic!(
                        "copy python {} -> {}: {e}",
                        src.display(),
                        home.python_dir().display()
                    )
                },
            );
        }
        let isolated_exe = home.runtime_dir().join("bin").join("tempest.exe");
        assert!(
            isolated_exe.is_file(),
            "copied runtime missing {}",
            isolated_exe.display()
        );
        // config.json: isolated ROCm mode.
        crate::core::config::save_config(&home, &crate::core::config::TempestConfig::default())
            .unwrap();
        assert_eq!(
            crate::core::config::load_config(&home).unwrap().rocm_mode,
            "isolated"
        );
        assert_eq!(
            choose_backend_exe(&home, "isolated", "tempest.exe").unwrap(),
            isolated_exe.to_string_lossy().into_owned()
        );
        // Poisoned env + fake TheRock/bin at front of PATH (OS dirs kept).
        std::fs::create_dir_all(&fake_rock).unwrap();
        std::fs::create_dir_all(&fake_py).unwrap();
        std::fs::write(fake_rock.join("amdhip64_7.dll"), b"CORRUPT-DLL-POISON").unwrap();
        std::fs::write(
            fake_py.join("sitecustomize.py"),
            "raise RuntimeError('poisoned')\n",
        )
        .unwrap();
        let mut saved_env = Vec::new();
        for key in [
            "TEMPEST_HOME",
            "ROCM_PATH",
            "HIP_PATH",
            "HIP_PATH_70",
            "HSA_OVERRIDE_GFX_VERSION",
            "MIOPEN_FIND_MODE",
            "HIP_VISIBLE_DEVICES",
            "PYTHONPATH",
            "PYTHONHOME",
            "PATH",
        ] {
            saved_env.push((key, std::env::var_os(key)));
        }
        std::env::set_var("TEMPEST_HOME", &home_root);
        std::env::set_var("ROCM_PATH", &fake_rock);
        std::env::set_var("HIP_PATH", &fake_rock);
        std::env::set_var("HIP_PATH_70", &fake_rock);
        std::env::set_var("HSA_OVERRIDE_GFX_VERSION", "99.9.9");
        std::env::set_var("MIOPEN_FIND_MODE", "POISON");
        std::env::set_var("HIP_VISIBLE_DEVICES", "99");
        std::env::set_var("PYTHONPATH", &fake_py);
        std::env::set_var("PYTHONHOME", &fake_py);
        std::env::set_var("PATH", format!("{};C:\\Windows\\System32;C:\\Windows;C:\\Windows\\System32\\WindowsPowerShell\\v1.0", fake_rock.display()));
        let _guard = GuiDaemonLiveGuard {
            home_root: home_root.clone(),
            fake_rock,
            fake_py,
            saved_env,
        };
        let port = if check_port_available(11457).is_ok() {
            11457
        } else {
            std::net::TcpListener::bind(("127.0.0.1", 0))
                .unwrap()
                .local_addr()
                .unwrap()
                .port()
        };
        let recipe = LaunchRecipe {
            backend_exe: isolated_exe.to_string_lossy().into_owned(),
            backend_style: "basalt".into(),
            model_id: "gui-daemon-live".into(),
            model_name: "GUI daemon live".into(),
            model_path: model_path.to_string_lossy().into_owned(),
            config_path: None,
            ctx_tokens: 32768,
            kv_format: "nvfp4".into(),
            budget_gib: "10".into(),
            vision_mode: "off".into(),
            spec_tokens: 8,
            backend_port: port,
            pass_budget: true,
            env: std::collections::BTreeMap::from([
                ("BASALT_KRATER_MOE".into(), "1".into()),
                ("TEMPEST_ROCM_MODE".into(), "isolated".into()),
            ]),
            extra_args: vec![],
        };
        let handle = DaemonHandle::new(recipe);
        handle.set_idle_timeout(0);
        handle.set_attach_model_to_app(true);
        // 1. Wake: must not crash with 0xc0000135 (missing-DLL) under poison.
        if let Err(e) = handle.ensure_ready().await {
            handle.unload_now("cleanup after failed wake").await;
            panic!("gui_daemon_live: first ensure_ready failed: {e}");
        }
        assert_eq!(handle.snapshot().phase, DaemonPhase::Ready);
        let running = tempest_exe_paths_from_home(&home_root);
        assert!(
            running.iter().any(|p| p == &isolated_exe),
            "expected tempest.exe from isolated runtime {isolated_exe:?}, found {running:?}"
        );
        let chat = post_chat(port, "gui-daemon-live")
            .await
            .unwrap_or_else(|e| panic!("gui_daemon_live: chat request failed: {e}"));
        assert!(
            chat.contains("391"),
            "expected 17*23=391 in chat response, got: {chat}"
        );
        // 2. Unload: port closed, zero tempest.exe from this home.
        handle.unload_now("test unload").await;
        for _ in 0..20 {
            if check_port_available(port).is_ok() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        assert!(
            check_port_available(port).is_ok(),
            "backend port {port} still in use after unload_now"
        );
        for _ in 0..20 {
            if tempest_exe_paths_from_home(&home_root).is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        assert!(
            tempest_exe_paths_from_home(&home_root).is_empty(),
            "lingering tempest.exe from test home after unload_now"
        );
        // 3. Re-wake with attach_model_to_app, then tear down (unload + drop).
        handle.set_attach_model_to_app(true);
        if let Err(e) = handle.ensure_ready().await {
            handle.unload_now("cleanup after failed re-wake").await;
            panic!("gui_daemon_live: re-wake ensure_ready failed: {e}");
        }
        assert_eq!(handle.snapshot().phase, DaemonPhase::Ready);
        let chat2 = post_chat(port, "gui-daemon-live")
            .await
            .unwrap_or_else(|e| panic!("gui_daemon_live: second chat request failed: {e}"));
        assert!(
            chat2.contains("391"),
            "expected 17*23=391 in second chat response, got: {chat2}"
        );
        handle.unload_now("test unload 2").await;
        drop(handle);
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert!(
            tempest_exe_paths_from_home(&home_root).is_empty(),
            "lingering tempest.exe from test home after teardown"
        );
        // _guard restores env vars and removes the home/fake trees on drop.
    }
}
