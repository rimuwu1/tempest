#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use core::{backends, daemon, models_catalog, settings, tray, vram_apps, win_proc};
use tempest_desktop::{core, paseo_mgr};

use daemon::{DaemonHandle, LaunchRecipe};
use models_catalog::InstalledModel;
use settings::{CliArgs, CloseAction, ModelDefaults, TempestSettings, ThemeMode};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tauri::{Emitter, Manager, State, WindowEvent};

#[derive(Debug, Clone, Default)]
pub struct LiveBackend {
    pub online: bool,
    pub port: u16,
    pub model_name: String,
}

pub struct AppState {
    pub daemon: DaemonHandle,
    pub settings: Mutex<TempestSettings>,
    pub models: Mutex<Vec<InstalledModel>>,
    pub backend: Mutex<backends::BackendSpec>,
    pub selected_model_idx: Mutex<usize>,
    pub live: Mutex<LiveBackend>,
    pub download_cancel: Mutex<HashMap<String, Arc<AtomicBool>>>,
}

const MIN_CTX_TOKENS: u64 = 4_096;
const MAX_CTX_TOKENS: u64 = 2_097_152;

fn parse_ctx_tokens(label: &str) -> Result<u64, String> {
    let norm = label.trim().to_ascii_uppercase();
    if norm.is_empty() {
        return Err("Context size cannot be empty (expected e.g. 16K, 256K, 1M, or 65536)".into());
    }
    let tokens = if let Some(num) = norm.strip_suffix('K') {
        num.trim()
            .parse::<u64>()
            .ok()
            .and_then(|v| v.checked_mul(1_024))
    } else if let Some(num) = norm.strip_suffix('M') {
        num.trim()
            .parse::<u64>()
            .ok()
            .and_then(|v| v.checked_mul(1_048_576))
    } else {
        norm.parse::<u64>().ok()
    };
    match tokens {
        Some(v) if (MIN_CTX_TOKENS..=MAX_CTX_TOKENS).contains(&v) => Ok(v),
        Some(v) => Err(format!(
            "Context size {v} out of range (expected {MIN_CTX_TOKENS}..={MAX_CTX_TOKENS} tokens)"
        )),
        None => Err(format!(
            "Invalid context size '{label}' (expected <int>K, <int>M, or raw tokens)"
        )),
    }
}

fn clamp_selected_idx(current: usize, len: usize) -> usize {
    if len == 0 {
        0
    } else {
        current.min(len - 1)
    }
}

fn should_set_disable_gpu(existing: Option<&str>) -> bool {
    existing.map(|v| v.trim().is_empty()).unwrap_or(true)
}

fn unload_and_exit(handle: tauri::AppHandle, daemon: DaemonHandle) {
    tauri::async_runtime::spawn(async move {
        if daemon.attach_model_to_app() {
            daemon.unload_now("App quit").await;
        }
        let _ = tauri::async_runtime::spawn_blocking(paseo_mgr::stop_if_owned).await;
        handle.exit(0);
    });
}

pub fn build_launch_recipe(
    backend: &backends::BackendSpec,
    m: Option<&InstalledModel>,
    settings: &TempestSettings,
    cli: Option<&CliArgs>,
) -> Result<LaunchRecipe, String> {
    let mut def = settings.defaults_for(
        m.map(|x| x.id.as_str()).unwrap_or(""),
        m.map(|x| x.default_spec).unwrap_or(8),
    );
    if let Some(cli) = cli {
        if let Some(v) = &cli.ctx {
            def.ctx = v.clone();
        }
        if let Some(v) = &cli.kv {
            def.kv = v.clone();
        }
        if let Some(v) = &cli.budget {
            def.budget = v.clone();
        }
        if let Some(v) = &cli.vision {
            def.vision = v.clone();
        }
        if let Some(v) = cli.spec {
            def.spec = v;
        }
    }
    let ctx_tokens = parse_ctx_tokens(&def.ctx)?;
    Ok(LaunchRecipe {
        backend_exe: backend.executable.clone(),
        backend_style: backend.style.clone(),
        model_id: m.map(|x| x.id.clone()).unwrap_or_default(),
        model_name: m
            .map(|x| x.display_name.clone())
            .unwrap_or_else(|| "No models installed".into()),
        model_path: m.map(|x| x.path.clone()).unwrap_or_default(),
        config_path: m.and_then(|x| x.config_path.clone()),
        ctx_tokens,
        kv_format: def.kv,
        budget_gib: def.budget,
        vision_mode: def.vision,
        spec_tokens: def.spec,
        backend_port: m.map(|x| x.port).unwrap_or(backend.default_port),
        pass_budget: def.pass_budget,
        env: def.env,
        extra_args: def.extra_args,
    })
}

pub fn build_catalog_recipes(
    backend: &backends::BackendSpec,
    models: &[InstalledModel],
    settings: &TempestSettings,
) -> Result<Vec<LaunchRecipe>, String> {
    models
        .iter()
        .map(|m| build_launch_recipe(backend, Some(m), settings, None))
        .collect()
}

fn snapshot_json(s: &daemon::DaemonSnapshot) -> serde_json::Value {
    serde_json::json!({ "phase": format!("{:?}", s.phase), "model_name": s.model_name, "last_event": s.last_event, "backend_port": s.backend_port, "idle_timeout_secs": s.idle_timeout_secs, "seconds_until_unload": s.seconds_until_unload, "proxy_bound": s.proxy_bound, "active_requests": s.active_requests })
}

fn build_paseo_init_script(paseo_port: u16) -> String {
    let template = r#"(function () {
  if (window === window.top) return;
  function isExternalHttp(raw) {
    try {
      var u = new URL(raw, location.href);
      if (u.protocol !== "http:" && u.protocol !== "https:") return null;
      if (u.origin === location.origin) return null;
      return u.href;
    } catch (_) {
      return null;
    }
  }
  function forwardExternal(url) {
    try {
      window.parent.postMessage({ type: "tempest-open-external", url: url }, "*");
    } catch (err) {
      console.error("Failed to forward external URL:", err);
    }
  }
  var origOpen = window.open;
  window.open = function (url, target, features) {
    var ext = typeof url === "string" ? isExternalHttp(url) : null;
    if (ext) {
      forwardExternal(ext);
      return null;
    }
    return origOpen ? origOpen.call(window, url, target, features) : null;
  };
  document.addEventListener("click", function (ev) {
    var a = ev.target && ev.target.closest ? ev.target.closest("a[href]") : null;
    if (!a) return;
    var href = a.getAttribute("href") || "";
    var ext = isExternalHttp(href);
    if (ext) {
      ev.preventDefault();
      ev.stopPropagation();
      forwardExternal(ext);
    }
  }, true);
  if (location.port === "__PASEO_PORT__") {
    window.addEventListener("message", function (e) {
      if (e.source !== window.parent) return;
      if (!e.data || e.data.type !== "tempest-theme") return;
      var t = e.data.theme;
      if (t !== "dark" && t !== "light") return;
      var wantId = t === "light" ? "paseo-tempest-theme/theme/tempest-light" : "paseo-tempest-theme/theme/tempest-dark";
      var cur = {};
      try {
        var raw = localStorage.getItem("@paseo:app-settings");
        if (raw) cur = JSON.parse(raw) || {};
      } catch (err) {
        console.error("Failed to read Paseo app settings:", err);
        return;
      }
      if (cur.theme !== "plugin" || cur.pluginThemeId !== wantId) {
        cur.theme = "plugin";
        cur.pluginThemeId = wantId;
        cur.pluginThemeSnapshot = null;
        try {
          localStorage.setItem("@paseo:app-settings", JSON.stringify(cur));
        } catch (err) {
          console.error("Failed to save Paseo app settings:", err);
          return;
        }
        location.reload();
      }
    });
  }
})();"#;
    template.replace("__PASEO_PORT__", &paseo_port.to_string())
}

fn apply_start_with_windows(enabled: bool) -> Result<(), String> {
    #[cfg(windows)]
    {
        const RUN_KEY: &str = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run";
        const VALUE_NAME: &str = "Tempest";
        if enabled {
            let exe = std::env::current_exe()
                .map_err(|e| format!("Failed to resolve Tempest executable path: {e}"))?;
            let exe_arg = format!("\"{}\"", exe.display());
            let out = win_proc::hidden_cmd("reg")
                .args([
                    "add", RUN_KEY, "/v", VALUE_NAME, "/t", "REG_SZ", "/d", &exe_arg, "/f",
                ])
                .output()
                .map_err(|e| format!("Failed to run reg.exe: {e}"))?;
            if !out.status.success() {
                let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
                return Err(format!("Failed to enable Start with Windows: {err}"));
            }
        } else {
            let query = win_proc::hidden_cmd("reg")
                .args(["query", RUN_KEY, "/v", VALUE_NAME])
                .output()
                .map_err(|e| format!("Failed to run reg.exe: {e}"))?;
            if query.status.success() {
                let out = win_proc::hidden_cmd("reg")
                    .args(["delete", RUN_KEY, "/v", VALUE_NAME, "/f"])
                    .output()
                    .map_err(|e| format!("Failed to run reg.exe: {e}"))?;
                if !out.status.success() {
                    let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
                    return Err(format!("Failed to disable Start with Windows: {err}"));
                }
            }
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = enabled;
        Err("Start with Windows is only supported on Windows".into())
    }
}

fn validate_external_url(url: &str) -> Result<String, String> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return Err("URL cannot be empty".into());
    }
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err("URL contains invalid characters".into());
    }
    let lower = trimmed.to_ascii_lowercase();
    if !lower.starts_with("http://") && !lower.starts_with("https://") {
        return Err(format!("Refusing to open non-http(s) URL: {trimmed}"));
    }
    Ok(trimmed.to_string())
}

#[tauri::command]
fn open_external_url(url: String) -> Result<(), String> {
    let valid = validate_external_url(&url)?;
    #[cfg(windows)]
    {
        // explorer.exe may return exit code 1 even on success, so use
        // rundll32 FileProtocolHandler and check its exit status instead.
        let status = std::process::Command::new("rundll32.exe")
            .args(["url.dll,FileProtocolHandler", &valid])
            .status()
            .map_err(|e| format!("Failed to open URL: {e}"))?;
        if !status.success() {
            return Err(format!("Failed to open URL (exit status {status})"));
        }
        Ok(())
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open")
            .arg(&valid)
            .spawn()
            .map_err(|e| format!("Failed to open URL: {e}"))?;
        Ok(())
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        std::process::Command::new("xdg-open")
            .arg(&valid)
            .spawn()
            .map_err(|e| format!("Failed to open URL: {e}"))?;
        Ok(())
    }
}

#[tauri::command]
async fn get_hardware_presets() -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(|| {
        let detected = core::hardware_presets::detect_hardware();
        let presets = core::hardware_presets::preset_table();
        serde_json::json!({
            "detected": {
                "gpu_name": detected.gpu_name,
                "vram_gib": detected.vram_gib,
                "ram_gib": detected.ram_gib,
                "matched_preset_id": detected.matched_preset_id,
            },
            "presets": presets,
        })
    })
    .await
    .map_err(|e| format!("Hardware preset detection failed: {e}"))
}

#[tauri::command]
fn get_state(state: State<'_, AppState>) -> serde_json::Value {
    let settings = state.settings.lock().unwrap();
    let models = state.models.lock().unwrap();
    let idx = *state.selected_model_idx.lock().unwrap();
    let sel = models.get(idx);
    let mut snap = snapshot_json(&state.daemon.snapshot());
    let live = state.live.lock().unwrap().clone();
    if live.online && snap["phase"] == "Idle" {
        snap["phase"] = serde_json::json!("Ready");
        snap["backend_port"] = serde_json::json!(live.port);
        if !live.model_name.is_empty() {
            snap["model_name"] = serde_json::json!(live.model_name);
        }
        snap["last_event"] =
            serde_json::json!(format!("Attached to live backend on :{}", live.port));
    }
    serde_json::json!({
        "snapshot": snap,
        "live": { "online": live.online, "port": live.port, "model_name": live.model_name },
        "settings": *settings,
        "models": *models,
        "selected_model_idx": idx,
        "defaults": sel.map(|m| settings.defaults_for(&m.id, m.default_spec)),
        "paseo_port": paseo_mgr::resolve_port(),
        "app_version": env!("CARGO_PKG_VERSION"),
        "tempest_port_env": std::env::var("TEMPEST_PORT").ok().filter(|v| !v.trim().is_empty())
    })
}

#[tauri::command]
async fn wake_model(state: State<'_, AppState>) -> Result<(), String> {
    state.daemon.ensure_ready().await
}

#[tauri::command]
async fn unload_model(state: State<'_, AppState>) -> Result<(), String> {
    state.daemon.unload_now("Manual unload").await;
    Ok(())
}

#[tauri::command]
fn select_model(state: State<'_, AppState>, index: usize) -> Result<(), String> {
    let recipe = {
        let backend = state.backend.lock().unwrap().clone();
        let models = state.models.lock().unwrap();
        let settings = state.settings.lock().unwrap();
        build_launch_recipe(&backend, models.get(index), &settings, None)?
    };
    *state.selected_model_idx.lock().unwrap() = index;
    state.daemon.update_recipe(recipe);
    Ok(())
}

#[tauri::command(rename_all = "snake_case")]
#[allow(clippy::too_many_arguments)]
fn save_settings(
    state: State<'_, AppState>,
    theme: Option<String>,
    close_action: Option<String>,
    idle_timeout_secs: Option<u64>,
    model_dirs: Option<Vec<String>>,
    start_with_windows: Option<bool>,
    attach_model_to_app: Option<bool>,
    topbar_collapsed: Option<bool>,
    proxy_port: Option<u16>,
) -> Result<(), String> {
    if let Some(enabled) = start_with_windows {
        apply_start_with_windows(enabled)?;
    }
    if let Some(p) = proxy_port {
        if p == 0 {
            return Err("Invalid proxy port '0' (expected 1..=65535)".into());
        }
    }
    let sync_model_dirs = model_dirs.is_some();
    let mut s = state.settings.lock().unwrap();
    if let Some(t) = theme {
        s.theme = if t == "light" {
            ThemeMode::Light
        } else {
            ThemeMode::Dark
        };
    }
    if let Some(c) = close_action {
        s.close_action = CloseAction::from_label(&c)?;
    }
    if let Some(v) = idle_timeout_secs {
        s.idle_timeout_mins = v / 60;
        state.daemon.set_idle_timeout(v);
    }
    if let Some(d) = model_dirs {
        s.model_dirs = d;
    }
    if let Some(enabled) = start_with_windows {
        s.start_with_windows = enabled;
    }
    if let Some(attach) = attach_model_to_app {
        s.attach_model_to_app = attach;
        state.daemon.set_attach_model_to_app(attach);
    }
    if let Some(collapsed) = topbar_collapsed {
        s.topbar_collapsed = collapsed;
    }
    if let Some(p) = proxy_port {
        s.proxy_port = p;
    }
    settings::save_settings(&s)?;
    if sync_model_dirs {
        // Keep <TEMPEST_HOME>\\ui_state.json in sync (preserves other keys);
        // without this, model_dirs diverge between settings.json and the
        // ui_state that catalog::model_dirs_from_ui_state reads.
        core::config::update_ui_state_model_dirs(&core_home(), &s.model_dirs)?;
    }
    if let Some(p) = proxy_port {
        // Best-effort: keep config.json `port` in sync with proxy_port.
        let home = core_home();
        if let Ok(mut cfg) = core::config::load_config(&home) {
            if cfg.port != p && core::config::set_value(&mut cfg, "port", &p.to_string()).is_ok() {
                let _ = core::config::save_config(&home, &cfg);
            }
        }
    }
    Ok(())
}

#[tauri::command(rename_all = "snake_case")]
#[allow(clippy::too_many_arguments)]
fn save_model_defaults(
    state: State<'_, AppState>,
    ctx: String,
    kv: String,
    budget: String,
    vision: String,
    spec: u32,
    pass_budget: bool,
    env: std::collections::BTreeMap<String, String>,
    extra_args: Vec<String>,
) -> Result<(), String> {
    let _ = parse_ctx_tokens(&ctx)?;
    let (catalog, recipe) = {
        let mut s = state.settings.lock().unwrap();
        let models = state.models.lock().unwrap();
        let idx = clamp_selected_idx(*state.selected_model_idx.lock().unwrap(), models.len());
        let backend = state.backend.lock().unwrap().clone();
        let sel = models.get(idx);
        if let Some(m) = sel {
            s.model_defaults.insert(
                m.id.clone(),
                ModelDefaults {
                    ctx,
                    kv,
                    budget,
                    vision,
                    spec,
                    pass_budget,
                    env,
                    extra_args,
                },
            );
        }
        settings::save_settings(&s)?;
        (
            build_catalog_recipes(&backend, &models, &s)?,
            build_launch_recipe(&backend, sel, &s, None)?,
        )
    };
    state.daemon.set_catalog(catalog);
    state.daemon.update_recipe(recipe);
    Ok(())
}

/// Always scans `<home>\models` first, then the user's configured dirs (deduplicated,
/// case-insensitive), matching `core::catalog::configured_model_dirs`.
fn effective_model_dirs(
    home: &core::home::TempestHome,
    settings: &TempestSettings,
) -> Vec<std::path::PathBuf> {
    let mut out: Vec<std::path::PathBuf> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    for dir in std::iter::once(home.models_dir()).chain(settings.model_dir_paths()) {
        let key = dir.to_string_lossy().to_ascii_lowercase();
        if !seen.contains(&key) {
            seen.push(key);
            out.push(dir);
        }
    }
    out
}

fn rescan_models_inner(state: &AppState) -> Vec<InstalledModel> {
    let dirs = effective_model_dirs(&core_home(), &state.settings.lock().unwrap());
    let found = models_catalog::scan_installed_models(&dirs);
    let (catalog, recipe) = {
        let mut idx_guard = state.selected_model_idx.lock().unwrap();
        *idx_guard = clamp_selected_idx(*idx_guard, found.len());
        let backend = state.backend.lock().unwrap().clone();
        let settings = state.settings.lock().unwrap();
        let catalog = build_catalog_recipes(&backend, &found, &settings).unwrap_or_default();
        let r = if found.is_empty() {
            None
        } else {
            build_launch_recipe(&backend, found.get(*idx_guard), &settings, None).ok()
        };
        *state.models.lock().unwrap() = found.clone();
        (catalog, r)
    };
    state.daemon.set_catalog(catalog);
    if let Some(r) = recipe {
        state.daemon.update_recipe(r);
    }
    found
}

#[tauri::command]
fn rescan_models(state: State<'_, AppState>) -> Result<Vec<InstalledModel>, String> {
    let dirs = effective_model_dirs(&core_home(), &state.settings.lock().unwrap());
    let found = models_catalog::scan_installed_models(&dirs);
    let (catalog, recipe) = {
        let mut idx_guard = state.selected_model_idx.lock().unwrap();
        *idx_guard = clamp_selected_idx(*idx_guard, found.len());
        let backend = state.backend.lock().unwrap().clone();
        let settings = state.settings.lock().unwrap();
        let catalog = build_catalog_recipes(&backend, &found, &settings)?;
        let r = if found.is_empty() {
            None
        } else {
            Some(build_launch_recipe(
                &backend,
                found.get(*idx_guard),
                &settings,
                None,
            )?)
        };
        *state.models.lock().unwrap() = found.clone();
        (catalog, r)
    };
    state.daemon.set_catalog(catalog);
    if let Some(r) = recipe {
        state.daemon.update_recipe(r);
    }
    Ok(found)
}

#[tauri::command]
async fn get_memory_snapshot() -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(|| {
        let s = vram_apps::query_vram_snapshot(&std::collections::HashSet::new());
        serde_json::json!({ "ram_used_gib": s.ram_used_gib, "ram_total_gib": s.ram_total_gib, "adapter_vram_mib": s.adapter_vram_mib, "error": s.error, "processes": s.processes.iter().map(|p| serde_json::json!({ "pid": p.pid, "name": p.name, "vram_mib": p.vram_mib, "tier": format!("{:?}", p.tier) })).collect::<Vec<_>>() })
    })
    .await
    .map_err(|e| format!("Memory snapshot task failed: {e}"))
}

#[tauri::command]
fn close_vram_apps(targets: Vec<(u32, String)>) -> serde_json::Value {
    let r = vram_apps::close_selected(&targets);
    serde_json::json!({ "closed": r.closed, "failed_elevated": r.failed_elevated, "admin_command": r.admin_command })
}

#[tauri::command]
fn hide_to_tray(app: tauri::AppHandle) {
    if let Some(w) = app.get_webview_window("tempest") {
        let _ = w.hide();
    }
}

#[tauri::command]
fn quit_app(app: tauri::AppHandle, state: State<'_, AppState>) {
    unload_and_exit(app, state.daemon.clone());
}

#[tauri::command]
async fn get_paseo_status() -> Result<paseo_mgr::PaseoStatus, String> {
    tauri::async_runtime::spawn_blocking(paseo_mgr::probe_status)
        .await
        .map_err(|e| format!("Paseo status task failed: {e}"))
}
#[tauri::command]
async fn start_paseo() -> Result<paseo_mgr::PaseoStatus, String> {
    tauri::async_runtime::spawn_blocking(paseo_mgr::start_paseo)
        .await
        .map_err(|e| format!("Paseo task failed: {e}"))?
}
#[tauri::command]
async fn stop_paseo() -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(paseo_mgr::stop_paseo)
        .await
        .map_err(|e| format!("Paseo task failed: {e}"))?
}

fn core_home() -> core::home::TempestHome {
    core::home::TempestHome::from_env_or_default()
}

#[tauri::command]
async fn core_probe() -> Result<core::probe::ProbeReport, String> {
    tauri::async_runtime::spawn_blocking(|| core::probe::run_probe(&core_home()))
        .await
        .map_err(|e| format!("core_probe task failed: {e}"))?
}

#[tauri::command]
async fn core_config_get() -> Result<core::config::TempestConfig, String> {
    tauri::async_runtime::spawn_blocking(|| core::config::load_config(&core_home()))
        .await
        .map_err(|e| format!("core_config_get task failed: {e}"))?
}

#[tauri::command]
async fn core_config_set(key: String, value: String) -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let home = core_home();
        let mut cfg = core::config::load_config(&home)?;
        let _ = core::config::set_value(&mut cfg, &key, &value)?;
        core::config::save_config(&home, &cfg)?;
        if key.trim() == "port" {
            // Best-effort: keep settings.json proxy_port in sync with
            // config.json `port` (the daemon proxy reads one, tempest-ctl
            // the other). model_defaults in settings.json are untouched.
            if let Ok(port) = value.trim().parse::<u16>() {
                let mut s = settings::load_settings();
                if s.proxy_port != port {
                    s.proxy_port = port;
                    let _ = settings::save_settings(&s);
                }
            }
        }
        serde_json::to_value(&cfg).map_err(|e| format!("serialize config: {e}"))
    })
    .await
    .map_err(|e| format!("core_config_set task failed: {e}"))?
}

#[tauri::command]
async fn core_catalog_list() -> Result<core::catalog::CatalogFile, String> {
    tauri::async_runtime::spawn_blocking(|| core::catalog::load_catalog(&core_home()))
        .await
        .map_err(|e| format!("core_catalog_list task failed: {e}"))?
}

#[tauri::command]
async fn core_catalog_recommend() -> Result<Vec<core::catalog::ModelFit>, String> {
    tauri::async_runtime::spawn_blocking(|| {
        core::probe::run_probe(&core_home()).map(|report| report.recommendations)
    })
    .await
    .map_err(|e| format!("core_catalog_recommend task failed: {e}"))?
}

#[tauri::command]
async fn core_model_download(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    id: String,
    url: Option<String>,
) -> Result<serde_json::Value, String> {
    let cancel = Arc::new(AtomicBool::new(false));
    {
        let mut map = state.download_cancel.lock().unwrap();
        if map.contains_key(&id) {
            return Err(format!("Download already in progress for '{id}'"));
        }
        map.insert(id.clone(), cancel.clone());
    }
    let last_downloaded = Arc::new(AtomicU64::new(0));
    let progress_app = app.clone();
    let progress_last = last_downloaded.clone();
    let progress_id = id.clone();
    let on_progress = move |downloaded: u64, total: Option<u64>| {
        progress_last.store(downloaded, Ordering::SeqCst);
        let _ = progress_app.emit(
            "core://download-progress",
            serde_json::json!({
                "id": progress_id,
                "downloaded": downloaded,
                "total": total,
                "done": false,
                "error": null
            }),
        );
    };
    let result = core::catalog::download_model(
        &core_home(),
        &id,
        url.as_deref(),
        None,
        &cancel,
        on_progress,
    )
    .await;
    {
        let mut map = state.download_cancel.lock().unwrap();
        map.remove(&id);
    }
    match result {
        Ok((model, download)) => {
            let _ = app.emit(
                "core://download-progress",
                serde_json::json!({
                    "id": id,
                    "downloaded": download.bytes_total,
                    "total": download.bytes_total,
                    "done": true,
                    "error": null
                }),
            );
            Ok(serde_json::json!({ "model": model, "download": download }))
        }
        Err(e) => {
            let _ = app.emit(
                "core://download-progress",
                serde_json::json!({
                    "id": id,
                    "downloaded": last_downloaded.load(Ordering::SeqCst),
                    "total": null,
                    "done": true,
                    "error": e
                }),
            );
            Err(e)
        }
    }
}

#[tauri::command]
fn core_model_cancel_download(state: State<'_, AppState>, id: String) -> Result<bool, String> {
    let map = state.download_cancel.lock().unwrap();
    if let Some(flag) = map.get(&id) {
        flag.store(true, Ordering::SeqCst);
        Ok(true)
    } else {
        Ok(false)
    }
}

#[tauri::command]
async fn core_model_register(
    path: String,
    id: Option<String>,
) -> Result<core::catalog::RegisteredModel, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let resolved_id = id
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                std::path::Path::new(&path)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("model")
                    .to_string()
            });
        core::catalog::register_local_model(
            &core_home(),
            std::path::Path::new(&path),
            &resolved_id,
            None,
            "registered",
            None,
        )
    })
    .await
    .map_err(|e| format!("core_model_register task failed: {e}"))?
}

#[tauri::command]
async fn core_model_remove(id: String) -> Result<bool, String> {
    tauri::async_runtime::spawn_blocking(move || core::catalog::remove_model(&core_home(), &id))
        .await
        .map_err(|e| format!("core_model_remove task failed: {e}"))?
}

/// Deduplicates model dirs case-insensitively, appending `new_dir` if new.
fn dedupe_model_dirs(existing: &[String], new_dir: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for d in existing.iter().chain(std::iter::once(&new_dir.to_string())) {
        let t = d.trim();
        if !t.is_empty() && !out.iter().any(|x| x.eq_ignore_ascii_case(t)) {
            out.push(t.to_string());
        }
    }
    out
}

/// Persists `model_dirs` into `<TEMPEST_HOME>\\ui_state.json` (preserving other keys).
/// Delegates to `core::config::update_ui_state_model_dirs` so the GUI and
/// lib-level tests exercise the same code path.
fn update_ui_state_model_dirs(
    home: &core::home::TempestHome,
    dirs: &[String],
) -> Result<(), String> {
    core::config::update_ui_state_model_dirs(home, dirs)
}

#[tauri::command]
fn pick_basalt_file() -> Vec<String> {
    #[cfg(windows)]
    {
        let script = r#"Add-Type -AssemblyName System.Windows.Forms; $dlg = New-Object System.Windows.Forms.OpenFileDialog; $dlg.Filter = 'Basalt/Caldera models (*.basalt;*.caldera)|*.basalt;*.caldera|All files (*.*)|*.*'; $dlg.Title = 'Pick Basalt/Caldera models'; $dlg.Multiselect = $true; if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { $dlg.FileNames | ForEach-Object { Write-Output $_ } }"#;
        let out = win_proc::hidden_cmd("powershell")
            .args(["-NoProfile", "-STA", "-Command", script])
            .output()
            .ok();
        let Some(out) = out else { return Vec::new() };
        if !out.status.success() {
            return Vec::new();
        }
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .map(str::to_string)
            .collect()
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

#[tauri::command(rename_all = "snake_case")]
fn pick_models_folder(state: State<'_, AppState>) -> Result<serde_json::Value, String> {
    #[cfg(windows)]
    {
        let script = r#"Add-Type -AssemblyName System.Windows.Forms; $dlg = New-Object System.Windows.Forms.FolderBrowserDialog; $dlg.Description = 'Select a folder containing .basalt / .caldera models'; $dlg.ShowNewFolderButton = $false; if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $dlg.SelectedPath }"#;
        let out = win_proc::hidden_cmd("powershell")
            .args(["-NoProfile", "-STA", "-Command", script])
            .output()
            .map_err(|e| format!("Failed to open folder picker: {e}"))?;
        if !out.status.success() {
            return Ok(serde_json::json!({ "folder": null, "added_models": 0 }));
        }
        let folder = String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(str::trim)
            .find(|line| !line.is_empty())
            .map(str::to_string);
        let Some(folder) = folder.filter(|f| std::path::Path::new(f).is_dir()) else {
            return Ok(serde_json::json!({ "folder": null, "added_models": 0 }));
        };
        // Persist to both legacy settings and ui_state (deduped), then rescan.
        let dirs = {
            let mut s = state.settings.lock().unwrap();
            s.model_dirs = dedupe_model_dirs(&s.model_dirs, &folder);
            let dirs = s.model_dirs.clone();
            settings::save_settings(&s)?;
            dirs
        };
        let _ = update_ui_state_model_dirs(&core_home(), &dirs);
        // Register every .basalt/.caldera pack directly in the folder.
        let home = core_home();
        if let Ok(entries) = std::fs::read_dir(&folder) {
            for entry in entries.flatten() {
                let p = entry.path();
                let ext = p
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if ext == "basalt" || ext == "caldera" {
                    let id = p
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("model")
                        .to_string();
                    let _ = core::catalog::register_local_model(
                        &home,
                        &p,
                        &id,
                        None,
                        "registered",
                        None,
                    );
                }
            }
        }
        let found = rescan_models_inner(&state);
        let added = found
            .iter()
            .filter(|m| {
                std::path::Path::new(&m.path)
                    .parent()
                    .map(|p| p.to_string_lossy().eq_ignore_ascii_case(&folder))
                    .unwrap_or(false)
            })
            .count();
        Ok(serde_json::json!({ "folder": folder, "added_models": added }))
    }
    #[cfg(not(windows))]
    {
        let _ = &state;
        Ok(serde_json::json!({ "folder": null, "added_models": 0 }))
    }
}

#[tauri::command]
async fn core_runtime_status() -> Result<core::runtime::RuntimeStatus, String> {
    tauri::async_runtime::spawn_blocking(|| {
        let home = core_home();
        let rocm_mode = core::config::load_config(&home)
            .map(|cfg| cfg.rocm_mode)
            .unwrap_or_else(|_| "isolated".to_string());
        Ok(core::runtime::inspect_runtime(&home, &rocm_mode))
    })
    .await
    .map_err(|e| format!("core_runtime_status task failed: {e}"))?
}

#[tauri::command(rename_all = "snake_case")]
async fn core_runtime_install(
    app: tauri::AppHandle,
    arch: Option<String>,
    rocm_mode: Option<String>,
    source: Option<String>,
    sha256: Option<String>,
) -> Result<serde_json::Value, String> {
    let emit = |stage: &str, message: &str, done: bool, error: Option<String>| {
        let _ = app.emit(
            "core://runtime-progress",
            serde_json::json!({ "stage": stage, "message": message, "done": done, "error": error }),
        );
    };
    let home = core_home();
    let rocm_mode = match rocm_mode
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        Some(mode) => mode,
        None => core::config::load_config(&home)
            .map(|cfg| cfg.rocm_mode)
            .unwrap_or_else(|_| "isolated".to_string()),
    };
    let arch_req = arch
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "auto".to_string());
    emit(
        "resolving",
        "Resolving runtime arch and release asset",
        false,
        None,
    );
    let arch = if arch_req.eq_ignore_ascii_case("auto") {
        match core::probe::run_probe(&home) {
            Ok(report) => {
                match core::runtime::resolve_runtime_arch(&arch_req, &report.hardware.arch_family) {
                    Ok(arch) => arch,
                    Err(e) => {
                        emit("resolving", &e, true, Some(e.clone()));
                        return Err(e);
                    }
                }
            }
            Err(e) => {
                emit("resolving", &e, true, Some(e.clone()));
                return Err(e);
            }
        }
    } else {
        match core::runtime::resolve_runtime_arch(&arch_req, "") {
            Ok(arch) => arch,
            Err(e) => {
                emit("resolving", &e, true, Some(e.clone()));
                return Err(e);
            }
        }
    };
    let (install_source, expected_sha) = match source
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        Some(src) => (src, sha256),
        None => match core::runtime::fetch_latest_release_asset(&arch).await {
            Ok(asset) => (asset.url, sha256.or(asset.sha256)),
            Err(e) => {
                emit("resolving", &e, true, Some(e.clone()));
                return Err(e);
            }
        },
    };
    emit(
        "runtime",
        &format!("Installing isolated ROCm runtime ({arch}) from {install_source}"),
        false,
        None,
    );
    let _runtime = match core::runtime::install_runtime(
        &home,
        &arch,
        &rocm_mode,
        &install_source,
        expected_sha.as_deref(),
    )
    .await
    {
        Ok(st) => st,
        Err(e) => {
            emit("runtime", &e, true, Some(e.clone()));
            return Err(e);
        }
    };
    emit("python", "Installing isolated Python 3.12", false, None);
    let python = match core::python_env::install_python(&home, None, None).await {
        Ok(py) => py,
        Err(e) => {
            emit("python", &e, true, Some(e.clone()));
            return Err(e);
        }
    };
    let runtime = core::runtime::inspect_runtime(&home, &rocm_mode);
    emit("done", "Runtime and isolated Python installed", true, None);
    Ok(serde_json::json!({ "runtime": runtime, "python": python, "source": install_source }))
}

#[tauri::command]
async fn core_paseo_status() -> Result<core::paseo::PaseoProbe, String> {
    tauri::async_runtime::spawn_blocking(|| core::paseo::inspect_paseo(&core_home()))
        .await
        .map_err(|e| format!("core_paseo_status task failed: {e}"))
}

#[tauri::command(rename_all = "snake_case")]
async fn core_paseo_install(dry_run: bool) -> Result<core::paseo::PaseoInstallResult, String> {
    core::paseo::install_paseo(&core_home(), dry_run, None, None).await
}

#[tauri::command]
async fn core_daemon_status() -> Result<core::daemon_ctl::DaemonStatus, String> {
    Ok(core::daemon_ctl::status_daemon(&core_home()).await)
}

#[tauri::command]
async fn core_daemon_start() -> Result<core::daemon_ctl::DaemonStatus, String> {
    let home = core_home();
    let cfg = core::config::load_config(&home)?;
    core::daemon_ctl::start_daemon(&home, &cfg, 120).await
}

#[tauri::command]
async fn core_daemon_stop() -> Result<core::daemon_ctl::DaemonStatus, String> {
    core::daemon_ctl::stop_daemon(&core_home()).await
}

#[tauri::command]
async fn core_daemon_logs() -> Result<core::daemon_ctl::DaemonLogs, String> {
    tauri::async_runtime::spawn_blocking(|| core::daemon_ctl::read_daemon_logs(&core_home()))
        .await
        .map_err(|e| format!("core_daemon_logs task failed: {e}"))
}

#[tauri::command]
async fn check_for_updates() -> Result<core::updater::UpdateCheckResult, String> {
    let arch_hint = tauri::async_runtime::spawn_blocking(|| {
        core::probe::run_probe(&core_home())
            .ok()
            .and_then(|r| match r.hardware.gpu_arch.as_str() {
                "gfx1201" | "gfx1200" => Some("rdna4".to_string()),
                "gfx1100" | "gfx1101" | "gfx1102" => Some("rdna3".to_string()),
                _ => None,
            })
    })
    .await
    .ok()
    .flatten();
    core::updater::check_for_updates(env!("CARGO_PKG_VERSION"), arch_hint.as_deref()).await
}

#[tauri::command]
async fn install_app_update(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    asset: core::updater::UpdateAsset,
    latest_version: String,
) -> Result<String, String> {
    state.daemon.unload_now("App update").await;
    let _ = tauri::async_runtime::spawn_blocking(paseo_mgr::stop_if_owned).await;
    let dest = core::updater::download_and_launch_installer(
        &asset,
        &latest_version,
        &std::env::temp_dir(),
    )
    .await?;
    let dest_str = dest.to_string_lossy().to_string();
    let app_exit = app.clone();
    tauri::async_runtime::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(350)).await;
        app_exit.exit(0);
    });
    Ok(dest_str)
}

fn main() {
    if should_set_disable_gpu(
        std::env::var("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS")
            .ok()
            .as_deref(),
    ) {
        std::env::set_var("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS", "--disable-gpu");
    }
    std::panic::set_hook(Box::new(|info| {
        let log_dir = settings::tempest_log_dir();
        let _ = std::fs::create_dir_all(&log_dir);
        let _ = std::fs::write(log_dir.join("desktop-panic.log"), format!("{info}\n"));
    }));
    let settings = settings::load_settings();
    let proxy_port = settings
        .resolve_proxy_port(std::env::var("TEMPEST_PORT").ok().as_deref())
        .unwrap_or_else(|e| {
            let log_dir = settings::tempest_log_dir();
            let _ = std::fs::create_dir_all(&log_dir);
            let _ = std::fs::write(log_dir.join("desktop-panic.log"), format!("{e}\n"));
            panic!("{e}");
        });
    let backends = backends::load_or_init_backends();
    let backend = backends
        .first()
        .cloned()
        .unwrap_or_else(|| backends::default_backends().into_iter().next().unwrap());
    let models =
        models_catalog::scan_installed_models(&effective_model_dirs(&core_home(), &settings));
    let catalog = build_catalog_recipes(&backend, &models, &settings).unwrap_or_else(|e| {
        let log_dir = settings::tempest_log_dir();
        let _ = std::fs::create_dir_all(&log_dir);
        let _ = std::fs::write(
            log_dir.join("desktop-panic.log"),
            format!("Invalid catalog launch recipe: {e}\n"),
        );
        panic!("Invalid catalog launch recipe: {e}");
    });
    let recipe =
        build_launch_recipe(&backend, models.first(), &settings, None).unwrap_or_else(|e| {
            let log_dir = settings::tempest_log_dir();
            let _ = std::fs::create_dir_all(&log_dir);
            let _ = std::fs::write(
                log_dir.join("desktop-panic.log"),
                format!("Invalid initial launch recipe: {e}\n"),
            );
            panic!("Invalid initial launch recipe: {e}");
        });
    let daemon = DaemonHandle::new(recipe);
    daemon.set_proxy_port(proxy_port);
    daemon.set_catalog(catalog);
    daemon.set_idle_timeout(settings.idle_timeout_mins * 60);
    daemon.set_attach_model_to_app(settings.attach_model_to_app);
    let state = AppState {
        daemon,
        settings: Mutex::new(settings),
        models: Mutex::new(models),
        backend: Mutex::new(backend),
        selected_model_idx: Mutex::new(0),
        live: Mutex::new(LiveBackend::default()),
        download_cancel: Mutex::new(HashMap::new()),
    };
    tauri::Builder::default()
        .manage(state)
        .invoke_handler(tauri::generate_handler![
            get_state,
            wake_model,
            unload_model,
            select_model,
            save_settings,
            save_model_defaults,
            rescan_models,
            get_memory_snapshot,
            close_vram_apps,
            hide_to_tray,
            quit_app,
            get_paseo_status,
            start_paseo,
            stop_paseo,
            open_external_url,
            get_hardware_presets,
            core_probe,
            core_config_get,
            core_config_set,
            core_catalog_list,
            core_catalog_recommend,
            core_model_download,
            core_model_cancel_download,
            core_model_register,
            core_model_remove,
            pick_basalt_file,
            pick_models_folder,
            core_runtime_status,
            core_runtime_install,
            core_paseo_status,
            core_paseo_install,
            core_daemon_status,
            core_daemon_start,
            core_daemon_stop,
            core_daemon_logs,
            check_for_updates,
            install_app_update
        ])
        .setup(move |app| {
            let win_cfg = app
                .config()
                .app
                .windows
                .iter()
                .find(|w| w.label == "tempest")
                .cloned()
                .ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        "Missing 'tempest' window config in tauri.conf.json",
                    )
                })?;
            let _win = tauri::WebviewWindowBuilder::from_config(app.handle(), &win_cfg)?
                .initialization_script_for_all_frames(build_paseo_init_script(
                    paseo_mgr::resolve_port(),
                ))
                .build()?;
            {
                let d = app.state::<AppState>().daemon.clone();
                tauri::async_runtime::spawn(async move {
                    d.start_background_tasks();
                });
            }
            {
                let handle = app.handle().clone();
                tauri::async_runtime::spawn(async move {
                    loop {
                        let probed =
                            daemon::probe_live_backend(&[daemon::QWEN_PORT, daemon::GLIMMER_PORT])
                                .await;
                        {
                            let st = handle.state::<AppState>();
                            let mut live = st.live.lock().unwrap();
                            if let Some((port, model_name)) = probed {
                                live.online = true;
                                live.port = port;
                                live.model_name = model_name;
                            } else {
                                live.online = false;
                                live.port = 0;
                                live.model_name.clear();
                            }
                        }
                        tokio::time::sleep(std::time::Duration::from_secs(3)).await;
                    }
                });
            }
            let tray = tray::TrayHandle::start(proxy_port);
            app.manage(tray.clone());
            {
                let handle = app.handle().clone();
                let daemon = app.state::<AppState>().daemon.clone();
                tauri::async_runtime::spawn(async move {
                    loop {
                        for cmd in tray.drain_commands() {
                            match cmd {
                                tray::TrayCommand::Show => {
                                    if let Some(w) = handle.get_webview_window("tempest") {
                                        let _ = w.show();
                                        let _ = w.set_focus();
                                    }
                                }
                                tray::TrayCommand::Unload => {
                                    daemon.unload_now("Tray unload").await;
                                }
                                tray::TrayCommand::Quit => {
                                    if daemon.attach_model_to_app() {
                                        daemon.unload_now("App quit").await;
                                    }
                                    let _ = tauri::async_runtime::spawn_blocking(
                                        paseo_mgr::stop_if_owned,
                                    )
                                    .await;
                                    handle.exit(0);
                                    return;
                                }
                            }
                        }
                        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
                    }
                });
            }
            if let Some(w) = app.get_webview_window("tempest") {
                let handle = app.handle().clone();
                let w2 = w.clone();
                w.on_window_event(move |ev| {
                    if let WindowEvent::CloseRequested { api, .. } = ev {
                        let action = handle
                            .state::<AppState>()
                            .settings
                            .lock()
                            .unwrap()
                            .close_action;
                        match action {
                            CloseAction::Minimize => {
                                let _ = w2.hide();
                                api.prevent_close();
                            }
                            CloseAction::Quit => {
                                api.prevent_close();
                                let d = handle.state::<AppState>().daemon.clone();
                                unload_and_exit(handle.clone(), d);
                            }
                            CloseAction::Ask => {
                                api.prevent_close();
                                let _ = handle.emit("tempest-close-requested", ());
                            }
                        }
                    }
                });
            }
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("Tempest desktop failed to run");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_model_dirs_includes_home_models_and_dedups() {
        let root = std::env::temp_dir().join(format!("tempest-emd-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let home = core::home::TempestHome::from_override(Some(&root));
        std::fs::create_dir_all(home.models_dir()).unwrap();
        std::fs::write(home.models_dir().join("test-model.basalt"), b"x").unwrap();

        let mut settings = TempestSettings::default();
        settings.model_dirs.clear();
        let dirs = effective_model_dirs(&home, &settings);
        assert_eq!(dirs, vec![home.models_dir()]);
        let found = models_catalog::scan_installed_models(&dirs);
        assert!(found.iter().any(|m| m.file_name.contains("test-model")));

        settings.model_dirs = vec![
            home.models_dir().to_string_lossy().to_uppercase(),
            home.models_dir().to_string_lossy().into_owned(),
        ];
        assert_eq!(effective_model_dirs(&home, &settings).len(), 1);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn fresh_user_e2e_discovers_model_and_builds_serve_args() {
        let root = std::env::temp_dir().join(format!("tempest-fresh-e2e-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let home = core::home::TempestHome::from_override(Some(&root));
        std::fs::create_dir_all(home.models_dir()).unwrap();
        let model_file = home.models_dir().join("Swift-Qwen4-35B-A3B-NVFP4.basalt");
        std::fs::write(&model_file, b"fake-basalt-pack").unwrap();

        let mut settings = TempestSettings::default();
        settings.model_dirs.clear();

        let dirs = effective_model_dirs(&home, &settings);
        assert_eq!(dirs, vec![home.models_dir()]);

        let found = models_catalog::scan_installed_models(&dirs);
        assert_eq!(found.len(), 1);
        let model = &found[0];
        assert_eq!(model.id, "qwen4-35b-a3b");
        assert!(model.config_path.is_none());

        let backend = backends::default_backends().into_iter().next().unwrap();
        let recipe = build_launch_recipe(&backend, Some(model), &settings, None).unwrap();
        assert_eq!(recipe.ctx_tokens, 262_144);
        assert!(recipe.config_path.is_none());

        let args = daemon::build_serve_args(&recipe, recipe.backend_port, None);
        assert!(args
            .windows(2)
            .any(|w| w == ["--model", model.path.as_str()]));
        assert!(args.windows(2).any(|w| w == ["--max-context", "262144"]));
        assert!(args.windows(2).any(|w| w == ["--kv", "nvfp4"]));
        assert!(args.windows(2).any(|w| w == ["--spec", "8"]));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn build_launch_recipe_flows_pass_budget_env_extra_args() {
        let mut settings = TempestSettings::default();
        settings.model_defaults.insert(
            "qwen4-35b-a3b".into(),
            ModelDefaults {
                pass_budget: false,
                env: std::collections::BTreeMap::from([("BASALT_KRATER_MOE".into(), "0".into())]),
                extra_args: vec!["--x".into()],
                ..ModelDefaults::default()
            },
        );
        let backend = backends::default_backends().into_iter().next().unwrap();
        let m = InstalledModel {
            id: "qwen4-35b-a3b".into(),
            display_name: "Q".into(),
            file_name: "q".into(),
            path: "q".into(),
            size_gib: 1.0,
            config_path: None,
            port: 11435,
            default_spec: 8,
        };
        let r = build_launch_recipe(&backend, Some(&m), &settings, None).unwrap();
        assert!(
            !r.pass_budget
                && r.env["BASALT_KRATER_MOE"] == "0"
                && r.extra_args == vec!["--x".to_string()]
        );
    }

    #[test]
    fn build_catalog_recipes_includes_all_installed_models() {
        let settings = TempestSettings::default();
        let backend = backends::default_backends().into_iter().next().unwrap();
        let models = vec![
            InstalledModel {
                id: "muse-glimmer-1.5-30b".into(),
                display_name: "Muse-Glimmer 1.5 30B (Base STQ-3.00)".into(),
                file_name: "glimmer.basalt".into(),
                path: "glimmer.basalt".into(),
                size_gib: 13.8,
                config_path: None,
                port: 11436,
                default_spec: 16,
            },
            InstalledModel {
                id: "qwen4-35b-a3b".into(),
                display_name: "Swift-Qwen4-35B-A3B NVFP4".into(),
                file_name: "qwen.basalt".into(),
                path: "qwen.basalt".into(),
                size_gib: 32.0,
                config_path: None,
                port: 11435,
                default_spec: 8,
            },
        ];
        let catalog = build_catalog_recipes(&backend, &models, &settings).unwrap();
        assert_eq!(catalog.len(), 2);
        assert_eq!(catalog[0].model_id, "muse-glimmer-1.5-30b");
        assert_eq!(catalog[0].backend_port, 11436);
        assert_eq!(catalog[1].model_id, "qwen4-35b-a3b");
        assert_eq!(catalog[1].backend_port, 11435);
    }

    #[test]
    fn parse_ctx_tokens_supports_general_sizes_and_bounds() {
        assert_eq!(parse_ctx_tokens("16K"), Ok(16_384));
        assert_eq!(parse_ctx_tokens("32K"), Ok(32_768));
        assert_eq!(parse_ctx_tokens(" 128k "), Ok(131_072));
        assert_eq!(parse_ctx_tokens("65536"), Ok(65_536));
        assert_eq!(parse_ctx_tokens("256K"), Ok(262_144));
        assert_eq!(parse_ctx_tokens("384K"), Ok(393_216));
        assert_eq!(parse_ctx_tokens("512K"), Ok(524_288));
        assert_eq!(parse_ctx_tokens("1M"), Ok(1_048_576));
        assert_eq!(parse_ctx_tokens("1m"), Ok(1_048_576));
        assert_eq!(parse_ctx_tokens("2M"), Ok(2_097_152));
        assert!(parse_ctx_tokens("0").is_err());
        assert!(parse_ctx_tokens("2048").is_err());
        assert!(parse_ctx_tokens("4M").is_err());
        assert!(parse_ctx_tokens("-16K").is_err());
        assert!(parse_ctx_tokens("99999999999999999999M").is_err());
        assert!(parse_ctx_tokens("bogus").is_err());
        assert!(parse_ctx_tokens("").is_err());
    }

    #[test]
    fn dedupe_model_dirs_is_case_insensitive_and_appends_new() {
        assert_eq!(
            dedupe_model_dirs(&["C:\\Models".into()], "c:\\models"),
            vec!["C:\\Models"]
        );
        assert_eq!(
            dedupe_model_dirs(&["C:\\Models".into()], "D:\\Packs"),
            vec!["C:\\Models", "D:\\Packs"]
        );
        assert_eq!(dedupe_model_dirs(&[], "  "), Vec::<String>::new());
    }

    #[test]
    fn clamps_selected_model_idx_after_rescan() {
        assert_eq!(clamp_selected_idx(3, 2), 1);
        assert_eq!(clamp_selected_idx(1, 2), 1);
        assert_eq!(clamp_selected_idx(5, 0), 0);
    }

    #[test]
    fn webview2_disable_gpu_only_when_unset() {
        assert!(should_set_disable_gpu(None));
        assert!(should_set_disable_gpu(Some("")));
        assert!(!should_set_disable_gpu(Some("--use-angle=d3d11")));
    }

    #[test]
    fn tempest_log_dir_uses_appdata_tempest_logs() {
        let dir = settings::tempest_log_dir();
        assert!(dir.ends_with(std::path::Path::new("tempest").join("logs")));
    }

    #[test]
    fn validate_external_url_allows_only_http_and_https() {
        assert_eq!(
            validate_external_url("https://antigravity.google/download"),
            Ok("https://antigravity.google/download".into())
        );
        assert_eq!(
            validate_external_url("http://127.0.0.1:8080/foo"),
            Ok("http://127.0.0.1:8080/foo".into())
        );
        assert!(validate_external_url("javascript:alert(1)").is_err());
        assert!(validate_external_url("file:///C:/Windows/System32/cmd.exe").is_err());
        assert!(validate_external_url("https://example.com\n&calc").is_err());
        assert!(validate_external_url("").is_err());
    }

    #[test]
    fn paseo_init_script_bridges_external_links_without_css_override() {
        let script = build_paseo_init_script(6767);
        assert!(script.contains("tempest-open-external"));
        assert!(script.contains("window.open"));
        assert!(script.contains("@paseo:app-settings"));
        assert!(script.contains(r#"location.port === "6767""#));
        assert!(script.contains("paseo-tempest-theme/theme/tempest-dark"));
        assert!(script.contains("paseo-tempest-theme/theme/tempest-light"));
        assert!(!script.contains("tempest-paseo-theme"));

        let custom = build_paseo_init_script(7777);
        assert!(custom.contains(r#"location.port === "7777""#));
        assert!(!custom.contains(r#"location.port === "6767""#));
    }
}
