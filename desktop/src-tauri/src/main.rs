#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[path = "../../../launcher/src/win_proc.rs"] mod win_proc;
#[path = "../../../launcher/src/settings.rs"] mod settings;
#[path = "../../../launcher/src/backends.rs"] mod backends;
#[path = "../../../launcher/src/models_catalog.rs"] mod models_catalog;
#[path = "../../../launcher/src/daemon.rs"] mod daemon;
#[path = "../../../launcher/src/vram_apps.rs"] mod vram_apps;
#[path = "../../../launcher/src/tray.rs"] mod tray;
#[path = "../../../launcher/src/telemetry.rs"] mod telemetry;
#[path = "../../../launcher/src/usage_log.rs"] mod usage_log;
#[path = "../../../launcher/src/config_sync.rs"] mod config_sync;
mod paseo_mgr;

use daemon::{DaemonHandle, LaunchRecipe};
use models_catalog::InstalledModel;
use settings::{CloseAction, CliArgs, ModelDefaults, TempestSettings, ThemeMode};
use std::sync::Mutex;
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
}

fn parse_ctx_tokens(label: &str) -> u64 {
    match label { "64K" => 65_536, "128K" => 131_072, "256K" => 262_144, "384K" => 393_216, "512K" => 524_288, _ => 65_536 }
}

pub fn build_launch_recipe(backend: &backends::BackendSpec, m: Option<&InstalledModel>, settings: &TempestSettings, cli: Option<&CliArgs>) -> LaunchRecipe {
    let mut def = settings.defaults_for(m.map(|x| x.id.as_str()).unwrap_or("qwen4-35b-a3b"), m.map(|x| x.default_spec).unwrap_or(8));
    if let Some(cli) = cli {
        if let Some(v) = &cli.ctx { def.ctx = v.clone(); }
        if let Some(v) = &cli.kv { def.kv = v.clone(); }
        if let Some(v) = &cli.budget { def.budget = v.clone(); }
        if let Some(v) = &cli.vision { def.vision = v.clone(); }
        if let Some(v) = cli.spec { def.spec = v; }
    }
    LaunchRecipe {
        backend_exe: backend.executable.clone(),
        backend_style: backend.style.clone(),
        model_id: m.map(|x| x.id.clone()).unwrap_or_else(|| "qwen4-35b-a3b".into()),
        model_name: m.map(|x| x.display_name.clone()).unwrap_or_else(|| "Select model".into()),
        model_path: m.map(|x| x.path.clone()).unwrap_or_default(),
        config_path: m.and_then(|x| x.config_path.clone()),
        ctx_tokens: parse_ctx_tokens(&def.ctx),
        kv_format: def.kv,
        budget_gib: def.budget,
        vision_mode: def.vision,
        spec_tokens: def.spec,
        backend_port: m.map(|x| x.port).unwrap_or(backend.default_port),
        pass_budget: def.pass_budget,
        env: def.env,
        extra_args: def.extra_args,
    }
}

fn snapshot_json(s: &daemon::DaemonSnapshot) -> serde_json::Value {
    serde_json::json!({ "phase": format!("{:?}", s.phase), "model_name": s.model_name, "last_event": s.last_event, "backend_port": s.backend_port, "idle_timeout_secs": s.idle_timeout_secs, "seconds_until_unload": s.seconds_until_unload, "proxy_bound": s.proxy_bound, "active_requests": s.active_requests })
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
        snap["last_event"] = serde_json::json!(format!("Attached to live backend on :{}", live.port));
    }
    serde_json::json!({
        "snapshot": snap,
        "live": { "online": live.online, "port": live.port, "model_name": live.model_name },
        "settings": *settings,
        "models": *models,
        "selected_model_idx": idx,
        "defaults": sel.map(|m| settings.defaults_for(&m.id, m.default_spec))
    })
}

#[tauri::command]
async fn wake_model(state: State<'_, AppState>) -> Result<(), String> { state.daemon.ensure_ready().await }

#[tauri::command]
async fn unload_model(state: State<'_, AppState>) -> Result<(), String> { state.daemon.unload_now("Manual unload").await; Ok(()) }

#[tauri::command]
fn select_model(state: State<'_, AppState>, index: usize) {
    let recipe = { let backend = state.backend.lock().unwrap().clone(); let models = state.models.lock().unwrap(); let settings = state.settings.lock().unwrap(); build_launch_recipe(&backend, models.get(index), &settings, None) };
    *state.selected_model_idx.lock().unwrap() = index;
    state.daemon.update_recipe(recipe);
}

#[tauri::command]
fn save_settings(state: State<'_, AppState>, theme: Option<String>, close_action: Option<String>, idle_timeout_secs: Option<u64>, model_dirs: Option<Vec<String>>) {
    let mut s = state.settings.lock().unwrap();
    if let Some(t) = theme { s.theme = if t == "light" { ThemeMode::Light } else { ThemeMode::Dark }; }
    if let Some(c) = close_action { s.close_action = CloseAction::from_label(&c); }
    if let Some(v) = idle_timeout_secs { s.idle_timeout_mins = v / 60; state.daemon.set_idle_timeout(v); }
    if let Some(d) = model_dirs { s.model_dirs = d; }
    settings::save_settings(&s);
}

#[tauri::command]
fn save_model_defaults(state: State<'_, AppState>, ctx: String, kv: String, budget: String, vision: String, spec: u32, pass_budget: bool, env: std::collections::BTreeMap<String, String>, extra_args: Vec<String>) {
    let mut s = state.settings.lock().unwrap();
    let models = state.models.lock().unwrap();
    if let Some(m) = models.get(*state.selected_model_idx.lock().unwrap()) {
        s.model_defaults.insert(m.id.clone(), ModelDefaults { ctx, kv, budget, vision, spec, pass_budget, env, extra_args });
    }
    settings::save_settings(&s);
}

#[tauri::command]
fn rescan_models(state: State<'_, AppState>) -> Vec<InstalledModel> {
    let dirs = state.settings.lock().unwrap().model_dir_paths();
    let found = models_catalog::scan_installed_models(&dirs);
    *state.models.lock().unwrap() = found.clone(); found
}

#[tauri::command]
fn get_memory_snapshot() -> serde_json::Value {
    let s = vram_apps::query_vram_snapshot(&std::collections::HashSet::new());
    serde_json::json!({ "ram_used_gib": s.ram_used_gib, "ram_total_gib": s.ram_total_gib, "adapter_vram_mib": s.adapter_vram_mib, "error": s.error, "processes": s.processes.iter().map(|p| serde_json::json!({ "pid": p.pid, "name": p.name, "vram_mib": p.vram_mib, "tier": format!("{:?}", p.tier) })).collect::<Vec<_>>() })
}

#[tauri::command]
fn close_vram_apps(targets: Vec<(u32, String)>) -> serde_json::Value {
    let r = vram_apps::close_selected(&targets);
    serde_json::json!({ "closed": r.closed, "failed_elevated": r.failed_elevated, "admin_command": r.admin_command })
}

#[tauri::command]
fn hide_to_tray(app: tauri::AppHandle) { if let Some(w) = app.get_webview_window("tempest") { let _ = w.hide(); } }

#[tauri::command]
fn quit_app(app: tauri::AppHandle) { app.exit(0); }

#[tauri::command]
fn get_paseo_status() -> paseo_mgr::PaseoStatus { paseo_mgr::probe_status() }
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

fn main() {
    std::panic::set_hook(Box::new(|info| {
        let log_dir = std::path::PathBuf::from(r"C:\Users\joash\Documents\llm\caldera-models\logs");
        let _ = std::fs::create_dir_all(&log_dir);
        let _ = std::fs::write(log_dir.join("desktop-panic.log"), format!("{info}\n"));
    }));
    let settings = settings::load_settings();
    let backends = backends::load_or_init_backends();
    let backend = backends.first().cloned().unwrap_or_else(|| backends::default_backends().into_iter().next().unwrap());
    let models = models_catalog::scan_installed_models(&settings.model_dir_paths());
    let recipe = build_launch_recipe(&backend, models.first(), &settings, None);
    let daemon = DaemonHandle::new(recipe);
    daemon.set_idle_timeout(settings.idle_timeout_mins * 60);
    let state = AppState { daemon, settings: Mutex::new(settings), models: Mutex::new(models), backend: Mutex::new(backend), selected_model_idx: Mutex::new(0), live: Mutex::new(LiveBackend::default()) };
    tauri::Builder::default()
        .manage(state)
        .invoke_handler(tauri::generate_handler![get_state, wake_model, unload_model, select_model, save_settings, save_model_defaults, rescan_models, get_memory_snapshot, close_vram_apps, hide_to_tray, quit_app, get_paseo_status, start_paseo, stop_paseo])
        .setup(|app| {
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
                        let probed = daemon::probe_live_backend(&[daemon::QWEN_PORT, daemon::GLIMMER_PORT]).await;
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
            let tray = tray::TrayHandle::start();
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
                        let action = handle.state::<AppState>().settings.lock().unwrap().close_action;
                        match action {
                            CloseAction::Minimize => { let _ = w2.hide(); api.prevent_close(); }
                            CloseAction::Quit => handle.exit(0),
                            CloseAction::Ask => { api.prevent_close(); let _ = w2.emit("tempest-close-requested", ()); }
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
    fn build_launch_recipe_flows_pass_budget_env_extra_args() {
        let mut settings = TempestSettings::default();
        settings.model_defaults.insert("qwen4-35b-a3b".into(), ModelDefaults { pass_budget: false, env: std::collections::BTreeMap::from([("BASALT_KRATER_MOE".into(), "0".into())]), extra_args: vec!["--x".into()], ..ModelDefaults::default() });
        let backend = backends::default_backends().into_iter().next().unwrap();
        let m = InstalledModel { id: "qwen4-35b-a3b".into(), display_name: "Q".into(), file_name: "q".into(), path: "q".into(), size_gib: 1.0, config_path: None, port: 11435, default_spec: 8 };
        let r = build_launch_recipe(&backend, Some(&m), &settings, None);
        assert!(!r.pass_budget && r.env["BASALT_KRATER_MOE"] == "0" && r.extra_args == vec!["--x".to_string()]);
    }
}
