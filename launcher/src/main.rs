//! Tempest — Zero-VRAM native Rust (`iced 0.13`, `tiny-skia`) launcher:
//! - Lazy-start / auto-wind-down reverse proxy daemon on `127.0.0.1:11435`
//! - 1:1 Basalt/Tempest Console visualizer (Decode/Prefill sparklines + Hex MoE Expert Spill Map)
//! - Barebones native `pi --mode rpc` multi-session & subagent harness
//! - Unsloth-style Model Picker + Hardware Presets + `~/.pi` / OpenCode sync
//! - Windows VRAM/RAM Cleaner (100% `CREATE_NO_WINDOW`, zero flashing terminals)

#![cfg_attr(windows, windows_subsystem = "windows")]

mod backends;
mod config_sync;
mod daemon;
mod hardware_presets;
mod models_catalog;
mod paseo;
mod pi_harness;
mod settings;
mod telemetry;
mod theme;
mod tray;
mod usage_log;
mod visualizer;
mod vram_apps;
mod win_proc;

use backends::BackendSpec;
use daemon::{DaemonHandle, DaemonPhase, DaemonSnapshot, LaunchRecipe, GLIMMER_PORT, PUBLIC_PROXY_PORT, QWEN_PORT};
use iced::widget::{
    button, checkbox, column, container, image, pick_list, row, scrollable, text, text_input, Space,
};
use iced::{clipboard, window, Alignment, Color, Element, Font, Length, Size, Subscription, Task, Theme};
use models_catalog::{InstalledModel, RecommendedModel};
use pi_harness::{PiManager, PiSessionInfo};
use settings::{CliArgs, CloseAction, TempestSettings, ThemeMode};
use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
use std::time::Duration;
use telemetry::TelemetrySnapshot;
use tray::{TrayCommand, TrayHandle};
use usage_log::ApiLogEntry;
use visualizer::{render_hex_map_rgba, render_sparkline_rgba};
use vram_apps::{CloseResult, ProcTier, SystemSnapshot};

const MONO: Font = Font::MONOSPACE;
const CTX_OPTS: &[&str] = &["64K", "128K", "256K", "384K", "512K"];
const KV_OPTS: &[&str] = &["nvfp4", "int8"];
const BUDGET_OPTS: &[&str] = &["6", "8", "10", "11", "12"];
const VISION_OPTS: &[&str] = &["dynamic", "cpu"];
const IDLE_OPTS: &[&str] = &["Idle: 5m", "Idle: 15m", "Idle: 30m", "Idle: Off"];
const CLOSE_OPTS: &[&str] = &["Ask every time", "Minimize to tray", "Quit Tempest"];

fn main() -> iced::Result {
    std::panic::set_hook(Box::new(|info| {
        let log_dir = PathBuf::from(r"C:\Users\joash\Documents\llm\caldera-models\logs");
        let _ = std::fs::create_dir_all(&log_dir);
        let msg = format!("{info}\n");
        let _ = std::fs::write(log_dir.join("launcher-panic.log"), msg);
    }));
    let cli = CliArgs::from_env();
    if daemon::notify_existing_instance(&cli) {
        return Ok(());
    }
    let settings = settings::load_settings();
    theme::set_mode(settings.theme);

    let win_icon = window::icon::from_rgba(tray::render_slime_icon_rgba(64), 64, 64).ok();
    let win_settings = window::Settings {
        size: Size::new(1280.0, 820.0),
        visible: !cli.headless,
        exit_on_close_request: false,
        icon: win_icon,
        ..Default::default()
    };

    iced::application("Tempest", Tempest::update, Tempest::view)
        .subscription(Tempest::subscription)
        .theme(Tempest::theme)
        .window(win_settings)
        .run_with(move || Tempest::new(cli, settings))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Nav {
    Console,
    PiAgents,
    Models,
    Memory,
    Settings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConsoleTab {
    Requests,
    Stats,
    Slots,
    Hardware,
    Logs,
}

#[derive(Debug, Clone)]
enum Message {
    Tick,
    AnimTick,
    TelemetryLoaded(TelemetrySnapshot),
    SwitchNav(Nav),
    SwitchConsoleTab(ConsoleTab),
    SelectIdleTimeout(String),
    WakeEngine,
    UnloadEngine,
    EngineActionDone(Result<String, String>),
    // Models & Launch Config
    SelectBackend(BackendSpec),
    SelectModel(usize),
    SelectCtx(String),
    SelectKv(String),
    SelectBudget(String),
    SelectVision(String),
    ApplyPreset(String),
    ToggleSyncOpencode(bool),
    ToggleSyncPi(bool),
    RunConfigSync,
    // Pi Harness
    PiCwdChanged(String),
    SpawnPiSession(bool), // false = session, true = subagent
    SelectPiSession(usize),
    KillPiSession(usize),
    PiPromptChanged(String),
    SendPiPrompt,
    AbortPiSession(usize),
    SteerPiPrompt(usize),
    QueuePiPrompt(usize),
    CompactPiSession(usize),
    Paseo(paseo::PaseoMsg),
    // Memory / VRAM Cleaner
    RefreshApps,
    AppsLoaded(SystemSnapshot),
    ToggleApp(u32, bool),
    CloseSelectedApps,
    AppsClosed(CloseResult),
    CopyCommand(String, String),
    RefreshLogs,
    // Window / Tray / Close confirmation
    CloseRequested(window::Id),
    ConfirmMinimizeToTray,
    ConfirmQuitApp,
    CancelCloseModal,
    ToggleDontAskAgain(bool),
    // Settings
    SetThemeMode(ThemeMode),
    SetCloseAction(String),
    ModelDirsChanged(String),
    RescanModelDirs,
    SaveModelDefaults,
}

struct Tempest {
    nav: Nav,
    console_tab: ConsoleTab,
    daemon: DaemonHandle,
    daemon_snap: DaemonSnapshot,
    idle_label: String,
    settings: TempestSettings,
    tray: TrayHandle,
    show_close_modal: bool,
    dont_ask_again: bool,
    model_dirs_input: String,
    settings_status: String,

    // Live Telemetry & Sparkline History
    telemetry: TelemetrySnapshot,
    anim_phase: f32,
    decode_hist: VecDeque<f64>,
    prefill_hist: VecDeque<f64>,
    log_lines: Vec<String>,
    api_entries: Vec<ApiLogEntry>,

    // Models & Presets
    backends: Vec<BackendSpec>,
    backend: BackendSpec,
    installed: Vec<InstalledModel>,
    selected_model_idx: usize,
    recommended: Vec<RecommendedModel>,
    ctx: String,
    kv: String,
    budget: String,
    vision: String,
    sync_opencode: bool,
    sync_pi: bool,
    sync_status: String,

    // Barebones Pi RPC Harness
    paseo: paseo::PaseoState,
    pi: PiManager,
    pi_sessions: Vec<PiSessionInfo>,
    selected_pi_id: Option<usize>,
    pi_cwd: String,
    pi_prompt: String,

    // Memory / VRAM Cleaner
    snapshot: Option<SystemSnapshot>,
    selected_pids: HashSet<u32>,
    apps_status: String,
    admin_cmd: Option<String>,
}

fn strip_inline_md(s: &str) -> String {
    s.replace("**", "").replace("__", "").replace('`', "")
}

fn render_markdown<'a>(src: &'a str, base_color: Color) -> Element<'a, Message> {
    let mut col = column![].spacing(4);
    let mut in_code = false;
    let mut code_buf = String::new();

    for line in src.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") {
            if in_code {
                let code_txt = code_buf.trim_end_matches('\n').to_string();
                let copy_val = code_txt.clone();
                col = col.push(
                    container(
                        column![
                            row![
                                Space::with_width(Length::Fill),
                                button(text("Copy code").size(10).font(MONO))
                                    .padding([2, 6])
                                    .style(theme::btn_quiet)
                                    .on_press(Message::CopyCommand(copy_val, "code".into())),
                            ],
                            text(code_txt).size(12).font(MONO).color(theme::fg_2()),
                        ]
                        .spacing(4),
                    )
                    .padding([6, 10])
                    .width(Length::Fill)
                    .style(theme::log_pane_style),
                );
                code_buf.clear();
                in_code = false;
            } else {
                in_code = true;
            }
            continue;
        }
        if in_code {
            code_buf.push_str(line);
            code_buf.push('\n');
            continue;
        }
        if trimmed.is_empty() {
            col = col.push(Space::with_height(4));
        } else if let Some(h) = trimmed.strip_prefix("### ") {
            col = col.push(text(strip_inline_md(h)).size(14).color(theme::SLIME_HOT));
        } else if let Some(h) = trimmed.strip_prefix("## ") {
            col = col.push(text(strip_inline_md(h)).size(15).color(theme::SLIME_HOT));
        } else if let Some(h) = trimmed.strip_prefix("# ") {
            col = col.push(text(strip_inline_md(h)).size(16).color(theme::fg()));
        } else if let Some(item) = trimmed.strip_prefix("- ").or_else(|| trimmed.strip_prefix("* ")) {
            col = col.push(
                row![
                    text("•").size(13).color(theme::accent()),
                    text(strip_inline_md(item)).size(13).color(base_color),
                ]
                .spacing(6),
            );
        } else {
            col = col.push(text(strip_inline_md(line)).size(13).color(base_color));
        }
    }

    if in_code && !code_buf.is_empty() {
        col = col.push(
            container(text(code_buf).size(12).font(MONO).color(theme::fg_2()))
                .padding([6, 10])
                .width(Length::Fill)
                .style(theme::log_pane_style),
        );
    }

    col.into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_inline_markdown_markers() {
        assert_eq!(strip_inline_md("**bold** and `code`"), "bold and code");
        assert_eq!(strip_inline_md("__underline__"), "underline");
    }
}

fn parse_ctx_tokens(label: &str) -> u64 {
    match label {
        "64K" => 65_536,
        "128K" => 131_072,
        "256K" => 262_144,
        "384K" => 393_216,
        "512K" => 524_288,
        _ => 65_536,
    }
}

fn parse_idle_secs(label: &str) -> u64 {
    match label {
        "Idle: 5m" => 300,
        "Idle: 15m" => 900,
        "Idle: 30m" => 1800,
        _ => 0,
    }
}

fn read_engine_log_lines() -> Vec<String> {
    let base = dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".cache")
        .join("basalt");
    let mut newest: Option<(std::time::SystemTime, PathBuf)> = None;
    if let Ok(entries) = std::fs::read_dir(base) {
        for e in entries.flatten() {
            let p = e.path().join("engine.log");
            if let Ok(meta) = std::fs::metadata(&p) {
                if let Ok(m) = meta.modified() {
                    if newest.as_ref().map(|(t, _)| m > *t).unwrap_or(true) {
                        newest = Some((m, p));
                    }
                }
            }
        }
    }
    let Some((_, path)) = newest else {
        return vec!["No engine.log found yet — daemon idles at 0 MiB VRAM until a request arrives on :11435.".into()];
    };
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return vec![format!("Unable to read {}", path.display())];
    };
    let lines: Vec<String> = raw.lines().map(|l| l.to_string()).collect();
    let start = lines.len().saturating_sub(80);
    lines[start..].to_vec()
}

fn log_line_color(line: &str) -> Color {
    let l = line.to_ascii_lowercase();
    if l.contains("error:") || l.contains("failed") || l.contains("fatal") {
        theme::GARNET
    } else if l.contains("warning") || l.contains("warn") || l.contains("spill") || l.contains("overflow") {
        theme::SULFUR
    } else if l.contains("tok/s") || l.contains("s1 done") {
        theme::SLIME
    } else if l.contains("ready") || l.contains("loaded") || l.contains("kv pool") {
        theme::OLIVINE
    } else {
        theme::FG_2
    }
}

fn hrule<'a>() -> Element<'a, Message> {
    container(Space::with_height(1))
        .width(Length::Fill)
        .style(theme::hrule_style)
        .into()
}

fn vrule<'a>() -> Element<'a, Message> {
    container(Space::with_width(1))
        .height(Length::Fill)
        .style(theme::vrule_style)
        .into()
}

impl Tempest {
    fn build_recipe(&self) -> LaunchRecipe {
        let m = self.installed.get(self.selected_model_idx);
        let def = self.settings.defaults_for(m.map(|x| x.id.as_str()).unwrap_or("qwen4-35b-a3b"), m.map(|x| x.default_spec).unwrap_or(8));
        LaunchRecipe {
            backend_exe: self.backend.executable.clone(),
            backend_style: self.backend.style.clone(),
            model_id: m.map(|x| x.id.clone()).unwrap_or_else(|| "qwen4-35b-a3b".into()),
            model_name: m.map(|x| x.display_name.clone()).unwrap_or_else(|| "No local model".into()),
            model_path: m.map(|x| x.path.clone()).unwrap_or_default(),
            config_path: m.and_then(|x| x.config_path.clone()),
            ctx_tokens: parse_ctx_tokens(&self.ctx),
            kv_format: self.kv.clone(),
            budget_gib: self.budget.clone(),
            vision_mode: self.vision.clone(),
            spec_tokens: m.map(|x| x.default_spec).unwrap_or(8),
            backend_port: m.map(|x| x.port).unwrap_or(QWEN_PORT),
            pass_budget: def.pass_budget,
            env: def.env,
            extra_args: def.extra_args,
        }
    }

    fn theme(&self) -> Theme {
        theme::tempest_theme_for(self.settings.theme)
    }

    fn new(cli: CliArgs, settings: TempestSettings) -> (Self, Task<Message>) {
        let backends = backends::load_or_init_backends();
        let backend = backends[0].clone();
        let scan_dirs = {
            let dirs = settings.model_dir_paths();
            if dirs.is_empty() {
                models_catalog::default_model_dirs()
            } else {
                dirs
            }
        };
        let installed = models_catalog::scan_installed_models(&scan_dirs);
        let recommended = models_catalog::recommended_catalog();
        let api_entries = usage_log::load_entries(80);
        let log_lines = read_engine_log_lines();
        let default_cwd = std::env::current_dir()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_else(|_| r"C:\Users\joash\Documents\llm\caldera".into());

        let selected_model_idx = cli
            .model
            .as_deref()
            .and_then(|req| {
                let lower = req.to_ascii_lowercase();
                installed.iter().position(|m| {
                    m.id.eq_ignore_ascii_case(req)
                        || m.display_name.to_ascii_lowercase().contains(&lower)
                })
            })
            .unwrap_or(0);

        let sel = installed.get(selected_model_idx);
        let sel_id = sel.map(|x| x.id.as_str()).unwrap_or("qwen4-35b-a3b");
        let sel_spec = sel.map(|x| x.default_spec).unwrap_or(8);
        let mut def = settings.defaults_for(sel_id, sel_spec);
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

        let initial_recipe = LaunchRecipe {
            backend_exe: backend.executable.clone(),
            backend_style: backend.style.clone(),
            model_id: sel.map(|x| x.id.clone()).unwrap_or_else(|| "qwen4-35b-a3b".into()),
            model_name: sel.map(|x| x.display_name.clone()).unwrap_or_else(|| "Select model".into()),
            model_path: sel.map(|x| x.path.clone()).unwrap_or_default(),
            config_path: sel.and_then(|x| x.config_path.clone()),
            ctx_tokens: parse_ctx_tokens(&def.ctx),
            kv_format: def.kv.clone(),
            budget_gib: def.budget.clone(),
            vision_mode: def.vision.clone(),
            spec_tokens: def.spec,
            backend_port: sel.map(|x| x.port).unwrap_or(QWEN_PORT),
            pass_budget: def.pass_budget,
            env: def.env.clone(),
            extra_args: def.extra_args.clone(),
        };

        let catalog: Vec<LaunchRecipe> = installed
            .iter()
            .map(|m| {
                let d = settings.defaults_for(&m.id, m.default_spec);
                LaunchRecipe {
                    backend_exe: backend.executable.clone(),
                    backend_style: backend.style.clone(),
                    model_id: m.id.clone(),
                    model_name: m.display_name.clone(),
                    model_path: m.path.clone(),
                    config_path: m.config_path.clone(),
                    ctx_tokens: parse_ctx_tokens(&d.ctx),
                    kv_format: d.kv,
                    budget_gib: d.budget,
                    vision_mode: d.vision,
                    spec_tokens: d.spec,
                    backend_port: m.port,
                    pass_budget: d.pass_budget,
                    env: d.env,
                    extra_args: d.extra_args,
                }
            })
            .collect();

        let idle_label = settings.idle_label();
        let daemon = DaemonHandle::new(initial_recipe);
        daemon.set_idle_timeout(settings.idle_timeout_mins * 60);
        if !catalog.is_empty() {
            daemon.set_catalog(catalog);
        }
        daemon.start_background_tasks();
        let daemon_snap = daemon.snapshot();
        let tray = TrayHandle::start();
        let model_dirs_input = settings.model_dirs.join("; ");

        let startup_task = if cli.has_wake_request() {
            let d = daemon.clone();
            Task::perform(
                async move { d.ensure_ready().await.map(|_| "Engine ready".into()) },
                Message::EngineActionDone,
            )
        } else {
            Task::none()
        };

        let state = Self {
            nav: Nav::Console,
            console_tab: ConsoleTab::Requests,
            daemon,
            daemon_snap,
            idle_label,
            settings,
            tray,
            show_close_modal: false,
            dont_ask_again: false,
            model_dirs_input,
            settings_status: String::new(),
            telemetry: TelemetrySnapshot::default(),
            anim_phase: 0.0,
            decode_hist: VecDeque::from(vec![0.0; 24]),
            prefill_hist: VecDeque::from(vec![0.0; 24]),
            log_lines,
            api_entries,
            backends,
            backend,
            installed,
            selected_model_idx,
            recommended,
            ctx: def.ctx,
            kv: def.kv,
            budget: def.budget,
            vision: def.vision,
            sync_opencode: true,
            sync_pi: true,
            sync_status: "Points ~/.pi & OpenCode to http://127.0.0.1:11434/v1".into(),
            paseo: paseo::PaseoState::default(),
            pi: PiManager::new(),
            pi_sessions: Vec::new(),
            selected_pi_id: None,
            pi_cwd: default_cwd,
            pi_prompt: String::new(),
            snapshot: None,
            selected_pids: HashSet::new(),
            apps_status: "Click Refresh to scan GPU processes (silent, no console flash).".into(),
            admin_cmd: None,
        };

        (state, startup_task)
    }

    fn subscription(&self) -> Subscription<Message> {
        let mut subs = vec![
            iced::time::every(Duration::from_millis(500)).map(|_| Message::Tick),
            window::close_requests().map(Message::CloseRequested),
        ];
        let active = self.telemetry.online
            && matches!(self.telemetry.state.as_str(), "generating" | "reading");
        if active && self.nav == Nav::Console {
            subs.push(iced::time::every(Duration::from_millis(50)).map(|_| Message::AnimTick));
        }
        Subscription::batch(subs)
    }

    fn update(&mut self, msg: Message) -> Task<Message> {
        match msg {
            Message::AnimTick => {
                self.anim_phase = (self.anim_phase + 0.05) % 1000.0;
                Task::none()
            }
            Message::Tick => {
                // Handle tray menu clicks & single-instance "show" IPC
                let mut ui_tasks = Vec::new();
                if self.daemon.take_show_request() {
                    ui_tasks.push(window::get_latest().and_then(|id| {
                        Task::batch([window::change_mode(id, window::Mode::Windowed), window::gain_focus(id)])
                    }));
                }
                for cmd in self.tray.drain_commands() {
                    match cmd {
                        TrayCommand::Show => {
                            ui_tasks.push(window::get_latest().and_then(|id| {
                                Task::batch([window::change_mode(id, window::Mode::Windowed), window::gain_focus(id)])
                            }));
                        }
                        TrayCommand::Unload => {
                            let d = self.daemon.clone();
                            ui_tasks.push(Task::perform(
                                async move {
                                    d.unload_now("tray").await;
                                    Ok("Engine unloaded".to_string())
                                },
                                Message::EngineActionDone,
                            ));
                        }
                        TrayCommand::Quit => {
                            return iced::exit();
                        }
                    }
                }

                self.pi_sessions = self.pi.list_snapshots();
                self.daemon.set_active_pi_sessions(self.pi.active_count());
                self.daemon_snap = self.daemon.snapshot();

                // Poll active backend port when Ready, or probe native :11435 / :11436 so
                // models launched via start-qwen.ps1 / start-glimmer.ps1 appear automatically.
                let ports: Vec<u16> = if self.daemon_snap.phase == DaemonPhase::Ready {
                    vec![self.daemon_snap.backend_port]
                } else {
                    let mut p = vec![self.daemon_snap.backend_port];
                    for cand in [QWEN_PORT, GLIMMER_PORT] {
                        if !p.contains(&cand) {
                            p.push(cand);
                        }
                    }
                    p
                };
                ui_tasks.push(Task::perform(
                    async move { telemetry::fetch_metrics_any(&ports).await },
                    Message::TelemetryLoaded,
                ));
                Task::batch(ui_tasks)
            }
            Message::TelemetryLoaded(snap) => {
                if snap.online {
                    let d = snap.decode_tok_s.unwrap_or(0.0);
                    let p = snap.prefill_tok_s.unwrap_or(0.0);
                    self.decode_hist.push_back(d);
                    if self.decode_hist.len() > 36 {
                        self.decode_hist.pop_front();
                    }
                    self.prefill_hist.push_back(p);
                    if self.prefill_hist.len() > 36 {
                        self.prefill_hist.pop_front();
                    }
                }
                self.telemetry = snap;
                Task::none()
            }
            Message::SwitchNav(n) => {
                self.nav = n;
                if n == Nav::Memory && self.snapshot.is_none() {
                    let keep = self.selected_pids.clone();
                    return Task::perform(
                        async move { vram_apps::query_vram_snapshot(&keep) },
                        Message::AppsLoaded,
                    );
                }
                Task::none()
            }
            Message::SwitchConsoleTab(t) => {
                self.console_tab = t;
                if t == ConsoleTab::Logs {
                    self.log_lines = read_engine_log_lines();
                }
                Task::none()
            }
            Message::SelectIdleTimeout(lbl) => {
                self.idle_label = lbl.clone();
                self.daemon.set_idle_timeout(parse_idle_secs(&lbl));
                self.daemon_snap = self.daemon.snapshot();
                Task::none()
            }
            Message::WakeEngine => {
                let recipe = self.build_recipe();
                self.daemon.update_recipe(recipe);
                let d = self.daemon.clone();
                Task::perform(
                    async move {
                        d.ensure_ready()
                            .await
                            .map(|_| "Engine ready".to_string())
                    },
                    Message::EngineActionDone,
                )
            }
            Message::UnloadEngine => {
                let d = self.daemon.clone();
                Task::perform(
                    async move {
                        d.unload_now("manual unload").await;
                        Ok("Unloaded · 0 MiB VRAM".to_string())
                    },
                    Message::EngineActionDone,
                )
            }
            Message::EngineActionDone(_) => {
                self.daemon_snap = self.daemon.snapshot();
                self.log_lines = read_engine_log_lines();
                Task::none()
            }
            Message::SelectBackend(b) => {
                self.backend = b;
                let r = self.build_recipe();
                self.daemon.update_recipe(r);
                Task::none()
            }
            Message::SelectModel(idx) => {
                if idx < self.installed.len() {
                    self.selected_model_idx = idx;
                    if let Some(sid) = self.selected_pi_id {
                        if let Some(sess) = self.pi_sessions.iter().find(|s| s.id == sid) {
                            if sess.running { self.pi.set_model(sid, self.installed[idx].id.clone()); }
                        }
                    }
                    let r = self.build_recipe();
                    self.daemon.update_recipe(r);
                }
                Task::none()
            }
            Message::SelectCtx(v) => {
                self.ctx = v;
                let r = self.build_recipe();
                self.daemon.update_recipe(r);
                Task::none()
            }
            Message::SelectKv(v) => {
                self.kv = v;
                let r = self.build_recipe();
                self.daemon.update_recipe(r);
                Task::none()
            }
            Message::SelectBudget(v) => {
                self.budget = v;
                let r = self.build_recipe();
                self.daemon.update_recipe(r);
                Task::none()
            }
            Message::SelectVision(v) => {
                self.vision = v;
                let r = self.build_recipe();
                self.daemon.update_recipe(r);
                Task::none()
            }
            Message::ApplyPreset(pid) => {
                if let Some(p) = hardware_presets::preset_table().into_iter().find(|x| x.id == pid) {
                    self.ctx = match p.recommended_ctx {
                        65_536 => "64K",
                        131_072 => "128K",
                        _ => "256K",
                    }
                    .into();
                    self.kv = p.kv_format;
                    self.budget = p.resident_budget_gib.to_string();
                    self.vision = p.vision_mode;
                    let r = self.build_recipe();
                    self.daemon.update_recipe(r);
                }
                Task::none()
            }
            Message::ToggleSyncOpencode(v) => {
                self.sync_opencode = v;
                Task::none()
            }
            Message::ToggleSyncPi(v) => {
                self.sync_pi = v;
                Task::none()
            }
            Message::RunConfigSync => {
                let model_id = self
                    .installed
                    .get(self.selected_model_idx)
                    .map(|m| m.id.as_str())
                    .unwrap_or("qwen4-35b-a3b");
                let ctx_len = parse_ctx_tokens(&self.ctx);
                let url = "http://127.0.0.1:11434/v1";
                let mut notes = Vec::new();
                if self.sync_opencode {
                    let r = config_sync::sync_opencode(model_id, ctx_len, &url);
                    notes.push(format!("{}: {}", r.target, if r.ok { r.summary } else { format!("ERR {}", r.summary) }));
                }
                if self.sync_pi {
                    let r = config_sync::sync_pi(model_id, ctx_len, &url);
                    notes.push(format!("{}: {}", r.target, if r.ok { r.summary } else { format!("ERR {}", r.summary) }));
                }
                self.sync_status = if notes.is_empty() {
                    "Select Pi or OpenCode to sync.".into()
                } else {
                    notes.join(" · ")
                };
                Task::none()
            }
            Message::PiCwdChanged(s) => {
                self.pi_cwd = s;
                Task::none()
            }
            Message::SpawnPiSession(is_sub) => {
                let n = self.pi_sessions.len() + 1;
                let title = if is_sub {
                    format!("Subagent #{n}")
                } else {
                    format!("Pi Session #{n}")
                };
                // Target the currently selected model (or live external model if detected).
                let model_id = if self.telemetry.online && !self.telemetry.model_name.is_empty() {
                    self.telemetry.model_name.clone()
                } else {
                    self.installed
                        .get(self.selected_model_idx)
                        .map(|m| m.id.clone())
                        .unwrap_or_else(|| "qwen4-35b-a3b".into())
                };
                let id = self.pi.spawn_session(title, self.pi_cwd.clone(), model_id, is_sub);
                self.pi_sessions = self.pi.list_snapshots();
                self.selected_pi_id = Some(id);
                Task::none()
            }
            Message::SelectPiSession(id) => {
                self.selected_pi_id = Some(id);
                Task::none()
            }
            Message::KillPiSession(id) => {
                self.pi.kill_session(id);
                self.pi_sessions = self.pi.list_snapshots();
                if self.selected_pi_id == Some(id) {
                    self.selected_pi_id = self.pi_sessions.first().map(|s| s.id);
                }
                Task::none()
            }
            Message::PiPromptChanged(s) => {
                self.pi_prompt = s;
                Task::none()
            }
            Message::SendPiPrompt => {
                let txt = self.pi_prompt.trim().to_string();
                if txt.is_empty() {
                    return Task::none();
                }
                let sid = match self.selected_pi_id {
                    Some(id) => id,
                    None => {
                        let model_id = if self.telemetry.online && !self.telemetry.model_name.is_empty() {
                            self.telemetry.model_name.clone()
                        } else {
                            self.installed
                                .get(self.selected_model_idx)
                                .map(|m| m.id.clone())
                                .unwrap_or_else(|| "qwen4-35b-a3b".into())
                        };
                        let id = self.pi.spawn_session("Pi Session #1".into(), self.pi_cwd.clone(), model_id, false);
                        self.selected_pi_id = Some(id);
                        id
                    }
                };
                self.pi.send_prompt(sid, txt);
                self.pi_prompt.clear();
                self.pi_sessions = self.pi.list_snapshots();
                Task::none()
            }
            Message::AbortPiSession(id) => { self.pi.abort(id); self.pi_sessions = self.pi.list_snapshots(); Task::none() }
            Message::SteerPiPrompt(id) => { let t = self.pi_prompt.trim().to_string(); if !t.is_empty() { self.pi.send_steer(id, t); self.pi_prompt.clear(); } self.pi_sessions = self.pi.list_snapshots(); Task::none() }
            Message::QueuePiPrompt(id) => { let t = self.pi_prompt.trim().to_string(); if !t.is_empty() { self.pi.send_follow_up(id, t); self.pi_prompt.clear(); } self.pi_sessions = self.pi.list_snapshots(); Task::none() }
            Message::CompactPiSession(id) => { self.pi.compact(id); self.pi_sessions = self.pi.list_snapshots(); Task::none() }
            Message::Paseo(m) => paseo::update(&mut self.paseo, m),
            Message::RefreshApps => {
                self.apps_status = "Scanning GPU processes…".into();
                let keep = self.selected_pids.clone();
                Task::perform(
                    async move { vram_apps::query_vram_snapshot(&keep) },
                    Message::AppsLoaded,
                )
            }
            Message::AppsLoaded(snap) => {
                if let Some(err) = &snap.error {
                    self.apps_status = err.clone();
                } else {
                    self.apps_status = format!(
                        "{} GPU processes · {:.2} GiB adapter · {:.1}/{:.1} GiB RAM",
                        snap.processes.len(),
                        snap.adapter_vram_mib as f64 / 1024.0,
                        snap.ram_used_gib,
                        snap.ram_total_gib
                    );
                }
                self.snapshot = Some(snap);
                Task::none()
            }
            Message::ToggleApp(pid, checked) => {
                if checked {
                    self.selected_pids.insert(pid);
                } else {
                    self.selected_pids.remove(&pid);
                }
                if let Some(snap) = &mut self.snapshot {
                    for p in &mut snap.processes {
                        if p.pid == pid && p.tier == ProcTier::Normal {
                            p.selected = checked;
                        }
                    }
                }
                Task::none()
            }
            Message::CloseSelectedApps => {
                let targets: Vec<(u32, String)> = self
                    .snapshot
                    .as_ref()
                    .map(|s| {
                        s.processes
                            .iter()
                            .filter(|p| p.selected && p.tier == ProcTier::Normal)
                            .map(|p| (p.pid, p.name.clone()))
                            .collect()
                    })
                    .unwrap_or_default();
                if targets.is_empty() {
                    self.apps_status = "Check one or more normal apps first.".into();
                    return Task::none();
                }
                self.apps_status = format!("Closing {} app(s)…", targets.len());
                Task::perform(
                    async move { vram_apps::close_selected(&targets) },
                    Message::AppsClosed,
                )
            }
            Message::AppsClosed(res) => {
                self.admin_cmd = res.admin_command.clone();
                let mut parts = Vec::new();
                if !res.closed.is_empty() {
                    parts.push(format!("Closed: {}", res.closed.join(", ")));
                }
                if !res.failed_elevated.is_empty() {
                    parts.push(format!("Needs Admin: {}", res.failed_elevated.len()));
                }
                self.apps_status = parts.join(" · ");
                self.selected_pids.clear();
                let keep = self.selected_pids.clone();
                Task::perform(
                    async move { vram_apps::query_vram_snapshot(&keep) },
                    Message::AppsLoaded,
                )
            }
            Message::CopyCommand(cmd, label) => {
                self.admin_cmd = Some(cmd.clone());
                self.apps_status = format!("Copied Admin PowerShell command for {label}.");
                clipboard::write(cmd)
            }
            Message::RefreshLogs => {
                self.log_lines = read_engine_log_lines();
                Task::none()
            }
            Message::CloseRequested(id) => match self.settings.close_action {
                CloseAction::Minimize => window::change_mode(id, window::Mode::Hidden),
                CloseAction::Quit => iced::exit(),
                CloseAction::Ask => {
                    self.show_close_modal = true;
                    Task::none()
                }
            },
            Message::ConfirmMinimizeToTray => {
                self.show_close_modal = false;
                if self.dont_ask_again {
                    self.settings.close_action = CloseAction::Minimize;
                    settings::save_settings(&self.settings);
                }
                window::get_latest().and_then(|id| window::change_mode(id, window::Mode::Hidden))
            }
            Message::ConfirmQuitApp => {
                self.show_close_modal = false;
                if self.dont_ask_again {
                    self.settings.close_action = CloseAction::Quit;
                    settings::save_settings(&self.settings);
                }
                iced::exit()
            }
            Message::CancelCloseModal => {
                self.show_close_modal = false;
                Task::none()
            }
            Message::ToggleDontAskAgain(v) => {
                self.dont_ask_again = v;
                Task::none()
            }
            Message::SetThemeMode(mode) => {
                self.settings.theme = mode;
                theme::set_mode(mode);
                settings::save_settings(&self.settings);
                self.settings_status = format!("Theme set to {}", mode.label());
                Task::none()
            }
            Message::SetCloseAction(lbl) => {
                self.settings.close_action = CloseAction::from_label(&lbl);
                if self.settings.close_action == CloseAction::Ask {
                    self.dont_ask_again = false;
                }
                settings::save_settings(&self.settings);
                self.settings_status = format!("Close behavior: {lbl}");
                Task::none()
            }
            Message::ModelDirsChanged(s) => {
                self.model_dirs_input = s;
                Task::none()
            }
            Message::RescanModelDirs => {
                let dirs: Vec<String> = self
                    .model_dirs_input
                    .split(';')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if !dirs.is_empty() {
                    self.settings.model_dirs = dirs;
                    settings::save_settings(&self.settings);
                }
                self.installed = models_catalog::scan_installed_models(&self.settings.model_dir_paths());
                self.selected_model_idx = 0;
                self.settings_status = format!("Scanned {} model(s)", self.installed.len());
                Task::none()
            }
            Message::SaveModelDefaults => {
                if let Some(m) = self.installed.get(self.selected_model_idx) {
                    let prev = self.settings.defaults_for(&m.id, m.default_spec);
                    let def = settings::ModelDefaults {
                        ctx: self.ctx.clone(),
                        kv: self.kv.clone(),
                        budget: self.budget.clone(),
                        vision: self.vision.clone(),
                        spec: m.default_spec,
                        pass_budget: prev.pass_budget,
                        env: prev.env,
                        extra_args: prev.extra_args,
                    };
                    self.settings.model_defaults.insert(m.id.clone(), def);
                    self.settings.idle_timeout_mins = parse_idle_secs(&self.idle_label) / 60;
                    settings::save_settings(&self.settings);
                    let r = self.build_recipe();
                    self.daemon.update_recipe(r);
                    self.settings_status = format!("Saved defaults for {}", m.display_name);
                }
                Task::none()
            }
        }
    }

    fn view(&self) -> Element<'_, Message> {
        let topbar = self.view_topbar();
        let body: Element<'_, Message> = if self.show_close_modal {
            self.view_close_modal()
        } else {
            match self.nav {
                Nav::Console => self.view_console(),
                Nav::PiAgents => paseo::view(&self.paseo),
                Nav::Models => self.view_models(),
                Nav::Memory => self.view_memory(),
                Nav::Settings => self.view_settings(),
            }
        };
        let footer = self.view_footer();

        // Opaque full-window root: tiny-skia must clear the previous tab's
        // canvas frames cleanly when switching top-nav tabs.
        container(
            column![topbar, hrule(), container(body).width(Length::Fill).height(Length::Fill), hrule(), footer]
                .width(Length::Fill)
                .height(Length::Fill),
        )
        .width(Length::Fill)
        .height(Length::Fill)
        .style(theme::topbar_style)
        .into()
    }

    fn view_topbar(&self) -> Element<'_, Message> {
        let (dot_color, status_txt) = match self.daemon_snap.phase {
            DaemonPhase::Ready => {
                if let Some(rem) = self.daemon_snap.seconds_until_unload {
                    (theme::OLIVINE, format!("ready · {}:{:02} idle", rem / 60, rem % 60))
                } else {
                    (theme::OLIVINE, "ready · active".into())
                }
            }
            DaemonPhase::Starting => (theme::SULFUR, "waking…".into()),
            DaemonPhase::Stopping => (theme::SULFUR, "unloading…".into()),
            DaemonPhase::Idle => {
                if self.telemetry.online {
                    (theme::OLIVINE, "external · live".into())
                } else {
                    (theme::fg_3(), "idle · 0 MiB VRAM".into())
                }
            }
        };

        let active_model = match self.daemon_snap.phase {
            DaemonPhase::Starting | DaemonPhase::Stopping => self.daemon_snap.model_name.as_str(),
            _ if self.telemetry.online && !self.telemetry.model_name.is_empty() => {
                self.telemetry.model_name.as_str()
            }
            _ => self
                .installed
                .get(self.selected_model_idx)
                .map(|m| m.display_name.as_str())
                .unwrap_or("No local model"),
        };

        let nav_btn = |label: &'static str, target: Nav| {
            button(text(label).size(14))
                .padding([8, 4])
                .style(theme::btn_top_nav(self.nav == target))
                .on_press(Message::SwitchNav(target))
        };

        let idle_opts: Vec<String> = IDLE_OPTS.iter().map(|s| s.to_string()).collect();
        let idle_picker = pick_list(idle_opts, Some(self.idle_label.clone()), Message::SelectIdleTimeout)
            .text_size(12)
            .padding([5, 10])
            .style(theme::pick_list_style);

        let power_btn = if self.daemon_snap.phase == DaemonPhase::Ready {
            button(text("Unload").size(13))
                .padding([6, 12])
                .style(theme::btn_danger)
                .on_press(Message::UnloadEngine)
        } else {
            button(text("Wake").size(13))
                .padding([6, 12])
                .style(theme::btn_accent)
                .on_press(Message::WakeEngine)
        };

        let bar = row![
            image::Image::new(image::Handle::from_rgba(28, 28, tray::render_slime_icon_rgba(28))).width(28).height(28),
            text("Tempest").size(19).color(theme::fg()),
            Space::with_width(8),
            container(Space::with_width(1)).height(20).style(theme::vrule_style),
            Space::with_width(6),
            container(Space::with_width(7)).height(7).style(theme::dot_style(dot_color)),
            button(
                row![
                    text(active_model).size(13).color(theme::fg()),
                    text(format!(" · {status_txt}")).size(12).font(MONO).color(theme::fg_3()),
                ]
                .align_y(Alignment::Center)
            )
            .padding([4, 8])
            .style(theme::btn_row_item(false))
            .on_press(Message::SwitchNav(Nav::Models)),
            Space::with_width(12),
            nav_btn("Console", Nav::Console),
            Space::with_width(12),
            nav_btn("Pi Agents", Nav::PiAgents),
            Space::with_width(12),
            nav_btn("Models", Nav::Models),
            Space::with_width(12),
            nav_btn("Memory", Nav::Memory),
            Space::with_width(12),
            nav_btn("Settings", Nav::Settings),
            Space::with_width(Length::Fill),
            idle_picker,
            Space::with_width(8),
            power_btn,
        ]
        .spacing(6)
        .align_y(Alignment::Center)
        .padding([0, 24]);

        container(bar)
            .width(Length::Fill)
            .height(58)
            .align_y(Alignment::Center)
            .style(theme::topbar_style)
            .into()
    }

    fn view_console(&self) -> Element<'_, Message> {
        let online = self.telemetry.online;

        // Col 1: Decode Hero + Sparkline
        let dec_val = match self.telemetry.decode_tok_s {
            Some(v) if online && v > 0.0 => format!("{v:.1}"),
            _ => "—".into(),
        };
        let dec_sub = if online {
            let best = self.telemetry.best_decode_tok_s.map(|v| format!("peak {v:.1}")).unwrap_or_else(|| "idle".into());
            format!("state: {} · {}", self.telemetry.state, best)
        } else {
            "lazy daemon armed on :11434".into()
        };
        let col_dec = column![
            text("DECODE").size(11).font(MONO).color(theme::fg_2()),
            row![
                text(dec_val).size(48).font(MONO).color(if online { theme::fg() } else { theme::fg_3() }),
                text(" tok/s").size(14).font(MONO).color(theme::fg_3()),
            ]
            .align_y(Alignment::End),
            text(dec_sub).size(12).color(theme::fg_3()),
            Space::with_height(8),
            image::Image::new(image::Handle::from_rgba(400, 196, render_sparkline_rgba(400, 196, &self.decode_hist.iter().copied().collect::<Vec<_>>(), theme::accent(), online)))
            .width(Length::Fill)
            .height(196),
        ]
        .spacing(4)
        .width(Length::FillPortion(12));

        // Col 2: Prefill Hero + Sparkline
        let pre_val = match self.telemetry.prefill_tok_s {
            Some(v) if online && v > 0.0 => format!("{:.0}", v),
            _ => "—".into(),
        };
        let pre_sub = if online {
            let best = self.telemetry.best_prefill_tok_s.map(|v| format!("peak {:.0} t/s", v)).unwrap_or_else(|| "ready".into());
            format!("queued: {} · {}", self.telemetry.queued, best)
        } else {
            "wakes automatically on first prompt".into()
        };
        let col_pre = column![
            text("PREFILL").size(11).font(MONO).color(theme::fg_2()),
            row![
                text(pre_val).size(48).font(MONO).color(if online { theme::fg() } else { theme::fg_3() }),
                text(" tok/s").size(14).font(MONO).color(theme::fg_3()),
            ]
            .align_y(Alignment::End),
            text(pre_sub).size(12).color(theme::fg_3()),
            Space::with_height(8),
            image::Image::new(image::Handle::from_rgba(400, 196, render_sparkline_rgba(400, 196, &self.prefill_hist.iter().copied().collect::<Vec<_>>(), theme::fg_2(), online)))
            .width(Length::Fill)
            .height(196),
        ]
        .spacing(4)
        .width(Length::FillPortion(10));

        // Col 3: Experts Hero + Spill Indicator + Hex Map
        let hit_pct = self.telemetry.expert_hit_pct.unwrap_or(0.0);
        let exp_val = if online && self.telemetry.expert_hit_pct.is_some() {
            format!("{hit_pct:.0}")
        } else {
            "—".into()
        };
        let (exp_sub, exp_sub_color) = if self.telemetry.spill_experts > 0 {
            (
                format!("SPILL: {} experts ({:.2} GiB SSD)", self.telemetry.spill_experts, self.telemetry.spill_gib),
                theme::SULFUR,
            )
        } else if online && self.telemetry.expert_total > 0 {
            (
                format!("{} / {} experts in VRAM · 0 SSD spill", self.telemetry.expert_slots, self.telemetry.expert_total),
                theme::FG_3,
            )
        } else {
            ("VRAM vs RAM tier · active routed".into(), theme::fg_3())
        };
        let col_exp = column![
            text("EXPERTS · VRAM HIT").size(11).font(MONO).color(theme::fg_2()),
            row![
                text(exp_val).size(48).font(MONO).color(if online { theme::fg() } else { theme::fg_3() }),
                text(" %").size(14).font(MONO).color(theme::fg_3()),
            ]
            .align_y(Alignment::End),
            text(exp_sub).size(12).font(MONO).color(exp_sub_color),
            Space::with_height(8),
            image::Image::new(image::Handle::from_rgba(400, 196, render_hex_map_rgba(400, 196, &self.telemetry.map_tiers, &self.telemetry.map_heats, (hit_pct as f32 / 100.0).clamp(0.0, 1.0), online, online && matches!(self.telemetry.state.as_str(), "generating" | "reading"), self.anim_phase)))
            .width(Length::Fill)
            .height(196),
        ]
        .spacing(4)
        .width(Length::FillPortion(11));

        let hero = row![col_dec, col_pre, col_exp]
            .spacing(36)
            .padding([22, 32]);

        // Hairline Tab Strip
        let sub_tab = |label: &'static str, tab: ConsoleTab| {
            let active = self.console_tab == tab;
            let bar: Element<'_, Message> = if active {
                container(Space::with_height(2))
                    .width(Length::Fill)
                    .style(theme::accent_rule_style)
                    .into()
            } else {
                Space::with_height(2).into()
            };
            column![
                button(text(label).size(13))
                    .padding([8, 12])
                    .style(theme::btn_top_nav(active))
                    .on_press(Message::SwitchConsoleTab(tab)),
                bar
            ]
            .width(Length::Shrink)
        };

        let tabs_row = row![
            sub_tab("Requests", ConsoleTab::Requests),
            sub_tab("Stats", ConsoleTab::Stats),
            sub_tab("Slots", ConsoleTab::Slots),
            sub_tab("Hardware", ConsoleTab::Hardware),
            sub_tab("Logs", ConsoleTab::Logs),
            Space::with_width(Length::Fill),
            button(text("Refresh Logs").size(12))
                .padding([4, 10])
                .style(theme::btn_quiet)
                .on_press(Message::RefreshLogs),
        ]
        .spacing(6)
        .align_y(Alignment::Center)
        .padding([0, 32]);

        let pane: Element<'_, Message> = match self.console_tab {
            ConsoleTab::Requests => self.view_pane_requests(),
            ConsoleTab::Stats => self.view_pane_stats(),
            ConsoleTab::Slots => self.view_pane_slots(),
            ConsoleTab::Hardware => self.view_pane_hardware(),
            ConsoleTab::Logs => self.view_pane_logs(),
        };

        column![
            hero,
            tabs_row,
            container(hrule()).padding([0, 32]),
            container(pane).padding([14, 32]).width(Length::Fill).height(Length::Fill),
        ]
        .width(Length::Fill)
        .height(Length::Fill)
        .into()
    }

    fn view_pane_requests(&self) -> Element<'_, Message> {
        let header = row![
            text("ID").size(12).color(theme::fg_3()).width(Length::FillPortion(2)),
            text("Endpoint").size(12).color(theme::fg_3()).width(Length::FillPortion(2)),
            text("Prompt").size(12).color(theme::fg_3()).width(Length::FillPortion(2)),
            text("Reused").size(12).color(theme::fg_3()).width(Length::FillPortion(2)),
            text("Decode").size(12).color(theme::fg_3()).width(Length::FillPortion(2)),
            text("Prefill t/s").size(12).color(theme::fg_3()).width(Length::FillPortion(2)),
            text("Decode t/s").size(12).color(theme::fg_3()).width(Length::FillPortion(2)),
            text("VRAM Hit").size(12).color(theme::fg_3()).width(Length::FillPortion(2)),
        ]
        .spacing(8);

        let mut list = column![header, hrule()].spacing(6);
        if self.telemetry.recent_requests.is_empty() {
            list = list.push(
                text("No live requests recorded yet. Send a prompt via Pi Agents, OpenCode, or :11435/v1.")
                    .size(13)
                    .color(theme::fg_3()),
            );
        } else {
            for r in &self.telemetry.recent_requests {
                let hit_str = r
                    .expert_hit_pct
                    .map(|h| format!("{h:.1}%"))
                    .unwrap_or_else(|| "—".into());
                list = list.push(
                    row![
                        text(&r.id).size(12).font(MONO).color(theme::fg()).width(Length::FillPortion(2)),
                        text(&r.endpoint).size(12).font(MONO).color(theme::fg_2()).width(Length::FillPortion(2)),
                        text(r.prompt_tokens.to_string()).size(12).font(MONO).color(theme::fg_2()).width(Length::FillPortion(2)),
                        text(r.reused.to_string()).size(12).font(MONO).color(theme::fg_3()).width(Length::FillPortion(2)),
                        text(r.output_tokens.to_string()).size(12).font(MONO).color(theme::fg()).width(Length::FillPortion(2)),
                        text(format!("{:.0}", r.prompt_tps)).size(12).font(MONO).color(theme::fg_2()).width(Length::FillPortion(2)),
                        text(format!("{:.1}", r.decode_tps)).size(12).font(MONO).color(theme::accent()).width(Length::FillPortion(2)),
                        text(hit_str).size(12).font(MONO).color(theme::OLIVINE).width(Length::FillPortion(2)),
                    ]
                    .spacing(8),
                );
                list = list.push(hrule());
            }
        }
        scrollable(list).style(theme::scrollable_style).height(Length::Fill).into()
    }

    fn view_pane_stats(&self) -> Element<'_, Message> {
        let kv_row = |k: &'static str, v: String, c: Color| {
            row![
                text(k).size(13).color(theme::fg_3()).width(Length::Fill),
                text(v).size(13).font(MONO).color(c),
            ]
        };
        let col1 = column![
            text("SESSION TOTALS").size(11).font(MONO).color(theme::fg_2()),
            hrule(),
            kv_row("Requests", self.telemetry.total_requests.to_string(), theme::fg()),
            kv_row("Prompt tokens", self.telemetry.total_prompt.to_string(), theme::fg()),
            kv_row("Reused prefix", self.telemetry.total_reused.to_string(), theme::accent()),
            kv_row("Output tokens", self.telemetry.total_output.to_string(), theme::fg()),
        ]
        .spacing(8)
        .width(Length::Fill);

        let col2 = column![
            text("DAEMON FOOTPRINT").size(11).font(MONO).color(theme::fg_2()),
            hrule(),
            kv_row("Launcher VRAM", "0 MiB (tiny-skia)".into(), theme::OLIVINE),
            kv_row("Proxy endpoint", format!("127.0.0.1:{PUBLIC_PROXY_PORT}"), theme::fg()),
            kv_row("Backend port", format!("127.0.0.1:{}", self.daemon_snap.backend_port), theme::fg_2()),
            kv_row("Idle wind-down", self.idle_label.clone(), theme::accent()),
        ]
        .spacing(8)
        .width(Length::Fill);

        row![col1, col2].spacing(40).into()
    }

    fn view_pane_slots(&self) -> Element<'_, Message> {
        let mut list = column![
            row![
                text("Slot").size(12).color(theme::fg_3()).width(Length::FillPortion(2)),
                text("State").size(12).color(theme::fg_3()).width(Length::FillPortion(2)),
                text("Context").size(12).color(theme::fg_3()).width(Length::FillPortion(3)),
                text("Speed").size(12).color(theme::fg_3()).width(Length::FillPortion(2)),
            ]
            .spacing(8),
            hrule(),
        ]
        .spacing(6);

        if self.telemetry.slots.is_empty() {
            list = list.push(text("No active slots (engine idle or single-slot mode).").size(13).color(theme::fg_3()));
        } else {
            for s in &self.telemetry.slots {
                list = list.push(
                    row![
                        text(&s.id).size(12).font(MONO).color(theme::fg()).width(Length::FillPortion(2)),
                        text(&s.state).size(12).font(MONO).color(if s.state == "active" { theme::SLIME } else { theme::fg_3() }).width(Length::FillPortion(2)),
                        text(format!("{} / {}", s.context_used, s.context_max)).size(12).font(MONO).color(theme::fg_2()).width(Length::FillPortion(3)),
                        text(format!("{:.1} t/s", s.tok_s)).size(12).font(MONO).color(theme::fg()).width(Length::FillPortion(2)),
                    ]
                    .spacing(8),
                );
                list = list.push(hrule());
            }
        }
        scrollable(list).style(theme::scrollable_style).height(Length::Fill).into()
    }

    fn view_pane_hardware(&self) -> Element<'_, Message> {
        let gpu_col = if let Some(g) = &self.telemetry.gpu {
            column![
                text(&g.name).size(12).font(MONO).color(theme::fg_2()),
                hrule(),
                text(format!("VRAM: {:.2} / {:.1} GiB", g.vram_used_gib, g.vram_total_gib)).size(13).font(MONO).color(theme::fg()),
                text(format!("Temp: {}", g.temp_c.map(|t| format!("{t:.0} °C")).unwrap_or_else(|| "—".into()))).size(13).font(MONO).color(theme::fg_2()),
                text(format!("Power: {}", g.power_w.map(|w| format!("{w:.0} W")).unwrap_or_else(|| "—".into()))).size(13).font(MONO).color(theme::fg_2()),
            ]
            .spacing(8)
        } else {
            column![
                text("GPU TELEMETRY").size(11).font(MONO).color(theme::fg_2()),
                hrule(),
                text("Live ADLX telemetry appears once the backend wakes.").size(13).color(theme::fg_3()),
                button(text("Open Memory & VRAM Cleaner →").size(12))
                    .padding([6, 12])
                    .style(theme::btn_accent)
                    .on_press(Message::SwitchNav(Nav::Memory)),
            ]
            .spacing(10)
        };
        gpu_col.into()
    }

    fn view_pane_logs(&self) -> Element<'_, Message> {
        let mut col = column![].spacing(3);
        for line in &self.log_lines {
            col = col.push(text(line).size(12).font(MONO).color(log_line_color(line)));
        }
        container(scrollable(col).style(theme::scrollable_style).height(Length::Fill))
            .padding(12)
            .width(Length::Fill)
            .height(Length::Fill)
            .style(theme::log_pane_style)
            .into()
    }

    fn view_pi_agents(&self) -> Element<'_, Message> {
        let model_pick_opts: Vec<String> = self
            .installed
            .iter()
            .map(|m| m.display_name.clone())
            .collect();
        let active_model_label = self
            .installed
            .get(self.selected_model_idx)
            .map(|m| m.display_name.clone())
            .unwrap_or_else(|| "Select model".into());

        let mut sess_list = column![
            row![
                text("PI RPC SESSIONS").size(11).font(MONO).color(theme::fg_2()),
                Space::with_width(Length::Fill),
                button(text("+ Session").size(11))
                    .padding([4, 8])
                    .style(theme::btn_accent)
                    .on_press(Message::SpawnPiSession(false)),
                button(text("+ Sub").size(11))
                    .padding([4, 8])
                    .style(theme::btn_quiet)
                    .on_press(Message::SpawnPiSession(true)),
            ]
            .spacing(6)
            .align_y(Alignment::Center),
            pick_list(model_pick_opts, Some(active_model_label), {
                let names: Vec<String> = self.installed.iter().map(|m| m.display_name.clone()).collect();
                move |chosen| {
                    let idx = names.iter().position(|n| n == &chosen).unwrap_or(0);
                    Message::SelectModel(idx)
                }
            })
            .text_size(12)
            .padding([5, 8])
            .width(Length::Fill)
            .style(theme::pick_list_style),
            text_input("Working directory...", &self.pi_cwd)
                .on_input(Message::PiCwdChanged)
                .size(12)
                .padding([6, 8])
                .style(theme::input_style),
            hrule(),
        ]
        .spacing(10);

        if self.pi_sessions.is_empty() {
            sess_list = sess_list.push(
                text("No active Pi sessions. Click + Session or + Sub to spawn a headless `pi --mode rpc` agent.")
                    .size(12)
                    .color(theme::fg_3()),
            );
        } else {
            for s in &self.pi_sessions {
                let active = self.selected_pi_id == Some(s.id);
                let dot_c = if s.running { theme::OLIVINE } else { theme::fg_3() };
                let tag = if s.is_subagent { "sub" } else { "pi" };
                sess_list = sess_list.push(
                    row![
                        button(
                            row![
                                container(Space::with_width(6)).height(6).style(theme::dot_style(dot_c)),
                                text(&s.title).size(13),
                                Space::with_width(Length::Fill),
                                text(tag).size(11).font(MONO).color(theme::fg_3()),
                            ]
                            .spacing(8)
                            .align_y(Alignment::Center)
                        )
                        .width(Length::Fill)
                        .padding([8, 10])
                        .style(theme::btn_row_item(active))
                        .on_press(Message::SelectPiSession(s.id)),
                        button(text("×").size(12))
                            .padding([6, 8])
                            .style(theme::btn_quiet)
                            .on_press(Message::KillPiSession(s.id)),
                    ]
                    .spacing(4)
                    .align_y(Alignment::Center),
                );
            }
        }

        let left_rail = container(
            column![
                scrollable(sess_list).style(theme::scrollable_style).height(Length::Fill),
                hrule(),
                text(&self.sync_status).size(11).font(MONO).color(theme::fg_3()),
                button(text("Sync ~/.pi & OpenCode (:11434)").size(12))
                    .width(Length::Fill)
                    .padding([7, 10])
                    .style(theme::btn_accent)
                    .on_press(Message::RunConfigSync),
            ]
            .spacing(8)
            .padding(14),
        )
        .width(280)
        .height(Length::Fill)
        .style(theme::sidebar_style);

        // Right Transcript + Composer
        let selected = self
            .selected_pi_id
            .and_then(|id| self.pi_sessions.iter().find(|s| s.id == id))
            .or_else(|| self.pi_sessions.first());

        let mut timeline = column![].spacing(12);
        if let Some(sess) = selected {
            for e in &sess.entries {
                let (role_lbl, role_c, txt_c, is_user) = match e.role.as_str() {
                    "user" => ("YOU", theme::FG_3, theme::FG, true),
                    "assistant" => ("PI AGENT", theme::SLIME, theme::FG, false),
                    "tool" => ("TOOL", theme::OLIVINE, theme::FG_2, false),
                    _ => ("SYSTEM", theme::FG_3, theme::FG_3, false),
                };
                let header = row![
                    text(role_lbl).size(10).font(MONO).color(role_c),
                    Space::with_width(Length::Fill),
                    button(text("Copy").size(10).font(MONO))
                        .padding([2, 8])
                        .style(theme::btn_quiet)
                        .on_press(Message::CopyCommand(e.text.clone(), role_lbl.into())),
                ]
                .align_y(Alignment::Center);

                let content_el: Element<'_, Message> = if e.role == "assistant" {
                    render_markdown(&e.text, txt_c)
                } else {
                    text(&e.text)
                        .size(13)
                        .font(if e.role == "tool" { MONO } else { Font::DEFAULT })
                        .color(txt_c)
                        .into()
                };

                let block = container(column![header, content_el].spacing(6))
                    .padding([8, 12])
                    .width(Length::Fill)
                    .style(theme::bubble_style(is_user));
                timeline = timeline.push(block);
            }
        } else {
            timeline = timeline.push(
                text("Spawn a Pi session or subagent on the left. Sending a message lazily wakes Tempest on :11435 with zero console popups.")
                    .size(13)
                    .color(theme::fg_3()),
            );
        }

        let sel_id = self.selected_pi_id.unwrap_or(0);
        let composer = row![
            text_input("Send prompt to active Pi RPC session (Enter to send)...", &self.pi_prompt)
                .on_input(Message::PiPromptChanged)
                .on_submit(Message::SendPiPrompt)
                .size(13)
                .padding([9, 12])
                .style(theme::input_style),
            button(text("Send").size(13))
                .padding([9, 18])
                .style(theme::btn_accent)
                .on_press(Message::SendPiPrompt),
            button(text("Stop").size(13)).padding([9, 12]).style(theme::btn_danger).on_press(Message::AbortPiSession(sel_id)),
            button(text("Steer").size(13)).padding([9, 12]).style(theme::btn_quiet).on_press(Message::SteerPiPrompt(sel_id)),
            button(text("Queue").size(13)).padding([9, 12]).style(theme::btn_quiet).on_press(Message::QueuePiPrompt(sel_id)),
            button(text("Compact").size(13)).padding([9, 12]).style(theme::btn_quiet).on_press(Message::CompactPiSession(sel_id)),
        ]
        .spacing(8);

        let right_pane = column![
            scrollable(timeline).style(theme::scrollable_style).height(Length::Fill),
            hrule(),
            composer,
        ]
        .spacing(12)
        .padding([16, 24])
        .width(Length::Fill)
        .height(Length::Fill);

        row![left_rail, vrule(), right_pane]
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }

    fn view_models(&self) -> Element<'_, Message> {
        let mut left = column![
            text("INSTALLED LOCAL MODELS").size(11).font(MONO).color(theme::fg_2()),
            hrule(),
        ]
        .spacing(8);

        if self.installed.is_empty() {
            left = left.push(
                text("No .basalt or .gguf files found in default model directory.")
                    .size(13)
                    .color(theme::fg_3()),
            );
        } else {
            for (idx, m) in self.installed.iter().enumerate() {
                let sel = idx == self.selected_model_idx;
                left = left.push(
                    button(
                        row![
                            column![
                                text(&m.display_name).size(14).color(theme::fg()),
                                text(format!("{} · spec {}", m.file_name, m.default_spec))
                                    .size(11)
                                    .font(MONO)
                                    .color(theme::fg_3()),
                            ]
                            .spacing(2)
                            .width(Length::Fill),
                            text(format!("{:.1} GiB", m.size_gib))
                                .size(12)
                                .font(MONO)
                                .color(if sel { theme::SLIME } else { theme::FG_2 }),
                        ]
                        .align_y(Alignment::Center),
                    )
                    .width(Length::Fill)
                    .padding([10, 12])
                    .style(theme::btn_row_item(sel))
                    .on_press(Message::SelectModel(idx)),
                );
            }
        }

        left = left.push(Space::with_height(14));
        left = left.push(text("RECOMMENDED CATALOG").size(11).font(MONO).color(theme::fg_2()));
        left = left.push(hrule());
        for rec in &self.recommended {
            left = left.push(
                column![
                    row![
                        text(&rec.name).size(13).color(theme::fg()).width(Length::Fill),
                        text(&rec.vram_tier).size(11).font(MONO).color(theme::OLIVINE),
                    ],
                    text(format!("{} · {} · {}", rec.quant, rec.role, rec.speed_note))
                        .size(11)
                        .font(MONO)
                        .color(theme::fg_3()),
                    hrule(),
                ]
                .spacing(4),
            );
        }

        let ctx_opts: Vec<String> = CTX_OPTS.iter().map(|s| s.to_string()).collect();
        let kv_opts: Vec<String> = KV_OPTS.iter().map(|s| s.to_string()).collect();
        let b_opts: Vec<String> = BUDGET_OPTS.iter().map(|s| s.to_string()).collect();
        let v_opts: Vec<String> = VISION_OPTS.iter().map(|s| s.to_string()).collect();

        let preset_row = row![
            button(text("RX 9070 XT 16G").size(11))
                .padding([5, 9])
                .style(theme::btn_quiet)
                .on_press(Message::ApplyPreset("rdna4-16g-32g".into())),
            button(text("RX 7600 8G").size(11))
                .padding([5, 9])
                .style(theme::btn_quiet)
                .on_press(Message::ApplyPreset("rdna3-8g-32g".into())),
        ]
        .spacing(8);

        let right = column![
            text("LAUNCH & LAZY-WAKE RECIPE").size(11).font(MONO).color(theme::fg_2()),
            hrule(),
            preset_row,
            text("Backend").size(11).font(MONO).color(theme::fg_3()),
            pick_list(self.backends.clone(), Some(self.backend.clone()), Message::SelectBackend)
                .width(Length::Fill)
                .text_size(13)
                .style(theme::pick_list_style),
            row![
                column![
                    text("Context").size(11).font(MONO).color(theme::fg_3()),
                    pick_list(ctx_opts, Some(self.ctx.clone()), Message::SelectCtx)
                        .width(Length::Fill)
                        .text_size(13)
                        .style(theme::pick_list_style),
                ]
                .spacing(4)
                .width(Length::Fill),
                column![
                    text("KV Format").size(11).font(MONO).color(theme::fg_3()),
                    pick_list(kv_opts, Some(self.kv.clone()), Message::SelectKv)
                        .width(Length::Fill)
                        .text_size(13)
                        .style(theme::pick_list_style),
                ]
                .spacing(4)
                .width(Length::Fill),
            ]
            .spacing(12),
            row![
                column![
                    text("Resident GiB").size(11).font(MONO).color(theme::fg_3()),
                    pick_list(b_opts, Some(self.budget.clone()), Message::SelectBudget)
                        .width(Length::Fill)
                        .text_size(13)
                        .style(theme::pick_list_style),
                ]
                .spacing(4)
                .width(Length::Fill),
                column![
                    text("Vision").size(11).font(MONO).color(theme::fg_3()),
                    pick_list(v_opts, Some(self.vision.clone()), Message::SelectVision)
                        .width(Length::Fill)
                        .text_size(13)
                        .style(theme::pick_list_style),
                ]
                .spacing(4)
                .width(Length::Fill),
            ]
            .spacing(12),
            hrule(),
            row![
                checkbox("Sync ~/.pi", self.sync_pi)
                    .on_toggle(Message::ToggleSyncPi)
                    .size(15)
                    .text_size(12)
                    .style(theme::checkbox_style),
                checkbox("Sync OpenCode", self.sync_opencode)
                    .on_toggle(Message::ToggleSyncOpencode)
                    .size(15)
                    .text_size(12)
                    .style(theme::checkbox_style),
            ]
            .spacing(16),
            text(&self.sync_status).size(11).font(MONO).color(theme::fg_3()),
            row![
                button(text("Wake & Load Now").size(13))
                    .width(Length::Fill)
                    .padding([9, 14])
                    .style(theme::btn_accent)
                    .on_press(Message::WakeEngine),
                button(text("Sync Configs").size(13))
                    .padding([9, 14])
                    .style(theme::btn_quiet)
                    .on_press(Message::RunConfigSync),
            ]
            .spacing(10),
        ]
        .spacing(10)
        .width(380);

        row![
            scrollable(left).style(theme::scrollable_style).width(Length::Fill).height(Length::Fill),
            vrule(),
            scrollable(right).style(theme::scrollable_style).height(Length::Fill),
        ]
        .spacing(28)
        .padding([20, 32])
        .width(Length::Fill)
        .height(Length::Fill)
        .into()
    }

    fn view_memory(&self) -> Element<'_, Message> {
        let (reclaim_mib, adapter_gib, ram_str) = if let Some(s) = &self.snapshot {
            let sel: u64 = s
                .processes
                .iter()
                .filter(|p| p.selected && p.tier == ProcTier::Normal)
                .map(|p| p.vram_mib)
                .sum();
            (
                sel,
                s.adapter_vram_mib as f64 / 1024.0,
                format!("{:.1} / {:.1} GiB", s.ram_used_gib, s.ram_total_gib),
            )
        } else {
            (0, 0.0, "—".into())
        };

        let hero = row![
            column![
                text("RECLAIMABLE VRAM").size(11).font(MONO).color(theme::fg_2()),
                text(format!("{reclaim_mib} MiB")).size(34).font(MONO).color(theme::accent()),
            ]
            .width(Length::Fill),
            column![
                text("ADAPTER VRAM").size(11).font(MONO).color(theme::fg_2()),
                text(format!("{adapter_gib:.2} GiB")).size(34).font(MONO).color(theme::fg()),
            ]
            .width(Length::Fill),
            column![
                text("SYSTEM RAM").size(11).font(MONO).color(theme::fg_2()),
                text(ram_str).size(34).font(MONO).color(theme::fg()),
            ]
            .width(Length::Fill),
        ]
        .spacing(28);

        let toolbar = row![
            text(&self.apps_status).size(12).font(MONO).color(theme::fg_3()).width(Length::Fill),
            button(text("Refresh").size(12))
                .padding([6, 12])
                .style(theme::btn_quiet)
                .on_press(Message::RefreshApps),
            button(text("Close Selected").size(12))
                .padding([6, 12])
                .style(theme::btn_danger)
                .on_press(Message::CloseSelectedApps),
        ]
        .spacing(10)
        .align_y(Alignment::Center);

        let mut list = column![
            row![
                text("Process").size(12).color(theme::fg_3()).width(Length::FillPortion(4)),
                text("Tier").size(12).color(theme::fg_3()).width(Length::FillPortion(2)),
                text("PID").size(12).color(theme::fg_3()).width(Length::FillPortion(2)),
                text("VRAM").size(12).color(theme::fg_3()).width(Length::FillPortion(2)),
                text("Action").size(12).color(theme::fg_3()).width(Length::FillPortion(2)),
            ]
            .spacing(8),
            hrule(),
        ]
        .spacing(6);

        if let Some(snap) = &self.snapshot {
            for p in &snap.processes {
                let first_col: Element<'_, Message> = if p.tier == ProcTier::Normal {
                    checkbox(&p.name, p.selected)
                        .on_toggle({
                            let pid = p.pid;
                            move |c| Message::ToggleApp(pid, c)
                        })
                        .size(15)
                        .text_size(13)
                        .style(theme::checkbox_style)
                        .into()
                } else {
                    text(&p.name)
                        .size(13)
                        .color(if p.tier == ProcTier::Critical { theme::fg_3() } else { theme::fg() })
                        .into()
                };

                let tier_lbl = match p.tier {
                    ProcTier::Normal => "closeable",
                    ProcTier::AdminRestartable => "admin",
                    ProcTier::Critical => "protected",
                };

                let action_el: Element<'_, Message> = match p.tier {
                    ProcTier::AdminRestartable => button(text("Copy Admin").size(11))
                        .padding([3, 8])
                        .style(theme::btn_quiet)
                        .on_press(Message::CopyCommand(vram_apps::admin_reset_command(p), p.name.clone()))
                        .into(),
                    ProcTier::Critical => text("Protected").size(12).color(theme::fg_3()).into(),
                    ProcTier::Normal => text("Select").size(12).color(theme::fg_3()).into(),
                };

                list = list.push(
                    row![
                        container(first_col).width(Length::FillPortion(4)),
                        text(tier_lbl).size(12).font(MONO).color(theme::fg_3()).width(Length::FillPortion(2)),
                        text(p.pid.to_string()).size(12).font(MONO).color(theme::fg_3()).width(Length::FillPortion(2)),
                        text(format!("{} MiB", p.vram_mib))
                            .size(12)
                            .font(MONO)
                            .color(if p.vram_mib >= 500 && p.tier != ProcTier::Critical { theme::SULFUR } else { theme::FG_2 })
                            .width(Length::FillPortion(2)),
                        container(action_el).width(Length::FillPortion(2)),
                    ]
                    .spacing(8)
                    .align_y(Alignment::Center),
                );
                list = list.push(hrule());
            }
        }

        let mut page = column![hero, hrule(), toolbar].spacing(14);
        if let Some(cmd) = &self.admin_cmd {
            page = page.push(
                container(
                    row![
                        text(cmd).size(11).font(MONO).color(theme::SULFUR).width(Length::Fill),
                        button(text("Copy").size(11))
                            .padding([4, 10])
                            .style(theme::btn_quiet)
                            .on_press(Message::CopyCommand(cmd.clone(), "Admin PowerShell".into())),
                    ]
                    .spacing(10)
                    .align_y(Alignment::Center),
                )
                .padding([8, 12])
                .style(theme::callout_style),
            );
        }
        page = page.push(scrollable(list).style(theme::scrollable_style).height(Length::Fill));

        container(page)
            .padding([20, 32])
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }

    fn view_close_modal(&self) -> Element<'_, Message> {
        let card = container(
            column![
                text("Close Tempest?").size(20),
                text("Minimize to the system tray to keep the :11434 lazy router ready for OpenCode, OpenChamber, and Pi.")
                    .size(13)
                    .color(theme::fg_2()),
                checkbox("Don't ask again (changeable in Settings)", self.dont_ask_again)
                    .on_toggle(Message::ToggleDontAskAgain)
                    .text_size(12)
                    .style(theme::checkbox_style),
                row![
                    button(text("Minimize to tray").size(13))
                        .padding([8, 14])
                        .style(theme::btn_accent)
                        .on_press(Message::ConfirmMinimizeToTray),
                    button(text("Quit Tempest").size(13))
                        .padding([8, 14])
                        .style(theme::btn_danger)
                        .on_press(Message::ConfirmQuitApp),
                    button(text("Cancel").size(13))
                        .padding([8, 14])
                        .style(theme::btn_quiet)
                        .on_press(Message::CancelCloseModal),
                ]
                .spacing(10),
            ]
            .spacing(16),
        )
        .padding(28)
        .max_width(480)
        .style(theme::modal_style);

        container(card)
            .width(Length::Fill)
            .height(Length::Fill)
            .center_x(Length::Fill)
            .center_y(Length::Fill)
            .into()
    }

    fn view_settings(&self) -> Element<'_, Message> {
        let close_opts: Vec<String> = CLOSE_OPTS.iter().map(|s| s.to_string()).collect();
        let active_name = self
            .installed
            .get(self.selected_model_idx)
            .map(|m| m.display_name.as_str())
            .unwrap_or("No model selected");

        let appearance = container(
            column![
                text("APPEARANCE").size(11).font(MONO).color(theme::fg_3()),
                row![
                    button(text("Dark Mode").size(13))
                        .padding([7, 14])
                        .style(if self.settings.theme == ThemeMode::Dark { theme::btn_accent } else { theme::btn_quiet })
                        .on_press(Message::SetThemeMode(ThemeMode::Dark)),
                    button(text("Light Mode").size(13))
                        .padding([7, 14])
                        .style(if self.settings.theme == ThemeMode::Light { theme::btn_accent } else { theme::btn_quiet })
                        .on_press(Message::SetThemeMode(ThemeMode::Light)),
                ]
                .spacing(10),
            ]
            .spacing(10),
        )
        .padding(18)
        .width(Length::Fill)
        .style(theme::surface_style);

        let window_card = container(
            column![
                text("WINDOW & TRAY").size(11).font(MONO).color(theme::fg_3()),
                row![
                    text("When clicking X:").size(13).color(theme::fg_2()),
                    pick_list(
                        close_opts,
                        Some(self.settings.close_action.label().to_string()),
                        Message::SetCloseAction,
                    )
                    .text_size(13)
                    .padding([6, 12])
                    .style(theme::pick_list_style),
                ]
                .spacing(12)
                .align_y(Alignment::Center),
                text(format!("Settings saved at {}", settings::settings_file().display()))
                    .size(11)
                    .font(MONO)
                    .color(theme::fg_3()),
            ]
            .spacing(10),
        )
        .padding(18)
        .width(Length::Fill)
        .style(theme::surface_style);

        let model_opts: Vec<String> = self.installed.iter().map(|m| m.display_name.clone()).collect();
        let ctx_opts: Vec<String> = CTX_OPTS.iter().map(|s| s.to_string()).collect();
        let kv_opts: Vec<String> = KV_OPTS.iter().map(|s| s.to_string()).collect();
        let budget_opts: Vec<String> = BUDGET_OPTS.iter().map(|s| s.to_string()).collect();
        let vis_opts: Vec<String> = VISION_OPTS.iter().map(|s| s.to_string()).collect();

        let defaults_card = container(
            column![
                text(format!("DEFAULT LAUNCH RECIPE ({active_name})")).size(11).font(MONO).color(theme::fg_3()),
                text("Edit directly here and click Save — used whenever an agent lazily wakes this model on :11434 unless CLI overrides are passed.")
                    .size(12)
                    .color(theme::fg_2()),
                row![
                    pick_list(model_opts, Some(active_name.to_string()), {
                        let names: Vec<String> = self.installed.iter().map(|m| m.display_name.clone()).collect();
                        move |chosen| {
                            let idx = names.iter().position(|n| n == &chosen).unwrap_or(0);
                            Message::SelectModel(idx)
                        }
                    })
                    .text_size(12)
                    .padding([6, 10])
                    .style(theme::pick_list_style),
                    pick_list(ctx_opts, Some(self.ctx.clone()), Message::SelectCtx)
                        .text_size(12)
                        .padding([6, 10])
                        .style(theme::pick_list_style),
                    pick_list(kv_opts, Some(self.kv.clone()), Message::SelectKv)
                        .text_size(12)
                        .padding([6, 10])
                        .style(theme::pick_list_style),
                    pick_list(budget_opts, Some(self.budget.clone()), Message::SelectBudget)
                        .text_size(12)
                        .padding([6, 10])
                        .style(theme::pick_list_style),
                    pick_list(vis_opts, Some(self.vision.clone()), Message::SelectVision)
                        .text_size(12)
                        .padding([6, 10])
                        .style(theme::pick_list_style),
                    Space::with_width(Length::Fill),
                    button(text("Save Default").size(13))
                        .padding([7, 14])
                        .style(theme::btn_accent)
                        .on_press(Message::SaveModelDefaults),
                ]
                .spacing(8)
                .align_y(Alignment::Center),
            ]
            .spacing(10),
        )
        .padding(18)
        .width(Length::Fill)
        .style(theme::surface_style);

        let dirs_card = container(
            column![
                text("MODEL DIRECTORIES (semicolon-separated)").size(11).font(MONO).color(theme::fg_3()),
                row![
                    text_input(r"C:\path\to\models", &self.model_dirs_input)
                        .on_input(Message::ModelDirsChanged)
                        .size(13)
                        .padding([7, 10])
                        .style(theme::input_style)
                        .width(Length::Fill),
                    button(text("Rescan").size(13))
                        .padding([7, 14])
                        .style(theme::btn_quiet)
                        .on_press(Message::RescanModelDirs),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
            ]
            .spacing(10),
        )
        .padding(18)
        .width(Length::Fill)
        .style(theme::surface_style);

        let mut page = column![
            text("Settings").size(22),
            appearance,
            window_card,
            defaults_card,
            dirs_card,
        ]
        .spacing(14);
        if !self.settings_status.is_empty() {
            page = page.push(text(&self.settings_status).size(12).font(MONO).color(theme::OLIVINE));
        }

        container(scrollable(page).style(theme::scrollable_style))
            .padding([20, 32])
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }

    fn view_footer(&self) -> Element<'_, Message> {
        let foot = row![
            text(&self.daemon_snap.last_event)
                .size(12)
                .font(MONO)
                .color(theme::fg_2())
                .width(Length::Fill),
            text(format!(
                "0 MiB launcher VRAM · :{} lazy proxy · {} pi active",
                PUBLIC_PROXY_PORT,
                self.daemon_snap.active_pi_sessions
            ))
            .size(12)
            .font(MONO)
            .color(theme::fg_3()),
        ]
        .align_y(Alignment::Center)
        .padding([0, 24]);

        container(foot)
            .width(Length::Fill)
            .height(34)
            .align_y(Alignment::Center)
            .style(theme::footer_style)
            .into()
    }
}
