//! Tempest — Zero-VRAM native launcher, model manager, VRAM app closer,
//! chat client, API log, and pi/OpenCode config sync.
//! M1: the 1:1 port of the Tempest web console (`serve/web/`) on top of the
//! existing launcher: topbar, hero, hex map, charts, tabs, tail and lock, all
//! on `iced` `tiny-skia` + `canvas` + `svg` (0 MiB GPU overhead). The old
//! launcher surfaces live under the `Launcher` nav tab, untouched.

#![windows_subsystem = "windows"]

mod api;
mod backends;
mod bench;
mod charts;
mod chat;
mod config_sync;
mod hexmap;
mod hero;
mod lock;
mod models_catalog;
mod panels;
mod paseo;
mod requests_view;
mod share;
mod tail;
mod theme;
mod topbar;
mod usage_log;
mod vram_apps;

use api::ApiConfig;
use backends::BackendSpec;
use iced::widget::{
    button, checkbox, column, container, pick_list, row, scrollable, text, text_input, Space,
};
use iced::{clipboard, Alignment, Color, Element, Font, Length, Task, Theme};
use models_catalog::{InstalledModel, RecommendedModel};
use std::collections::HashSet;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use usage_log::ApiLogEntry;
use vram_apps::{CloseResult, ProcTier, SystemSnapshot};

const MONO: Font = Font::MONOSPACE;

fn main() -> iced::Result {
    iced::application("Tempest", Tempest::update, Tempest::view)
        .theme(|_| Theme::Dark)
        .window_size((1280.0, 800.0))
        .subscription(|_| {
            iced::keyboard::on_key_press(|key, mods| {
                if mods.intersects(
                    iced::keyboard::Modifiers::CTRL
                        | iced::keyboard::Modifiers::ALT
                        | iced::keyboard::Modifiers::LOGO,
                ) {
                    return None;
                }
                if matches!(key, iced::keyboard::Key::Named(iced::keyboard::key::Named::Escape)) {
                    return Some(Message::Escape);
                }
                if let iced::keyboard::Key::Character(c) = key {
                    if let Some(ch) = c.chars().next() {
                        return Some(Message::KeyPress(ch.to_ascii_lowercase()));
                    }
                }
                None
            })
        })
        .run_with(Tempest::new)
}

/// The top-level pages (topbar nav): the web console plus the M2/M3 hosts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Page {
    Console,
    Requests,
    Chat,
    Bench,
    Harness,
    Launcher,
}

/// The "…" / Share / model popovers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuKind {
    Model,
    Share,
    More,
}

/// The Launcher tab's sub-surfaces: the old launcher, kept intact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LauncherTab {
    Launch,
    Logs,
    Sync,
    Models,
    Apps,
    ApiLog,
    Chat,
}

impl LauncherTab {
    const ALL: [LauncherTab; 7] = [
        LauncherTab::Launch,
        LauncherTab::Logs,
        LauncherTab::Sync,
        LauncherTab::Models,
        LauncherTab::Apps,
        LauncherTab::ApiLog,
        LauncherTab::Chat,
    ];

    fn label(self) -> &'static str {
        match self {
            LauncherTab::Launch => "Launch",
            LauncherTab::Logs => "Logs",
            LauncherTab::Sync => "Config Sync",
            LauncherTab::Models => "Models",
            LauncherTab::Apps => "Apps",
            LauncherTab::ApiLog => "API Log",
            LauncherTab::Chat => "Chat",
        }
    }
}

#[derive(Debug, Clone)]
struct ChatMsg {
    role: String,
    content: String,
    meta: String,
}

#[derive(Debug, Clone)]
enum Message {
    SwitchPage(Page),
    SwitchLauncherTab(LauncherTab),
    KeyPress(char),
    ApiEvent(api::ApiEvent),
    LogsPrimed(Option<api::LogBatch>),
    ReloadState,
    UrlInputChanged(String),
    ApplyUrl,
    KeyInputChanged(String),
    SubmitKey,
    PickModel(String),
    SleepModel,
    WakeModel,
    ToggleMenu(MenuKind),
    Placeholder(String),
    Chat(chat::MsgKind),
    Bench(bench::MsgKind),
    Requests(requests_view::MsgKind),
    Paseo(paseo::PaseoMsg),
    OpenShare,
    CloseShare,
    CopyShareSummary,
    UnloadModel,
    Escape,
    DismissToast,
    SetTab(panels::PaneTab),
    SetLogFilter(bool),
    SelectBackend(BackendSpec),
    SelectModel(InstalledModel),
    UseModel(usize),
    SelectCtx(String),
    SelectKv(String),
    SelectBudget(String),
    SelectVision(String),
    SelectEffort(String),
    ToggleSyncOpencode(bool),
    ToggleSyncPi(bool),
    RunConfigSync,
    StartEngine,
    StopEngine,
    RefreshLog,
    RefreshApps,
    AppsLoaded(SystemSnapshot),
    ToggleApp(u32, bool),
    CloseSelectedApps,
    AppsClosed(CloseResult),
    CopyCommand(String, String),
    ChatInputChanged(String),
    SendChat,
    ChatReply(Result<(String, ApiLogEntry), String>),
    ClearChat,
    RefreshApiLog,
}

struct Tempest {
    page: Page,
    launcher_tab: LauncherTab,
    // ---- the web console (M1) ----
    web: Option<api::StateSnapshot>,
    logs: panels::LogPane,
    tab: panels::PaneTab,
    menu: Option<MenuKind>,
    // ---- M2: chat / bench / monitor / share ----
    chat: chat::State,
    bench: bench::State,
    mon: requests_view::State,
    paseo: paseo::PaseoState,
    share: Option<share::ShareData>,
    toast: Option<String>,
    url_input: String,
    key_input: String,
    locked: bool,
    key_refused: bool,
    api_cfg: Arc<Mutex<ApiConfig>>,
    stream_gen: Arc<AtomicU32>,
    log_cursor: Arc<Mutex<api::LogCursor>>,
    ui_file: PathBuf,
    // ---- the launcher (kept) ----
    backends: Vec<BackendSpec>,
    backend: BackendSpec,
    installed: Vec<InstalledModel>,
    selected_model: Option<InstalledModel>,
    recommended: Vec<RecommendedModel>,
    ctx: String,
    kv: String,
    budget: String,
    vision: String,
    effort: String,
    sync_opencode: bool,
    sync_pi: bool,
    sync_status: String,
    engine_status: String,
    engine_running: bool,
    log_lines: Vec<String>,
    snapshot: Option<SystemSnapshot>,
    selected_pids: HashSet<u32>,
    apps_status: String,
    admin_cmd: Option<String>,
    chat_input: String,
    chat_messages: Vec<ChatMsg>,
    chat_busy: bool,
    api_entries: Vec<ApiLogEntry>,
}

const CTX_OPTS: &[&str] = &["128K", "256K", "384K", "512K"];
const KV_OPTS: &[&str] = &["nvfp4", "int8"];
const BUDGET_OPTS: &[&str] = &["6", "8", "10", "11", "12"];
const VISION_OPTS: &[&str] = &["dynamic", "cpu"];
const EFFORT_OPTS: &[&str] = &["low", "medium", "high", "xhigh"];

// ---- crate-root helpers shared by the console modules ----

pub fn now_s() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub fn fmt_clock(t_s: f64) -> String {
    use chrono::TimeZone;
    match chrono::Local.timestamp_opt(t_s as i64, 0) {
        chrono::LocalResult::Single(d) => d.format("%H:%M:%S").to_string(),
        _ => "--:--:--".into(),
    }
}

/// app.js `kt`: 41.2k, 262k, 1M.
pub fn fmt_kt(n: f64) -> String {
    if n >= 1e6 {
        format!("{}M", (n / 1e6 * 10.0).round() / 10.0)
    } else if n >= 100_000.0 {
        format!("{}k", (n / 1000.0).round())
    } else if n >= 1000.0 {
        format!("{}k", (n / 1000.0 * 10.0).round() / 10.0)
    } else {
        format!("{n}")
    }
}

/// app.js `kn` (the requests table's short counts).
pub fn fmt_kn(n: f64) -> String {
    if n >= 1e6 {
        format!("{}M", (n / 1e6 * 10.0).round() / 10.0)
    } else if n >= 1e5 {
        format!("{}k", (n / 1000.0).round())
    } else if n >= 1000.0 {
        format!("{}k", (n / 1000.0 * 10.0).round() / 10.0)
    } else {
        format!("{}", n.round())
    }
}

/// app.js `big`.
pub fn fmt_big(n: f64) -> String {
    if n >= 1e6 {
        format!("{}M", (n / 1e6 * 10.0).round() / 10.0)
    } else {
        fmt_kn(n)
    }
}

/// app.js `dur`.
pub fn fmt_dur(ms: f64) -> String {
    if !(ms.is_finite()) || ms <= 0.0 {
        "-".into()
    } else if ms < 60_000.0 {
        format!("{} s", (ms / 1000.0).round())
    } else if ms < 3_600_000.0 {
        format!("{} min", (ms / 60_000.0).round())
    } else {
        format!("{:.1} h", ms / 3_600_000.0)
    }
}

pub fn short_gpu(s: &str) -> String {
    let s = s.trim();
    for p in ["NVIDIA ", "GeForce "] {
        if let Some(rest) = s.strip_prefix(p) {
            return rest.to_string();
        }
    }
    s.to_string()
}

pub fn short_cpu(s: &str) -> String {
    let mut s = s.replace("(R)", "").replace("(TM)", "");
    // "… CPU @ 3.40GHz" → cut at " CPU @"
    if let Some(i) = s.find(" CPU @") {
        s.truncate(i);
    }
    // trailing "-Core Processor" (with its core count) or " Processor"
    if let Some(i) = s.rfind("-Core Processor") {
        s.truncate(i);
    } else if let Some(i) = s.rfind(" Processor") {
        s.truncate(i);
    }
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

impl Tempest {
    fn ui_file() -> PathBuf {
        dirs::data_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("tempest")
            .join("ui.json")
    }

    fn persist(&self) {
        let cfg = self.api_cfg.lock().unwrap();
        let body = serde_json::json!({
            "tab": format!("{:?}", self.tab),
            "base_url": cfg.base_url,
            "api_key": cfg.api_key,
        });
        if let Some(dir) = self.ui_file.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let _ = std::fs::write(&self.ui_file, body.to_string());
    }

    fn spawn_streams(&self) -> Task<Message> {
        use iced::futures::StreamExt;
        self.stream_gen.fetch_add(1, Ordering::SeqCst);
        let gen = self.stream_gen.clone();
        let cfg = self.api_cfg.clone();
        let cursor = self.log_cursor.clone();
        Task::batch([
            Task::stream(api::state_stream(cfg.clone(), gen.clone()).map(Message::ApiEvent)),
            Task::stream(api::logs_stream(cfg, gen, cursor).map(Message::ApiEvent)),
        ])
    }

    // ---- M2 helpers: toast, bench rig, share cards ----

    fn toast_msg(&mut self, s: String) -> Task<Message> {
        self.toast = Some(s);
        Task::perform(
            async {
                tokio::time::sleep(std::time::Duration::from_millis(3000)).await;
            },
            |_| Message::DismissToast,
        )
    }

    /// bench.js `getRig`: the loaded model, the GPUs, busy while the server
    /// generates or a model loads.
    fn rig(&self) -> bench::Rig {
        let (model, gpu, cpu, busy) = match &self.web {
            None => (String::new(), String::new(), String::new(), false),
            Some(w) => {
                let model = w.engine.model.clone();
                let gpu = w
                    .hardware_static
                    .gpus
                    .iter()
                    .map(|g| crate::short_gpu(&g.name))
                    .collect::<Vec<_>>()
                    .join(", ");
                let cpu = crate::short_cpu(&w.hardware_static.cpu_name);
                let busy = w.live.state == "generating"
                    || w.live.queued.unwrap_or(0) > 0
                    || w
                        .models
                        .iter()
                        .any(|m| m.status.value == "loading" || m.status.value == "starting");
                (model, gpu, cpu, busy)
            }
        };
        let build = match &self.web {
            Some(w) => {
                let v = w.engine.version.as_deref().filter(|v| !v.is_empty());
                let c = w
                    .engine
                    .commit
                    .as_deref()
                    .filter(|c| *c != "unknown" && !c.is_empty());
                match (v, c) {
                    (Some(v), Some(c)) => format!("v{v} · {c}"),
                    (Some(v), None) => format!("v{v}"),
                    (None, Some(c)) => c.to_string(),
                    (None, None) => String::new(),
                }
            }
            None => String::new(),
        };
        bench::Rig {
            ready: !model.is_empty(),
            model,
            gpu,
            cpu,
            build,
            busy,
        }
    }

    fn share_from_web(&self) -> share::ShareData {
        let date = chrono::Local::now().format("%d %b %Y").to_string();
        match &self.web {
            Some(w) => {
                let gpu = w
                    .hardware_static
                    .gpus
                    .iter()
                    .map(|g| crate::short_gpu(&g.name))
                    .collect::<Vec<_>>()
                    .join(", ");
                let vram = {
                    let used: f64 = w.hardware.gpus.iter().filter_map(|g| g.mem_used).sum::<f64>() / 1024.0;
                    let total: f64 = w.hardware.gpus.iter().filter_map(|g| g.mem_total).sum::<f64>() / 1024.0;
                    if total > 0.0 { Some((used, total)) } else { None }
                };
                share::ShareData {
                    model: w.engine.model.clone(),
                    dec: w.best.decode.as_ref().map(|b| b.tok_s),
                    pre: w.best.prefill.as_ref().map(|b| b.tok_s),
                    gpu,
                    vram,
                    ctx: w.engine.max_context,
                    bench: None,
                    date,
                }
            }
            None => share::ShareData {
                model: String::new(),
                dec: None,
                pre: None,
                gpu: String::new(),
                vram: None,
                ctx: None,
                bench: None,
                date,
            },
        }
    }

    fn share_from_bench(&self, r: &serde_json::Value) -> share::ShareData {
        let mut d = self.share_from_web();
        if let Some(m) = r["model"].as_str() {
            d.model = m.to_string();
        }
        if let Some(g) = r["gpu"].as_str() {
            d.gpu = g.to_string();
        }
        let mut rows = Vec::new();
        if let Some(map) = r["rows"].as_object() {
            for (i, id) in bench::ORDER.iter().enumerate() {
                if let Some(v) = map.get(*id).and_then(|v| v["tps"].as_f64()) {
                    rows.push((bench::LABELS[i].to_string(), v));
                }
            }
        }
        d.bench = if rows.is_empty() { None } else { Some(rows) };
        d.dec = None;
        d.pre = None;
        d
    }

    // ---- M2: chat ----

    fn update_chat(&mut self, m: chat::MsgKind) -> Task<Message> {
        match m {
            chat::MsgKind::InputChanged(s) => {
                self.chat.input = s;
                Task::none()
            }
            chat::MsgKind::TempChanged(s) => {
                self.chat.temp = s;
                Task::none()
            }
            chat::MsgKind::EffortChanged(s) => {
                self.chat.effort = s;
                Task::none()
            }
            chat::MsgKind::SysChanged(s) => {
                self.chat.sys = s;
                Task::none()
            }
            chat::MsgKind::Send => {
                let text = self.chat.input.trim().to_string();
                if text.is_empty() || self.chat.streaming {
                    return Task::none();
                }
                let model = self
                    .web
                    .as_ref()
                    .map(|w| w.engine.model.clone())
                    .unwrap_or_default();
                if model.is_empty() {
                    return self.toast_msg("No model loaded. Pick one from the model menu.".into());
                }
                self.chat.msgs.push(chat::Msg {
                    role: chat::Role::User,
                    content: text,
                    ..Default::default()
                });
                let cfg = self.api_cfg.clone();
                chat::send_task(&mut self.chat, cfg, &model)
            }
            chat::MsgKind::Stop => {
                chat::stop(&mut self.chat);
                Task::none()
            }
            chat::MsgKind::Clear => {
                chat::stop(&mut self.chat);
                self.chat.msgs.clear();
                Task::none()
            }
            chat::MsgKind::ToggleThink => {
                self.chat.think = !self.chat.think;
                Task::none()
            }
            chat::MsgKind::ToggleThinkBlock(i) => {
                if let Some(m) = self.chat.msgs.get_mut(i) {
                    m.think_open = !m.think_open;
                }
                Task::none()
            }
            chat::MsgKind::ToggleTool(i, j) => {
                if let Some(m) = self.chat.msgs.get_mut(i) {
                    if let Some(tc) = m.tool_calls.get_mut(j) {
                        tc.open = !tc.open;
                    }
                }
                Task::none()
            }
            chat::MsgKind::Event(ev) => {
                match ev {
                    chat::Event::Delta { content, reasoning } => {
                        if let Some(m) = self.chat.msgs.last_mut() {
                            m.content.push_str(&content);
                            m.reasoning.push_str(&reasoning);
                        }
                    }
                    chat::Event::ToolDelta { index, id, name, args } => {
                        if let Some(m) = self.chat.msgs.last_mut() {
                            while m.tool_calls.len() <= index {
                                m.tool_calls.push(chat::ToolCall {
                                    id: String::new(),
                                    name: String::new(),
                                    arguments: String::new(),
                                    open: false,
                                });
                            }
                            let tc = &mut m.tool_calls[index];
                            if !id.is_empty() && tc.id.is_empty() {
                                tc.id = id;
                            }
                            if !name.is_empty() && tc.name.is_empty() {
                                tc.name = name;
                            }
                            tc.arguments.push_str(&args);
                        }
                    }
                    chat::Event::Done(stats) => {
                        self.chat.streaming = false;
                        if let Some(m) = self.chat.msgs.last_mut() {
                            m.stats = Some(stats);
                        }
                    }
                    chat::Event::Err(e) => {
                        self.chat.streaming = false;
                        if e == "locked" {
                            self.key_refused = self.api_cfg.lock().unwrap().api_key.is_some();
                            self.locked = true;
                        } else if let Some(m) = self.chat.msgs.last_mut() {
                            m.error = Some(if e.is_empty() {
                                "Request failed".into()
                            } else {
                                format!("Request failed: {e}")
                            });
                        }
                    }
                    chat::Event::Stopped => {
                        self.chat.streaming = false;
                        if let Some(m) = self.chat.msgs.last_mut() {
                            if m.content.is_empty() && m.reasoning.is_empty() {
                                m.stopped = true;
                            }
                        }
                    }
                }
                Task::none()
            }
        }
    }

    // ---- M2: bench ----

    fn update_bench(&mut self, m: bench::MsgKind) -> Task<Message> {
        match m {
            bench::MsgKind::Run => {
                let rig = self.rig();
                if !rig.ready || rig.busy {
                    self.bench.msg = Some(if !rig.ready {
                        "No model is loaded. Pick one from the model menu.".into()
                    } else {
                        "Wait for the server to be idle".into()
                    });
                    return Task::none();
                }
                let cfg = self.api_cfg.clone();
                bench::run_task(&mut self.bench, cfg, rig)
            }
            bench::MsgKind::Cancel => {
                self.bench.stop_gen.fetch_add(1, Ordering::SeqCst);
                self.bench.active = false;
                self.bench.rows = vec![bench::RowState::Pending; 4];
                self.bench.msg = Some("Cancelled".into());
                Task::none()
            }
            bench::MsgKind::Event(ev) => {
                match ev {
                    bench::Event::RowStarted(i) => {
                        self.bench.rows[i] = bench::RowState::Running;
                    }
                    bench::Event::RowDone(i, r) => {
                        self.bench.rows[i] = bench::RowState::Done(r);
                    }
                    bench::Event::AllDone(result) => {
                        self.bench.active = false;
                        self.share = Some(self.share_from_bench(&result));
                    }
                    bench::Event::Failed(e) => {
                        self.bench.active = false;
                        self.bench.rows = vec![bench::RowState::Pending; 4];
                        self.bench.msg = Some(if e == "locked" {
                            "This server needs an API key".into()
                        } else {
                            format!("Failed: {e}")
                        });
                    }
                    bench::Event::Cancelled => {
                        self.bench.active = false;
                        self.bench.rows = vec![bench::RowState::Pending; 4];
                        self.bench.msg = Some("Cancelled".into());
                    }
                }
                Task::none()
            }
        }
    }

    // ---- M2: requests view ----

    fn update_mon(&mut self, m: requests_view::MsgKind) -> Task<Message> {
        match m {
            requests_view::MsgKind::Search(s) => {
                self.mon.search = s;
                Task::none()
            }
            requests_view::MsgKind::SetFilter(f) => {
                self.mon.filter = f;
                Task::none()
            }
            requests_view::MsgKind::SetView(v) => {
                self.mon.view = v;
                Task::none()
            }
            requests_view::MsgKind::Select(id) => {
                self.mon.selected = Some(id.clone());
                self.mon.detail = None;
                let cfg = self.api_cfg.clone();
                requests_view::detail_task(cfg, id)
            }
            requests_view::MsgKind::ToggleFold(key) => {
                self.mon.unfolded.insert(key);
                Task::none()
            }
            requests_view::MsgKind::Clear => {
                let cfg = self.api_cfg.clone();
                requests_view::clear_task(cfg)
            }
            requests_view::MsgKind::Cleared => {
                self.mon.records.clear();
                self.mon.selected = None;
                self.mon.detail = None;
                self.mon.unfolded.clear();
                let cfg = self.api_cfg.clone();
                requests_view::start_task(&mut self.mon, cfg)
            }
            requests_view::MsgKind::Detail(res) => {
                match res {
                    Ok(v) => self.mon.detail = Some(v),
                    Err(_) => {
                        self.mon.detail = None;
                        self.mon.selected = None;
                    }
                }
                Task::none()
            }
            requests_view::MsgKind::Event(ev) => {
                match ev {
                    requests_view::Event::List(v) => {
                        self.mon.foot_err = None;
                        if let Some(recs) = v["requests"].as_array() {
                            self.mon.records = recs.clone();
                        }
                        self.mon.capacity = v["capacity"].as_u64().unwrap_or(0);
                        self.mon.in_flight = v["in_flight"].as_u64().unwrap_or(0);
                        if let Some(sel) = &self.mon.selected {
                            if !self.mon.records.iter().any(|r| r["id"].as_str() == Some(sel.as_str())) {
                                self.mon.selected = None;
                                self.mon.detail = None;
                            }
                        }
                        if !self.mon.picked && !self.mon.records.is_empty() {
                            self.mon.picked = true;
                            if self.mon.selected.is_none() {
                                self.mon.selected =
                                    self.mon.records[0]["id"].as_str().map(|s| s.to_string());
                            }
                        }
                        // the web re-pulls the selected request while it is live
                        let want_detail = self.mon.selected.is_some()
                            && (self.mon.detail.is_none()
                                || {
                                    let s = self.mon.detail.as_ref().and_then(|d| d["state"].as_str()).unwrap_or("");
                                    s == "queued" || s == "generating"
                                });
                        if want_detail {
                            let id = self.mon.selected.clone().unwrap_or_default();
                            let cfg = self.api_cfg.clone();
                            return requests_view::detail_task(cfg, id);
                        }
                    }
                    requests_view::Event::Err(e) => {
                        self.mon.foot_err = Some(if e == "locked" {
                            "This server needs an API key".into()
                        } else {
                            e
                        });
                    }
                }
                Task::none()
            }
        }
    }

    fn new() -> (Self, Task<Message>) {
        let backends = backends::load_or_init_backends();
        let backend = backends[0].clone();
        let installed = models_catalog::scan_installed_models(&models_catalog::default_model_dirs());
        let selected_model = installed.first().cloned();
        let recommended = models_catalog::recommended_catalog();
        let api_entries = usage_log::load_entries(100);
        let engine_running = check_engine_running();
        let log_lines = read_engine_log_lines();

        // persisted UI state: tab, server URL, API key
        let ui_file = Self::ui_file();
        let mut cfg = ApiConfig::default();
        let mut tab = panels::PaneTab::Req;
        if let Ok(raw) = std::fs::read_to_string(&ui_file) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                if let Some(url) = v["base_url"].as_str() {
                    cfg.base_url = url.to_string();
                }
                if let Some(key) = v["api_key"].as_str().filter(|k| !k.is_empty()) {
                    cfg.api_key = Some(key.to_string());
                }
                if let Some(t) = v["tab"].as_str() {
                    tab = match t {
                        "Stats" => panels::PaneTab::Stats,
                        "Slots" => panels::PaneTab::Slots,
                        "Hw" => panels::PaneTab::Hw,
                        "Logs" => panels::PaneTab::Logs,
                        _ => panels::PaneTab::Req,
                    };
                }
            }
        }

        let state = Self {
            page: Page::Console,
            launcher_tab: LauncherTab::Launch,
            web: None,
            logs: panels::LogPane::default(),
            tab,
            menu: None,
            chat: chat::State::default(),
            bench: bench::State::default(),
            mon: requests_view::State::default(),
            paseo: paseo::PaseoState::default(),
            share: None,
            toast: None,
            url_input: cfg.base_url.clone(),
            key_input: String::new(),
            locked: false,
            key_refused: false,
            api_cfg: Arc::new(Mutex::new(cfg)),
            stream_gen: Arc::new(AtomicU32::new(0)),
            log_cursor: Arc::new(Mutex::new(api::LogCursor::default())),
            ui_file,
            backends,
            backend,
            installed,
            selected_model,
            recommended,
            ctx: "256K".into(),
            kv: "nvfp4".into(),
            budget: "10".into(),
            vision: "dynamic".into(),
            effort: "xhigh".into(),
            sync_opencode: true,
            sync_pi: true,
            sync_status: "Ready to sync pi & OpenCode.".into(),
            engine_status: if engine_running { "online".into() } else { "offline".into() },
            engine_running,
            log_lines,
            snapshot: None,
            selected_pids: HashSet::new(),
            apps_status: "Scanning GPU memory holders…".into(),
            admin_cmd: None,
            chat_input: String::new(),
            chat_messages: Vec::new(),
            chat_busy: false,
            api_entries,
        };

        let cfg0 = state.api_cfg.lock().unwrap().clone();
        let tasks = vec![
            Task::perform(
                async move { vram_apps::query_vram_snapshot(&HashSet::new()) },
                Message::AppsLoaded,
            ),
            // prime the log pane with one GET /api/logs before the stream takes over
            Task::perform(
                async move {
                    let client = reqwest::Client::new();
                    api::fetch_logs(&client, &cfg0, None).await.ok()
                },
                Message::LogsPrimed,
            ),
            state.spawn_streams(),
        ];
        (state, Task::batch(tasks))
    }
}

fn parse_ctx_tokens(label: &str) -> u64 {
    match label {
        "128K" => 131_072,
        "256K" => 262_144,
        "384K" => 393_216,
        "512K" => 524_288,
        _ => 262_144,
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
        return vec!["No engine.log found yet.".into()];
    };
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return vec![format!("Unable to read {}", path.display())];
    };
    let lines: Vec<String> = raw.lines().map(|l| l.to_string()).collect();
    let start = lines.len().saturating_sub(80);
    lines[start..].to_vec()
}

fn check_engine_running() -> bool {
    Command::new("powershell")
        .args([
            "-NoProfile",
            "-Command",
            "if (Get-Process basalt,strata,strata-glimmer,llama-server -ErrorAction SilentlyContinue) { 'UP' } else { 'DOWN' }",
        ])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim() == "UP")
        .unwrap_or(false)
}

fn log_line_color(line: &str) -> Color {
    let l = line.to_ascii_lowercase();
    if l.contains("error:") || l.contains("failed") || l.contains("fatal") {
        theme::GARNET
    } else if l.contains("warning") || l.contains("warn") || l.contains("spill") || l.contains("overflow") {
        theme::SULFUR
    } else if l.contains("s1 done") || l.contains("tok/s") {
        theme::EMBER
    } else if l.contains("ready") || l.contains("loaded") || l.contains("kv pool") {
        theme::OLIVINE
    } else {
        theme::FG_2
    }
}

fn hrule() -> Element<'static, Message> {
    container(Space::with_height(1))
        .width(Length::Fill)
        .style(theme::hrule_style)
        .into()
}

// ---- shared console figures (app.js / topbar.js) ----

const MIN_READ: f64 = 512.0;

fn read_of(r: &api::RequestRow) -> f64 {
    let prompt = r.prompt_tokens.unwrap_or(0) as f64;
    prompt - (r.reused.unwrap_or(0) as f64).min(prompt)
}

/// A request that read at least MIN_READ new tokens has a read rate worth showing.
pub fn real_read(r: &api::RequestRow) -> bool {
    r.prompt_ms.unwrap_or(0.0) > 0.0 && read_of(r) >= MIN_READ
}

pub fn read_rate(r: &api::RequestRow) -> Option<f64> {
    if real_read(r) {
        Some(read_of(r) / (r.prompt_ms.unwrap_or(1.0) / 1000.0))
    } else {
        None
    }
}

pub struct ReadBest {
    pub tok_s: f64,
}

/// topbar.js `bestRead`: the server's best prefill; without one, the fastest
/// real read among the listed requests.
pub fn best_read(web: Option<&api::StateSnapshot>) -> Option<ReadBest> {
    let web = web?;
    if let Some(b) = &web.best.prefill {
        return Some(ReadBest { tok_s: b.tok_s });
    }
    let top = web
        .requests
        .iter()
        .filter(|r| real_read(r))
        .filter_map(read_rate)
        .fold(f64::NEG_INFINITY, f64::max);
    if top.is_finite() && top > 0.0 {
        Some(ReadBest { tok_s: top })
    } else {
        None
    }
}

/// app.js `heatTop`.
pub fn heat_top(best: f64, v: f64) -> f64 {
    400.0_f64.max((best.max(v) * 1.1 / 100.0).ceil() * 100.0)
}

/// app.js `uptime`.
pub fn uptime(web: &api::StateSnapshot) -> String {
    match web.totals.since {
        Some(s) => fmt_dur((now_s() - s as f64) * 1000.0),
        None => "-".into(),
    }
}

/// app.js `shortLog`: the engine's long conversation-cache lines, shortened.
pub fn short_log(msg: &str) -> String {
    let k = |n: f64| -> String {
        if n >= 1e6 {
            format!("{}M", (n / 1e6 * 10.0).round() / 10.0)
        } else if n >= 1000.0 {
            format!("{}k", (n / 1000.0).round())
        } else {
            format!("{n}")
        }
    };
    let bytes = |b: f64| format!("{:.1} GiB", b / 1024.0_f64.powi(3));
    if let Some(rest) = msg.strip_prefix("conversation cache: parked ") {
        // parked 1234 tokens in 5.6 ms; parked=1234 bytes=5678
        let mut parts = rest.split(';');
        let head = parts.next().unwrap_or("");
        if let Some(tokens) = head.split(' ').next() {
            if let Some((_key, val)) = parts.next().and_then(|p| p.split_once('=')) {
                if let Ok(b) = val.parse::<f64>() {
                    return format!("cached {} · {}", k(tokens.parse().unwrap_or(0.0)), bytes(b));
                }
            }
        }
    }
    msg.to_string()
}
impl Tempest {
    fn update(&mut self, msg: Message) -> Task<Message> {
        match msg {
            // ---- the console shell (M1) ----
            Message::SwitchPage(p) => {
                self.page = p;
                self.menu = None;
                if p == Page::Requests {
                    let cfg = self.api_cfg.clone();
                    return requests_view::start_task(&mut self.mon, cfg);
                }
                requests_view::stop(&mut self.mon);
                Task::none()
            }
            Message::KeyPress(ch) => {
                if self.locked || self.menu.is_some() || self.page != Page::Console {
                    return Task::none();
                }
                if let Some(t) = panels::PaneTab::from_key(ch) {
                    self.tab = t;
                    self.persist();
                    return self.logs.scroll_task();
                }
                if ch == 'l' {
                    self.tab = panels::PaneTab::Logs;
                    self.persist();
                    return self.logs.scroll_task();
                }
                Task::none()
            }
            Message::ApiEvent(ev) => match ev {
                api::ApiEvent::State(snap) => {
                    self.web = Some(snap);
                    Task::none()
                }
                api::ApiEvent::Logs(batch) => {
                    let scroll = self.logs.append(&batch);
                    if scroll {
                        self.logs.scroll_task()
                    } else {
                        Task::none()
                    }
                }
                api::ApiEvent::Status(st) => {
                    self.logs.status = st;
                    if st == api::StreamStatus::Locked {
                        let had_key = self.api_cfg.lock().unwrap().api_key.is_some();
                        self.key_refused = had_key;
                        self.locked = true;
                    }
                    Task::none()
                }
            },
            Message::LogsPrimed(batch) => {
                if let Some(batch) = batch {
                    let scroll = self.logs.append(&batch);
                    if scroll {
                        return self.logs.scroll_task();
                    }
                }
                Task::none()
            }
            Message::ReloadState => self.spawn_streams(),
            Message::UrlInputChanged(s) => {
                self.url_input = s;
                Task::none()
            }
            Message::ApplyUrl => {
                let url = self.url_input.trim().to_string();
                if !url.is_empty() {
                    let url = if url.contains("://") {
                        url
                    } else {
                        format!("http://{url}")
                    };
                    self.api_cfg.lock().unwrap().base_url = url.clone();
                    self.url_input = url;
                    self.persist();
                }
                self.menu = None;
                self.spawn_streams()
            }
            Message::KeyInputChanged(s) => {
                self.key_input = s;
                Task::none()
            }
            Message::SubmitKey => {
                let key = self.key_input.trim().to_string();
                if key.is_empty() {
                    return Task::none();
                }
                self.api_cfg.lock().unwrap().api_key = Some(key);
                self.persist();
                self.locked = false;
                self.key_refused = false;
                self.key_input.clear();
                self.spawn_streams()
            }
            Message::PickModel(id) => {
                self.menu = None;
                let cfg = self.api_cfg.lock().unwrap().clone();
                let id2 = id.clone();
                Task::perform(
                    async move {
                        let client = reqwest::Client::new();
                        api::load_model(&client, &cfg, &id).await
                    },
                    move |res| match res {
                        Err(e) if e == "locked" => {
                            Message::ApiEvent(api::ApiEvent::Status(api::StreamStatus::Locked))
                        }
                        Err(e) => Message::Placeholder(format!("Load failed: {e}")),
                        Ok(()) => Message::Placeholder(format!("Loading {id2}…")),
                    },
                )
            }
            Message::SleepModel | Message::WakeModel => {
                self.menu = None;
                let cfg = self.api_cfg.lock().unwrap().clone();
                let sleep = matches!(msg, Message::SleepModel);
                Task::perform(
                    async move {
                        let client = reqwest::Client::new();
                        if sleep {
                            api::sleep_server(&client, &cfg).await
                        } else {
                            api::wake_server(&client, &cfg).await
                        }
                    },
                    |res| match res {
                        Err(e) if e == "locked" => {
                            Message::ApiEvent(api::ApiEvent::Status(api::StreamStatus::Locked))
                        }
                        Err(e) => Message::Placeholder(e),
                        Ok(()) => Message::Placeholder("ok".into()),
                    },
                )
            }
            Message::ToggleMenu(k) => {
                self.menu = if self.menu == Some(k) { None } else { Some(k) };
                Task::none()
            }
            Message::Placeholder(s) => {
                self.menu = None;
                if s.is_empty() {
                    return Task::none();
                }
                self.toast_msg(s)
            }

            // ---- M2: chat / bench / monitor / share ----
            Message::Chat(m) => self.update_chat(m),
            Message::Bench(m) => self.update_bench(m),
            Message::Requests(m) => self.update_mon(m),
            Message::Paseo(m) => paseo::update(&mut self.paseo, m),
            Message::OpenShare => {
                self.menu = None;
                self.share = Some(self.share_from_web());
                Task::none()
            }
            Message::CloseShare => {
                self.share = None;
                Task::none()
            }
            Message::CopyShareSummary => {
                let text = self.share.as_ref().map(share::summary).unwrap_or_default();
                if text.is_empty() {
                    return Task::none();
                }
                self.toast = Some("Copied".into());
                clipboard::write(text)
            }
            Message::UnloadModel => {
                self.menu = None;
                let model = self
                    .web
                    .as_ref()
                    .map(|w| w.engine.model.clone())
                    .unwrap_or_default();
                if model.is_empty() {
                    return self.toast_msg("No model loaded".into());
                }
                let cfg = self.api_cfg.clone();
                let model_msg = model.clone();
                Task::perform(
                    async move {
                        let client = reqwest::Client::new();
                        let c = cfg.lock().unwrap().clone();
                        api::unload_model(&client, &c, &model).await
                    },
                    move |res| match res {
                        Err(e) if e == "locked" => {
                            Message::ApiEvent(api::ApiEvent::Status(api::StreamStatus::Locked))
                        }
                        Err(e) => Message::Placeholder(format!("Unload failed: {e}")),
                        Ok(()) => Message::Placeholder(format!("Unloading {model_msg}…")),
                    },
                )
            }
            Message::Escape => {
                if self.share.is_some() {
                    self.share = None;
                }
                Task::none()
            }
            Message::DismissToast => {
                self.toast = None;
                Task::none()
            }
            Message::SetTab(t) => {
                self.tab = t;
                self.persist();
                self.logs.scroll_task()
            }
            Message::SetLogFilter(warn_only) => {
                self.logs.warn_only = warn_only;
                Task::none()
            }

            // ---- the launcher (kept) ----
            Message::SwitchLauncherTab(t) => {
                self.launcher_tab = t;
                if t == LauncherTab::Apps {
                    let keep = self.selected_pids.clone();
                    return Task::perform(
                        async move { vram_apps::query_vram_snapshot(&keep) },
                        Message::AppsLoaded,
                    );
                } else if t == LauncherTab::ApiLog {
                    self.api_entries = usage_log::load_entries(100);
                } else if matches!(t, LauncherTab::Logs | LauncherTab::Launch) {
                    self.log_lines = read_engine_log_lines();
                }
                Task::none()
            }
            Message::SelectBackend(b) => { self.backend = b; Task::none() }
            Message::SelectModel(m) => { self.selected_model = Some(m); Task::none() }
            Message::UseModel(idx) => {
                if let Some(m) = self.installed.get(idx).cloned() {
                    self.selected_model = Some(m);
                    self.page = Page::Launcher;
                    self.launcher_tab = LauncherTab::Launch;
                }
                Task::none()
            }
            Message::SelectCtx(v) => { self.ctx = v; Task::none() }
            Message::SelectKv(v) => { self.kv = v; Task::none() }
            Message::SelectBudget(v) => { self.budget = v; Task::none() }
            Message::SelectVision(v) => { self.vision = v; Task::none() }
            Message::SelectEffort(v) => { self.effort = v; Task::none() }
            Message::ToggleSyncOpencode(v) => { self.sync_opencode = v; Task::none() }
            Message::ToggleSyncPi(v) => { self.sync_pi = v; Task::none() }
            Message::RunConfigSync => {
                let model_id = self
                    .selected_model
                    .as_ref()
                    .map(|m| m.id.as_str())
                    .unwrap_or("qwen4-35b-a3b");
                let ctx_len = parse_ctx_tokens(&self.ctx);
                let url = "http://127.0.0.1:11434/v1";
                let mut notes = Vec::new();
                if self.sync_opencode {
                    let r = config_sync::sync_opencode(model_id, ctx_len, url);
                    notes.push(format!("{} ({}): {}", r.target, r.path, if r.ok { r.summary } else { format!("ERR {}", r.summary) }));
                }
                if self.sync_pi {
                    let r = config_sync::sync_pi(model_id, ctx_len, url);
                    notes.push(format!("{} ({}): {}", r.target, r.path, if r.ok { r.summary } else { format!("ERR {}", r.summary) }));
                }
                self.sync_status = if notes.is_empty() {
                    "Select OpenCode or pi to sync.".into()
                } else {
                    notes.join(" | ")
                };
                Task::none()
            }
            Message::StartEngine => {
                let is_glimmer = self
                    .selected_model
                    .as_ref()
                    .map(|m| m.id.contains("glimmer"))
                    .unwrap_or(false);
                let script = if is_glimmer {
                    r"C:\Users\joash\Documents\llm\scripts\start-glimmer.ps1"
                } else {
                    r"C:\Users\joash\Documents\llm\scripts\start-qwen.ps1"
                };
                let ctx_tok = parse_ctx_tokens(&self.ctx);
                let mut args = vec![
                    "-NoProfile".into(),
                    "-ExecutionPolicy".into(),
                    "Bypass".into(),
                    "-File".into(),
                    script.into(),
                    "-Background".into(),
                    "-Restart".into(),
                    "-Ctx".into(),
                    ctx_tok.to_string(),
                    "-Kv".into(),
                    self.kv.clone(),
                ];
                if !is_glimmer {
                    args.push("-Budget".into());
                    args.push(self.budget.clone());
                    if self.vision == "cpu" {
                        args.push("-CpuVision".into());
                    }
                }
                let _ = Command::new("powershell").args(&args).spawn();
                self.engine_status = "loading".into();
                self.engine_running = true;
                self.log_lines = read_engine_log_lines();
                Task::none()
            }
            Message::StopEngine => {
                let _ = Command::new("powershell")
                    .args([
                        "-NoProfile",
                        "-Command",
                        "Get-Process basalt,strata,strata-glimmer,llama-server -ErrorAction SilentlyContinue | Stop-Process -Force",
                    ])
                    .status();
                self.engine_status = "offline".into();
                self.engine_running = false;
                self.log_lines = read_engine_log_lines();
                Task::none()
            }
            Message::RefreshLog => {
                self.engine_running = check_engine_running();
                self.engine_status = if self.engine_running { "online".into() } else { "offline".into() };
                self.log_lines = read_engine_log_lines();
                Task::none()
            }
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
                    self.apps_status = "Check one or more normal apps to close, or click Copy Admin Cmd on dwm/AMDRSServ/explorer.".into();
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
                let mut msg = Vec::new();
                if !res.closed.is_empty() {
                    msg.push(format!("Closed: {}", res.closed.join(", ")));
                }
                if !res.failed_elevated.is_empty() {
                    let names: Vec<String> = res.failed_elevated.iter().map(|(p, n)| format!("{n} ({p})")).collect();
                    msg.push(format!("Needs Admin: {}", names.join(", ")));
                }
                self.apps_status = msg.join(" · ");
                self.selected_pids.clear();
                let keep = self.selected_pids.clone();
                Task::perform(
                    async move { vram_apps::query_vram_snapshot(&keep) },
                    Message::AppsLoaded,
                )
            }
            Message::CopyCommand(cmd, label) => {
                self.admin_cmd = Some(cmd.clone());
                self.apps_status = format!("Copied Admin PowerShell command for {label}. Paste into Admin PowerShell to run.");
                clipboard::write(cmd)
            }
            Message::ChatInputChanged(s) => { self.chat_input = s; Task::none() }
            Message::ClearChat => { self.chat_messages.clear(); Task::none() }
            Message::SendChat => {
                let prompt = self.chat_input.trim().to_string();
                if prompt.is_empty() || self.chat_busy {
                    return Task::none();
                }
                let model = self
                    .selected_model
                    .as_ref()
                    .map(|m| m.id.clone())
                    .unwrap_or_else(|| "qwen4-35b-a3b".into());
                let effort = self.effort.clone();
                self.chat_input.clear();
                self.chat_busy = true;
                self.chat_messages.push(ChatMsg {
                    role: "user".into(),
                    content: prompt,
                    meta: String::new(),
                });
                let payload_msgs: Vec<serde_json::Value> = self
                    .chat_messages
                    .iter()
                    .filter(|m| m.role == "user" || m.role == "assistant")
                    .map(|m| serde_json::json!({ "role": m.role, "content": m.content }))
                    .collect();

                Task::perform(
                    async move {
                        let client = reqwest::Client::new();
                        let t0 = Instant::now();
                        let body = serde_json::json!({
                            "model": model,
                            "messages": payload_msgs,
                            "max_tokens": 1024,
                            "chat_template_kwargs": { "reasoning_effort": effort }
                        });
                        let resp = client
                            .post("http://127.0.0.1:11434/v1/chat/completions")
                            .bearer_auth("local")
                            .json(&body)
                            .send()
                            .await
                            .map_err(|e| format!("Request failed: {e}"))?;
                        let status = resp.status().as_u16();
                        let v: serde_json::Value = resp
                            .json()
                            .await
                            .map_err(|e| format!("Invalid JSON response (HTTP {status}): {e}"))?;
                        let wall_s = t0.elapsed().as_secs_f64();
                        if status >= 400 {
                            return Err(format!("HTTP {status}: {}", v["error"]["message"].as_str().unwrap_or("server error")));
                        }
                        let content = v["choices"][0]["message"]["content"]
                            .as_str()
                            .unwrap_or("")
                            .trim()
                            .to_string();
                        let pt = v["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
                        let ct = v["usage"]["completion_tokens"].as_u64().unwrap_or(0);
                        let pp = v["timings"]["prompt_per_second"].as_f64().unwrap_or(0.0);
                        let tg = v["timings"]["predicted_per_second"].as_f64().unwrap_or(0.0);
                        let dn = v["timings"]["draft_n"].as_f64().unwrap_or(0.0);
                        let da = v["timings"]["draft_n_accepted"].as_f64().unwrap_or(0.0);
                        let acc = if dn > 0.0 { Some(100.0 * da / dn) } else { None };
                        let entry = ApiLogEntry {
                            ts: chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string(),
                            model,
                            prompt_tokens: pt,
                            completion_tokens: ct,
                            prompt_tps: pp,
                            decode_tps: tg,
                            draft_acc_pct: acc,
                            wall_s,
                            status,
                        };
                        usage_log::append_entry(&entry);
                        Ok((content, entry))
                    },
                    Message::ChatReply,
                )
            }
            Message::ChatReply(res) => {
                self.chat_busy = false;
                match res {
                    Ok((content, entry)) => {
                        let acc_s = entry
                            .draft_acc_pct
                            .map(|a| format!(" · acc {a:.0}%"))
                            .unwrap_or_default();
                        self.chat_messages.push(ChatMsg {
                            role: "assistant".into(),
                            content,
                            meta: format!(
                                "{:.1} t/s · {:.0} pp · {} tok{} · {:.2}s",
                                entry.decode_tps, entry.prompt_tps, entry.completion_tokens, acc_s, entry.wall_s
                            ),
                        });
                        self.api_entries.insert(0, entry);
                    }
                    Err(err) => {
                        self.chat_messages.push(ChatMsg {
                            role: "error".into(),
                            content: err,
                            meta: String::new(),
                        });
                    }
                }
                Task::none()
            }
            Message::RefreshApiLog => {
                self.api_entries = usage_log::load_entries(100);
                Task::none()
            }
        }
    }

    fn view(&self) -> Element<'_, Message> {
        let top = topbar::view(self.page, self.menu, &self.web, &self.url_input, self.locked);
        let body: Element<'_, Message> = if self.locked {
            let base = self.api_cfg.lock().unwrap().base_url.clone();
            lock::view(&self.key_input, self.key_refused, &base)
        } else {
            match self.page {
                Page::Console => self.view_console(),
                Page::Requests => requests_view::view(&self.mon),
                Page::Chat => {
                    let model: &str = self
                        .web
                        .as_ref()
                        .map(|w| w.engine.model.as_str())
                        .unwrap_or("");
                    chat::view(&self.chat, model)
                }
                Page::Bench => {
                    let rig = self.rig();
                    bench::view(&self.bench, rig.model, rig.gpu, rig.ready, rig.busy)
                }
                Page::Harness => paseo::view(&self.paseo),
                Page::Launcher => self.view_launcher(),
            }
        };
        let mut root = column![top].spacing(0);
        if let Some(t) = &self.toast {
            root = root.push(
                container(
                    row![
                        text(t.clone()).size(12).color(theme::FG_2),
                        Space::with_width(Length::Fill),
                        button(text("✕").size(11).color(theme::FG_3))
                            .on_press(Message::DismissToast)
                            .padding([2, 6])
                            .style(theme::btn_quiet),
                    ]
                    .spacing(8)
                    .align_y(Alignment::Center),
                )
                .width(Length::Fill)
                .padding(theme::pad(6.0, theme::GUT, 6.0, theme::GUT))
                .style(|_| container::Style {
                    background: Some(theme::SURFACE_ALT.into()),
                    ..Default::default()
                }),
            );
        }
        root = root.push(
            container(body)
                .width(Length::Fill)
                .height(Length::Fill)
                .padding([0.0, theme::GUT]),
        );
        if !self.locked && matches!(self.page, Page::Console | Page::Requests) {
            root = root.push(tail::view(&self.web, &self.logs));
        }
        let base: Element<'_, Message> = container(root)
            .width(Length::Fill)
            .height(Length::Fill)
            .style(|_| container::Style {
                background: Some(theme::BG.into()),
                ..Default::default()
            })
            .into();
        match &self.share {
            Some(d) => {
                let overlay: Element<'_, Message> = container(share::view(d))
                    .width(Length::Fill)
                    .height(Length::Fill)
                    .style(|_| container::Style {
                        background: Some(Color::from_rgba(8.0 / 255.0, 11.0 / 255.0, 16.0 / 255.0, 0.88).into()),
                        ..Default::default()
                    })
                    .into();
                iced::widget::stack![base, overlay].into()
            }
            None => base,
        }
    }

    /// The web console: hero over the tabbed panel, both inside the gutters.
    fn view_console(&self) -> Element<'_, Message> {
        let panel = column![
            container(panels::tab_bar(self.tab, &self.web, &self.logs))
                .width(Length::Fill)
                .style(|_| container::Style {
                    border: iced::Border {
                        color: theme::LINE,
                        width: 0.0,
                        radius: 0.0.into(),
                    },
                    ..Default::default()
                }),
            container(panels::pane(self.tab, &self.web, &self.logs))
                .width(Length::Fill)
                .height(Length::Fill)
                .style(theme::pane_style),
        ]
        .height(theme::PANEL_H);
        column![hero::view(&self.web), panel]
            .height(Length::Fill)
            .into()
    }

    // ---- the Launcher tab: the old launcher, sub-tabbed ----

    fn view_launcher(&self) -> Element<'_, Message> {
        let mut tabs = row![].spacing(18);
        for t in LauncherTab::ALL {
            tabs = tabs.push(subtab_btn(t.label(), t, self.launcher_tab));
        }
        tabs = tabs
            .push(Space::with_width(Length::Fill))
            .push(
                button(text("Refresh").size(12))
                    .on_press(Message::RefreshLog)
                    .padding([4, 10])
                    .style(theme::btn_quiet),
            );
        let tabs = tabs.align_y(Alignment::Center);

        let content: Element<'_, Message> = match self.launcher_tab {
            LauncherTab::Launch => self.view_launch(),
            LauncherTab::Logs => self.view_engine_logs(),
            LauncherTab::Sync => self.view_sync(),
            LauncherTab::Models => self.view_models(),
            LauncherTab::Apps => self.view_apps(),
            LauncherTab::ApiLog => self.view_api_log(),
            LauncherTab::Chat => self.view_chat(),
        };
        column![tabs, hrule(), content].spacing(10).height(Length::Fill).into()
    }

    fn view_launch(&self) -> Element<'_, Message> {
        let sum = usage_log::summarize(&self.api_entries);
        let vram_fig = self
            .snapshot
            .as_ref()
            .map(|s| format!("{:.2}", s.adapter_vram_mib as f64 / 1024.0))
            .unwrap_or_else(|| "—".into());
        let ram_fig = self
            .snapshot
            .as_ref()
            .map(|s| format!("{:.1}", s.ram_used_gib))
            .unwrap_or_else(|| "—".into());

        let hero = row![
            hero_col("DECODE", if sum.avg_decode_tps > 0.0 { format!("{:.1}", sum.avg_decode_tps) } else { "—".into() }, "tok/s avg", theme::FG),
            hero_col("PREFILL", if sum.avg_prompt_tps > 0.0 { format!("{:.0}", sum.avg_prompt_tps) } else { "—".into() }, "tok/s avg", theme::FG),
            hero_col("VRAM", vram_fig, "GiB adapter", theme::GLASS),
            hero_col("RAM", ram_fig, "GiB used", theme::FG_2),
        ]
        .spacing(48);

        let model_pick = pick_list(
            self.installed.as_slice(),
            self.selected_model.as_ref(),
            Message::SelectModel,
        )
        .width(Length::Fill);
        let backend_pick = pick_list(
            self.backends.as_slice(),
            Some(&self.backend),
            Message::SelectBackend,
        )
        .width(Length::Fill);

        let pane: Element<'_, Message> = column![
            row![
                labeled("BACKEND", backend_pick),
                labeled("MODEL", model_pick),
            ]
            .spacing(16),
            row![
                labeled("CONTEXT", pick_list(CTX_OPTS, Some(self.ctx.as_str()), |v| Message::SelectCtx(v.into())).width(Length::Fill)),
                labeled("KV FORMAT", pick_list(KV_OPTS, Some(self.kv.as_str()), |v| Message::SelectKv(v.into())).width(Length::Fill)),
                labeled("RAM BUDGET", pick_list(BUDGET_OPTS, Some(self.budget.as_str()), |v| Message::SelectBudget(v.into())).width(Length::Fill)),
                labeled("VISION", pick_list(VISION_OPTS, Some(self.vision.as_str()), |v| Message::SelectVision(v.into())).width(Length::Fill)),
                labeled("REASONING", pick_list(EFFORT_OPTS, Some(self.effort.as_str()), |v| Message::SelectEffort(v.into())).width(Length::Fill)),
            ]
            .spacing(16),
            Space::with_height(4),
            row![
                button(text("Start / Restart").size(13)).on_press(Message::StartEngine).padding([8, 16]).style(theme::btn_accent),
                button(text("Stop").size(13)).on_press(Message::StopEngine).padding([8, 16]).style(theme::btn_danger),
                Space::with_width(Length::Fill),
                text(&self.backend.notes).size(12).color(theme::FG_3),
            ]
            .spacing(10)
            .align_y(Alignment::Center),
        ]
        .spacing(16)
        .into();

        column![hero, Space::with_height(16), hrule(), pane].spacing(12).into()
    }

    fn view_engine_logs(&self) -> Element<'_, Message> {
        let mut col = column![].spacing(3);
        for line in &self.log_lines {
            col = col.push(
                text(line)
                    .size(12)
                    .font(MONO)
                    .color(log_line_color(line)),
            );
        }
        container(scrollable(col).height(Length::Fill))
            .padding([12, 14])
            .width(Length::Fill)
            .height(Length::Fill)
            .style(theme::log_pane_style)
            .into()
    }

    fn view_sync(&self) -> Element<'_, Message> {
        column![
            text("Updates only the local provider context length — preserves all other keys with automatic .tempest-bak backup.").size(12).color(theme::FG_3),
            row![
                checkbox("OpenCode (~/.config/opencode/opencode.json)", self.sync_opencode).on_toggle(Message::ToggleSyncOpencode).size(16),
                checkbox("pi (~/.pi/agent/models.json)", self.sync_pi).on_toggle(Message::ToggleSyncPi).size(16),
            ]
            .spacing(24),
            row![
                button(text(format!("Sync {} to OpenCode / pi", self.ctx)).size(13)).on_press(Message::RunConfigSync).padding([8, 16]).style(theme::btn_accent),
                Space::with_width(Length::Fill),
            ],
            text(&self.sync_status).size(12).font(MONO).color(theme::FG_2),
        ]
        .spacing(14)
        .into()
    }

    fn view_models(&self) -> Element<'_, Message> {
        let mut inst = column![text("INSTALLED").size(11).color(theme::FG_3).font(MONO)].spacing(0);
        for (i, m) in self.installed.iter().enumerate() {
            inst = inst.push(hrule()).push(
                row![
                    column![
                        text(&m.display_name).size(13).color(theme::FG),
                        text(&m.file_name).size(11).color(theme::FG_3).font(MONO),
                    ]
                    .spacing(2)
                    .width(Length::Fill),
                    text(format!("{:.2} GiB", m.size_gib)).size(12).color(theme::FG_2).font(MONO).width(85),
                    text(format!(":{}", m.port)).size(12).color(theme::FG_3).font(MONO).width(65),
                    button(text("Use").size(12)).on_press(Message::UseModel(i)).padding([4, 12]).style(theme::btn_accent),
                ]
                .spacing(12)
                .padding([10, 4])
                .align_y(Alignment::Center),
            );
        }

        let mut rec = column![text("RECOMMENDED FOR OTHERS").size(11).color(theme::FG_3).font(MONO)].spacing(0);
        for r in &self.recommended {
            rec = rec.push(hrule()).push(
                column![
                    row![
                        text(&r.name).size(13).color(theme::FG),
                        Space::with_width(Length::Fill),
                        text(&r.vram_tier).size(11).color(theme::GLASS).font(MONO),
                    ],
                    text(format!("{} · {} · {} · {}", r.role, r.quant, r.size_note, r.speed_note)).size(12).color(theme::FG_2),
                    text(&r.url).size(11).color(theme::FG_3).font(MONO),
                ]
                .spacing(3)
                .padding([10, 4]),
            );
        }

        scrollable(column![inst, Space::with_height(24), rec]).into()
    }

    fn view_apps(&self) -> Element<'_, Message> {
        let combined_admin = self.snapshot.as_ref().and_then(|s| {
            let cmds: Vec<String> = s
                .processes
                .iter()
                .filter(|p| p.tier == ProcTier::AdminRestartable)
                .map(vram_apps::admin_reset_command)
                .collect();
            if cmds.is_empty() { None } else { Some(cmds.join("; ")) }
        });

        let header = row![
            column![
                text("APPS & VRAM CLEANUP").size(11).color(theme::FG_3).font(MONO),
                text(&self.apps_status).size(12).color(theme::FG_2),
            ]
            .spacing(4),
            Space::with_width(Length::Fill),
            button(text("Refresh").size(12)).on_press(Message::RefreshApps).padding([6, 12]).style(theme::btn_quiet),
            button(text("Close Selected").size(12)).on_press(Message::CloseSelectedApps).padding([6, 12]).style(theme::btn_danger),
        ]
        .spacing(10)
        .align_y(Alignment::Center);

        let mut body = column![header, Space::with_height(8)].spacing(6);

        if let Some(all_cmd) = combined_admin {
            body = body.push(
                container(
                    row![
                        column![
                            text("ADMIN RESET (dwm / AMDRSServ / explorer)").size(10).color(theme::SULFUR).font(MONO),
                            text(all_cmd.clone()).size(11).color(theme::FG_2).font(MONO),
                        ]
                        .spacing(2)
                        .width(Length::Fill),
                        button(text("Copy All").size(12))
                            .on_press(Message::CopyCommand(all_cmd, "dwm/AMDRSServ/explorer".into()))
                            .padding([6, 12])
                            .style(theme::btn_accent),
                    ]
                    .spacing(12)
                    .align_y(Alignment::Center),
                )
                .padding([10, 14])
                .width(Length::Fill)
                .style(theme::callout_style),
            );
        }

        if let Some(cmd) = &self.admin_cmd {
            body = body.push(
                container(
                    row![
                        column![
                            text("CLIPBOARD / ADMIN POWERSHELL COMMAND").size(10).color(theme::EMBER).font(MONO),
                            text(cmd).size(12).color(theme::FG).font(MONO),
                        ]
                        .spacing(2)
                        .width(Length::Fill),
                        button(text("Copy").size(12))
                            .on_press(Message::CopyCommand(cmd.clone(), "clipboard".into()))
                            .padding([5, 10])
                            .style(theme::btn_quiet),
                    ]
                    .spacing(10)
                    .align_y(Alignment::Center),
                )
                .padding([10, 14])
                .width(Length::Fill)
                .style(theme::log_pane_style),
            );
        }

        let col_head = row![
            text("PROCESS").size(11).color(theme::FG_3).font(MONO).width(Length::Fill),
            text("PID").size(11).color(theme::FG_3).font(MONO).width(70),
            text("VRAM").size(11).color(theme::FG_3).font(MONO).width(95),
            text("ACTION").size(11).color(theme::FG_3).font(MONO).width(150),
        ]
        .padding([8, 4]);

        let mut list = column![].spacing(0);
        if let Some(snap) = &self.snapshot {
            for p in &snap.processes {
                let vram_color = if p.vram_mib >= 1000 { theme::SULFUR } else { theme::FG_2 };
                let row_el: Element<'_, Message> = match p.tier {
                    ProcTier::Normal => {
                        let pid = p.pid;
                        row![
                            row![
                                checkbox("", p.selected).on_toggle(move |c| Message::ToggleApp(pid, c)).size(15),
                                text(&p.name).size(13).color(theme::FG),
                            ]
                            .spacing(10)
                            .width(Length::Fill)
                            .align_y(Alignment::Center),
                            text(p.pid.to_string()).size(12).color(theme::FG_3).font(MONO).width(70),
                            text(format!("{} MiB", p.vram_mib)).size(12).color(vram_color).font(MONO).width(95),
                            text("Closeable").size(11).color(theme::FG_3).width(150),
                        ]
                        .padding([9, 4])
                        .align_y(Alignment::Center)
                        .into()
                    }
                    ProcTier::AdminRestartable => {
                        let cmd = vram_apps::admin_reset_command(p);
                        let lbl = p.name.clone();
                        row![
                            row![
                                text("ADMIN").size(10).color(theme::SULFUR).font(MONO),
                                text(&p.name).size(13).color(theme::FG),
                            ]
                            .spacing(10)
                            .width(Length::Fill)
                            .align_y(Alignment::Center),
                            text(p.pid.to_string()).size(12).color(theme::FG_3).font(MONO).width(70),
                            text(format!("{} MiB", p.vram_mib)).size(12).color(vram_color).font(MONO).width(95),
                            container(
                                button(text("Copy Admin Cmd").size(11))
                                    .on_press(Message::CopyCommand(cmd, lbl))
                                    .padding([4, 10])
                                    .style(theme::btn_quiet),
                            )
                            .width(150),
                        ]
                        .padding([7, 4])
                        .align_y(Alignment::Center)
                        .into()
                    }
                    ProcTier::Critical => row![
                        row![
                            text("SYSTEM").size(10).color(theme::FG_3).font(MONO),
                            text(&p.name).size(13).color(theme::FG_3),
                        ]
                        .spacing(10)
                        .width(Length::Fill)
                        .align_y(Alignment::Center),
                        text(p.pid.to_string()).size(12).color(theme::FG_3).font(MONO).width(70),
                        text(format!("{} MiB", p.vram_mib)).size(12).color(theme::FG_3).font(MONO).width(95),
                        text("Protected").size(11).color(theme::FG_3).width(150),
                    ]
                    .padding([9, 4])
                    .align_y(Alignment::Center)
                    .into(),
                };
                list = list.push(hrule());
                list = list.push(container(row_el).width(Length::Fill).style(theme::flat_row_style));
            }
        }

        body.push(col_head)
            .push(scrollable(list).height(Length::Fill))
            .height(Length::Fill)
            .into()
    }

    fn view_chat(&self) -> Element<'_, Message> {
        let model_lbl = self.selected_model.as_ref().map(|m| m.display_name.as_str()).unwrap_or("local model");
        let mut stream = column![].spacing(14);
        if self.chat_messages.is_empty() {
            stream = stream.push(
                column![
                    Space::with_height(40),
                    text("Start a session").size(20).color(theme::FG),
                    text(format!("Connected to {model_lbl} via http://127.0.0.1:11434/v1 · auto-logged to API Log.")).size(12).color(theme::FG_3),
                ]
                .spacing(6),
            );
        } else {
            for m in &self.chat_messages {
                let is_user = m.role == "user";
                let (label, color) = match m.role.as_str() {
                    "user" => ("YOU", theme::FG_3),
                    "error" => ("ERROR", theme::GARNET),
                    _ => (model_lbl, theme::EMBER),
                };
                let mut block = column![
                    text(label).size(11).color(color).font(MONO),
                    text(&m.content).size(14).color(theme::FG),
                ]
                .spacing(4);
                if !m.meta.is_empty() {
                    block = block.push(text(&m.meta).size(11).color(theme::FG_3).font(MONO));
                }
                stream = stream.push(
                    container(block)
                        .padding(if is_user { [10, 14] } else { [6, 2] })
                        .width(Length::Fill)
                        .style(theme::bubble_style(is_user)),
                );
            }
        }

        let input = text_input("Message your local model…", &self.chat_input)
            .on_input(Message::ChatInputChanged)
            .on_submit(Message::SendChat)
            .padding([10, 12])
            .width(Length::Fill);

        let send_lbl = if self.chat_busy { "…" } else { "Send" };

        column![
            row![
                text(model_lbl).size(13).color(theme::FG),
                Space::with_width(Length::Fill),
                button(text("Clear").size(12)).on_press(Message::ClearChat).padding([4, 10]).style(theme::btn_quiet),
            ]
            .align_y(Alignment::Center),
            hrule(),
            scrollable(stream).height(Length::Fill),
            hrule(),
            row![
                input,
                button(text(send_lbl).size(13)).on_press(Message::SendChat).padding([9, 20]).style(theme::btn_accent),
            ]
            .spacing(10),
        ]
        .spacing(10)
        .height(Length::Fill)
        .into()
    }

    fn view_api_log(&self) -> Element<'_, Message> {
        let sum = usage_log::summarize(&self.api_entries);
        let hero = row![
            hero_col("REQUESTS", format!("{}", sum.requests), "logged", theme::FG),
            hero_col("AVG DECODE", if sum.avg_decode_tps > 0.0 { format!("{:.1}", sum.avg_decode_tps) } else { "—".into() }, "tok/s", theme::OLIVINE),
            hero_col("AVG PREFILL", if sum.avg_prompt_tps > 0.0 { format!("{:.0}", sum.avg_prompt_tps) } else { "—".into() }, "tok/s", theme::GLASS),
            hero_col("TOKENS", format!("{}/{}", sum.total_prompt_tokens, sum.total_completion_tokens), "in / out", theme::FG_2),
        ]
        .spacing(48);

        let head = row![
            text("TIME").size(11).color(theme::FG_3).font(MONO).width(150),
            text("MODEL").size(11).color(theme::FG_3).font(MONO).width(Length::Fill),
            text("TOKENS").size(11).color(theme::FG_3).font(MONO).width(95),
            text("PP").size(11).color(theme::FG_3).font(MONO).width(70),
            text("TG").size(11).color(theme::FG_3).font(MONO).width(70),
            text("ACC").size(11).color(theme::FG_3).font(MONO).width(55),
            text("HTTP").size(11).color(theme::FG_3).font(MONO).width(50),
        ]
        .padding([8, 4]);

        let mut list = column![].spacing(0);
        if self.api_entries.is_empty() {
            list = list.push(hrule()).push(text("No API calls logged yet.").size(13).color(theme::FG_3));
        } else {
            for e in &self.api_entries {
                let acc = e.draft_acc_pct.map(|a| format!("{a:.0}%")).unwrap_or_else(|| "—".into());
                list = list.push(hrule()).push(
                    row![
                        text(&e.ts).size(12).color(theme::FG_3).font(MONO).width(150),
                        text(&e.model).size(12).color(theme::FG).font(MONO).width(Length::Fill),
                        text(format!("{}/{}", e.prompt_tokens, e.completion_tokens)).size(12).color(theme::FG_2).font(MONO).width(95),
                        text(format!("{:.0}", e.prompt_tps)).size(12).color(theme::GLASS).font(MONO).width(70),
                        text(format!("{:.1}", e.decode_tps)).size(12).color(theme::OLIVINE).font(MONO).width(70),
                        text(acc).size(12).color(theme::FG_2).font(MONO).width(55),
                        text(format!("{}", e.status)).size(12).font(MONO).color(if e.status < 400 { theme::OLIVINE } else { theme::GARNET }).width(50),
                    ]
                    .padding([8, 4])
                    .align_y(Alignment::Center),
                );
            }
        }

        column![
            hero,
            Space::with_height(20),
            row![
                text("RECENT REQUESTS").size(11).color(theme::FG_3).font(MONO),
                Space::with_width(Length::Fill),
                button(text("Refresh").size(12)).on_press(Message::RefreshApiLog).padding([4, 10]).style(theme::btn_quiet),
            ]
            .align_y(Alignment::Center),
            head,
            scrollable(list).height(Length::Fill),
        ]
        .height(Length::Fill)
        .into()
    }
}


fn subtab_btn(label: &'static str, tab: LauncherTab, current: LauncherTab) -> Element<'static, Message> {
    let active = tab == current;
    let underline = container(Space::with_height(2))
        .width(Length::Fill)
        .style(move |_| container::Style {
            background: Some((if active { theme::EMBER } else { Color::TRANSPARENT }).into()),
            ..Default::default()
        });
    column![
        button(text(label).size(13))
            .on_press(Message::SwitchLauncherTab(tab))
            .padding([8, 0])
            .style(theme::btn_subtab(active)),
        underline,
    ]
    .width(Length::Shrink)
    .into()
}

fn hero_col<'a>(label: &'a str, figure: String, unit: &'a str, fig_color: Color) -> Element<'a, Message> {
    column![
        text(label).size(11).color(theme::FG_2).font(MONO),
        text(figure).size(42).color(fig_color).font(MONO),
        text(unit).size(12).color(theme::FG_3),
    ]
    .spacing(4)
    .into()
}

fn labeled<'a>(label: &'a str, child: impl Into<Element<'a, Message>>) -> Element<'a, Message> {
    column![text(label).size(10).color(theme::FG_3).font(MONO), child.into()]
        .spacing(4)
        .width(Length::Fill)
        .into()
}
