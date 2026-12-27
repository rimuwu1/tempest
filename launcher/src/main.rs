//! Tempest — Zero-VRAM native launcher, model manager, VRAM app closer,
//! chat client, API log, and pi/OpenCode config sync.
//! Layout: Paseo-style left sidebar rail + Basalt-style flat obsidian hero,
//! hairline tables, underline sub-tabs, and color-coded monospace log view.
//! Renderer: `iced` `tiny-skia` software only (0 MiB VRAM).

#![windows_subsystem = "windows"]

mod backends;
mod config_sync;
mod models_catalog;
mod theme;
mod usage_log;
mod vram_apps;

use backends::BackendSpec;
use iced::widget::{
    button, checkbox, column, container, pick_list, row, scrollable, text, text_input, Space,
};
use iced::{clipboard, Alignment, Color, Element, Font, Length, Task, Theme};
use models_catalog::{InstalledModel, RecommendedModel};
use std::collections::HashSet;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;
use usage_log::ApiLogEntry;
use vram_apps::{CloseResult, ProcTier, SystemSnapshot};

const MONO: Font = Font::MONOSPACE;

fn main() -> iced::Result {
    iced::application("Tempest", Tempest::update, Tempest::view)
        .theme(|_| Theme::Dark)
        .window_size((1240.0, 800.0))
        .run_with(Tempest::new)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Nav {
    Console,
    Chat,
    Models,
    Apps,
    ApiLog,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConsoleSubTab {
    Launch,
    Logs,
    Sync,
}

#[derive(Debug, Clone)]
struct ChatMsg {
    role: String,
    content: String,
    meta: String,
}

#[derive(Debug, Clone)]
enum Message {
    SwitchNav(Nav),
    SwitchConsoleSub(ConsoleSubTab),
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
    nav: Nav,
    console_sub: ConsoleSubTab,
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

fn vrule() -> Element<'static, Message> {
    container(Space::with_width(1))
        .height(Length::Fill)
        .style(theme::vrule_style)
        .into()
}

impl Tempest {
    fn new() -> (Self, Task<Message>) {
        let backends = backends::load_or_init_backends();
        let backend = backends[0].clone();
        let installed = models_catalog::scan_installed_models(&models_catalog::default_model_dirs());
        let selected_model = installed.first().cloned();
        let recommended = models_catalog::recommended_catalog();
        let api_entries = usage_log::load_entries(100);
        let engine_running = check_engine_running();
        let log_lines = read_engine_log_lines();

        let state = Self {
            nav: Nav::Console,
            console_sub: ConsoleSubTab::Logs,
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

        let task = Task::perform(
            async move { vram_apps::query_vram_snapshot(&HashSet::new()) },
            Message::AppsLoaded,
        );
        (state, task)
    }

    fn update(&mut self, msg: Message) -> Task<Message> {
        match msg {
            Message::SwitchNav(n) => {
                self.nav = n;
                if n == Nav::Apps {
                    let keep = self.selected_pids.clone();
                    return Task::perform(
                        async move { vram_apps::query_vram_snapshot(&keep) },
                        Message::AppsLoaded,
                    );
                } else if n == Nav::ApiLog {
                    self.api_entries = usage_log::load_entries(100);
                } else if n == Nav::Console {
                    self.log_lines = read_engine_log_lines();
                }
                Task::none()
            }
            Message::SwitchConsoleSub(t) => {
                self.console_sub = t;
                if t == ConsoleSubTab::Logs {
                    self.log_lines = read_engine_log_lines();
                }
                Task::none()
            }
            Message::SelectBackend(b) => { self.backend = b; Task::none() }
            Message::SelectModel(m) => { self.selected_model = Some(m); Task::none() }
            Message::UseModel(idx) => {
                if let Some(m) = self.installed.get(idx).cloned() {
                    self.selected_model = Some(m);
                    self.nav = Nav::Console;
                    self.console_sub = ConsoleSubTab::Launch;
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
        let sidebar = self.view_sidebar();
        let main = match self.nav {
            Nav::Console => self.view_console(),
            Nav::Chat => self.view_chat(),
            Nav::Models => self.view_models(),
            Nav::Apps => self.view_apps(),
            Nav::ApiLog => self.view_api_log(),
        };

        container(
            row![
                sidebar,
                vrule(),
                container(main)
                    .width(Length::Fill)
                    .height(Length::Fill)
                    .padding([24, 32]),
            ]
            .height(Length::Fill),
        )
        .width(Length::Fill)
        .height(Length::Fill)
        .style(|_| container::Style {
            background: Some(theme::BG.into()),
            ..Default::default()
        })
        .into()
    }

    fn view_sidebar(&self) -> Element<'_, Message> {
        let dot_color = match self.engine_status.as_str() {
            "online" => theme::OLIVINE,
            "loading" => theme::SULFUR,
            _ => theme::FG_3,
        };
        let active_model_label = self
            .selected_model
            .as_ref()
            .map(|m| m.id.as_str())
            .unwrap_or("none");

        let (vram_txt, ram_txt) = if let Some(s) = &self.snapshot {
            (
                format!("{:.2} GiB", s.adapter_vram_mib as f64 / 1024.0),
                format!("{:.1} / {:.0} GiB", s.ram_used_gib, s.ram_total_gib),
            )
        } else {
            ("—".into(), "—".into())
        };

        let nav_col = column![
            nav_btn("Console", Nav::Console, self.nav),
            nav_btn("Chat", Nav::Chat, self.nav),
            nav_btn("Models", Nav::Models, self.nav),
            nav_btn("Apps", Nav::Apps, self.nav),
            nav_btn("API Log", Nav::ApiLog, self.nav),
        ]
        .spacing(4);

        let engine_btn = if self.engine_running {
            button(text("Stop Engine").size(12).color(theme::GARNET))
                .on_press(Message::StopEngine)
                .width(Length::Fill)
                .padding([7, 10])
                .style(theme::btn_danger)
        } else {
            button(text("Start Engine").size(12).color(theme::EMBER))
                .on_press(Message::StartEngine)
                .width(Length::Fill)
                .padding([7, 10])
                .style(theme::btn_accent)
        };

        container(
            column![
                row![
                    text("TEMPEST").size(16).color(theme::FG).font(MONO),
                    Space::with_width(Length::Fill),
                    text(format!("● {}", self.engine_status)).size(11).color(dot_color).font(MONO),
                ]
                .align_y(Alignment::Center),
                text(active_model_label).size(11).color(theme::FG_3).font(MONO),
                Space::with_height(12),
                hrule(),
                Space::with_height(12),
                nav_col,
                Space::with_height(Length::Fill),
                hrule(),
                Space::with_height(12),
                row![
                    text("BACKEND").size(10).color(theme::FG_3).font(MONO),
                    Space::with_width(Length::Fill),
                    text(&self.backend.id).size(11).color(theme::FG_2).font(MONO),
                ],
                row![
                    text("VRAM").size(10).color(theme::FG_3).font(MONO),
                    Space::with_width(Length::Fill),
                    text(vram_txt).size(11).color(theme::FG_2).font(MONO),
                ],
                row![
                    text("RAM").size(10).color(theme::FG_3).font(MONO),
                    Space::with_width(Length::Fill),
                    text(ram_txt).size(11).color(theme::FG_2).font(MONO),
                ],
                Space::with_height(8),
                engine_btn,
            ]
            .spacing(6)
            .padding(18),
        )
        .width(228)
        .height(Length::Fill)
        .style(theme::sidebar_style)
        .into()
    }

    fn view_console(&self) -> Element<'_, Message> {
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

        // Basalt-style flat hero strip: big monospace figures, zero boxes.
        let hero = row![
            hero_col("DECODE", if sum.avg_decode_tps > 0.0 { format!("{:.1}", sum.avg_decode_tps) } else { "—".into() }, "tok/s avg", theme::FG),
            hero_col("PREFILL", if sum.avg_prompt_tps > 0.0 { format!("{:.0}", sum.avg_prompt_tps) } else { "—".into() }, "tok/s avg", theme::FG),
            hero_col("VRAM", vram_fig, "GiB adapter", theme::GLASS),
            hero_col("RAM", ram_fig, "GiB used", theme::FG_2),
        ]
        .spacing(48);

        let subtabs = row![
            subtab_btn("Logs", ConsoleSubTab::Logs, self.console_sub),
            subtab_btn("Launch", ConsoleSubTab::Launch, self.console_sub),
            subtab_btn("Config Sync", ConsoleSubTab::Sync, self.console_sub),
            Space::with_width(Length::Fill),
            button(text("Refresh").size(12)).on_press(Message::RefreshLog).padding([4, 10]).style(theme::btn_quiet),
        ]
        .spacing(22)
        .align_y(Alignment::Center);

        let pane: Element<'_, Message> = match self.console_sub {
            ConsoleSubTab::Logs => {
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
            ConsoleSubTab::Launch => {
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
                column![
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
                .padding([12, 0])
                .into()
            }
            ConsoleSubTab::Sync => column![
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
            .padding([12, 0])
            .into(),
        };

        column![
            hero,
            Space::with_height(24),
            subtabs,
            hrule(),
            Space::with_height(10),
            pane,
        ]
        .height(Length::Fill)
        .into()
    }

    fn view_apps(&self) -> Element<'_, Message> {
        // Build one combined Admin PowerShell command for all restartable admin apps (dwm, AMDRSServ, explorer).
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

fn nav_btn(label: &'static str, nav: Nav, current: Nav) -> Element<'static, Message> {
    let active = nav == current;
    let marker = if active { "▸ " } else { "  " };
    button(text(format!("{marker}{label}")).size(13))
        .on_press(Message::SwitchNav(nav))
        .width(Length::Fill)
        .padding([8, 10])
        .style(theme::btn_nav(active))
        .into()
}

fn subtab_btn(label: &'static str, tab: ConsoleSubTab, current: ConsoleSubTab) -> Element<'static, Message> {
    let active = tab == current;
    let underline = container(Space::with_height(2))
        .width(Length::Fill)
        .style(move |_| container::Style {
            background: Some((if active { theme::EMBER } else { Color::TRANSPARENT }).into()),
            ..Default::default()
        });
    column![
        button(text(label).size(13))
            .on_press(Message::SwitchConsoleSub(tab))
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
