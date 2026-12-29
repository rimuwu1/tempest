//! The agent process registry: spawns `pi` / `opencode` / a custom CLI with
//! `tokio::process::Command`, decodes its stdout JSONL event stream into
//! [`timeline::Event`]s and tracks `idle` / `running` / `error` status with
//! stop/kill support.

use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use iced::futures::{SinkExt, StreamExt};
use iced::widget::{button, column, container, row, text, Space};
use iced::{Element, Length, Task};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Command, Child};

use crate::paseo::timeline;
use crate::paseo::PaseoMsg;
use crate::theme;
use crate::Message;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Idle,
    Running,
    Error,
}

impl Status {
    pub fn label(self) -> &'static str {
        match self {
            Status::Idle => "idle",
            Status::Running => "running",
            Status::Error => "error",
        }
    }

    pub fn color(self) -> iced::Color {
        match self {
            Status::Idle => theme::fg_3(),
            Status::Running => theme::accent(),
            Status::Error => theme::ERR,
        }
    }
}

#[derive(Debug)]
pub struct Agent {
    #[allow(dead_code)] // stable handle once agents are selectable in the UI
    pub id: u32,
    pub title: String,
    pub cli: String,
    pub cwd: PathBuf,
    pub status: Status,
    pub timeline: timeline::State,
    #[allow(dead_code)] // pending prompts; the composer drives one at a time for now
    pub queue: Vec<String>,
    pub error: Option<String>,
    /// Bumped on stop so the reader task drops its generation.
    pub gen: Arc<AtomicU32>,
    pub session_file: Option<PathBuf>,
}

pub fn session_path_for_id(id: u32) -> Option<PathBuf> {
    dirs::data_dir().map(|d| d.join("tempest").join("paseo_sessions").join(format!("agent_{id}.jsonl")))
}

impl Agent {
    fn new(id: u32, title: String, cli: String, cwd: PathBuf) -> Self {
        Self {
            id,
            title,
            cli,
            cwd,
            status: Status::Idle,
            timeline: timeline::State::default(),
            queue: Vec::new(),
            error: None,
            gen: Arc::new(AtomicU32::new(0)),
            session_file: session_path_for_id(id),
        }
    }
}

#[derive(Debug, Default)]
pub struct Registry {
    pub agents: Vec<Agent>,
    pub next_id: u32,
    pub active: Option<usize>,
}

impl Registry {
    pub fn add(&mut self, title: String, cli: String, cwd: PathBuf) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        self.agents.push(Agent::new(id, title, cli, cwd));
        self.agents.len() - 1
    }

    pub fn active(&self) -> Option<&Agent> {
        self.active.and_then(|i| self.agents.get(i))
    }

    pub fn active_mut(&mut self) -> Option<&mut Agent> {
        let i = self.active?;
        self.agents.get_mut(i)
    }

    pub fn counts(&self) -> (usize, usize, usize) {
        let (mut running, mut idle, mut errored) = (0, 0, 0);
        for a in &self.agents {
            match a.status {
                Status::Running => running += 1,
                Status::Idle => idle += 1,
                Status::Error => errored += 1,
            }
        }
        (running, idle, errored)
    }
}

#[derive(Debug, Clone)]
pub enum AgentMsg {
    Spawn(usize, String),
    Stop,
    Event(timeline::Event),
    Exited(i32),
    Select(usize),
}

/// Decode one stdout line. Paseo-style agents emit one JSON object per line;
/// anything that is not JSON is treated as a plain assistant text frame.
pub fn build_agent_args(cli: &str, prompt: &str, model_id: Option<&str>, effort: &str) -> (String, Vec<String>) {
    build_agent_args_with_session(cli, prompt, model_id, effort, None)
}

pub fn build_agent_args_with_session(cli: &str, prompt: &str, model_id: Option<&str>, effort: &str, session_file: Option<&std::path::Path>) -> (String, Vec<String>) {
    let inner: Vec<String> = if cli == "pi" {
        let mut a = vec!["--print".into(), "--mode".into(), "json".into(), "--no-skills".into(), "--no-mcp".into()];
        if let Some(s) = session_file { a.push("--session".into()); a.push(s.to_string_lossy().into_owned()); }
        if let Some(id) = model_id {
            let bare = id.rsplit('/').next().unwrap_or(id);
            a.push("--model".into());
            a.push(if effort == "off" { format!("rustingstrata/{bare}") } else { format!("rustingstrata/{bare}:{effort}") });
        }
        a.push(prompt.to_string());
        a
    } else {
        vec![prompt.to_string()]
    };
    #[cfg(windows)]
    if cli == "pi" || cli == "opencode" {
        let mut a = vec!["/C".to_string(), cli.to_string()];
        a.extend(inner);
        return ("cmd".to_string(), a);
    }
    (cli.to_string(), inner)
}

pub struct Decoder { pub streamed_text: bool }
impl Default for Decoder { fn default() -> Self { Self { streamed_text: false } } }
impl Decoder {
    pub fn decode(&mut self, line: &str) -> Option<timeline::Event> {
        let ev = decode_inner(line, self.streamed_text);
        // Track streaming text: only text_delta counts; reset on turn boundaries.
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(line.trim()) {
            if v["type"].as_str() == Some("message_update") && v["assistantMessageEvent"]["type"].as_str() == Some("text_delta") {
                if !v["assistantMessageEvent"]["delta"].as_str().unwrap_or("").is_empty() { self.streamed_text = true; }
            }
            if v["type"].as_str() == Some("message_end") { self.streamed_text = false; }
        }
        ev
    }
}
pub fn decode(line: &str) -> Option<timeline::Event> { decode_inner(line, false) }
fn decode_inner(line: &str, streamed_text: bool) -> Option<timeline::Event> {
    let line = line.trim();
    if line.is_empty() {
        return None;
    }
    let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
        return Some(timeline::Event::Assistant(line.to_string()));
    };

    let kind = v["type"].as_str().unwrap_or("").to_ascii_lowercase();
    match kind.as_str() {
        "message_update" => {
            let ev = &v["assistantMessageEvent"];
            match ev["type"].as_str() {
                Some("thinking_delta") | Some("toolcall_delta") | Some("toolcall_start") | Some("toolcall_end") => return None,
                _ => {}
            }
            let delta = ev["delta"].as_str().or_else(|| ev["text"].as_str()).or_else(|| v["delta"].as_str()).unwrap_or("");
            if delta.is_empty() { return None; }
            return Some(timeline::Event::Assistant(delta.to_string()));
        }
        "message_end" => {
            if streamed_text { return None; }
            if v["message"]["role"].as_str() != Some("assistant") { return None; }
            let mut out = String::new();
            if let Some(parts) = v["message"]["content"].as_array() {
                for p in parts { if p["type"].as_str() == Some("text") { if let Some(t) = p["text"].as_str() { out.push_str(t); } } }
            }
            if out.trim().is_empty() { return None; }
            return Some(timeline::Event::Assistant(out));
        }
        "tool_execution_start" => return Some(timeline::Event::Tool { name: v["toolName"].as_str().or_else(|| v["name"].as_str()).unwrap_or("tool").to_string(), input: String::new() }),
        "tool_execution_end" => return Some(timeline::Event::ToolResult { name: v["toolName"].as_str().or_else(|| v["name"].as_str()).unwrap_or("tool").to_string(), output: String::new(), ok: !v["isError"].as_bool().unwrap_or(false) }),
        "error" => return Some(timeline::Event::System(format!("Error: {}", v["message"].as_str().or_else(|| v["error"].as_str()).unwrap_or("RPC error")))),
        "response" => {
            if v["success"].as_bool() == Some(false) {
                return Some(timeline::Event::System(format!("Pi error: {}", v["error"].as_str().or_else(|| v["message"].as_str()).unwrap_or("RPC command failed"))));
            }
            return None;
        }
        "user" => Some(timeline::Event::User(text_of(&v))),
        "assistant" | "message" => Some(timeline::Event::Assistant(text_of(&v))),
        "thinking" | "reasoning" => Some(timeline::Event::Thinking(text_of(&v))),
        "system" => Some(timeline::Event::System(text_of(&v))),
        "tool_use" | "tool_call" => Some(timeline::Event::Tool {
            name: v["name"].as_str().unwrap_or("tool").to_string(),
            input: v["input"].to_string(),
        }),
        "tool_result" => Some(timeline::Event::ToolResult {
            name: v["name"].as_str().unwrap_or("tool").to_string(),
            output: text_of(&v),
            ok: !v["is_error"].as_bool().unwrap_or(false),
        }),
        _ => {
            // Anthropic-shaped content blocks: {"role":…,"content":[{"type":…}]}
            let role = v["role"].as_str().unwrap_or("").to_ascii_lowercase();
            if let Some(blocks) = v["content"].as_array() {
                if let Some(b) = blocks.first() {
                    match b["type"].as_str().unwrap_or("") {
                        "text" => {
                            let t = b["text"].as_str().unwrap_or("").to_string();
                            return Some(if role == "user" {
                                timeline::Event::User(t)
                            } else {
                                timeline::Event::Assistant(t)
                            });
                        }
                        "thinking" => {
                            return Some(timeline::Event::Thinking(
                                b["thinking"].as_str().unwrap_or("").to_string(),
                            ))
                        }
                        "tool_use" => {
                            return Some(timeline::Event::Tool {
                                name: b["name"].as_str().unwrap_or("tool").to_string(),
                                input: b["input"].to_string(),
                            })
                        }
                        _ => {}
                    }
                }
            }
            if role == "user" {
                return Some(timeline::Event::User(text_of(&v)));
            }
            Some(timeline::Event::Assistant(text_of(&v)))
        }
    }
}

fn text_of(v: &serde_json::Value) -> String {
    for path in [
        &v["text"],
        &v["message"]["text"],
        &v["content"],
        &v["delta"]["text"],
    ] {
        if let Some(s) = path.as_str() {
            return s.to_string();
        }
    }
    String::new()
}

/// Spawn the CLI and stream its stdout into the agent's timeline.
pub fn run(agent: &mut Agent, prompt: String, model_id: Option<String>, effort: String) -> Task<AgentMsg> {
    agent.gen.fetch_add(1, Ordering::SeqCst);
    let my_gen = agent.gen.load(Ordering::SeqCst);
    let gen = agent.gen.clone();
    if let Some(p) = &agent.session_file { if let Some(parent) = p.parent() { let _ = std::fs::create_dir_all(parent); } }
    let (program, args) = build_agent_args_with_session(&agent.cli, &prompt, model_id.as_deref(), &effort, agent.session_file.as_deref());
    let mut cmd = Command::new(&program);
    cmd.args(&args)
        .current_dir(&agent.cwd)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(windows)]
    {
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let mut child: Child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            agent.status = Status::Error;
            agent.error = Some(e.to_string());
            agent.timeline.apply(timeline::Event::System(format!("Spawn error: {e}")));
            return Task::none();
        }
    };
    agent.status = Status::Running;
    agent.error = None;
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let wait = async move {
        let status = child.wait().await;
        status.map(|s| s.code().unwrap_or(-1)).unwrap_or(-1)
    };
    let err_reader = iced::stream::channel(64, move |mut tx| async move {
        let Some(err) = stderr else { return };
        let mut buf = BufReader::new(err);
        let mut line = String::new();
        loop {
            line.clear();
            match buf.read_line(&mut line).await {
                Ok(0) | Err(_) => break,
                Ok(_) => { let t = line.trim().to_string(); if !t.is_empty() && tx.send(timeline::Event::System(t)).await.is_err() { break; } }
            }
        }
    });

    let reader = iced::stream::channel(64, move |mut tx| async move {
        let mut decoder = Decoder::default();
        let Some(out) = stdout else { return };
        let mut buf = BufReader::new(out);
        let mut line = String::new();
        loop {
            if gen.load(Ordering::SeqCst) != my_gen {
                break;
            }
            line.clear();
            match buf.read_line(&mut line).await {
                Ok(0) => break,
                Ok(_) => {
                    if let Some(ev) = decoder.decode(&line) {
                        if tx.send(ev).await.is_err() {
                            break;
                        }
                    }
                }
                Err(_) => break,
            }
        }
    });

    Task::batch([
        Task::perform(wait, AgentMsg::Exited),
        Task::stream(reader.map(AgentMsg::Event)),
        Task::stream(err_reader.map(AgentMsg::Event)),
    ])
}

/// Stop: bump the generation so the reader drops, mark the agent idle.
pub fn stop(agent: &mut Agent) {
    agent.gen.fetch_add(1, Ordering::SeqCst);
    agent.status = Status::Idle;
}

pub fn view<'a>(reg: &'a Registry) -> Element<'a, Message> {
    let mut col = column![].spacing(2);
    for (i, a) in reg.agents.iter().enumerate() {
        let active = reg.active == Some(i);
        col = col.push(
            button(
                row![
                    container(Space::with_width(6.0).height(6.0)).style(|_| container::Style {
                        background: Some(a.status.color().into()),
                        border: iced::Border {
                            radius: 3.0.into(),
                            ..Default::default()
                        },
                        ..Default::default()
                    }),
                    text(a.title.clone())
                        .size(12)
                        .color(if active { theme::fg() } else { theme::fg_2() }),
                    text(a.status.label()).size(11).color(a.status.color()),
                    Space::with_width(Length::Fill),
                ]
                .spacing(8)
                .align_y(iced::alignment::Vertical::Center),
            )
            .on_press(Message::Paseo(PaseoMsg::Agent(AgentMsg::Select(i))))
            .padding([4, 8])
            .width(Length::Fill)
            .style(theme::btn_quiet),
        );
    }
    container(col).width(Length::Fill).into()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn builds_windows_pi_command_with_model_and_effort() {
        let (prog, args) = build_agent_args("pi", "hello", Some("muse-glimmer-1.5-30b"), "high");
        #[cfg(windows)]
        {
            assert_eq!(prog, "cmd");
            assert_eq!(args, vec!["/C", "pi", "--print", "--mode", "json", "--no-skills", "--no-mcp", "--model", "rustingstrata/muse-glimmer-1.5-30b:high", "hello"]);
        }
        #[cfg(not(windows))]
        {
            assert_eq!(prog, "pi");
            assert!(args.contains(&"--model".to_string()));
        }
        let (_, off) = build_agent_args("pi", "hi", Some("rustingstrata/foo"), "off");
        assert!(off.contains(&"rustingstrata/foo".to_string()));
    }
    #[test]
    fn passes_session_file_flag_for_pi() {
        let p = std::path::Path::new("/tmp/tempest/paseo_sessions/agent_1.jsonl");
        let (prog, args) = build_agent_args_with_session("pi", "hi", None, "high", Some(p));
        assert!(args.windows(2).any(|w| w[0] == "--session" && w[1] == p.to_string_lossy().as_ref()));
        #[cfg(windows)] assert_eq!(prog, "cmd");
        let (_, no_sess) = build_agent_args("pi", "hi", None, "high");
        assert!(!no_sess.contains(&"--session".to_string()));
        assert_eq!(session_path_for_id(3).and_then(|p| p.file_name().map(|f| f.to_string_lossy().into_owned())), Some("agent_3.jsonl".into()));
    }
    #[test]
    fn ignores_toolcall_delta_json_leak() {
        assert_eq!(decode(r#"{"type":"message_update","assistantMessageEvent":{"type":"toolcall_delta","delta":"{\"command\":\"ls\"}"}}"#), None);
        assert_eq!(decode(r#"{"type":"message_update","assistantMessageEvent":{"type":"toolcall_start","delta":"bash"}}"#), None);
        assert_eq!(decode(r#"{"type":"message_update","assistantMessageEvent":{"type":"toolcall_end"}}"#), None);
        let mut d = Decoder::default();
        assert_eq!(d.decode(r#"{"type":"message_update","assistantMessageEvent":{"type":"text_delta","delta":"Hello"}}"#), Some(timeline::Event::Assistant("Hello".into())));
        // Duplicate: message_end suppressed after streaming.
        assert_eq!(d.decode(r#"{"type":"message_end","message":{"role":"assistant","content":[{"type":"text","text":"Hello"}]}}"#), None);
        // Without streaming, message_end still delivered.
        assert_eq!(decode(r#"{"type":"message_end","message":{"role":"assistant","content":[{"type":"text","text":"Hi"}]}}"#), Some(timeline::Event::Assistant("Hi".into())));
    }
    #[test]
    fn decodes_pi_json_message_update_and_response_error() {
        assert_eq!(decode(r#"{"type":"message_update","assistantMessageEvent":{"type":"text_delta","delta":"Hello "}}"#), Some(timeline::Event::Assistant("Hello ".into())));
        assert_eq!(decode(r#"{"type":"message_update","assistantMessageEvent":{"type":"thinking_delta","delta":"hmm"}}"#), None);
        assert_eq!(decode(r#"{"type":"response","success":false,"error":"bad"}"#), Some(timeline::Event::System("Pi error: bad".into())));
        assert_eq!(decode(r#"{"type":"message_end","message":{"role":"assistant","content":[{"type":"text","text":"Hi"}]}}"#), Some(timeline::Event::Assistant("Hi".into())));
        assert!(matches!(decode(r#"{"type":"tool_execution_start","toolName":"bash"}"#), Some(timeline::Event::Tool { name, .. }) if name == "bash"));
        assert!(matches!(decode(r#"{"type":"tool_execution_end","toolName":"bash","isError":true}"#), Some(timeline::Event::ToolResult { ok: false, .. })));
    }
}