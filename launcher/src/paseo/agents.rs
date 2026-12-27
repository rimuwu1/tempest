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
            Status::Idle => theme::FG_3,
            Status::Running => theme::SLIME,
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
pub fn decode(line: &str) -> Option<timeline::Event> {
    let line = line.trim();
    if line.is_empty() {
        return None;
    }
    let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
        return Some(timeline::Event::Assistant(line.to_string()));
    };

    let kind = v["type"].as_str().unwrap_or("").to_ascii_lowercase();
    match kind.as_str() {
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
pub fn run(agent: &mut Agent, prompt: String) -> Task<AgentMsg> {
    agent.gen.fetch_add(1, Ordering::SeqCst);
    let my_gen = agent.gen.load(Ordering::SeqCst);
    let gen = agent.gen.clone();

    let mut cmd = Command::new(&agent.cli);
    cmd.arg(&prompt)
        .current_dir(&agent.cwd)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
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
            return Task::none();
        }
    };
    agent.status = Status::Running;
    agent.error = None;

    let stdout = child.stdout.take();
    let wait = async move {
        let status = child.wait().await;
        status.map(|s| s.code().unwrap_or(-1)).unwrap_or(-1)
    };

    let reader = iced::stream::channel(64, move |mut tx| async move {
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
                    if let Some(ev) = decode(&line) {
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
                        .color(if active { theme::FG } else { theme::FG_2 }),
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