//! Barebones native Rust Pi RPC harness (`pi --mode rpc`) supporting multiple
//! parallel sessions & subagents with zero terminal popups (`CREATE_NO_WINDOW`).

use crate::win_proc;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::ChildStdin;
use tokio::sync::Mutex as AsyncMutex;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PiEntry {
    pub role: String, // "user" | "assistant" | "tool" | "system"
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PiSessionInfo {
    pub id: usize,
    pub title: String,
    pub is_subagent: bool,
    pub cwd: String,
    pub running: bool,
    #[serde(default)]
    pub busy: bool,
    pub entries: Vec<PiEntry>,
}

fn sessions_path() -> Option<std::path::PathBuf> { dirs::config_dir().map(|d| d.join("tempest").join("pi_sessions.json")) }
pub fn load_saved_sessions_from_json(json: &str) -> Option<Vec<PiSessionInfo>> {
    let mut v: Vec<PiSessionInfo> = serde_json::from_str(json).ok()?;
    for s in &mut v { s.running = false; s.busy = false; }
    Some(v)
}
pub fn load_saved_sessions() -> Vec<PiSessionInfo> {
    let Some(path) = sessions_path() else { return vec![] };
    let Ok(json) = std::fs::read_to_string(&path) else { return vec![] };
    load_saved_sessions_from_json(&json).unwrap_or_default()
}
fn save_saved_sessions(sessions: &[PiSessionInfo]) {
    let Some(path) = sessions_path() else { return };
    if let Some(parent) = path.parent() { let _ = std::fs::create_dir_all(parent); }
    if let Ok(json) = serde_json::to_string_pretty(sessions) { let _ = std::fs::write(&path, json); }
}
fn persist_one(info: &PiSessionInfo) {
    let mut all = load_saved_sessions();
    if let Some(existing) = all.iter_mut().find(|s| s.id == info.id) { *existing = info.clone(); } else { all.push(info.clone()); }
    // keep loaded order by id for determinism
    all.sort_by_key(|s| s.id);
    save_saved_sessions(&all);
}
fn persist_snapshot(info: &Arc<Mutex<PiSessionInfo>>) { if let Ok(g) = info.lock() { persist_one(&g); } }

struct PiSessionHandle {
    info: Arc<Mutex<PiSessionInfo>>,
    stdin: Arc<AsyncMutex<Option<ChildStdin>>>,
    kill_tx: Option<tokio::sync::oneshot::Sender<()>>,
}

#[derive(Clone, Default)]
pub struct PiManager {
    sessions: Arc<Mutex<Vec<PiSessionHandle>>>,
    next_id: Arc<Mutex<usize>>,
}

impl PiManager {
    pub fn new() -> Self {
        let mgr = Self::default();
        let loaded = load_saved_sessions();
        if let Some(max_id) = loaded.iter().map(|s| s.id).max() {
            *mgr.next_id.lock().unwrap() = max_id;
        }
        let mut g = mgr.sessions.lock().unwrap();
        for info in loaded {
            let info = Arc::new(Mutex::new(info));
            g.push(PiSessionHandle { info, stdin: Arc::new(AsyncMutex::new(None)), kill_tx: None });
        }
        drop(g);
        mgr
    }

    pub fn list_snapshots(&self) -> Vec<PiSessionInfo> {
        let g = self.sessions.lock().unwrap();
        g.iter()
            .map(|h| h.info.lock().unwrap().clone())
            .collect()
    }

    pub fn active_count(&self) -> usize {
        let g = self.sessions.lock().unwrap();
        g.iter()
            .filter(|h| h.info.lock().unwrap().running)
            .count()
    }

    /// Spawns a new headless `pi --mode rpc` session (or subagent) in `cwd` targeting `model_id`.
    pub fn spawn_session(&self, title: String, cwd: String, model_id: String, is_subagent: bool) -> usize {
        let id = {
            let mut n = self.next_id.lock().unwrap();
            *n += 1;
            *n
        };

        let pi_model = if model_id.contains('/') {
            model_id.clone()
        } else {
            format!("rustingstrata/{model_id}")
        };

        let info = Arc::new(Mutex::new(PiSessionInfo {
            id,
            title,
            is_subagent,
            cwd: cwd.clone(),
            running: true,
            busy: false,
            entries: vec![PiEntry {
                role: "system".into(),
                text: format!(
                    "Started {} (`pi --mode rpc --model {pi_model}`) in {cwd} -> Tempest :11434/v1",
                    if is_subagent { "subagent" } else { "session" }
                ),
            }],
        }));

        let stdin_slot: Arc<AsyncMutex<Option<ChildStdin>>> = Arc::new(AsyncMutex::new(None));
        let (kill_tx, kill_rx) = tokio::sync::oneshot::channel::<()>();

        let info_bg = info.clone();
        let stdin_bg = stdin_slot.clone();

        tokio::spawn(async move {
            #[cfg(windows)]
            let mut cmd = {
                let mut c = win_proc::hidden_tokio_cmd("cmd");
                c.args(["/C", "pi", "--mode", "rpc", "--model", &pi_model]);
                c
            };
            #[cfg(not(windows))]
            let mut cmd = {
                let mut c = win_proc::hidden_tokio_cmd("pi");
                c.args(["--mode", "rpc", "--model", &pi_model]);
                c
            };

            if !cwd.trim().is_empty() && std::path::Path::new(&cwd).is_dir() {
                cmd.current_dir(&cwd);
            }
            cmd.env("PI_OFFLINE", "1")
                .env("PI_SKIP_VERSION_CHECK", "1")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true);

            let Ok(mut child) = cmd.spawn() else {
                if let Ok(mut g) = info_bg.lock() {
                    g.running = false;
                    g.entries.push(PiEntry {
                        role: "system".into(),
                        text: "Could not launch `pi --mode rpc`. Install with: npm i -g @earendil-works/pi-coding-agent".into(),
                    });
                }
                return;
            };

            if let Some(sin) = child.stdin.take() {
                *stdin_bg.lock().await = Some(sin);
            }

            let stdout = child.stdout.take();
            let stderr = child.stderr.take();
            let info_out = info_bg.clone();
            let read_task = tokio::spawn(async move {
                if let Some(out) = stdout {
                    let mut reader = BufReader::new(out);
                    let mut buf = Vec::new();
                    loop {
                        buf.clear();
                        match reader.read_until(b'\n', &mut buf).await {
                            Ok(0) | Err(_) => break,
                            Ok(_) => {
                                let line = String::from_utf8_lossy(&buf).trim_end_matches(&['\r', '\n'][..]).to_string();
                                if line.is_empty() {
                                    continue;
                                }
                                apply_rpc_line(&info_out, &line);
                            }
                        }
                    }
                }
            });
            let info_err = info_bg.clone();
            let err_task = tokio::spawn(async move {
                if let Some(err) = stderr {
                    let mut reader = BufReader::new(err);
                    let mut buf = Vec::new();
                    loop {
                        buf.clear();
                        match reader.read_until(b'\n', &mut buf).await {
                            Ok(0) | Err(_) => break,
                            Ok(_) => {
                                let line = String::from_utf8_lossy(&buf).trim().to_string();
                                if line.is_empty() {
                                    continue;
                                }
                                if let Ok(mut g) = info_err.lock() {
                                    g.entries.push(PiEntry {
                                        role: "system".into(),
                                        text: format!("[stderr] {line}"),
                                    });
                                }
                            }
                        }
                    }
                }
            });

            tokio::select! {
                _ = kill_rx => {
                    let _ = child.kill().await;
                }
                _ = child.wait() => {}
            }
            let _ = read_task.await;
            let _ = err_task.await;

            if let Ok(mut g) = info_bg.lock() {
                g.running = false;
                g.busy = false;
                g.entries.push(PiEntry {
                    role: "system".into(),
                    text: "Pi RPC process exited.".into(),
                });
            }
            persist_snapshot(&info_bg);
        });

        let mut g = self.sessions.lock().unwrap();
        g.push(PiSessionHandle {
            info: info.clone(),
            stdin: stdin_slot,
            kill_tx: Some(kill_tx),
        });
        drop(g);
        persist_snapshot(&info);
        id
    }

    /// Sends a user prompt to the specified `pi --mode rpc` session via LF-delimited JSONL.
    pub fn send_prompt(&self, session_id: usize, prompt: String) {
        let handle_pair = {
            let g = self.sessions.lock().unwrap();
            g.iter()
                .find(|h| h.info.lock().unwrap().id == session_id)
                .map(|h| (h.info.clone(), h.stdin.clone()))
        };
        let Some((info, stdin_slot)) = handle_pair else {
            return;
        };

        if let Ok(mut g) = info.lock() {
            g.entries.push(PiEntry {
                role: "user".into(),
                text: prompt.clone(),
            });
        }
        persist_snapshot(&info);

        tokio::spawn(async move {
            let payload = serde_json::json!({
                "type": "prompt",
                "message": prompt,
            });
            let mut line = payload.to_string();
            line.push('\n');
            let mut guard = stdin_slot.lock().await;
            if let Some(stdin) = guard.as_mut() {
                if let Err(e) = stdin.write_all(line.as_bytes()).await {
                    if let Ok(mut g) = info.lock() {
                        g.entries.push(PiEntry {
                            role: "system".into(),
                            text: format!("Write to pi stdin failed: {e}"),
                        });
                    }
                } else {
                    let _ = stdin.flush().await;
                }
            } else if let Ok(mut g) = info.lock() {
                g.entries.push(PiEntry {
                    role: "system".into(),
                    text: "Pi RPC stdin is not ready yet — wait a moment and resend.".into(),
                });
            }
        });
    }

    fn write_rpc(&self, session_id: usize, line: String) {
        let handle = {
            let g = self.sessions.lock().unwrap();
            g.iter().find(|h| h.info.lock().unwrap().id == session_id).map(|h| (h.info.clone(), h.stdin.clone()))
        };
        let Some((info, stdin_slot)) = handle else { return };
        tokio::spawn(async move {
            let mut line = line; line.push('\n');
            let mut guard = stdin_slot.lock().await;
            if let Some(stdin) = guard.as_mut() {
                if let Err(e) = stdin.write_all(line.as_bytes()).await {
                    if let Ok(mut g) = info.lock() { g.entries.push(PiEntry { role: "system".into(), text: format!("Write to pi stdin failed: {e}") }); }
                } else { let _ = stdin.flush().await; }
            } else if let Ok(mut g) = info.lock() {
                g.entries.push(PiEntry { role: "system".into(), text: "Pi RPC stdin is not ready yet.".into() });
            }
        });
    }
    pub fn abort(&self, session_id: usize) { self.write_rpc(session_id, build_rpc_command("abort", "")); }
    pub fn send_steer(&self, session_id: usize, text: String) { self.write_rpc(session_id, build_rpc_command("steer", &text)); }
    pub fn send_follow_up(&self, session_id: usize, text: String) { self.write_rpc(session_id, build_rpc_command("follow_up", &text)); }
    pub fn compact(&self, session_id: usize) { self.write_rpc(session_id, build_rpc_command("compact", "")); }
    pub fn set_model(&self, session_id: usize, model_id: String) {
        let bare = model_id.rsplit('/').next().unwrap_or(&model_id).to_string();
        self.write_rpc(session_id, build_rpc_command("set_model", &bare));
    }
    pub fn kill_session(&self, session_id: usize) {
        let mut g = self.sessions.lock().unwrap();
        if let Some(pos) = g.iter().position(|h| h.info.lock().unwrap().id == session_id) {
            let mut removed = g.remove(pos);
            if let Some(tx) = removed.kill_tx.take() {
                let _ = tx.send(());
            }
            let remaining: Vec<PiSessionInfo> = g.iter().map(|h| h.info.lock().unwrap().clone()).collect();
            drop(g);
            save_saved_sessions(&remaining);
        }
    }
}

pub fn build_rpc_command(kind: &str, text: &str) -> String {
    match kind {
        "abort" => r#"{"type":"abort"}"#.to_string(),
        "steer" => format!("{{\"type\":\"steer\",\"message\":{}}}", serde_json::to_string(text).unwrap()),
        "follow_up" => format!("{{\"type\":\"follow_up\",\"message\":{}}}", serde_json::to_string(text).unwrap()),
        "compact" => r#"{"type":"compact"}"#.to_string(),
        "set_model" => format!("{{\"type\":\"set_model\",\"provider\":\"rustingstrata\",\"modelId\":{}}}", serde_json::to_string(text).unwrap()),
        _ => String::new(),
    }
}

fn apply_rpc_line(info: &Arc<Mutex<PiSessionInfo>>, line: &str) {
    let trimmed = line.trim_start_matches('\u{feff}').trim();
    if trimmed.is_empty() { return; }
    let Ok(v) = serde_json::from_str::<Value>(trimmed) else { return; };
    let ev_type = v["type"].as_str().unwrap_or("");
    {
    let Ok(mut g) = info.lock() else { return; };
    match ev_type {
        "agent_start" | "message_start" => { g.busy = true; }
        "agent_end" => { g.busy = false; }
        "response" if v["success"].as_bool() == Some(false) => { g.busy = false; let err = v["error"].as_str().or_else(|| v["message"].as_str()).unwrap_or("RPC command failed"); g.entries.push(PiEntry { role: "system".into(), text: format!("Pi error: {err}") }); }
        "response" => {
            if v["success"].as_bool() == Some(false) {
                let err = v["error"]
                    .as_str()
                    .or_else(|| v["message"].as_str())
                    .unwrap_or("RPC command failed");
                g.entries.push(PiEntry {
                    role: "system".into(),
                    text: format!("Pi error: {err}"),
                });
            }
        }
        "message_update" => {
            let delta = v["assistantMessageEvent"]["delta"]
                .as_str()
                .or_else(|| v["assistantMessageEvent"]["text"].as_str())
                .or_else(|| v["delta"].as_str())
                .unwrap_or("");
            let sub_type = v["assistantMessageEvent"]["type"].as_str().unwrap_or("");
            if !delta.is_empty() && sub_type != "thinking_delta" {
                if let Some(last) = g.entries.last_mut() {
                    if last.role == "assistant" {
                        last.text.push_str(delta);
                    } else {
                        g.entries.push(PiEntry { role: "assistant".into(), text: delta.to_string() });
                    }
                } else {
                    g.entries.push(PiEntry { role: "assistant".into(), text: delta.to_string() });
                }
            }
        }
        "message_end" => {
            // If no streaming deltas arrived, extract final text from message.content
            let has_assistant_tail = g
                .entries
                .last()
                .map(|e| e.role == "assistant" && !e.text.is_empty())
                .unwrap_or(false);
            if !has_assistant_tail && v["message"]["role"].as_str() == Some("assistant") {
                if let Some(parts) = v["message"]["content"].as_array() {
                    let mut out = String::new();
                    for p in parts {
                        if p["type"].as_str() == Some("text") {
                            if let Some(t) = p["text"].as_str() {
                                out.push_str(t);
                            }
                        }
                    }
                    if !out.trim().is_empty() {
                        g.entries.push(PiEntry {
                            role: "assistant".into(),
                            text: out,
                        });
                    }
                }
            }
        }
        "tool_execution_start" => {
            let tool = v["toolName"].as_str().or_else(|| v["name"].as_str()).unwrap_or("tool");
            g.entries.push(PiEntry {
                role: "tool".into(),
                text: format!("[tool:start] {tool}"),
            });
        }
        "tool_execution_end" => {
            let tool = v["toolName"].as_str().or_else(|| v["name"].as_str()).unwrap_or("tool");
            let is_err = v["isError"].as_bool().unwrap_or(false);
            g.entries.push(PiEntry {
                role: "tool".into(),
                text: format!("[tool:{}] {tool}", if is_err { "err" } else { "ok" }),
            });
        }
        "bash_execution_update" => {
            if let Some(delta) = v["delta"].as_str() {
                let trimmed = delta.trim();
                if !trimmed.is_empty() {
                    g.entries.push(PiEntry {
                        role: "tool".into(),
                        text: format!("$ {trimmed}"),
                    });
                }
            }
        }
        "error" => {
            let msg = v["message"]
                .as_str()
                .or_else(|| v["error"].as_str())
                .unwrap_or("RPC error");
            g.entries.push(PiEntry {
                role: "system".into(),
                text: format!("Error: {msg}"),
            });
        }
        _ => {}
    }
    } // drop guard before persisting (avoid re-lock deadlock)
    persist_snapshot(info);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_info() -> Arc<Mutex<PiSessionInfo>> {
        Arc::new(Mutex::new(PiSessionInfo {
            id: 1,
            title: "t".into(),
            is_subagent: false,
            cwd: ".".into(),
            running: true,
            busy: false,
            entries: vec![],
        }))
    }

    #[test]
    fn persists_and_loads_sessions_roundtrip() {
        let orig = vec![PiSessionInfo {
            id: 3, title: "t".into(), is_subagent: true, cwd: "/tmp".into(), running: true, busy: true,
            entries: vec![PiEntry{role:"user".into(), text:"hi".into()}, PiEntry{role:"assistant".into(), text:"yo".into()}],
        }];
        let json = serde_json::to_string(&orig).unwrap();
        let restored = load_saved_sessions_from_json(&json).unwrap();
        assert_eq!(restored.len(), 1);
        assert_eq!(restored[0].entries.len(), 2);
        assert_eq!(restored[0].entries[1].text, "yo");
        assert_eq!(restored[0].title, "t");
        assert_eq!(restored[0].cwd, "/tmp");
        assert!(restored[0].is_subagent);
        assert!(!restored[0].running);
        assert!(!restored[0].busy);
    }

    #[test]
    fn builds_abort_steer_followup_compact_and_set_model_commands() {
        assert_eq!(build_rpc_command("abort", ""), r#"{"type":"abort"}"#);
        assert_eq!(build_rpc_command("steer", "go"), r#"{"type":"steer","message":"go"}"#);
        assert_eq!(build_rpc_command("follow_up", "next"), r#"{"type":"follow_up","message":"next"}"#);
        assert_eq!(build_rpc_command("compact", ""), r#"{"type":"compact"}"#);
        assert_eq!(build_rpc_command("set_model", "qwen"), r#"{"type":"set_model","provider":"rustingstrata","modelId":"qwen"}"#);
    }

    #[test]
    fn tracks_busy_state_from_agent_start_and_agent_end() {
        let info = mk_info();
        apply_rpc_line(&info, r#"{"type":"agent_start"}"#);
        assert!(info.lock().unwrap().busy);
        apply_rpc_line(&info, r#"{"type":"message_start"}"#);
        assert!(info.lock().unwrap().busy);
        apply_rpc_line(&info, r#"{"type":"agent_end"}"#);
        assert!(!info.lock().unwrap().busy);
        apply_rpc_line(&info, r#"{"type":"agent_start"}"#);
        apply_rpc_line(&info, r#"{"type":"response","success":false,"error":"x"}"#);
        assert!(!info.lock().unwrap().busy);
    }

    #[test]
    fn surfaces_response_errors_in_chat() {
        let info = mk_info();
        apply_rpc_line(
            &info,
            r#"{"type":"response","command":"parse","success":false,"error":"bad json"}"#,
        );
        let g = info.lock().unwrap();
        assert_eq!(g.entries.len(), 1);
        assert_eq!(g.entries[0].role, "system");
        assert!(g.entries[0].text.contains("bad json"));
    }

    #[test]
    fn appends_streaming_deltas_and_ignores_thinking_delta() {
        let info = mk_info();
        apply_rpc_line(&info, r#"{"type":"message_update","assistantMessageEvent":{"type":"thinking_delta","delta":"hmm"}}"#);
        apply_rpc_line(&info, r#"{"type":"message_update","assistantMessageEvent":{"type":"text_delta","delta":"Hello "}}"#);
        apply_rpc_line(&info, r#"{"type":"message_update","assistantMessageEvent":{"type":"text_delta","delta":"world!"}}"#);
        let g = info.lock().unwrap();
        assert_eq!(g.entries.len(), 1);
        assert_eq!(g.entries[0].role, "assistant");
        assert_eq!(g.entries[0].text, "Hello world!");
    }

    #[test]
    fn extracts_final_text_on_message_end_when_no_deltas() {
        let info = mk_info();
        apply_rpc_line(
            &info,
            r#"{"type":"message_end","message":{"role":"assistant","content":[{"type":"text","text":"Hi there"}]}}"#,
        );
        let g = info.lock().unwrap();
        assert_eq!(g.entries.len(), 1);
        assert_eq!(g.entries[0].text, "Hi there");
    }
}
