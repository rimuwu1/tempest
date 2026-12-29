//! The Bench panel (`serve/web/bench.js`): the rig's four fixtures in the
//! FIXED order conv, struct, prose, prefill, run once against the loaded
//! model with thinking off, then drawn as the Share card. The prefill filler
//! is the seeded stand-in of `/etc/services` (`benchFiller`), the same text on
//! every machine. Run All / Cancel; results land in the share modal.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use iced::futures::{SinkExt, Stream, StreamExt};
use iced::widget::{button, column, container, row, text, Space};
use iced::{Element, Font, Length};

use crate::api::ApiConfig;
use crate::theme;
use crate::Message;

pub const ORDER: [&str; 4] = ["conv", "struct", "prose", "prefill"];
pub const LABELS: [&str; 4] = ["Conversation", "Structured JSON", "Prose", "Prefill (16K)"];
const PROMPTS: [&str; 4] = [
    "Explain how a B-tree differs from an LSM tree, with a worked example of each. About 600 words.",
    "Output a JSON array of 200 objects, no prose, no fence. Keys in order: \"id\" (1..200), \"name\" (\"item_\"+id), \"category\" (cycle alpha,beta,gamma,delta), \"value\" (id*7), \"active\" (true if id even), \"tags\" ([\"t1\",\"t2\"]). Start with [ end with ].",
    "Write an essay on the Odyssey.",
    "", // prefill builds its own body
];
const PARAMS: [(u64, f64); 4] = [(1200, 0.6), (8192, 0.0), (1200, 0.6), (32, 0.0)];
pub const FILLER_CHARS: usize = 32700;

// ---- the seeded filler: mulberry32, the same stand-in on every machine ----

struct Rng(u32);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6D2B79F5);
        let a = self.0;
        let mut t = (a ^ (a >> 15)).wrapping_mul(1u32 | a);
        t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61u32 | t)) ^ t;
        (t ^ (t >> 14)) as f64 / 4_294_967_296.0
    }
}

pub fn filler(chars: usize) -> String {
    const SYL: [&str; 25] = [
        "ba", "ko", "ne", "tri", "su", "mx", "dh", "ra", "qu", "li", "vo", "ze", "pro", "net",
        "sync", "dat", "mon", "gw", "ssl", "rpc", "ftp", "smt", "ldap", "ntp", "x11",
    ];
    const WORDS: [&str; 20] = [
        "service", "gateway", "remote", "control", "protocol", "server", "agent", "daemon",
        "transfer", "session", "monitor", "relay", "name", "mail", "port", "bridge", "access",
        "message", "registry", "channel",
    ];
    let mut r = Rng(20260910);
    fn pick<'a>(r: &mut Rng, l: &'a [&'a str]) -> &'a str {
        l[(r.next() * l.len() as f64) as usize % l.len()]
    }
    let mut out = String::new();
    while out.len() < chars {
        let n = 3 + (r.next() * 3.0) as usize;
        let mut name = String::new();
        for _ in 0..n {
            name += pick(&mut r, &SYL);
        }
        let port = 1 + (r.next() * 65535.0) as u32;
        let proto = if r.next() < 0.5 { "tcp" } else { "udp" };
        let w = pick(&mut r, &WORDS);
        let w2 = if r.next() < 0.5 {
            format!(" {}", pick(&mut r, &WORDS))
        } else {
            String::new()
        };
        out.push_str(&format!("{name}\t\t{port}/{proto}\t\t# {w}{w2}\n"));
    }
    out.truncate(chars);
    out
}

fn payload(id: usize, model: &str, nonce: u64) -> serde_json::Value {
    if id == 3 {
        serde_json::json!({
            "model": model,
            "messages": [{ "role": "user", "content": format!("Document {nonce}:\n{}\n\nIn one sentence, what is this document?", filler(FILLER_CHARS)) }],
            "max_tokens": PARAMS[id].0,
            "temperature": PARAMS[id].1,
            "chat_template_kwargs": { "enable_thinking": false },
        })
    } else {
        serde_json::json!({
            "model": model,
            "messages": [{ "role": "user", "content": PROMPTS[id] }],
            "max_tokens": PARAMS[id].0,
            "temperature": PARAMS[id].1,
            "chat_template_kwargs": { "enable_thinking": false },
        })
    }
}

// ---- the report math: benchSpec / benchTimings / benchRow ----

#[derive(Debug, Clone, Default)]
pub struct BenchRow {
    pub tps: f64,
    pub n: u64,
    pub acc: Option<f64>,
    pub len: Option<f64>,
    pub est: bool,
}

/// bench.js `benchSpec`: acceptance alone misleads; len is tokens per verify
/// pass. Omitted without draft counters.
fn spec(n: u64, draft_n: u64, accepted: u64) -> Option<(f64, f64)> {
    if draft_n > 0 && n > accepted {
        Some((100.0 * accepted as f64 / draft_n as f64, n as f64 / (n - accepted) as f64))
    } else {
        None
    }
}

#[derive(Debug, Clone, Default)]
struct Timings {
    n: u64,
    tps: f64,
    prompt_n: u64,
    prompt_tps: f64,
    draft_n: u64,
    accepted: u64,
    spec: Option<(f64, f64)>,
    est: bool,
}

fn ok(v: Option<f64>) -> Option<f64> {
    v.filter(|x| x.is_finite() && *x > 0.0)
}

/// bench.js `benchTimings`: the server's `timings` when it has them; per
/// field, else usage over the wall clock (estimated).
fn bench_timings(v: &serde_json::Value, wall_ms: f64) -> Option<Timings> {
    let t = v.get("timings").and_then(|x| x.as_object());
    let u = v.get("usage").and_then(|x| x.as_object());
    let get = |o: Option<&serde_json::Map<String, serde_json::Value>>, k: &str| -> Option<f64> {
        o.and_then(|m| m.get(k)).and_then(|x| x.as_f64())
    };
    let s = wall_ms / 1000.0;
    let mut est = t.map(|m| m.is_empty()).unwrap_or(true);
    let n = ok(get(t, "predicted_n")).or_else(|| ok(get(u, "completion_tokens"))).unwrap_or(0.0) as u64;
    let prompt_n = ok(get(t, "prompt_n")).or_else(|| ok(get(u, "prompt_tokens"))).unwrap_or(0.0) as u64;
    if n == 0 && prompt_n == 0 {
        return None;
    }
    let mut tt = Timings::default();
    let tps = ok(get(t, "predicted_per_second")).unwrap_or_else(|| {
        est = true;
        if n > 0 && s > 0.0 {
            n as f64 / s
        } else {
            0.0
        }
    });
    let prompt_tps = ok(get(t, "prompt_per_second")).unwrap_or_else(|| {
        est = true;
        if prompt_n > 0 && s > 0.0 {
            prompt_n as f64 / s
        } else {
            0.0
        }
    });
    tt.n = n;
    tt.tps = tps;
    tt.prompt_n = prompt_n;
    tt.prompt_tps = prompt_tps;
    tt.draft_n = ok(get(t, "draft_n")).unwrap_or(0.0) as u64;
    tt.accepted = get(t, "draft_n_accepted").unwrap_or(0.0) as u64;
    tt.spec = spec(tt.n, tt.draft_n, tt.accepted);
    tt.est = est;
    Some(tt)
}

fn row_of(id: usize, t: &Timings) -> BenchRow {
    if id == 3 {
        BenchRow { tps: t.prompt_tps, n: t.prompt_n, acc: None, len: None, est: t.est }
    } else {
        BenchRow {
            tps: t.tps,
            n: t.n,
            acc: t.spec.map(|s| s.0),
            len: t.spec.map(|s| s.1),
            est: t.est,
        }
    }
}

// ---- state ----

#[derive(Debug, Clone)]
pub enum RowState {
    Pending,
    Running,
    Done(BenchRow),
}

#[derive(Debug, Clone)]
pub struct State {
    pub rows: Vec<RowState>,
    pub active: bool,
    pub msg: Option<String>,
    pub stop_gen: Arc<AtomicU32>,
    pub gen: u32,
}

impl Default for State {
    fn default() -> Self {
        Self {
            rows: vec![RowState::Pending; 4],
            active: false,
            msg: None,
            stop_gen: Arc::new(AtomicU32::new(0)),
            gen: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub enum Event {
    RowStarted(usize),
    RowDone(usize, BenchRow),
    AllDone(serde_json::Value),
    Failed(String),
    Cancelled,
}

#[derive(Debug, Clone)]
pub enum MsgKind {
    Run,
    Cancel,
    Event(Event),
}

/// The rig the panel runs against (bench.js `getRig`).
pub struct Rig {
    pub model: String,
    pub gpu: String,
    pub cpu: String,
    pub build: String,
    pub ready: bool,
    pub busy: bool,
}

// ---- the run: four sequential posts, cancel between and during ----

pub fn stream(
    cfg: Arc<Mutex<ApiConfig>>,
    stop: Arc<AtomicU32>,
    my_gen: u32,
    rig: Rig,
) -> impl Stream<Item = Event> {
    iced::stream::channel(16, move |mut tx| async move {
        let (base, key) = {
            let c = cfg.lock().unwrap();
            (c.base_url.clone(), c.api_key.clone())
        };
        let local = ApiConfig { base_url: base, api_key: key };
        let Some(client) = crate::api::shared_http_client() else {
            let _ = tx.send(Event::Cancelled).await;
            return;
        };
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let mut results = Vec::new();
        for id in 0..4 {
            if stop.load(Ordering::SeqCst) != my_gen {
                let _ = tx.send(Event::Cancelled).await;
                return;
            }
            let _ = tx.send(Event::RowStarted(id)).await;
            let t0 = Instant::now();
            let body = payload(id, &rig.model, nonce);
            let url = format!("{}/v1/chat/completions", local.base_url.trim_end_matches('/'));
            let mut req = client.post(&url).json(&body);
            if let Some(k) = &local.api_key {
                req = req.bearer_auth(k);
            }
            // cancel lands between fixtures and during the post alike
            let stop_fut = async {
                loop {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    if stop.load(Ordering::SeqCst) != my_gen {
                        return true;
                    }
                }
            };
            let resp = tokio::select! {
                biased;
                _c = stop_fut => {
                    let _ = tx.send(Event::Cancelled).await;
                    return;
                }
                r = req.send() => match r {
                    Ok(r) => r,
                    Err(e) => {
                        let _ = tx.send(Event::Failed(e.to_string())).await;
                        return;
                    }
                },
            };
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if resp.status() == reqwest::StatusCode::UNAUTHORIZED {
                let _ = tx.send(Event::Failed("locked".into())).await;
                return;
            }
            if !resp.status().is_success() {
                let status = resp.status();
                let msg = resp
                    .json::<serde_json::Value>()
                    .await
                    .ok()
                    .and_then(|v| {
                        v.pointer("/error/message")
                            .and_then(|m| m.as_str())
                            .map(|s| s.to_string())
                    });
                let _ = tx
                    .send(Event::Failed(msg.unwrap_or_else(|| format!("HTTP {status}"))))
                    .await;
                return;
            }
            let v: serde_json::Value = match resp.json().await {
                Ok(v) => v,
                Err(e) => {
                    let _ = tx.send(Event::Failed(e.to_string())).await;
                    return;
                }
            };
            match bench_timings(&v, wall_ms) {
                Some(t) => {
                    let row = row_of(id, &t);
                    results.push(row.clone());
                    let _ = tx.send(Event::RowDone(id, row)).await;
                }
                None => {
                    let _ = tx.send(Event::Failed("empty response".into())).await;
                    return;
                }
            }
        }
        let result = serde_json::json!({
            "model": rig.model,
            "gpu": rig.gpu,
            "cpu": rig.cpu,
            "build": rig.build,
            "rows": ORDER
                .iter()
                .enumerate()
                .map(|(i, k)| {
                    (
                        k.to_string(),
                        serde_json::json!({
                            "tps": results[i].tps,
                            "n": results[i].n,
                            "acc": results[i].acc,
                            "len": results[i].len,
                            "est": results[i].est,
                        }),
                    )
                })
                .collect::<serde_json::Map<_, _>>(),
            "at": std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0),
        });
        let _ = tx.send(Event::AllDone(result)).await;
    })
}

pub fn run_task(st: &mut State, cfg: Arc<Mutex<ApiConfig>>, rig: Rig) -> iced::Task<Message> {
    st.gen += 1;
    let my_gen = st.gen;
    let stop = st.stop_gen.clone();
    st.rows = vec![RowState::Pending; 4];
    st.active = true;
    st.msg = None;
    iced::Task::stream(
        stream(cfg, stop, my_gen, rig).map(|ev| Message::Bench(MsgKind::Event(ev))),
    )
}

// ---- the view ----

fn fmt_tps(v: f64, id: usize) -> String {
    if id == 3 {
        format!("{v:.0}")
    } else {
        format!("{v:.1}")
    }
}

pub fn view<'a>(st: &'a State, model: String, gpu: String, ready: bool, busy: bool) -> Element<'a, Message> {
    let mut rows = column![].spacing(6);
    for (i, id) in ORDER.iter().enumerate() {
        let (left, right): (Element<'a, Message>, Element<'a, Message>) = match &st.rows[i] {
            RowState::Pending => (
                text(LABELS[i]).size(13).color(theme::FG_2).into(),
                text("Pending").size(12).color(theme::FG_3).into(),
            ),
            RowState::Running => (
                text(LABELS[i]).size(13).color(theme::FG).into(),
                text("Running…").size(12).color(theme::ACCENT).font(Font::MONOSPACE).into(),
            ),
            RowState::Done(r) => (
                text(LABELS[i]).size(13).color(theme::FG).into(),
                row![
                    text(fmt_tps(r.tps, i)).size(14).color(theme::FG).font(Font::MONOSPACE),
                    text("tok/s").size(11).color(theme::FG_3),
                ]
                .spacing(5)
                .align_y(iced::Alignment::Center)
                .into(),
            ),
        };
        rows = rows.push(
            container(
                row![
                    text(*id).size(11).color(theme::FG_3).font(Font::MONOSPACE).width(56),
                    left,
                    Space::with_width(Length::Fill),
                    right,
                ]
                .spacing(10)
                .align_y(iced::Alignment::Center)
                .padding([7, 10]),
            )
            .width(Length::Fill)
            .style(theme::flat_row_style),
        );
    }

    let act: Element<'a, Message> = if st.active {
        button(text("Cancel").size(13).color(theme::ERR))
            .on_press(Message::Bench(MsgKind::Cancel))
            .padding([8, 16])
            .style(theme::btn_danger)
            .into()
    } else {
        let run_msg = if ready && !busy {
            Some(Message::Bench(MsgKind::Run))
        } else {
            None
        };
        button(text("Run All").size(13).color(theme::ACCENT))
            .on_press_maybe(run_msg)
            .padding([8, 16])
            .style(theme::btn_accent)
            .into()
    };

    let msg = st.msg.clone().unwrap_or_else(|| {
        if !ready {
            "No model is loaded. Pick one from the model menu.".into()
        } else if busy {
            "Wait for the server to be idle".into()
        } else {
            String::new()
        }
    });

    let model_lbl = if model.is_empty() { "-".to_string() } else { model };
    let gpu_lbl = if gpu.is_empty() { "-".to_string() } else { gpu };

    column![
        text("Benchmark").size(20).color(theme::FG),
        row![
            text("Model").size(12).color(theme::FG_3),
            text(model_lbl).size(12).color(theme::FG_2),
            Space::with_width(40),
            text("GPU").size(12).color(theme::FG_3),
            text(gpu_lbl).size(12).color(theme::FG_2),
        ]
        .spacing(8),
        text("Runs four fixed prompts against the loaded model, once. Thinking is off.")
            .size(12)
            .color(theme::FG_3),
        container(rows)
            .width(Length::Fill)
            .style(theme::pane_card_style),
        row![
            text(msg).size(12).color(theme::FG_2),
            Space::with_width(Length::Fill),
            act,
        ]
        .spacing(10)
        .align_y(iced::Alignment::Center),
    ]
    .spacing(14)
    .padding([16, 0])
    .into()
}
