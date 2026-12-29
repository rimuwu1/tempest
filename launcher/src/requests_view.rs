//! The Requests view (`serve/web/monitor.js`): recent requests read as
//! transcripts from `GET /api/monitor` — the left list with status/latency/
//! tok-s badges, the right reader with Read / Tools / Input / Response tabs,
//! refresh and clear (`POST /api/monitor/clear`). Polls while shown, like the
//! web view's 700 ms / 2 s loop.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use iced::futures::{SinkExt, Stream, StreamExt};
use iced::widget::{button, column, container, row, scrollable, text, text_input, Space};
use iced::{Element, Font, Length};

use crate::api::{self, ApiConfig};
use crate::theme;
use crate::Message;

const FOLD: usize = 900; // turns longer than this start folded

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MonView {
    Read,
    Tools,
    Input,
    Response,
}

impl MonView {
    const ALL: [MonView; 4] = [MonView::Read, MonView::Tools, MonView::Input, MonView::Response];
    fn label(self) -> &'static str {
        match self {
            MonView::Read => "Read",
            MonView::Tools => "Tools",
            MonView::Input => "Request",
            MonView::Response => "Response",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MonFilter {
    All,
    Active,
    Errors,
}

impl MonFilter {
    const ALL: [MonFilter; 3] = [MonFilter::All, MonFilter::Active, MonFilter::Errors];
    fn label(self) -> &'static str {
        match self {
            MonFilter::All => "All",
            MonFilter::Active => "Active",
            MonFilter::Errors => "Errors",
        }
    }
}

#[derive(Debug, Clone)]
pub struct State {
    pub records: Vec<serde_json::Value>,
    pub capacity: u64,
    pub in_flight: u64,
    pub selected: Option<String>,
    pub detail: Option<serde_json::Value>,
    pub view: MonView,
    pub filter: MonFilter,
    pub search: String,
    pub active: bool,
    pub picked: bool,
    pub unfolded: HashSet<String>,
    pub foot_err: Option<String>,
    pub stop_gen: Arc<AtomicU32>,
    pub gen: u32,
}

impl Default for State {
    fn default() -> Self {
        Self {
            records: Vec::new(),
            capacity: 0,
            in_flight: 0,
            selected: None,
            detail: None,
            view: MonView::Read,
            filter: MonFilter::All,
            search: String::new(),
            active: false,
            picked: false,
            unfolded: HashSet::new(),
            foot_err: None,
            stop_gen: Arc::new(AtomicU32::new(0)),
            gen: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub enum Event {
    List(serde_json::Value),
    Err(String),
}

#[derive(Debug, Clone)]
pub enum MsgKind {
    Search(String),
    SetFilter(MonFilter),
    SetView(MonView),
    Select(String),
    ToggleFold(String),
    Clear,
    Event(Event),
    Detail(Result<serde_json::Value, String>),
    Cleared,
}

// ---- the poll: GET /api/monitor every 700 ms while live, 2 s otherwise ----

pub fn poll_stream(
    cfg: Arc<Mutex<ApiConfig>>,
    stop: Arc<AtomicU32>,
    my_gen: u32,
) -> impl Stream<Item = Event> {
    iced::stream::channel(8, move |mut tx| async move {
        let Some(client) = api::shared_http_client() else {
            let _ = tx.send(Event::Err("http client unavailable".into())).await;
            return;
        };
        let mut live = false;
        loop {
            if stop.load(Ordering::SeqCst) != my_gen {
                return;
            }
            let (base, key) = {
                let c = cfg.lock().unwrap();
                (c.base_url.clone(), c.api_key.clone())
            };
            let local = ApiConfig { base_url: base, api_key: key };
            match api::monitor_list(client, &local).await {
                Ok(v) => {
                    let recs = v["requests"].as_array().cloned().unwrap_or_default();
                    live = recs.iter().any(|r| {
                        let s = r["state"].as_str().unwrap_or("");
                        s == "queued" || s == "generating"
                    });
                    let _ = tx.send(Event::List(v)).await;
                }
                Err(e) => {
                    let _ = tx.send(Event::Err(e)).await;
                }
            }
            tokio::time::sleep(if live { Duration::from_millis(700) } else { Duration::from_secs(2) })
                .await;
        }
    })
}

pub fn start_task(st: &mut State, cfg: Arc<Mutex<ApiConfig>>) -> iced::Task<Message> {
    st.stop_gen.fetch_add(1, Ordering::SeqCst);
    st.gen += 1;
    let my_gen = st.gen;
    let stop = st.stop_gen.clone();
    st.active = true;
    iced::Task::stream(
        poll_stream(cfg, stop, my_gen).map(|ev| Message::Requests(MsgKind::Event(ev))),
    )
}

pub fn stop(st: &mut State) {
    st.stop_gen.fetch_add(1, Ordering::SeqCst);
    st.active = false;
}

pub fn detail_task(cfg: Arc<Mutex<ApiConfig>>, id: String) -> iced::Task<Message> {
    iced::Task::perform(
        async move {
            let (base, key) = {
                let c = cfg.lock().unwrap();
                (c.base_url.clone(), c.api_key.clone())
            };
            let local = ApiConfig { base_url: base, api_key: key };
            let Some(client) = api::shared_http_client() else {
                return Err("http client unavailable".into());
            };
            api::monitor_detail(client, &local, &id).await
        },
        |res| Message::Requests(MsgKind::Detail(res)),
    )
}

pub fn clear_task(cfg: Arc<Mutex<ApiConfig>>) -> iced::Task<Message> {
    iced::Task::perform(
        async move {
            let (base, key) = {
                let c = cfg.lock().unwrap();
                (c.base_url.clone(), c.api_key.clone())
            };
            let local = ApiConfig { base_url: base, api_key: key };
            let Some(client) = api::shared_http_client() else {
                return Err("http client unavailable".into());
            };
            api::monitor_clear(client, &local).await
        },
        |res| match res {
            Ok(()) => Message::Requests(MsgKind::Cleared),
            Err(e) => Message::Requests(MsgKind::Event(Event::Err(e))),
        },
    )
}

// ---- helpers mirroring monitor.js ----

fn live(r: &serde_json::Value) -> bool {
    let s = r["state"].as_str().unwrap_or("");
    s == "queued" || s == "generating"
}

fn state_color(s: &str) -> iced::Color {
    match s {
        "completed" => theme::FG_3,
        "generating" | "queued" => theme::ACCENT,
        "error" => theme::ERR,
        _ => theme::FG_2,
    }
}

fn wall_s(r: &serde_json::Value) -> f64 {
    r["wallclock_s"].as_f64().unwrap_or(0.0)
}

fn fmt_sec(s: f64) -> String {
    if s < 60.0 {
        format!("{:.2} s", s)
    } else {
        format!("{} m {:02} s", (s / 60.0) as u64, (s % 60.0).round() as u64)
    }
}

fn clock(t: f64) -> String {
    crate::fmt_clock(t)
}

/// monitor.js `counts`: token counts under either API's names.
fn counts(r: &serde_json::Value) -> (Option<u64>, Option<u64>, Option<u64>, Option<f64>) {
    // (prompt, cached, out, rate)
    let u = &r["usage"];
    let t = &r["timings"];
    let prompt = u["prompt_tokens"]
        .as_u64()
        .or_else(|| u["input_tokens"].as_u64());
    let cached = t["cache_n"]
        .as_u64()
        .or_else(|| u["prompt_tokens_details"]["cached_tokens"].as_u64())
        .or_else(|| u["cache_read_input_tokens"].as_u64());
    let out = u["completion_tokens"]
        .as_u64()
        .or_else(|| u["output_tokens"].as_u64());
    let rate = t["predicted_per_second"].as_f64();
    (prompt, cached, out, rate)
}

/// monitor.js `plain`: content as text under either API's shapes.
fn plain(c: &serde_json::Value) -> String {
    match c {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Null => String::new(),
        serde_json::Value::Array(items) => items
            .iter()
            .map(|p| {
                let ty = p["type"].as_str().unwrap_or("");
                if ty == "text" || ty == "input_text" || ty == "output_text" {
                    p["text"].as_str().unwrap_or("").to_string()
                } else if ty == "tool_result" || ty == "function_call_output" {
                    plain(&p["content"])
                } else if ty == "tool_use" {
                    format!("{}({})", p["name"].as_str().unwrap_or(""), pretty(&p["input"]))
                } else if ty.contains("image") {
                    "[image]".into()
                } else {
                    pretty(p)
                }
            })
            .collect::<Vec<_>>()
            .join("\n\n"),
        other => pretty(other),
    }
}

fn pretty(v: &serde_json::Value) -> String {
    serde_json::to_string_pretty(v).unwrap_or_else(|_| v.to_string())
}

/// monitor.js `args`/`call`: a tool call's arguments as text.
fn call(name: &str, raw: &serde_json::Value) -> String {
    let args = if let serde_json::Value::String(s) = raw {
        serde_json::from_str::<serde_json::Value>(s)
            .map(|v| pretty(&v))
            .unwrap_or_else(|_| s.clone())
    } else {
        plain(raw)
    };
    [name, args.as_str()]
        .iter()
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

/// monitor.js `turns`: the conversation the client sent, as (role, text).
fn turns(d: &serde_json::Value) -> Option<Vec<(String, String)>> {
    let req = serde_json::from_str::<serde_json::Value>(d["input"].as_str()?).ok()?;
    let mut out: Vec<(String, String)> = Vec::new();
    if let Some(sys) = req.get("system") {
        let t = plain(sys);
        if !t.is_empty() {
            out.push(("system".into(), t));
        }
    }
    if let Some(ins) = req.get("instructions") {
        let t = plain(ins);
        if !t.is_empty() {
            out.push(("system".into(), t));
        }
    }
    let msgs: Vec<serde_json::Value> = if let Some(m) = req["messages"].as_array() {
        m.clone()
    } else if let serde_json::Value::String(s) = &req["input"] {
        vec![serde_json::json!({ "role": "user", "content": s })]
    } else if let Some(m) = req["input"].as_array() {
        m.clone()
    } else {
        Vec::new()
    };
    for m in &msgs {
        let ty = m["type"].as_str().unwrap_or("");
        if ty == "function_call" {
            out.push(("tool call".into(), call(m["name"].as_str().unwrap_or(""), &m["arguments"])));
            continue;
        }
        if ty == "function_call_output" {
            out.push(("tool result".into(), plain(&m["output"])));
            continue;
        }
        let role = m["role"]
            .as_str()
            .or_else(|| m["type"].as_str())
            .unwrap_or("message")
            .to_string();
        if role == "tool" {
            out.push(("tool result".into(), plain(&m["content"])));
            continue;
        }
        if let Some(blocks) = m["content"].as_array() {
            let mut text = Vec::new();
            for p in blocks {
                let pty = p["type"].as_str().unwrap_or("");
                if pty == "tool_use" {
                    if !text.is_empty() {
                        out.push((role.clone(), text.join("\n\n")));
                        text.clear();
                    }
                    out.push(("tool call".into(), call(p["name"].as_str().unwrap_or(""), &p["input"])));
                } else if pty == "tool_result" {
                    if !text.is_empty() {
                        out.push((role.clone(), text.join("\n\n")));
                        text.clear();
                    }
                    out.push(("tool result".into(), plain(&p["content"])));
                } else {
                    text.push(plain(&serde_json::json!([p])));
                }
            }
            if !text.is_empty() {
                out.push((role.clone(), text.join("\n\n")));
            }
        } else {
            let t = plain(&m["content"]);
            if !t.is_empty() {
                out.push((role, t));
            }
        }
        for tc in m["tool_calls"].as_array().cloned().unwrap_or_default() {
            out.push((
                "tool call".into(),
                call(
                    tc["function"]["name"].as_str().unwrap_or(""),
                    &tc["function"]["arguments"],
                ),
            ));
        }
    }
    if let serde_json::Value::String(p) = &req["prompt"] {
        if !p.is_empty() {
            out.push(("prompt".into(), p.clone()));
        }
    }
    out.retain(|(_, t)| !t.is_empty());
    Some(out)
}

fn fold_text(key: &str, text: &str, unfolded: &HashSet<String>) -> (String, bool) {
    if text.chars().count() > FOLD && !unfolded.contains(key) {
        let head: String = text.chars().take(FOLD).collect();
        (format!("{head}…"), true)
    } else {
        (text.to_string(), false)
    }
}

// ---- the view ----

fn tab_btn(v: MonView, current: MonView, count: Option<usize>) -> Element<'static, Message> {
    let active = v == current;
    let label = match count {
        Some(n) if v == MonView::Tools => format!("{} ({n})", v.label()),
        _ => v.label().to_string(),
    };
    button(
        text(label)
            .size(12)
            .color(if active { theme::FG } else { theme::FG_3 }),
    )
    .on_press(Message::Requests(MsgKind::SetView(v)))
    .padding([6, 10])
    .style(theme::btn_subtab(active))
    .into()
}

pub fn view(st: &State) -> Element<'_, Message> {
    // ---- the list ----
    let q = st.search.trim().to_lowercase();
    let shown: Vec<&serde_json::Value> = st
        .records
        .iter()
        .filter(|r| {
            let hay = format!(
                "{} {} {}",
                r["id"].as_str().unwrap_or(""),
                r["path"].as_str().unwrap_or(""),
                r["model"].as_str().unwrap_or("")
            )
            .to_lowercase();
            hay.contains(&q)
                && (st.filter == MonFilter::All
                    || (st.filter == MonFilter::Active && live(r))
                    || (st.filter == MonFilter::Errors && r["state"].as_str() == Some("error")))
        })
        .collect();

    let n_all = st.records.len();
    let n_active = st.records.iter().filter(|r| live(r)).count();
    let n_err = st
        .records
        .iter()
        .filter(|r| r["state"].as_str() == Some("error"))
        .count();

    let mut list = column![].spacing(2);
    if shown.is_empty() {
        list = list.push(
            container(
                text(if n_all > 0 { "No request matches." } else { "No requests yet. Calls to the API show up here as they happen." })
                    .size(12)
                    .color(theme::FG_3),
            )
            .padding(10),
        );
    }
    for r in shown {
        let id = r["id"].as_str().unwrap_or("").to_string();
        let path = r["path"].as_str().unwrap_or("").to_string();
        let state = r["state"].as_str().unwrap_or("").to_string();
        let selected = st.selected.as_deref() == Some(id.as_str());
        let (_, _, _, rate) = counts(r);
        let right: Element<'_, Message> = if state == "completed" {
            text(fmt_sec(wall_s(r))).size(11).color(theme::FG_3).font(Font::MONOSPACE).into()
        } else {
            text(if state == "error" {
                format!("HTTP {} error", r["http_status"].as_u64().unwrap_or(0))
            } else {
                state.clone()
            })
            .size(11)
            .color(state_color(&state))
            .into()
        };
        let meta = [
            clock(r["started_at"].as_f64().unwrap_or(0.0)),
            if state == "error" {
                format!("HTTP {}", r["http_status"].as_u64().unwrap_or(0))
            } else if let Some(rate) = rate {
                format!("{} tok/s", rate.round() as i64)
            } else {
                String::new()
            },
        ]
        .iter()
        .filter(|s| !s.is_empty())
        .cloned()
        .collect::<Vec<_>>()
        .join(" · ");
        list = list.push(
            button(
                column![
                    row![
                        text(path).size(12).color(if selected { theme::FG } else { theme::FG_2 }),
                        Space::with_width(Length::Fill),
                        right,
                    ]
                    .spacing(8),
                    text(meta).size(10).color(theme::FG_3).font(Font::MONOSPACE),
                ]
                .spacing(3)
                .width(Length::Fill),
            )
            .on_press(Message::Requests(MsgKind::Select(id)))
            .width(Length::Fill)
            .padding([7, 10])
            .style(move |_: &iced::Theme, status: button::Status| button::Style {
                background: Some(
                    (if selected {
                        theme::SURFACE_ALT
                    } else if matches!(status, button::Status::Hovered) {
                        theme::SURFACE
                    } else {
                        iced::Color::TRANSPARENT
                    })
                        .into(),
                ),
                border: iced::Border {
                    color: if selected { theme::ACCENT } else { iced::Color::TRANSPARENT },
                    width: if selected { 1.0 } else { 0.0 },
                    radius: 4.0.into(),
                },
                text_color: theme::FG_2,
                ..Default::default()
            }),
        );
    }

    let mut filters = row![].spacing(4);
    for f in MonFilter::ALL {
        let n = match f {
            MonFilter::All => n_all,
            MonFilter::Active => n_active,
            MonFilter::Errors => n_err,
        };
        let label = if n > 0 { format!("{} {}", f.label(), n) } else { f.label().to_string() };
        filters = filters.push({
            let active = st.filter == f;
            button(
                text(label)
                    .size(11)
                    .color(if active { theme::ACCENT } else { theme::FG_3 }),
            )
            .on_press(Message::Requests(MsgKind::SetFilter(f)))
            .padding([4, 8])
            .style(theme::btn_subtab(active))
        });
    }

    let left = column![
        text_input("Filter by id, path or model", &st.search)
            .on_input(|v| Message::Requests(MsgKind::Search(v)))
            .padding([6, 10])
            .width(Length::Fill),
        filters,
        scrollable(list).height(Length::Fill),
        container(
            text(match &st.foot_err {
                Some(e) => e.clone(),
                None => format!(
                    "{} of {} kept in memory until the server restarts{}",
                    n_all,
                    st.capacity,
                    if st.in_flight > 0 { format!(" · {} in flight", st.in_flight) } else { String::new() }
                ),
            })
            .size(10)
            .color(theme::FG_3)
            .font(Font::MONOSPACE),
        )
        .padding([6, 2]),
    ]
    .spacing(6)
    .width(300);

    // ---- the reader ----
    let right: Element<'_, Message> = match &st.detail {
        None => container(
            text(
                if !st.records.is_empty() {
                    "Pick a request to read its prompt, thinking and answer."
                } else {
                    ""
                },
            )
            .size(12)
            .color(theme::FG_3),
        )
        .width(Length::Fill)
        .height(Length::Fill)
        .center_x(Length::Fill)
        .center_y(Length::Fill)
        .into(),
        Some(d) => {
            let path = d["path"].as_str().unwrap_or("").to_string();
            let model = d["model"].as_str().unwrap_or("").to_string();
            let state = d["state"].as_str().unwrap_or("").to_string();
            let tools_n = d["tools"].as_array().map(|a| a.len()).unwrap_or(0);

            let mut tabs = row![].spacing(2);
            for v in MonView::ALL {
                tabs = tabs.push(tab_btn(v, st.view, if v == MonView::Tools { Some(tools_n) } else { None }));
            }

            let body: Element<'_, Message> = match st.view {
                MonView::Read => read_view(d, &st.unfolded),
                MonView::Tools => tools_view(d),
                _ => raw_view(d, st.view == MonView::Input),
            };

            let colophon = colophon(d);
            let side = side_view(d);

            column![
                row![
                    text(format!("POST {path}")).size(13).color(theme::FG).font(Font::MONOSPACE),
                    Space::with_width(Length::Fill),
                    text(model).size(12).color(theme::FG_2),
                    text(state.clone()).size(11).color(state_color(&state)),
                ]
                .spacing(10)
                .align_y(iced::Alignment::Center),
                tabs,
                container(row![
                    scrollable(body).height(Length::Fill),
                    container(side).width(220).padding(theme::pad(0.0, 0.0, 0.0, 12.0)),
                ]
                .spacing(12))
                .width(Length::Fill)
                .height(Length::Fill),
                text(colophon).size(11).color(theme::FG_3),
            ]
            .spacing(8)
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
        }
    };

    let foot_btn = button(
        text("Clear all").size(11).color(theme::FG_3),
    )
    .on_press(Message::Requests(MsgKind::Clear))
    .padding([4, 8])
    .style(theme::btn_quiet);

    row![
        container(left).width(300).height(Length::Fill).padding(theme::pad(0.0, 12.0, 0.0, 0.0)),
        container(right).width(Length::Fill).height(Length::Fill).padding(theme::pad(0.0, 0.0, 0.0, 12.0)),
        container(foot_btn).align_y(iced::Alignment::End).padding(theme::pad(0.0, 0.0, 8.0, 0.0)),
    ]
    .spacing(0)
    .height(Length::Fill)
    .into()
}

fn read_view<'a>(d: &'a serde_json::Value, unfolded: &HashSet<String>) -> Element<'a, Message> {
    let mut col = column![].spacing(10);
    let id = d["id"].as_str().unwrap_or("");
    let generating = d["state"].as_str() == Some("generating");
    match turns(d) {
        None => col = col.push(
            text("The request body was cut short, so it can't be read as a conversation; see Request.")
                .size(12)
                .color(theme::FG_3),
        ),
        Some(ts) => {
            for (i, (role, turn_text)) in ts.iter().enumerate() {
                let key = format!("{id}:{i}");
                let (shown, folded) = fold_text(&key, turn_text, unfolded);
                let mut block = column![
                    text(role.clone()).size(11).color(theme::FG_3).font(Font::MONOSPACE),
                    text(shown).size(13).color(theme::FG),
                ]
                .spacing(3);
                if folded {
                    block = block.push(
                        button(
                            text(format!(
                                "Show all {} characters",
                                turn_text.chars().count()
                            ))
                            .size(11)
                            .color(theme::ACCENT),
                        )
                        .on_press(Message::Requests(MsgKind::ToggleFold(key)))
                        .padding([3, 6])
                        .style(theme::btn_quiet),
                    );
                }
                col = col.push(block);
            }
        }
    }
    if let Some(err) = d["error"].as_object() {
        col = col.push(
            column![
                text("error").size(11).color(theme::ERR).font(Font::MONOSPACE),
                text(err["message"].as_str().unwrap_or("").to_string())
                    .size(13)
                    .color(theme::FG),
            ]
            .spacing(3),
        );
    }
    let reasoning = d["reasoning"].as_str().unwrap_or("");
    if !reasoning.is_empty() {
        let key = format!("{id}:think");
        let (shown, folded) = fold_text(&key, reasoning, unfolded);
        let mut block = column![
            text(if generating && d["output"].as_str().unwrap_or("").is_empty() {
                "thinking…".to_string()
            } else {
                "thinking".to_string()
            })
            .size(11)
            .color(if generating && d["output"].as_str().unwrap_or("").is_empty() {
                theme::ACCENT
            } else {
                theme::FG_3
            })
            .font(Font::MONOSPACE),
            text(shown).size(13).color(theme::FG_2),
        ]
        .spacing(3);
        if folded {
            block = block.push(
                button(
                    text(format!("Show all {} characters", reasoning.chars().count()))
                        .size(11)
                        .color(theme::ACCENT),
                )
                .on_press(Message::Requests(MsgKind::ToggleFold(key)))
                .padding([3, 6])
                .style(theme::btn_quiet),
            );
        }
        col = col.push(block);
    }
    let output = d["output"].as_str().unwrap_or("");
    if !output.is_empty() {
        let key = format!("{id}:out");
        let (shown, folded) = fold_text(&key, output, unfolded);
        let mut block = column![
            text(if generating { "answer…" } else { "answer" })
                .size(11)
                .color(if generating { theme::ACCENT } else { theme::FG_3 })
                .font(Font::MONOSPACE),
            text(shown).size(13).color(theme::FG),
        ]
        .spacing(3);
        if folded {
            block = block.push(
                button(
                    text(format!("Show all {} characters", output.chars().count()))
                        .size(11)
                        .color(theme::ACCENT),
                )
                .on_press(Message::Requests(MsgKind::ToggleFold(key)))
                .padding([3, 6])
                .style(theme::btn_quiet),
            );
        }
        col = col.push(block);
    }
    for (i, c) in d["tool_calls"].as_array().cloned().unwrap_or_default().iter().enumerate() {
        let name = c["name"].as_str().unwrap_or("");
        let args = c["arguments"].as_str().unwrap_or("");
        let key = format!("{id}:call{i}");
        let call_text = call(name, &serde_json::Value::String(args.to_string()));
        let (shown, folded) = fold_text(&key, &call_text, unfolded);
        let mut block = column![
            text("tool call").size(11).color(theme::FG_3).font(Font::MONOSPACE),
            text(shown).size(12).color(theme::FG_2).font(Font::MONOSPACE),
        ]
        .spacing(3);
        if folded {
            block = block.push(
                button(
                    text(format!("Show all {} characters", call_text.chars().count()))
                        .size(11)
                        .color(theme::ACCENT),
                )
                .on_press(Message::Requests(MsgKind::ToggleFold(key)))
                .padding([3, 6])
                .style(theme::btn_quiet),
            );
        }
        col = col.push(block);
    }
    if d["output"].as_str().unwrap_or("").is_empty()
        && d["tool_calls"].as_array().map(|a| a.is_empty()).unwrap_or(true)
        && live(d)
        && d["reasoning"].as_str().unwrap_or("").is_empty()
    {
        col = col.push(
            column![
                text(d["state"].as_str().unwrap_or("")).size(11).color(theme::ACCENT).font(Font::MONOSPACE),
                text("Waiting for the first token.").size(12).color(theme::FG_3),
            ]
            .spacing(3),
        );
    }
    col.into()
}

fn tools_view<'a>(d: &'a serde_json::Value) -> Element<'a, Message> {
    let tools = d["tools"].as_array().cloned().unwrap_or_default();
    if tools.is_empty() {
        return text("This request offered no tools.").size(12).color(theme::FG_3).into();
    }
    let mut col = column![].spacing(10);
    for t in &tools {
        let mut block = column![
            text(t["name"].as_str().unwrap_or("").to_string())
                .size(13)
                .color(theme::FG)
                .font(Font::MONOSPACE),
        ]
        .spacing(3);
        if let Some(desc) = t["description"].as_str() {
            if !desc.is_empty() {
                block = block.push(text(desc.to_string()).size(12).color(theme::FG_2));
            }
        }
        let params = t["params"].as_array().cloned().unwrap_or_default();
        if params.is_empty() {
            block = block.push(text("No parameters.").size(11).color(theme::FG_3));
        } else {
            for p in &params {
                let req = if p["required"].as_bool().unwrap_or(false) { "required" } else { "optional" };
                block = block.push(
                    row![
                        text(p["name"].as_str().unwrap_or("").to_string())
                            .size(11)
                            .color(theme::FG_2)
                            .font(Font::MONOSPACE),
                        text(format!(
                            "{} · {}",
                            p["type"].as_str().unwrap_or(""),
                            req
                        ))
                        .size(11)
                        .color(theme::FG_3),
                    ]
                    .spacing(8),
                );
            }
        }
        col = col.push(block);
    }
    col.into()
}

fn raw_view<'a>(d: &'a serde_json::Value, input: bool) -> Element<'a, Message> {
    if input {
        let note = if d["input_truncated"].as_bool().unwrap_or(false) {
            "The body as it arrived, cut short in this view."
        } else {
            "The body as it arrived."
        };
        return column![
            text(note).size(11).color(theme::FG_3),
            text(d["input"].as_str().unwrap_or("").to_string())
                .size(12)
                .color(theme::FG_2)
                .font(Font::MONOSPACE),
        ]
        .spacing(6)
        .into();
    }
    let resp = d["response"].as_str().unwrap_or("");
    if resp.is_empty() {
        let note = if d["stream"].as_bool().unwrap_or(false) {
            "Streamed: the reply went out as events and has no single body. The text is under Read."
        } else {
            "Written when the request finishes."
        };
        return text(note).size(12).color(theme::FG_3).into();
    }
    let body = serde_json::from_str::<serde_json::Value>(resp)
        .map(|v| pretty(&v))
        .unwrap_or_else(|_| resp.to_string());
    let note = if d["response_truncated"].as_bool().unwrap_or(false) {
        "The JSON body the server replied with, cut short in this view."
    } else {
        "The JSON body the server replied with."
    };
    column![
        text(note).size(11).color(theme::FG_3),
        text(body).size(12).color(theme::FG_2).font(Font::MONOSPACE),
    ]
    .spacing(6)
    .into()
}

fn fmt_ms(s: f64) -> String {
    if s < 1.0 {
        format!("{} ms", (s * 1000.0).round() as i64)
    } else {
        format!("{:.2} s", s)
    }
}

fn colophon(d: &serde_json::Value) -> String {
    let state = d["state"].as_str().unwrap_or("");
    let (_, _, out, rate) = counts(d);
    let mut parts = Vec::new();
    if state == "error" {
        return format!(
            "Refused with HTTP {} after {}.",
            d["http_status"].as_u64().unwrap_or(0),
            fmt_ms(wall_s(d))
        );
    }
    parts.push(if live(d) {
        format!("Running for {}.", fmt_sec(wall_s(d)))
    } else {
        format!("Answered in {}.", fmt_sec(wall_s(d)))
    });
    if let Some(ft) = d["first_token_s"].as_f64() {
        parts.push(format!("The first token came after {}.", fmt_ms(ft)));
    }
    if let (Some(o), Some(r)) = (out, rate) {
        parts.push(format!("Then {o} tokens at {} tok/s.", r.round() as i64));
    }
    if !live(d) {
        parts.push(format!(
            "{}HTTP {}.",
            if d["stream"].as_bool().unwrap_or(false) { "Streamed, " } else { "Sent as one JSON body, " },
            d["http_status"].as_u64().unwrap_or(0)
        ));
    }
    parts.join(" ")
}

fn side_view<'a>(d: &'a serde_json::Value) -> Element<'a, Message> {
    let (_, cached, out, rate) = counts(d);
    let prompt = counts(d).0;
    let row = |k: &str, v: String| -> Element<'static, Message> {
        row![
            text(k.to_string()).size(11).color(theme::FG_3).width(90),
            text(v).size(11).color(theme::FG_2).font(Font::MONOSPACE),
        ]
        .spacing(6)
        .into()
    };
    column![
        row("First token", d["first_token_s"].as_f64().map(fmt_ms).unwrap_or_else(|| "–".into())),
        row(
            "Decode",
            rate.map(|r| format!("{} tok/s", r.round() as i64)).unwrap_or_else(|| "–".into())
        ),
        row(
            "Prompt",
            prompt.map(|p| match cached {
                Some(c) if c > 0 => format!("{p} ({c} cached)"),
                _ => format!("{p}"),
            }).unwrap_or_else(|| "–".into())
        ),
        row(
            "Output",
            out.map(|o| format!("{o}")).unwrap_or_else(|| "–".into())
        ),
        row("Wall clock", fmt_sec(wall_s(d))),
        row(
            "Status",
            d["http_status"]
                .as_u64()
                .map(|s| s.to_string())
                .unwrap_or_else(|| if live(d) { "pending".into() } else { "–".into() }),
        ),
        row("Format", d["response_format"].as_str().unwrap_or("text").to_string()),
        row("Request", d["id"].as_str().unwrap_or("–").to_string()),
    ]
    .spacing(5)
    .into()
}
