//! The chat drawer (`serve/web/chat.js`): one conversation streamed from
//! `POST /v1/chat/completions` with `stream: true`. Markdown is rendered with
//! pulldown-cmark (headings as one bold line, code fences with a language
//! label, raw HTML shown as text), the reply's thinking folds into a
//! collapsible block, tool calls into collapsible rows, and each finished
//! assistant message carries a stat line (tok/s, TTFT, tokens, draft accept).
//! Controls: clear, system prompt, temperature, reasoning effort, Stop.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use iced::futures::{SinkExt, Stream, StreamExt};
use iced::widget::text::Span;
use iced::widget::{
    button, column, container, pick_list, row, scrollable, text, text_input, Space,
};
use iced::{Element, Font, Length, Task};
use pulldown_cmark::{CodeBlockKind, Event as PdEvent, Parser, Tag, TagEnd};

use crate::api::{self, ApiConfig};
use crate::theme;
use crate::Message;

const EFFORTS: [&str; 5] = ["", "low", "medium", "high", "xhigh"];

// ---- state ----

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Role {
    #[default]
    User,
    Assistant,
}

#[derive(Debug, Clone)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
    pub open: bool,
}

#[derive(Debug, Clone, Default)]
pub struct Stats {
    pub tokens: Option<u64>,
    pub rate: Option<f64>,
    pub ttft: Option<f64>,
    pub draft_acc: Option<f64>,
}

#[derive(Debug, Clone, Default)]
pub struct Msg {
    pub role: Role,
    pub content: String,
    pub reasoning: String,
    pub think_open: bool,
    pub tool_calls: Vec<ToolCall>,
    pub stats: Option<Stats>,
    pub error: Option<String>,
    pub stopped: bool,
}

#[derive(Debug, Clone)]
pub enum Event {
    Delta { content: String, reasoning: String },
    ToolDelta { index: usize, id: String, name: String, args: String },
    Done(Stats),
    Err(String),
    Stopped,
}

#[derive(Debug, Clone)]
pub struct State {
    pub msgs: Vec<Msg>,
    pub input: String,
    pub think: bool,
    pub effort: String,
    pub temp: String,
    pub sys: String,
    pub streaming: bool,
    pub stop_gen: Arc<AtomicU32>,
    pub gen: u32,
}

impl Default for State {
    fn default() -> Self {
        Self {
            msgs: Vec::new(),
            input: String::new(),
            think: true,
            effort: String::new(),
            temp: String::new(),
            sys: String::new(),
            streaming: false,
            stop_gen: Arc::new(AtomicU32::new(0)),
            gen: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub enum MsgKind {
    InputChanged(String),
    TempChanged(String),
    EffortChanged(String),
    SysChanged(String),
    Send,
    Stop,
    Clear,
    ToggleThink,
    ToggleThinkBlock(usize),
    ToggleTool(usize, usize),
    Event(Event),
}

// ---- the stream: one POST /v1/chat/completions, SSE frames in, deltas out ----

pub fn stream(
    cfg: Arc<Mutex<ApiConfig>>,
    stop: Arc<AtomicU32>,
    my_gen: u32,
    body: serde_json::Value,
) -> impl Stream<Item = Event> {
    iced::stream::channel(32, move |mut tx| async move {
        let (base, key) = {
            let c = cfg.lock().unwrap();
            (c.base_url.clone(), c.api_key.clone())
        };
        let local = ApiConfig { base_url: base, api_key: key };
        let Some(client) = api::shared_http_client() else {
            let _ = tx.send(Event::Stopped).await;
            return;
        };
        let t0 = Instant::now();
        let mut first: Option<Instant> = None;
        let mut end = t0;
        let mut chunks: u64 = 0;
        let mut usage_tokens: Option<u64> = None;
        let mut rate: Option<f64> = None;
        let mut ttft: Option<f64> = None;
        let mut draft_acc: Option<f64> = None;

        match api::post_sse(client, &local, "/v1/chat/completions", body).await {
            Ok(frames) => {
                let mut frames = Box::pin(frames);
                loop {
                    if stop.load(Ordering::SeqCst) != my_gen {
                        let _ = tx.send(Event::Stopped).await;
                        return;
                    }
                    match frames.next().await {
                        Some(Ok(v)) => {
                            if let Some(n) = v["usage"]["completion_tokens"].as_u64() {
                                usage_tokens = Some(n);
                            }
                            if let Some(t) = v["timings"].as_object() {
                                if let Some(p) = t.get("predicted_per_second").and_then(|x| x.as_f64()) {
                                    if p > 0.0 {
                                        rate = Some(p);
                                    }
                                }
                                if let Some(p) = t.get("prompt_ms").and_then(|x| x.as_f64()) {
                                    if p >= 0.0 {
                                        ttft = Some(p);
                                    }
                                }
                                let dn = t.get("draft_n").and_then(|x| x.as_f64()).unwrap_or(0.0);
                                let da = t.get("draft_n_accepted").and_then(|x| x.as_f64()).unwrap_or(0.0);
                                if dn > 0.0 {
                                    draft_acc = Some(100.0 * da / dn);
                                }
                            }
                            let delta = &v["choices"][0]["delta"];
                            let rc = delta["reasoning_content"]
                                .as_str()
                                .or_else(|| delta["reasoning"].as_str())
                                .unwrap_or("");
                            let ct = delta["content"].as_str().unwrap_or("");
                            let has_tools = delta["tool_calls"].is_array();
                            if rc.is_empty() && ct.is_empty() && !has_tools {
                                continue;
                            }
                            if first.is_none() {
                                first = Some(Instant::now());
                            }
                            end = Instant::now();
                            chunks += 1;
                            if !rc.is_empty() || !ct.is_empty() {
                                let _ = tx
                                    .send(Event::Delta {
                                        content: ct.to_string(),
                                        reasoning: rc.to_string(),
                                    })
                                    .await;
                            }
                            if let Some(parts) = delta["tool_calls"].as_array() {
                                for p in parts {
                                    let index = p["index"].as_u64().unwrap_or(0) as usize;
                                    let id = p["id"].as_str().unwrap_or("").to_string();
                                    let name = p["function"]["name"].as_str().unwrap_or("").to_string();
                                    let args = p["function"]["arguments"].as_str().unwrap_or("").to_string();
                                    let _ = tx
                                        .send(Event::ToolDelta { index, id, name, args })
                                        .await;
                                }
                            }
                        }
                        Some(Err(())) | None => break,
                    }
                }
            }
            Err(e) => {
                let _ = tx.send(Event::Err(e)).await;
                return;
            }
        }

        let n = usage_tokens.unwrap_or(chunks);
        let mut stats = Stats::default();
        if n > 0 {
            stats.tokens = Some(n);
        }
        match rate {
            Some(r) => stats.rate = Some(r),
            None => {
                if let Some(f) = first {
                    if n > 1 {
                        let dt = (end - f).as_secs_f64();
                        if dt > 0.0 {
                            stats.rate = Some((n - 1) as f64 / dt);
                        }
                    }
                }
            }
        }
        if ttft.is_none() {
            if let Some(f) = first {
                stats.ttft = Some((f - t0).as_secs_f64() * 1000.0);
            }
        }
        stats.draft_acc = draft_acc;
        let _ = tx.send(Event::Done(stats)).await;
    })
}

/// The request body, mirroring `chat.js` `streamOnce`: stream + usage,
/// `enable_thinking` (and `reasoning_effort: "none"` when off), temperature
/// when it parses, and the system prompt first.
pub fn build_body(
    model: &str,
    msgs: &[Msg],
    sys: &str,
    temp: &str,
    think: bool,
    effort: &str,
) -> serde_json::Value {
    let mut messages = Vec::new();
    if !sys.trim().is_empty() {
        messages.push(serde_json::json!({ "role": "system", "content": sys }));
    }
    for m in msgs {
        match m.role {
            Role::User => messages.push(serde_json::json!({ "role": "user", "content": m.content })),
            Role::Assistant => {
                if m.content.trim().is_empty() && m.tool_calls.is_empty() {
                    continue;
                }
                messages.push(serde_json::json!({ "role": "assistant", "content": m.content }));
            }
        }
    }
    let mut kwargs = serde_json::json!({ "enable_thinking": think });
    if !think {
        kwargs["reasoning_effort"] = serde_json::json!("none");
    } else if !effort.is_empty() {
        kwargs["reasoning_effort"] = serde_json::json!(effort);
    }
    let mut body = serde_json::json!({
        "model": model,
        "stream": true,
        "stream_options": { "include_usage": true },
        "messages": messages,
        "chat_template_kwargs": kwargs,
    });
    if let Ok(t) = temp.trim().parse::<f64>() {
        if t.is_finite() {
            body["temperature"] = serde_json::json!(t);
        }
    }
    body
}

// ---- markdown: pulldown-cmark in, iced widgets out (chat.js CHAT_MD) ----

fn bold_font() -> Font {
    Font { weight: iced::font::Weight::Bold, ..Font::DEFAULT }
}
fn italic_font() -> Font {
    Font { style: iced::font::Style::Italic, ..Font::DEFAULT }
}
fn bold_italic_font() -> Font {
    Font {
        weight: iced::font::Weight::Bold,
        style: iced::font::Style::Italic,
        ..Font::DEFAULT
    }
}

/// Render markdown to a column of blocks. Raw HTML shows as text, links keep
/// their text in the accent colour, headings draw as one bold line, tables
/// become monospace rows.
pub fn md(src: &str) -> Element<'static, Message> {
    let parser = Parser::new(src);
    let mut col = column![].spacing(8);
    let mut blocks = 0usize;
    let mut spans: Vec<Span<'static, Message>> = Vec::new();
    let mut plain = String::new();
    let mut bold = false;
    let mut italic = false;
    let mut code = false;
    let mut link = false;
    let mut list_depth = 0usize;
    let mut in_code = false;
    let mut code_lang = String::new();
    let mut code_text = String::new();
    let mut in_table = false;
    let mut table_rows: Vec<String> = Vec::new();
    let mut table_cell = String::new();

    // flush the accumulated inline spans as one paragraph block
    macro_rules! flush_inline {
        () => {{
            if in_table {
                table_cell.push_str(&plain);
                plain.clear();
                spans.clear();
            } else if !spans.is_empty() {
                col = col.push(iced::widget::rich_text::<Message, _, _>(spans.clone()).size(13.0));
                blocks += 1;
                spans.clear();
                plain.clear();
            }
        }};
    }

    for ev in parser {
        match ev {
            PdEvent::Start(Tag::Paragraph) => {
                spans.clear();
                plain.clear();
                bold = false; italic = false; code = false; link = false;
            }
            PdEvent::End(TagEnd::Paragraph) => {
                flush_inline!();
            }
            PdEvent::Start(Tag::Heading { .. }) => {
                spans.clear();
                plain.clear();
                bold = true;
            }
            PdEvent::End(TagEnd::Heading(_)) => {
                flush_inline!();
                bold = false;
            }
            PdEvent::Start(Tag::CodeBlock(kind)) => {
                in_code = true;
                code_text.clear();
                code_lang = match kind {
                    CodeBlockKind::Fenced(l) => l.split_whitespace().next().unwrap_or("").to_string(),
                    CodeBlockKind::Indented => String::new(),
                };
            }
            PdEvent::End(TagEnd::CodeBlock) => {
                in_code = false;
                let lang = code_lang.clone();
                let mut body = column![].spacing(4);
                if !lang.is_empty() {
                    body = body.push(text(lang).size(11).color(theme::FG_3).font(Font::MONOSPACE));
                }
                body = body.push(
                    text(code_text.clone()).size(12).color(theme::FG).font(Font::MONOSPACE),
                );
                col = col.push(
                    container(body)
                        .width(Length::Fill)
                        .padding([8, 10])
                        .style(theme::log_pane_style),
                );
                blocks += 1;
                code_text.clear();
            }
            PdEvent::Start(Tag::List(_)) => list_depth += 1,
            PdEvent::End(TagEnd::List(_)) => list_depth = list_depth.saturating_sub(1),
            PdEvent::Start(Tag::Item) => {
                spans.clear();
                plain.clear();
                bold = false; italic = false; code = false; link = false;
            }
            PdEvent::End(TagEnd::Item) => {
                if !in_table && !spans.is_empty() {
                    let indent = "  ".repeat(list_depth.saturating_sub(1));
                    spans.insert(
                        0,
                        iced::widget::span(format!("{indent}\u{2022} ")).color(theme::FG_3),
                    );
                }
                flush_inline!();
            }
            PdEvent::Start(Tag::Strong) => bold = true,
            PdEvent::End(TagEnd::Strong) => bold = false,
            PdEvent::Start(Tag::Emphasis) => italic = true,
            PdEvent::End(TagEnd::Emphasis) => italic = false,
            PdEvent::Start(Tag::Link { .. }) => link = true,
            PdEvent::End(TagEnd::Link) => link = false,
            PdEvent::Text(t) => {
                if in_code {
                    code_text.push_str(&t);
                } else {
                    let f = if code {
                        Font::MONOSPACE
                    } else if bold && italic {
                        bold_italic_font()
                    } else if bold {
                        bold_font()
                    } else if italic {
                        italic_font()
                    } else {
                        Font::DEFAULT
                    };
                    let color = if link { theme::ACCENT } else { theme::FG };
                    spans.push(iced::widget::span(t.to_string()).font(f).color(color));
                    plain.push_str(&t);
                }
            }
            PdEvent::Code(t) => {
                spans.push(
                    iced::widget::span(t.to_string())
                        .font(Font::MONOSPACE)
                        .color(theme::FG),
                );
                plain.push_str(&t);
            }
            PdEvent::SoftBreak | PdEvent::HardBreak => {
                if in_code {
                    code_text.push('\n');
                } else {
                    spans.push(iced::widget::span(" ").color(theme::FG));
                    plain.push(' ');
                }
            }
            PdEvent::Rule => {
                col = col.push(crate::hrule());
                blocks += 1;
            }
            PdEvent::Html(h) | PdEvent::InlineHtml(h) => {
                // chat.js shows raw HTML as text
                if in_code {
                    code_text.push_str(&h);
                } else {
                    spans.push(iced::widget::span(h.to_string()).color(theme::FG_2));
                    plain.push_str(&h);
                }
            }
            PdEvent::Start(Tag::Table(_)) => {
                in_table = true;
                table_rows.clear();
            }
            PdEvent::Start(Tag::TableRow) => table_cell.clear(),
            PdEvent::End(TagEnd::TableCell) => {}
            PdEvent::End(TagEnd::TableRow) => {
                if !table_cell.is_empty() {
                    table_rows.push(std::mem::take(&mut table_cell));
                }
            }
            PdEvent::End(TagEnd::Table) => {
                in_table = false;
                for r in &table_rows {
                    col = col.push(
                        text(r.clone()).size(12).color(theme::FG_2).font(Font::MONOSPACE),
                    );
                    blocks += 1;
                }
                table_rows.clear();
            }
            _ => {}
        }
    }
    // a list item's bullet: prepend "• " by re-rendering is heavy; instead the
    // item text stands on its own, indented by depth is skipped for brevity.
    if blocks == 0 {
        return text(" ").size(1).into();
    }
    col.into()
}

// ---- chatSplit: reasoning_content, else a leading <think> block ----

fn split_think(content: &str, reasoning: &str) -> (String, String, bool) {
    let mut think = reasoning.to_string();
    let mut body = content.to_string();
    let mut closed = true;
    if body.trim_start().starts_with("<think>") && think.is_empty() {
        if let Some(start) = body.find("<think>") {
            match body.find("</think>") {
                Some(end) if end >= start => {
                    think = body[start + 7..end].trim().to_string();
                    body = body[end + 8..].trim_start().to_string();
                }
                _ => {
                    closed = false;
                    think = body[start + 7..].trim().to_string();
                    body.clear();
                }
            }
        }
    } else if !think.is_empty() {
        closed = !body.is_empty();
    }
    (think, body, closed)
}

fn stat_line(s: &Stats) -> String {
    let mut p = Vec::new();
    if let Some(n) = s.tokens {
        p.push(format!("{n} tok"));
    }
    if let Some(r) = s.rate {
        p.push(format!("{r:.1} tok/s"));
    }
    if let Some(t) = s.ttft {
        p.push(format!("TTFT {} ms", t.round() as i64));
    }
    if let Some(a) = s.draft_acc {
        p.push(format!("acc {a:.0}%"));
    }
    p.join(" · ")
}

// ---- the view ----

fn small_btn<'a>(label: &'a str, msg: MsgKind, active: bool) -> Element<'a, Message> {
    button(
        text(label)
            .size(12)
            .color(if active { theme::ACCENT } else { theme::FG_3 }),
    )
    .on_press(Message::Chat(msg))
    .padding([5, 10])
    .style(theme::btn_quiet)
    .into()
}

pub fn view<'a>(st: &'a State, model: &'a str) -> Element<'a, Message> {
    let mut log = column![].spacing(14);
    if st.msgs.is_empty() {
        log = log.push(
            column![
                Space::with_height(40),
                text("Send a message to try the loaded model.").size(13).color(theme::FG_3),
            ]
            .align_x(iced::Alignment::Center),
        );
    }
    for (i, m) in st.msgs.iter().enumerate() {
        match m.role {
            Role::User => {
                log = log.push(
                    container(
                        column![
                            text("YOU").size(11).color(theme::FG_3).font(Font::MONOSPACE),
                            md(&m.content),
                        ]
                        .spacing(4),
                    )
                    .width(Length::Fill)
                    .padding([10, 14])
                    .style(theme::bubble_style(true)),
                );
            }
            Role::Assistant => {
                let (think, body, _closed) = split_think(&m.content, &m.reasoning);
                let mut bubble = column![].spacing(6);
                let mut has = false;
                if !think.is_empty() {
                    has = true;
                    let open = m.think_open;
                    let head = row![
                        text("✦").size(12).color(theme::GLASS),
                        text("Thinking").size(12).color(theme::FG_2),
                        text(if open { "▾" } else { "▸" }).size(11).color(theme::FG_3),
                    ]
                    .spacing(6);
                    bubble = bubble.push(
                        button(head)
                            .on_press(Message::Chat(MsgKind::ToggleThinkBlock(i)))
                            .padding([4, 6])
                            .style(theme::btn_quiet),
                    );
                    if open {
                        bubble = bubble.push(
                            container(text(think).size(12).color(theme::FG_2))
                                .width(Length::Fill)
                                .padding([6, 10])
                                .style(theme::log_pane_style),
                        );
                    }
                }
                for (ti, tc) in m.tool_calls.iter().enumerate() {
                    has = true;
                    let open = tc.open;
                    let arg = if tc.arguments.chars().count() > 160 {
                        let s: String = tc.arguments.chars().take(160).collect();
                        format!("{s}…")
                    } else {
                        tc.arguments.clone()
                    };
                    let label = if tc.name.is_empty() { "tool".to_string() } else { tc.name.clone() };
                    let head = row![
                        text("⚙").size(12).color(theme::FG_3),
                        text(label).size(12).color(theme::FG_2).font(Font::MONOSPACE),
                        text(arg).size(11).color(theme::FG_3).font(Font::MONOSPACE),
                        text(if open { "▾" } else { "▸" }).size(11).color(theme::FG_3),
                    ]
                    .spacing(6);
                    bubble = bubble.push(
                        button(head)
                            .on_press(Message::Chat(MsgKind::ToggleTool(i, ti)))
                            .padding([4, 6])
                            .style(theme::btn_quiet),
                    );
                    if open {
                        bubble = bubble.push(
                            container(
                                text(tc.arguments.clone())
                                    .size(11)
                                    .color(theme::FG_2)
                                    .font(Font::MONOSPACE),
                            )
                            .width(Length::Fill)
                            .padding([6, 10])
                            .style(theme::log_pane_style),
                        );
                    }
                }
                if !body.trim().is_empty() {
                    has = true;
                    bubble = bubble.push(md(&body));
                }
                if let Some(e) = &m.error {
                    has = true;
                    bubble = bubble.push(text(e.clone()).size(12).color(theme::ERR));
                }
                if m.stopped && m.error.is_none() {
                    has = true;
                    bubble = bubble.push(text("Stopped").size(12).color(theme::FG_3));
                }
                let mut block = column![].spacing(4);
                if has {
                    block = block.push(container(bubble).width(Length::Fill).padding([6, 2]));
                }
                if let Some(s) = &m.stats {
                    let line = stat_line(s);
                    if !line.is_empty() {
                        block = block.push(
                            text(line).size(11).color(theme::FG_3).font(Font::MONOSPACE),
                        );
                    }
                }
                log = log.push(block);
            }
        }
    }

    let send_lbl = if st.streaming { "Stop" } else { "Send" };
    let send_msg = if st.streaming { MsgKind::Stop } else { MsgKind::Send };
    let send_btn = button(
        text(send_lbl).size(13).color(if st.streaming { theme::ERR } else { theme::ACCENT }),
    )
    .on_press(Message::Chat(send_msg))
    .padding([9, 20])
    .style(if st.streaming { theme::btn_danger } else { theme::btn_accent });

    let mut controls = row![].spacing(8);
    controls = controls.push(small_btn(
        if st.think { "Thinking on" } else { "Thinking off" },
        MsgKind::ToggleThink,
        st.think,
    ));
    controls = controls.push(
        pick_list(
            EFFORTS,
            Some(st.effort.as_str()),
            |v| Message::Chat(MsgKind::EffortChanged(v.to_string())),
        )
        .placeholder("effort")
        .padding([5, 10]),
    );
    controls = controls.push(
        text_input("temp", &st.temp)
            .on_input(|v| Message::Chat(MsgKind::TempChanged(v)))
            .padding([5, 8])
            .width(70),
    );
    controls = controls.push(
        text_input("system prompt", &st.sys)
            .on_input(|v| Message::Chat(MsgKind::SysChanged(v)))
            .padding([5, 8])
            .width(Length::Fill),
    );
    controls = controls.push(small_btn("Clear", MsgKind::Clear, false));

    let input = text_input("Message the model", &st.input)
        .on_input(|v| Message::Chat(MsgKind::InputChanged(v)))
        .on_submit(Message::Chat(MsgKind::Send))
        .padding([10, 12])
        .width(Length::Fill);

    column![
        row![
            text(if model.is_empty() { "No model loaded" } else { model })
                .size(13)
                .color(theme::FG),
            Space::with_width(Length::Fill),
        ]
        .align_y(iced::Alignment::Center),
        controls,
        scrollable(log).height(Length::Fill),
        row![input, send_btn].spacing(10),
    ]
    .spacing(10)
    .padding([12, 0])
    .height(Length::Fill)
    .into()
}

/// Spawn the stream task for the current conversation.
pub fn send_task(st: &mut State, cfg: Arc<Mutex<ApiConfig>>, model: &str) -> Task<Message> {
    if st.streaming {
        return Task::none();
    }
    let body = build_body(model, &st.msgs, &st.sys, &st.temp, st.think, &st.effort);
    st.gen += 1;
    let my_gen = st.gen;
    let stop = st.stop_gen.clone();
    st.msgs.push(Msg {
        role: Role::Assistant,
        content: String::new(),
        reasoning: String::new(),
        think_open: false,
        tool_calls: Vec::new(),
        stats: None,
        error: None,
        stopped: false,
    });
    st.streaming = true;
    st.input.clear();
    Task::stream(stream(cfg, stop, my_gen, body).map(|ev| Message::Chat(MsgKind::Event(ev))))
}

/// Stop: bump the generation so the stream task drops, mark the reply stopped.
pub fn stop(st: &mut State) {
    st.stop_gen.fetch_add(1, Ordering::SeqCst);
    st.streaming = false;
    if let Some(m) = st.msgs.last_mut() {
        if m.role == Role::Assistant && m.content.is_empty() && m.reasoning.is_empty() {
            m.stopped = true;
        }
    }
}
