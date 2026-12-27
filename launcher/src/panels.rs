//! The tabbed lower panel (`serve/web/app.js` L450–980): Requests | Stats |
//! Slots | Hardware | Logs, with live badges on the tabs, keys 1–5/L handled
//! in `main.rs`, and the log viewer with level colors, filter and warn count.

use iced::widget::canvas::{self, Frame, Path, Text};
use iced::widget::text::{LineHeight, Shaping};
use iced::widget::{
    button, column, container, row, scrollable, text, Canvas, Space,
};
use iced::{
    alignment::{Horizontal as HAlign, Vertical as VAlign},
    Color, Element, Font, Length, Point, Rectangle, Task,
};

use crate::api::{self, SlotRow};
use crate::charts::{self, Spark};
use crate::theme;
use crate::Message;

pub const MAXLOG: usize = 400;
pub const LOG_SCROLL_ID: &str = "tempest-console-log";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaneTab {
    Req,
    Stats,
    Slots,
    Hw,
    Logs,
}

impl PaneTab {
    pub const ALL: [PaneTab; 5] = [PaneTab::Req, PaneTab::Stats, PaneTab::Slots, PaneTab::Hw, PaneTab::Logs];

    pub fn label(self) -> &'static str {
        match self {
            PaneTab::Req => "Requests",
            PaneTab::Stats => "Stats",
            PaneTab::Slots => "Slots",
            PaneTab::Hw => "Hardware",
            PaneTab::Logs => "Logs",
        }
    }

    pub fn from_key(c: char) -> Option<PaneTab> {
        match c {
            '1' => Some(PaneTab::Req),
            '2' => Some(PaneTab::Stats),
            '3' => Some(PaneTab::Slots),
            '4' => Some(PaneTab::Hw),
            '5' => Some(PaneTab::Logs),
            _ => None,
        }
    }
}

/// The log pane's state: the lines on screen, the counts, the filter and the
/// stream's status (app.js `append`/`drawLogNote`/`drawLogStatus`).
#[derive(Debug, Clone)]
pub struct LogPane {
    pub lines: Vec<api::LogLine>,
    pub count: u64,
    pub warn_count: u64,
    pub last: Option<api::LogLine>,
    pub warn_only: bool,
    pub follow: bool,
    pub status: api::StreamStatus,
    pub note: Option<String>,
}

impl Default for LogPane {
    fn default() -> Self {
        Self {
            lines: Vec::new(),
            count: 0,
            warn_count: 0,
            last: None,
            warn_only: false,
            follow: true,
            status: api::StreamStatus::Connecting,
            note: Some("Connecting".into()),
        }
    }
}

impl LogPane {
    /// app.js `append`: add a batch, keep the last MAXLOG, count warns; return
    /// true when the view should scroll to the bottom (follow is on).
    pub fn append(&mut self, batch: &api::LogBatch) -> bool {
        if batch.reset == Some(true) {
            self.lines.clear();
            self.count = 0;
            self.warn_count = 0;
            self.last = None;
        }
        self.note = None;
        if batch.dropped == Some(true) {
            self.lines.push(api::LogLine {
                id: 0,
                t: crate::now_s(),
                src: "srv".into(),
                lvl: "warn".into(),
                msg: "Some log lines were dropped".into(),
            });
        }
        let fresh: Vec<&api::LogLine> = batch
            .lines
            .iter()
            .filter(|l| self.last.as_ref().map(|last| l.id > last.id).unwrap_or(true))
            .collect();
        if fresh.is_empty() {
            return false;
        }
        self.count += fresh.len() as u64;
        self.warn_count += fresh
            .iter()
            .filter(|l| l.lvl == "warn" || l.lvl == "err")
            .count() as u64;
        self.last = fresh.last().map(|l| (*l).clone());
        self.lines.extend(fresh.into_iter().cloned());
        while self.lines.len() > MAXLOG {
            self.lines.remove(0);
        }
        self.follow
    }

    pub fn status_word(&self) -> &'static str {
        match self.status {
            api::StreamStatus::Connecting => "Connecting",
            api::StreamStatus::Live => "Live",
            api::StreamStatus::Offline => "Disconnected — retrying",
            api::StreamStatus::Locked => "API key required",
        }
    }

    pub fn scroll_task(&self) -> Task<Message> {
        if self.follow {
            iced::widget::scrollable::scroll_by(
                scrollable::Id::new(LOG_SCROLL_ID),
                iced::widget::scrollable::AbsoluteOffset { x: 0.0, y: 1.0e6 },
            )
        } else {
            Task::none()
        }
    }
}

// ---- small formatters and cells shared with the other panes ----

fn lvl_color(lvl: &str) -> Color {
    match lvl {
        "warn" => theme::WARN,
        "err" => theme::ERR,
        _ => theme::FG_2,
    }
}

fn label(main: impl Into<String>) -> Element<'static, Message> {
    text(main.into())
        .size(11)
        .color(theme::FG_2)
        .font(Font::MONOSPACE)
        .into()
}

fn heading(main: impl Into<String>, note: impl Into<String>) -> Element<'static, Message> {
    row![label(main.into()), text(note.into()).size(12).color(theme::FG_3)]
        .spacing(12)
        .into()
}

fn kv_row<'a>(k: &'a str, v: String) -> Element<'a, Message> {
    row![
        text(k).size(13).color(theme::FG_3),
        Space::with_width(Length::Fill),
        text(v).size(13).font(Font::MONOSPACE).color(theme::FG),
    ]
    .padding([3, 0])
    .into()
}

fn empty(note: impl Into<String>) -> Element<'static, Message> {
    container(text(note.into()).size(12).color(theme::FG_3))
        .padding([2, 0])
        .into()
}

/// A fixed- or fill-width cell holding one text (iced's `Text` has no width).
fn cell(txt: String, color: Color, w: impl Into<Length>, mono: bool, size: f32) -> Element<'static, Message> {
    let t = text(txt).size(size).color(color);
    let t = if mono { t.font(Font::MONOSPACE) } else { t };
    container(t).width(w).align_x(iced::alignment::Horizontal::Left).into()
}

fn th(txt: &str, w: impl Into<Length>) -> Element<'static, Message> {
    cell(txt.into(), theme::FG_3, w, false, 12.0)
}

fn td(txt: String, color: Color, w: impl Into<Length>) -> Element<'static, Message> {
    cell(txt, color, w, true, 13.0)
}

fn bar(frac: f64, color: Color) -> Element<'static, Message> {
    let frac = frac.clamp(0.0, 1.0);
    row![
        container(Space::with_width(Length::FillPortion((frac * 100.0).round() as u16)))
            .height(4)
            .style(move |_| container::Style {
                background: Some(color.into()),
                ..Default::default()
            }),
        container(Space::with_width(Length::FillPortion(((1.0 - frac) * 100.0).round() as u16)))
            .height(4)
            .style(|_| container::Style {
                background: Some(theme::SURFACE_ALT.into()),
                ..Default::default()
            }),
    ]
    .height(4)
    .width(Length::Fill)
    .into()
}

// ---- the tab bar ----

fn btn_plain(_theme: &iced::Theme, _status: button::Status) -> button::Style {
    button::Style {
        background: Some(Color::TRANSPARENT.into()),
        ..Default::default()
    }
}

pub fn tab_bar(
    tab: PaneTab,
    web: &Option<api::StateSnapshot>,
    logs: &LogPane,
) -> Element<'static, Message> {
    let queued = web.as_ref().and_then(|w| w.live.queued).unwrap_or(0);
    let nreq = web.as_ref().map(|w| w.requests.len()).unwrap_or(0);
    let active = web
        .as_ref()
        .and_then(|w| w.live.slots.as_ref())
        .and_then(|s| s.active)
        .unwrap_or(0);
    let total = web
        .as_ref()
        .and_then(|w| w.live.slots.as_ref())
        .and_then(|s| s.total)
        .unwrap_or(1);
    let ngpu = web.as_ref().map(|w| w.hardware.gpus.len()).unwrap_or(0);

    let badge = |t: PaneTab| -> Option<(String, Color)> {
        match t {
            PaneTab::Req => {
                if queued > 0 {
                    Some((format!("{queued}"), theme::ACCENT))
                } else if nreq > 0 {
                    Some((format!("{nreq}"), theme::FG_3))
                } else {
                    None
                }
            }
            PaneTab::Slots => {
                if active > 0 {
                    Some((
                        if total > 1 { format!("{active}/{total}") } else { "1".into() },
                        theme::ACCENT,
                    ))
                } else if total <= 1 {
                    Some(("1".into(), theme::FG_3))
                } else {
                    None
                }
            }
            PaneTab::Hw => {
                if ngpu > 0 {
                    Some((format!("{ngpu}"), theme::FG_3))
                } else {
                    None
                }
            }
            PaneTab::Logs => {
                if logs.warn_count > 0 {
                    Some((format!("{}", logs.warn_count), theme::WARN))
                } else if logs.count > 0 {
                    Some((format!("{}", logs.count), theme::FG_3))
                } else {
                    None
                }
            }
            PaneTab::Stats => None,
        }
    };

    let mut tabs = row![].spacing(2);
    for t in PaneTab::ALL {
        let active_tab = t == tab;
        let mut btn = row![text(t.label()).size(14).color(theme::FG)].spacing(8);
        if let Some((b, c)) = badge(t) {
            btn = btn.push(text(b).size(12).font(Font::MONOSPACE).color(c));
        }
        let underline = container(Space::with_height(2))
            .width(Length::Fill)
            .style(move |_| container::Style {
                background: Some(
                    (if active_tab { theme::ACCENT } else { Color::TRANSPARENT }).into(),
                ),
                ..Default::default()
            });
        tabs = tabs.push(
            column![
                button(btn)
                    .on_press(Message::SetTab(t))
                    .padding([13, 14])
                    .style(move |_: &iced::Theme, status: button::Status| button::Style {
                        background: Some(
                            (if matches!(status, button::Status::Hovered) {
                                theme::SURFACE
                            } else {
                                Color::TRANSPARENT
                            })
                                .into(),
                        ),
                        text_color: theme::FG,
                        ..Default::default()
                    }),
                underline,
            ]
            .spacing(0),
        );
    }

    let right: Element<'static, Message> = if tab == PaneTab::Logs {
        row![
            button(
                text("All")
                    .size(14)
                    .color(if !logs.warn_only { theme::FG } else { theme::FG_3 })
            )
            .on_press(Message::SetLogFilter(false))
            .padding([4, 6])
            .style(btn_plain),
            text("·").size(14).color(theme::FG_3),
            button(
                text("Warnings")
                    .size(14)
                    .color(if logs.warn_only { theme::FG } else { theme::FG_3 })
            )
            .on_press(Message::SetLogFilter(true))
            .padding([4, 6])
            .style(btn_plain),
        ]
        .spacing(8)
        .align_y(iced::Alignment::Center)
        .into()
    } else {
        Space::with_width(Length::Fill).into()
    };

    row![tabs, right]
        .spacing(12)
        .align_y(iced::Alignment::Center)
        .into()
}

// ---- the pane switch ----

pub fn pane<'a>(
    tab: PaneTab,
    web: &Option<api::StateSnapshot>,
    logs: &'a LogPane,
) -> Element<'a, Message> {
    match tab {
        PaneTab::Req => req_pane(web),
        PaneTab::Stats => stats_pane(web),
        PaneTab::Slots => slots_pane(web),
        PaneTab::Hw => hw_pane(web),
        PaneTab::Logs => logs_pane(logs),
    }
}

// ---- Requests: queue + history ----

fn ep(path: &str) -> String {
    path.replace("/v1/", "").replace("chat/completions", "chat")
}

fn requests_table(web: &Option<api::StateSnapshot>, multi: bool) -> Element<'static, Message> {
    let Some(web) = web else {
        return empty("No state yet");
    };
    let live = &web.live;
    let reqs = &web.requests;
    let generating = live.state == "generating" || live.state == "reading";

    struct Row<'a> {
        time: String,
        id: String,
        id_color: Color,
        slot: String,
        endpoint: String,
        dur: String,
        prompt: String,
        cache: String,
        prefill: String,
        ttft: String,
        out: String,
        rate: String,
        r: Option<&'a api::RequestRow>,
        live: bool,
    }

    let mut rows: Vec<Row> = Vec::new();
    if !multi && generating {
        rows.push(Row {
            time: crate::fmt_clock(crate::now_s() - live.elapsed_s.unwrap_or(0.0)),
            id: "Running".into(),
            id_color: theme::ACCENT,
            slot: "-".into(),
            endpoint: "-".into(),
            dur: crate::fmt_dur(live.elapsed_s.unwrap_or(0.0) * 1000.0),
            prompt: "-".into(),
            cache: "-".into(),
            prefill: "-".into(),
            ttft: "-".into(),
            out: live
                .generated
                .map(|g| crate::fmt_kn(g as f64))
                .unwrap_or("-".into()),
            rate: live.tok_s.map(|t| format!("{t:.1}")).unwrap_or("-".into()),
            r: None,
            live: true,
        });
    }
    for r in reqs {
        let odd = r.finish.as_deref().filter(|f| *f != "stop");
        let id_color = match odd {
            Some("error") => theme::ERR,
            Some(_) => theme::WARN,
            None => theme::FG,
        };
        rows.push(Row {
            time: crate::fmt_clock(r.time),
            id: format!("{}{}", r.id, odd.map(|f| format!(" · {f}")).unwrap_or_default()),
            id_color,
            slot: r.slot.map(|s| format!("Slot {}", s + 1)).unwrap_or("-".into()),
            endpoint: ep(&r.path),
            dur: r.duration_s.map(|d| format!("{d:.1} s")).unwrap_or("-".into()),
            prompt: r
                .prompt_tokens
                .map(|p| crate::fmt_kn(p as f64))
                .unwrap_or("-".into()),
            cache: match (r.prompt_tokens, r.reused) {
                (Some(p), Some(u)) if p > 0 => {
                    format!("{}%", (u.min(p) as f64 / p as f64 * 100.0).round())
                }
                _ => "-".into(),
            },
            prefill: crate::read_rate(r)
                .map(|rate| crate::fmt_kn(rate))
                .unwrap_or("-".into()),
            ttft: r.ttft_s.map(|t| format!("{t:.1} s")).unwrap_or("-".into()),
            out: r.output_tokens.map(|o| crate::fmt_kn(o as f64)).unwrap_or("-".into()),
            rate: r.decode_tok_s.map(|t| format!("{t:.1}")).unwrap_or("-".into()),
            r: Some(r),
            live: false,
        });
    }
    if rows.is_empty() {
        return empty("No requests yet");
    }
    let draft = reqs.iter().any(|r| r.drafts_offered.is_some() || r.draft_len.is_some());
    let hit = reqs.iter().any(|r| r.hit_rate.is_some());

    let mut head = row![th("Time", 70), th("ID", 110)];
    if multi {
        head = head.push(th("Slot", 60));
    }
    head = head
        .push(th("Endpoint", Length::Fill))
        .push(th("Duration", 80))
        .push(th("Prompt", 70))
        .push(th("Cache", 60))
        .push(th("Prefill", 70))
        .push(th("TTFT", 60))
        .push(th("Output", 70))
        .push(th("Rate", 60));
    if draft {
        head = head.push(th("Draft", 55));
    }
    if hit {
        head = head.push(th("Experts", 70));
    }

    let mut body = column![head.padding([6, 0])].spacing(0);
    for r in rows {
        let mut line = row![
            td(r.time, if r.live { theme::ACCENT } else { theme::FG_3 }, 70),
            td(r.id, r.id_color, 110),
        ];
        if multi {
            line = line.push(td(r.slot, theme::FG_3, 60));
        }
        line = line
            .push(td(r.endpoint, theme::FG, Length::Fill))
            .push(td(r.dur, theme::FG_2, 80))
            .push(td(r.prompt, theme::FG_2, 70))
            .push(td(r.cache, theme::FG_2, 60))
            .push(td(r.prefill, theme::FG_2, 70))
            .push(td(r.ttft, theme::FG_2, 60))
            .push(td(r.out, theme::FG_2, 70))
            .push(td(r.rate, theme::FG_2, 60));
        if draft {
            line = line.push(td(
                r.r.and_then(|r| r.accept_pct()).map(|a| format!("{a}%")).unwrap_or("-".into()),
                theme::FG_2,
                55,
            ));
        }
        if hit {
            line = line.push(td(
                r.r.and_then(|r| r.hit_rate).map(|h| format!("{:.1}%", h * 100.0)).unwrap_or("-".into()),
                theme::FG_2,
                70,
            ));
        }
        body = body.push(
            container(line.padding([8, 0]))
                .width(Length::Fill)
                .style(theme::flat_row_style),
        );
    }
    scrollable(body).into()
}

fn queue_pane(web: &Option<api::StateSnapshot>) -> Element<'static, Message> {
    let Some(web) = web else {
        return empty("No state yet");
    };
    let q = &web.live.queue;
    let n = web.live.queued.unwrap_or(0);
    if n == 0 && q.is_empty() {
        return empty("Queue is empty");
    }
    let toks: u64 = q.iter().filter_map(|r| r.prompt_tokens).sum();
    let mut col = column![
        row![
            text(format!("{} prompts waiting", n.max(q.len() as u64)))
                .size(12)
                .font(Font::MONOSPACE)
                .color(theme::FG_2),
            text(format!("{} tokens to read", toks))
                .size(12)
                .font(Font::MONOSPACE)
                .color(theme::FG_2),
        ]
        .spacing(24),
        row![th("API", Length::Fill), th("Prompt tok", 90), th("Waiting", 70)].padding([6, 0]),
    ]
    .spacing(8);
    for r in q {
        let waited = r.waited_s.unwrap_or(0.0);
        col = col.push(
            row![
                td(r.api.clone().unwrap_or("-".into()), theme::FG_2, Length::Fill),
                td(r.prompt_tokens.map(|p| format!("{p}")).unwrap_or("-".into()), theme::FG_2, 90),
                td(format!("{}:{:02}", (waited / 60.0) as u64, (waited % 60.0) as u64), theme::FG_2, 70),
            ]
            .padding([7, 0]),
        );
    }
    scrollable(col).into()
}

fn req_pane(web: &Option<api::StateSnapshot>) -> Element<'static, Message> {
    let multi = web
        .as_ref()
        .and_then(|w| w.live.slots.as_ref())
        .and_then(|s| s.total)
        .unwrap_or(1)
        > 1;
    column![
        heading("Queue", ""),
        queue_pane(web),
        Space::with_height(16),
        heading("Recent requests", ""),
        requests_table(web, multi),
    ]
    .spacing(8)
    .padding(theme::pad(18.0, 0.0, 20.0, 0.0))
    .into()
}

// ---- Stats: tokens per request | last + best + cache | totals ----

/// app.js `ctxHistory`: stacked columns, one per recent request, oldest first.
#[derive(Debug, Clone, Default)]
pub struct CtxHistory {
    pub bars: Vec<(f64, f64)>,
}

impl canvas::Program<Message> for CtxHistory {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &iced::Renderer,
        _theme: &iced::Theme,
        bounds: Rectangle,
        _cursor: iced::mouse::Cursor,
    ) -> Vec<canvas::Geometry<iced::Renderer>> {
        let w = bounds.width;
        let h = bounds.height;
        let mut frame = Frame::new(renderer, bounds.size());
        if self.bars.is_empty() || w < 4.0 || h < 4.0 {
            return vec![frame.into_geometry()];
        }
        let top = charts::nice(
            self.bars
                .iter()
                .map(|(p, g)| p + g)
                .fold(1.0, f64::max)
                / 1.15,
        )
        .max(1.0);
        let step = w / self.bars.len() as f32;
        let bw = step * 0.62;
        for (i, (p, g)) in self.bars.iter().enumerate() {
            let x = i as f32 * step + (step - bw) / 2.0;
            let mut y = h;
            for (v, col) in [
                (
                    *p,
                    Color::from_rgba(154.0 / 255.0, 164.0 / 255.0, 173.0 / 255.0, 0.5),
                ),
                (*g, theme::ACCENT),
            ] {
                let hh = (v / top * h as f64) as f32;
                y -= hh;
                frame.fill(
                    &Path::rectangle(Point::new(x, y), iced::Size::new(bw, hh)),
                    col,
                );
            }
        }
        frame.stroke(
            &Path::line(Point::new(0.0, h), Point::new(w, h)),
            canvas::Stroke {
                width: 1.0,
                ..canvas::Stroke::default()
            }
            .with_color(theme::LINE),
        );
        frame.stroke(
            &Path::line(Point::new(0.0, h / 2.0), Point::new(w, h / 2.0)),
            canvas::Stroke {
                width: 1.0,
                line_dash: canvas::LineDash {
                    segments: &[2.0, 4.0],
                    offset: 0,
                },
                ..canvas::Stroke::default()
            }
            .with_color(theme::LINE_SOFT),
        );
        for (frac, txt) in [
            (0.0, charts::tick(top)),
            (0.5, charts::tick(top / 2.0)),
            (1.0, "0".into()),
        ] {
            frame.fill_text(Text {
                content: txt,
                position: Point::new(w, h * frac),
                color: theme::FG_3,
                size: 12.0.into(),
                line_height: LineHeight::Relative(1.0),
                font: Font::MONOSPACE,
                horizontal_alignment: HAlign::Right,
                vertical_alignment: VAlign::Center,
                shaping: Shaping::Basic,
            });
        }
        vec![frame.into_geometry()]
    }
}

fn stats_pane(web: &Option<api::StateSnapshot>) -> Element<'static, Message> {
    let Some(web) = web else {
        return empty("No state yet");
    };
    let bars: Vec<(f64, f64)> = web
        .requests
        .iter()
        .take(24)
        .rev()
        .map(|r| {
            let prompt = r.prompt_tokens.unwrap_or(0) as f64;
            let read = prompt - (r.reused.unwrap_or(0) as f64).min(prompt);
            (read.max(0.0), r.output_tokens.unwrap_or(0) as f64)
        })
        .collect();

    // last request + best since start
    let r = web.requests.first();
    let mut last_col = column![heading("Last request", "")].spacing(6);
    last_col = last_col.push(kv_row(
        "Prompt",
        match r {
            Some(r) if r.prompt_tokens.unwrap_or(0) > 0 => match r.prompt_ms {
                Some(ms) if ms > 0.0 => {
                    format!("{} tokens in {:.2} s", r.prompt_tokens.unwrap(), ms / 1000.0)
                }
                _ => format!("{} tokens", r.prompt_tokens.unwrap()),
            },
            _ => "-".into(),
        },
    ));
    last_col = last_col.push(kv_row(
        "Prefix cache hit",
        match r.filter(|r| r.prompt_tokens.unwrap_or(0) > 0).and_then(|r| r.reused) {
            Some(u) => format!(
                "{}%",
                (u as f64 / r.unwrap().prompt_tokens.unwrap() as f64 * 100.0).round()
            ),
            None => "-".into(),
        },
    ));
    last_col = last_col.push(kv_row(
        "Decode",
        r.and_then(|r| r.decode_tok_s)
            .map(|t| format!("{t:.1} tok/s"))
            .unwrap_or("-".into()),
    ));
    last_col = last_col.push(Space::with_height(10));
    last_col = last_col.push(heading("Best since started", ""));
    last_col = last_col.push(kv_row(
        "Decode",
        web.best
            .decode
            .as_ref()
            .map(|b| format!("{:.1} tok/s", b.tok_s))
            .unwrap_or("-".into()),
    ));
    last_col = last_col.push(kv_row(
        "Prefill",
        crate::best_read(Some(web))
            .map(|b| format!("{} tok/s", crate::fmt_kn(b.tok_s)))
            .unwrap_or("-".into()),
    ));

    // conversation cache
    let conv = &web.conversation;
    let up = !["unloaded", "asleep", "loading"].contains(&web.live.state.as_str());
    let mut cache_col = column![].spacing(6);
    if up && conv.parked.unwrap_or(0) > 0 {
        cache_col = cache_col.push(heading("Conversation cache", ""));
        cache_col = cache_col.push(kv_row(
            "Cached",
            format!(
                "{} tokens in {:.1} GiB",
                conv.parked.unwrap(),
                conv.bytes.map(|b| b / 1024.0_f64.powi(3)).unwrap_or(0.0)
            ),
        ));
        if let Some(e) = conv.evictions {
            cache_col = cache_col.push(kv_row("Evicted to make room", format!("{e}")));
        }
        if let Some(rf) = conv.refused.filter(|r| *r > 0) {
            cache_col = cache_col.push(kv_row("Parking refused", format!("{rf}")));
        }
        if let Some(restored) = conv.restored {
            cache_col = cache_col.push(kv_row(
                "Last restore",
                format!(
                    "{restored} tokens{}",
                    conv.restored_ms
                        .map(|ms| format!(" in {} ms", ms.round() as u64))
                        .unwrap_or_default()
                ),
            ));
        }
    }

    // totals
    let t = &web.totals;
    let mut totals_col = column![heading("Totals", "")].spacing(6);
    if t.requests.unwrap_or(0) > 0 {
        totals_col = totals_col
            .push(kv_row("Requests served", format!("{}", t.requests.unwrap())))
            .push(kv_row("Tokens written", crate::fmt_big(t.written.unwrap_or(0) as f64)))
            .push(kv_row("Prompt tokens", crate::fmt_big(t.prompt.unwrap_or(0) as f64)))
            .push(kv_row("Reused from cache", crate::fmt_big(t.reused.unwrap_or(0) as f64)))
            .push(kv_row("Time reading", crate::fmt_dur(t.prompt_ms.unwrap_or(0.0))))
            .push(kv_row("Time generating", crate::fmt_dur(t.decode_ms.unwrap_or(0.0))))
            .push(kv_row(
                "Average decode",
                match t.decode_ms {
                    Some(ms) if ms > 0.0 => {
                        format!("{:.1} tok/s", t.written.unwrap_or(0) as f64 / (ms / 1000.0))
                    }
                    _ => "-".into(),
                },
            ))
            .push(kv_row("Uptime", crate::uptime(web)));
    } else {
        totals_col = totals_col.push(kv_row("Requests served", "-".into()));
    }

    row![
        column![
            heading("Tokens per request", &format!("last {}", bars.len())),
            container(Canvas::new(CtxHistory { bars }).width(Length::Fill).height(Length::Fill))
                .width(Length::Fill)
                .height(Length::Fill)
                .padding(theme::pad(0.0, 34.0, 0.0, 0.0)),
            row![
                text("oldest").size(12).color(theme::FG_3),
                Space::with_width(Length::Fill),
                text("latest").size(12).color(theme::FG_3),
            ],
        ]
        .width(Length::FillPortion(5))
        .spacing(8),
        column![last_col, cache_col].width(Length::FillPortion(2)).spacing(14),
        column![totals_col].width(Length::FillPortion(2)),
    ]
    .spacing(40)
    .padding(theme::pad(18.0, 0.0, 20.0, 0.0))
    .height(Length::Fill)
    .into()
}

// ---- Slots ----

fn slot_rate(s: &SlotRow) -> String {
    if !s.is_processing {
        return "-".into();
    }
    if s.state == "prefill" {
        match (s.prefill_done, s.prompt_tokens) {
            (Some(done), Some(total)) if total > 0 => {
                format!("{}%", (done as f64 / total as f64 * 100.0).min(100.0).round())
            }
            _ => "…".into(),
        }
    } else {
        s.tok_s.map(|t| format!("{t:.0}")).unwrap_or("-".into())
    }
}

fn st_avg(series: &[Option<f64>]) -> String {
    charts::stats(series)
        .map(|(_, _, avg, _)| format!("avg {}", avg.round()))
        .unwrap_or_default()
}

fn slots_pane(web: &Option<api::StateSnapshot>) -> Element<'static, Message> {
    let Some(web) = web else {
        return empty("No state yet");
    };
    let total = web.live.slots.as_ref().and_then(|s| s.total).unwrap_or(1);
    let all = &web.slots;
    if all.is_empty() {
        // slotsDown: the cards' layout, quiet
        let n = total.clamp(1, 4);
        let mut cards = row![].spacing(24);
        for k in 0..n {
            cards = cards.push(
                column![
                    text(format!("Slot {}", k + 1)).size(14).color(theme::FG),
                    text("- tok/s").size(24).font(Font::MONOSPACE).color(theme::FG_3),
                    text("Context —").size(13).color(theme::FG_3),
                ]
                .spacing(6)
                .width(Length::FillPortion(1)),
            );
        }
        return container(column![cards].padding([24, 0])).into();
    }
    // past 4 slots only the busy ones and those that ran in the last 60 s
    let shown: Vec<(usize, &SlotRow)> = if total <= 4 {
        all.iter().enumerate().collect()
    } else {
        all.iter()
            .enumerate()
            .filter(|(_, s)| {
                s.is_processing
                    || web
                        .history
                        .slot_tok_s
                        .get(s.id as usize)
                        .map(|a| a.iter().any(|v| v.unwrap_or(0.0) > 0.0))
                        .unwrap_or(false)
            })
            .collect()
    };
    if shown.is_empty() {
        return empty(&format!("No slots in use — {} available", total));
    }
    let dense = shown.len() > 4;
    let series_max = shown
        .iter()
        .flat_map(|(k, _)| web.history.slot_tok_s.get(*k).cloned().unwrap_or_default())
        .filter(|v| v.unwrap_or(0.0) > 0.0)
        .fold(20.0_f64, |m, v| m.max(v.unwrap()));
    let max = charts::nice(series_max);

    let head = row![
        th("Slot", 110),
        th("tok/s", 50),
        th("Last 60s", 120),
        th("Output", 110),
        th("Context", 130),
        th("Accept", 60),
    ]
    .padding([6, 0]);

    let mut body = column![head].spacing(0);
    for (k, s) in &shown {
        let series = charts::tail(
            web.history
                .slot_tok_s
                .get(*k)
                .cloned()
                .unwrap_or_default()
                .as_slice(),
        );
        let run = s.is_processing;
        let line = row![
            cell(format!("Slot {}", s.id + 1), theme::FG, 110, false, 13.0),
            cell(
                slot_rate(s),
                if run { theme::ACCENT } else { theme::FG_3 },
                50,
                true,
                13.0
            ),
            container(
                Canvas::new(Spark { data: series.clone(), max })
                    .width(Length::Fill)
                    .height(24)
            )
            .width(120)
            .align_y(iced::Alignment::Center),
            column![
                text(format!(
                    "{}{}",
                    s.generated.map(|g| crate::fmt_kn(g as f64)).unwrap_or("-".into()),
                    s.max_tokens
                        .map(|m| format!("/{}", crate::fmt_kn(m as f64)))
                        .unwrap_or_default()
                ))
                .size(13)
                .font(Font::MONOSPACE)
                .color(theme::FG_2),
                bar(
                    s.max_tokens
                        .filter(|m| *m > 0)
                        .map(|m| s.generated.unwrap_or(0) as f64 / m as f64)
                        .unwrap_or(0.0),
                    theme::FG_2
                ),
            ]
            .width(110)
            .spacing(3),
            column![
                text(format!(
                    "{}/{}",
                    crate::fmt_kn(s.ctx_used.unwrap_or(0) as f64),
                    crate::fmt_kn(s.n_ctx.unwrap_or(0) as f64)
                ))
                .size(13)
                .font(Font::MONOSPACE)
                .color(theme::FG_2),
                bar(
                    s.n_ctx
                        .filter(|n| *n > 0)
                        .map(|n| s.ctx_used.unwrap_or(0) as f64 / n as f64)
                        .unwrap_or(0.0),
                    theme::ACCENT
                ),
            ]
            .width(130)
            .spacing(3),
            cell(
                s.accept_pct().map(|a| format!("{a}%")).unwrap_or("-".into()),
                theme::FG_2,
                60,
                true,
                13.0
            ),
        ]
        .padding([9, 0])
        .align_y(iced::Alignment::Center);
        body = body.push(
            container(line)
                .width(Length::Fill)
                .style(theme::flat_row_style),
        );
        if dense {
            continue;
        }
        // the idle sub-line under each slot (app.js `.s` cells)
        let hit = match (s.reused, s.prompt_tokens) {
            (Some(u), Some(p)) if p > 0 => {
                format!("{}% cache hit", (u as f64 / p as f64 * 100.0).round())
            }
            _ => String::new(),
        };
        body = body.push(
            container(
                row![
                    cell(String::new(), theme::FG_3, 110, false, 12.0),
                    cell(
                        if run {
                            if s.state == "prefill" {
                                "read".into()
                            } else {
                                st_avg(&series)
                            }
                        } else {
                            "idle".into()
                        },
                        theme::FG_3,
                        120,
                        false,
                        12.0
                    ),
                    Space::with_width(Length::Fill),
                    cell(
                        s.ttft_s.map(|t| format!("TTFT {t:.1} s")).unwrap_or_default(),
                        theme::FG_3,
                        110,
                        false,
                        12.0
                    ),
                    cell(hit, theme::FG_3, 130, false, 12.0),
                    cell(
                        s.draft_len.map(|d| format!("draft {}", format!("{d:.1}"))).unwrap_or_default(),
                        theme::FG_3,
                        60,
                        false,
                        12.0
                    ),
                ]
                .padding([0, 8]),
            )
            .width(Length::Fill)
            .style(theme::flat_row_style),
        );
    }
    scrollable(body).into()
}

// ---- Hardware ----

fn hw_pane(web: &Option<api::StateSnapshot>) -> Element<'static, Message> {
    let Some(web) = web else {
        return empty("No state yet");
    };
    let gpus = &web.hardware.gpus;
    let mut gpu_col = column![].spacing(14);
    if gpus.is_empty() {
        gpu_col = gpu_col.push(empty("No GPU readings"));
    }
    for g in gpus {
        let hist = web.history.gpus.iter().find(|h| h.index == g.index);
        let name = web
            .hardware_static
            .gpus
            .iter()
            .find(|s| s.index == g.index)
            .map(|s| crate::short_gpu(&s.name))
            .unwrap_or_else(|| format!("GPU {}", g.index));
        let link = match (g.pcie_gen.or(g.pcie_gen_max), g.pcie_width) {
            (Some(gen), Some(width)) => format!("Gen{gen} x{width}"),
            (Some(gen), None) => format!("Gen{gen}"),
            _ => String::new(),
        };
        let meta = [
            g.temp.map(|t| format!("{} °C", t.round())),
            Some(link).filter(|s| !s.is_empty()),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>()
        .join(" · ");
        let mut card = column![
            row![
                text(name).size(14).color(theme::FG),
                Space::with_width(Length::Fill),
                text(meta).size(12).color(theme::FG_3).font(Font::MONOSPACE),
            ],
            row![
                text("VRAM").size(11).color(theme::FG_3).font(Font::MONOSPACE),
                Space::with_width(Length::Fill),
                text(format!(
                    "{:.1} / {:.1} GiB",
                    g.mem_used.map(|u| u / 1024.0_f64.powi(3)).unwrap_or(0.0),
                    g.mem_total.map(|u| u / 1024.0_f64.powi(3)).unwrap_or(0.0)
                ))
                .size(12)
                .font(Font::MONOSPACE)
                .color(theme::FG_2),
            ],
            bar(
                g.mem_total
                    .filter(|t| *t > 0.0)
                    .map(|t| g.mem_used.unwrap_or(0.0) / t)
                    .unwrap_or(0.0),
                theme::FG_2
            ),
        ]
        .spacing(5);
        let trio = row![
            sb_metric(
                "Load",
                g.util.map(|u| format!("{}%", u.round())),
                hist.map(|h| charts::tail(&h.util)),
                0.0,
                100.0,
                true,
                None,
            ),
            sb_metric(
                "Power",
                g.power.map(|p| {
                    format!(
                        "{}{}",
                        p.round() as i64,
                        g.power_limit
                            .map(|l| format!(" / {}", l.round() as i64))
                            .unwrap_or_default()
                    )
                }),
                hist.map(|h| charts::tail(&h.power)),
                0.0,
                g.power_limit.unwrap_or(1.0).max(1.0),
                false,
                g.power_limit,
            ),
            sb_metric(
                "Temp",
                g.temp.map(|t| format!("{} °C", t.round())),
                hist.map(|h| charts::tail(&h.temp)),
                35.0,
                90.0,
                false,
                None,
            ),
        ]
        .spacing(18);
        card = card.push(trio);
        gpu_col = gpu_col.push(
            container(card.padding([10, 12]).width(Length::Fill)).style(theme::pane_card_style),
        );
    }

    // the System column
    let hw = &web.hardware;
    let st = &web.hardware_static;
    let mut sys = column![].spacing(12);
    sys = sys.push(
        column![
            row![
                text(crate::short_cpu(&st.cpu_name)).size(13).color(theme::FG),
                Space::with_width(Length::Fill),
                text(hw.cpu.map(|c| format!("{}%", c.round())).unwrap_or_default())
                    .size(12)
                    .font(Font::MONOSPACE)
                    .color(theme::FG_2),
            ],
        ]
        .spacing(4),
    );
    if let Some(ccd) = &hw.cpu_ccd {
        let mut ccd_row = row![].spacing(8);
        for (i, v) in ccd.iter().enumerate() {
            ccd_row = ccd_row.push(
                column![
                    text(format!("CCD {i}")).size(11).color(theme::FG_3).font(Font::MONOSPACE),
                    bar(v.unwrap_or(0.0) / 100.0, theme::FG_2),
                ]
                .spacing(3)
                .width(Length::FillPortion(1)),
            );
        }
        sys = sys.push(ccd_row);
    }
    sys = sys.push(
        column![
            row![
                text("RAM").size(13).color(theme::FG),
                Space::with_width(Length::Fill),
                text(format!(
                    "{:.1} / {:.1} GiB",
                    hw.ram_used.map(|u| u / 1024.0_f64.powi(3)).unwrap_or(0.0),
                    hw.ram_total.map(|u| u / 1024.0_f64.powi(3)).unwrap_or(0.0)
                ))
                .size(12)
                .font(Font::MONOSPACE)
                .color(theme::FG_2),
            ],
        ]
        .spacing(4),
    );
    sys = sys.push(match &hw.ram_parts {
        Some(parts) => {
            let total = hw.ram_total.unwrap_or(1.0).max(1.0);
            let seg = |v: f64, c: Color| -> Element<'static, Message> {
                container(Space::with_width(Length::FillPortion(
                    ((v / total) * 100.0).round().clamp(0.0, 100.0) as u16,
                )))
                .height(6)
                .style(move |_| container::Style {
                    background: Some(c.into()),
                    ..Default::default()
                })
                .into()
            };
            row![
                seg(parts.experts.unwrap_or(0.0), theme::T_CPU),
                seg(parts.other.unwrap_or(0.0), theme::RAISED),
                seg((total - hw.ram_used.unwrap_or(0.0)).max(0.0), theme::SURFACE_ALT),
            ]
            .height(6)
            .into()
        }
        None => bar(
            hw.ram_total
                .filter(|t| *t > 0.0)
                .map(|t| hw.ram_used.unwrap_or(0.0) / t)
                .unwrap_or(0.0),
            theme::FG_2,
        ),
    });
    sys = sys.push(
        row![
            text("Read").size(12).color(theme::FG_3),
            container(
                Canvas::new(Spark {
                    data: charts::tail(hw.disk_hist.as_deref().unwrap_or(&[])),
                    max: 10.0,
                })
                .width(120)
                .height(20)
            ),
            Space::with_width(Length::Fill),
            text(format!(
                "{} MB/s",
                hw.disk_read_mb.map(|d| format!("{d:.1}")).unwrap_or("-".into())
            ))
            .size(12)
            .font(Font::MONOSPACE)
            .color(theme::FG_2),
        ]
        .spacing(10)
        .align_y(iced::Alignment::Center),
    );
    let held = match (web.engine.expert_slots, web.engine.expert_total) {
        (Some(slots), Some(total)) if total > 0 => format!("{} of {}", slots.min(total), total),
        _ => String::new(),
    };
    sys = sys.push(
        column![
            kv_row("Uptime", crate::uptime(web)),
            kv_row(
                "Driver",
                if st.driver.is_empty() {
                    "-".into()
                } else {
                    format!(
                        "{} CUDA {}",
                        st.driver,
                        if st.cuda.is_empty() { "-".into() } else { st.cuda.clone() }
                    )
                },
            ),
        ]
        .spacing(2),
    );
    if !held.is_empty() {
        sys = sys.push(kv_row("Experts in VRAM", held));
    }
    if let Some(v) = web.engine.version.as_ref() {
        sys = sys.push(kv_row(
            "Tempest",
            format!(
                "{}{}",
                v,
                web.engine
                    .commit
                    .as_ref()
                    .filter(|c| *c != "unknown")
                    .map(|c| format!(" {c}"))
                    .unwrap_or_default()
            ),
        ));
    }

    row![
        container(scrollable(gpu_col).height(Length::Fill))
            .width(Length::FillPortion(3))
            .height(Length::Fill),
        container(scrollable(sys).height(Length::Fill))
            .width(Length::FillPortion(1))
            .height(Length::Fill),
    ]
    .spacing(40)
    .padding(theme::pad(18.0, 0.0, 20.0, 0.0))
    .height(Length::Fill)
    .into()
}

#[allow(clippy::too_many_arguments)]
fn sb_metric<'a>(
    name: &'a str,
    now: Option<String>,
    hist: Option<Vec<Option<f64>>>,
    lo: f64,
    hi: f64,
    accent: bool,
    limit: Option<f64>,
) -> Element<'a, Message> {
    column![
        row![
            text(name).size(11).color(theme::FG_3).font(Font::MONOSPACE),
            Space::with_width(Length::Fill),
            text(now.unwrap_or("-".into()))
                .size(12)
                .font(Font::MONOSPACE)
                .color(theme::FG_2),
        ],
        Canvas::new(charts::SbChart {
            data: hist.unwrap_or_default(),
            lo,
            hi,
            accent,
            limit,
        })
        .width(Length::Fill)
        .height(40),
    ]
    .spacing(4)
    .width(Length::FillPortion(1))
    .into()
}

// ---- Logs ----

fn logs_pane<'a>(logs: &'a LogPane) -> Element<'a, Message> {
    let mut col = column![
        row![text(logs.status_word()).size(12).color(theme::FG_3),].padding([6, 0]),
    ]
    .spacing(4);
    if let Some(note) = &logs.note {
        col = col.push(container(text(note).size(13).color(theme::FG_3)).padding([20, 0]));
    } else if logs.lines.is_empty() {
        col = col.push(container(text("No log lines yet").size(13).color(theme::FG_3)).padding([20, 0]));
    } else {
        let mut lines = column![].spacing(0);
        for (i, l) in logs.lines.iter().enumerate() {
            let newest = i + 1 == logs.lines.len();
            let color = if newest && l.lvl == "info" {
                theme::FG
            } else {
                lvl_color(&l.lvl)
            };
            lines = lines.push(
                row![
                    cell(crate::fmt_clock(l.t), theme::FG_3, 76, true, 13.0),
                    cell(l.src.clone(), theme::FG_3, 40, true, 13.0),
                    container(text(&l.msg).size(13).font(Font::MONOSPACE).color(color))
                        .width(Length::Fill),
                ]
                .spacing(10)
                .padding([0, 4]),
            );
        }
        col = col.push(
            container(
                scrollable(lines)
                    .id(scrollable::Id::new(LOG_SCROLL_ID))
                    .height(Length::Fill),
            )
            .height(Length::Fill),
        );
    }
    col.into()
}