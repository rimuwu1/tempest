//! Expandable tool-call cards (`paseo-ref` `tool-calls/`): name, status badge,
//! input/output JSON and duration, with an expand/collapse toggle.

use std::time::Instant;

use iced::widget::{button, column, container, row, text, Space};
use iced::{Color, Element, Font, Length};

use crate::theme;
use crate::Message;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolStatus {
    Running,
    Done,
    Failed,
}

impl ToolStatus {
    pub fn label(self) -> &'static str {
        match self {
            ToolStatus::Running => "running",
            ToolStatus::Done => "done",
            ToolStatus::Failed => "failed",
        }
    }

    pub fn color(self) -> Color {
        match self {
            ToolStatus::Running => theme::accent(),
            ToolStatus::Done => theme::OK,
            ToolStatus::Failed => theme::ERR,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Call {
    pub name: String,
    pub status: ToolStatus,
    pub input: String,
    pub output: String,
    pub duration_ms: Option<f64>,
    pub open: bool,
    started: Instant,
}

impl Call {
    pub fn new(name: String, input: String) -> Self {
        Self {
            name,
            status: ToolStatus::Running,
            input,
            output: String::new(),
            duration_ms: None,
            open: false,
            started: Instant::now(),
        }
    }

    pub fn elapsed_ms(&self) -> f64 {
        self.started.elapsed().as_secs_f64() * 1000.0
    }
}

fn pretty(raw: &str) -> String {
    match serde_json::from_str::<serde_json::Value>(raw) {
        Ok(v) => serde_json::to_string_pretty(&v).unwrap_or_else(|_| raw.to_string()),
        Err(_) => raw.to_string(),
    }
}

pub fn view(call: &Call, toggle: Message) -> Element<'_, Message> {
    let mut head = row![
        button(
            text(if call.open { "▾" } else { "▸" }).size(11).color(theme::fg_3())
        )
        .on_press(toggle)
        .padding([0, 4])
        .style(theme::btn_quiet),
        text(call.name.clone()).size(12).color(theme::fg()).font(Font::MONOSPACE),
        container(text(call.status.label()).size(10).color(call.status.color()))
            .padding([1, 5])
            .style(|_| container::Style {
                background: Some(
                    Color::from_rgba(
                        call.status.color().r,
                        call.status.color().g,
                        call.status.color().b,
                        0.16,
                    )
                    .into(),
                ),
                border: iced::Border {
                    color: call.status.color(),
                    width: 1.0,
                    radius: 4.0.into(),
                },
                ..Default::default()
            }),
        Space::with_width(Length::Fill),
    ]
    .spacing(6);

    if let Some(ms) = call.duration_ms {
        head = head.push(text(format!("{:.0} ms", ms)).size(11).color(theme::fg_3()));
    }

    let mut card = column![
        container(head).width(Length::Fill).padding([4, 6]),
    ]
    .spacing(0);

    if call.open {
        let mut body = column![].spacing(4);
        if !call.input.is_empty() {
            body = body.push(
                column![
                    text("input").size(10).color(theme::fg_3()),
                    text(pretty(&call.input)).size(11).color(theme::fg_2()).font(Font::MONOSPACE),
                ]
                .spacing(2),
            );
        }
        if !call.output.is_empty() {
            body = body.push(
                column![
                    text("output").size(10).color(theme::fg_3()),
                    text(pretty(&call.output)).size(11).color(theme::fg_2()).font(Font::MONOSPACE),
                ]
                .spacing(2),
            );
        }
        card = card.push(
            container(body)
                .width(Length::Fill)
                .padding([6, 10])
                .style(theme::log_pane_style),
        );
    }

    container(card)
        .width(Length::Fill)
        .padding([2, 0])
        .style(theme::pane_card_style)
        .into()
}