//! The live agent timeline (`paseo-ref` `agent-stream/`, `timeline/`): a
//! `scrollable` of user / assistant / system rows with a bottom anchor, a
//! chat-find filter and per-row thinking collapse.

use iced::widget::{button, column, container, row, scrollable, text, text_input, Space};
use iced::{Element, Font, Length, Task};

use crate::paseo::tool_calls;
use crate::theme;
use crate::{paseo::PaseoMsg, Message};

fn msg(m: PaseoMsg) -> Message {
    Message::Paseo(m)
}

pub const SCROLL_ID: &str = "paseo-timeline";

#[derive(Debug, Clone)]
pub enum Row {
    User(String),
    Assistant {
        text: String,
        thinking: String,
        think_open: bool,
    },
    System(String),
    Tool(tool_calls::Call),
}

/// One decoded agent stdout event, folded into [`State::rows`].
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    User(String),
    Assistant(String),
    Thinking(String),
    System(String),
    Tool { name: String, input: String },
    ToolResult { name: String, output: String, ok: bool },
}

#[derive(Debug, Clone)]
pub struct State {
    pub rows: Vec<Row>,
    pub follow: bool,
    pub find: String,
    pub find_open: bool,
}

impl Default for State {
    fn default() -> Self {
        Self {
            rows: Vec::new(),
            follow: true,
            find: String::new(),
            find_open: false,
        }
    }
}

impl State {
    /// Fold one event in; returns whether the view should re-anchor to the bottom.
    pub fn apply(&mut self, ev: Event) -> bool {
        match ev {
            Event::User(t) => self.rows.push(Row::User(t)),
            Event::Assistant(t) => match self.rows.last_mut() {
                Some(Row::Assistant { text, .. }) => text.push_str(&t),
                _ => self.rows.push(Row::Assistant {
                    text: t,
                    thinking: String::new(),
                    think_open: false,
                }),
            },
            Event::Thinking(t) => match self.rows.last_mut() {
                Some(Row::Assistant { thinking, .. }) => thinking.push_str(&t),
                _ => self.rows.push(Row::Assistant {
                    text: String::new(),
                    thinking: t,
                    think_open: false,
                }),
            },
            Event::System(t) => self.rows.push(Row::System(t)),
            Event::Tool { name, input } => {
                self.rows.push(Row::Tool(tool_calls::Call::new(name, input)))
            }
            Event::ToolResult { name, output, ok } => {
                let target = self.rows.iter_mut().rev().find_map(|r| match r {
                    Row::Tool(c) if c.name == name && c.status == tool_calls::ToolStatus::Running => {
                        Some(c)
                    }
                    _ => None,
                });
                if let Some(c) = target {
                    c.status = if ok { tool_calls::ToolStatus::Done } else { tool_calls::ToolStatus::Failed };
                    c.output = output;
                    c.duration_ms = Some(c.elapsed_ms());
                }
            }
        }
        self.follow
    }
}

/// Bottom anchor: scroll to the end when new rows land and we are following.
pub fn scroll_task<T>(follow: bool) -> Task<T> {
    if follow {
        scrollable::scroll_to(
            scrollable::Id::new(SCROLL_ID),
            scrollable::AbsoluteOffset { x: 0.0, y: 1.0e6 },
        )
    } else {
        Task::none()
    }
}

fn row_view(row: &Row, i: usize) -> Element<'_, Message> {
    match row {
        Row::User(t) => container(text(t.clone()).size(13).color(theme::fg()))
            .width(Length::Fill)
            .padding([6, 8])
            .style(theme::bubble_style(true))
            .into(),
        Row::Assistant {
            text: body,
            thinking,
            think_open,
        } => {
            let mut col = column![].spacing(4);
            if !thinking.is_empty() {
                let mut think = column![].spacing(2);
                if *think_open {
                    think = think.push(
                        text(thinking.clone())
                            .size(12)
                            .color(theme::fg_3())
                            .font(Font::MONOSPACE),
                    );
                }
                col = col.push(
                    column![
                        button(
                            text(if *think_open { "▾ thinking" } else { "▸ thinking" })
                                .size(11)
                                .color(theme::fg_3())
                        )
                        .on_press(msg(PaseoMsg::Timeline(TimelineMsg::ToggleThink(i))))
                        .padding([0, 4])
                        .style(theme::btn_quiet),
                        container(think).width(Length::Fill).padding([0, 6]),
                    ]
                    .spacing(2),
                );
            }
            col = col.push(text(body.clone()).size(13).color(theme::fg()));
            container(col)
                .width(Length::Fill)
                .padding([6, 8])
                .style(theme::bubble_style(false))
                .into()
        }
        Row::System(t) => container(text(t.clone()).size(12).color(theme::fg_3()))
            .width(Length::Fill)
            .padding([4, 8])
            .into(),
        Row::Tool(call) => tool_calls::view(call, msg(PaseoMsg::Timeline(TimelineMsg::ToggleTool(i))))
            .into(),
    }
}

#[derive(Debug, Clone)]
pub enum TimelineMsg {
    ToggleThink(usize),
    ToggleTool(usize),
    SetFind(String),
    ToggleFind,
}

pub fn view(st: &State) -> Element<'_, Message> {
    let needle = st.find.trim().to_ascii_lowercase();
    let mut list = column![].spacing(4);
    let mut shown = 0usize;

    for (i, row) in st.rows.iter().enumerate() {
        let hit = |s: &str| needle.is_empty() || s.to_ascii_lowercase().contains(&needle);
        let keep = match row {
            Row::User(t) => hit(t),
            Row::Assistant { text: b, thinking, .. } => hit(b) || hit(thinking),
            Row::System(t) => hit(t),
            Row::Tool(c) => hit(&c.name) || hit(&c.output),
        };
        if !keep {
            continue;
        }
        shown += 1;
        list = list.push(row_view(row, i));
    }

    if shown == 0 {
        list = list.push(text("No messages").size(12).color(theme::fg_3()));
    }

    let mut head = column![].spacing(4);
    if st.find_open {
        head = head.push(
            row![
                text_input("Find in timeline", &st.find)
                    .on_input(|s| msg(PaseoMsg::Timeline(TimelineMsg::SetFind(s))))
                    .size(12)
                    .padding([3, 6]),
                button(text("✕").size(11).color(theme::fg_3()))
                    .on_press(msg(PaseoMsg::Timeline(TimelineMsg::ToggleFind)))
                    .padding([2, 6])
                    .style(theme::btn_quiet),
                text(format!("{shown} match{}", if shown == 1 { "" } else { "es" }))
                    .size(11)
                    .color(theme::fg_3()),
                Space::with_width(Length::Fill),
            ]
            .spacing(6)
            .align_y(iced::alignment::Vertical::Center),
        );
    } else {
        head = head.push(
            row![
                Space::with_width(Length::Fill),
                button(text("Find").size(11).color(theme::fg_3()))
                    .on_press(msg(PaseoMsg::Timeline(TimelineMsg::ToggleFind)))
                    .padding([2, 6])
                    .style(theme::btn_quiet),
            ]
            .spacing(6),
        );
    }

    container(
        column![
            head,
            container(scrollable(list).height(Length::Fill).id(scrollable::Id::new(SCROLL_ID)))
                .padding([6, 0]),
        ]
        .spacing(4),
    )
    .width(Length::Fill)
    .height(Length::Fill)
    .into()
}