//! The Paseo sidebar (`paseo-ref` `sidebar-nav/`): the New Workspace / Search
//! header, the workspace (project) list with an active indicator, and the
//! Schedules & Agents status counts in the footer.

use iced::widget::{button, column, container, row, scrollable, text, text_input, Space};
use iced::{Element, Length};

use crate::theme;
use crate::paseo::agents;
use crate::{paseo::PaseoMsg, Message};

fn msg(m: PaseoMsg) -> Message {
    Message::Paseo(m)
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Workspace {
    pub name: String,
    pub path: String,
}

#[derive(Debug, Clone)]
pub struct State {
    pub workspaces: Vec<Workspace>,
    pub active: Option<usize>,
    pub filter: String,
    pub new_open: bool,
    pub new_path: String,
}

impl Default for State {
    fn default() -> Self {
        Self {
            workspaces: Vec::new(),
            active: None,
            filter: String::new(),
            new_open: false,
            new_path: String::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub enum Msg {
    New,
    SetPath(String),
    Create,
    Cancel,
    Filter(String),
    Select(usize),
}

/// The workspace rows the filter lets through, as `(index, workspace)`.
pub fn visible(st: &State) -> Vec<(usize, &Workspace)> {
    let f = st.filter.trim().to_ascii_lowercase();
    st.workspaces
        .iter()
        .enumerate()
        .filter(|(_, w)| {
            f.is_empty()
                || w.name.to_ascii_lowercase().contains(&f)
                || w.path.to_ascii_lowercase().contains(&f)
        })
        .collect()
}

fn action_btn<'a>(label: &'a str, m: PaseoMsg) -> Element<'a, Message> {
    button(text(label).size(12).color(theme::fg_2()))
        .on_press(msg(m))
        .padding([4, 8])
        .style(theme::btn_quiet)
        .into()
}

pub fn view<'a>(st: &'a State, reg: &'a agents::Registry) -> Element<'a, Message> {
    let (running, idle, errored) = reg.counts();
    let mut header = column![action_btn(
        "+ New Workspace",
        PaseoMsg::Sidebar(Msg::New)
    )]
    .spacing(6);

    if st.new_open {
        header = header.push(
            column![
                text_input(r"C:\path\to\project", &st.new_path)
                    .on_input(|s| msg(PaseoMsg::Sidebar(Msg::SetPath(s))))
                    .on_submit(msg(PaseoMsg::Sidebar(Msg::Create)))
                    .size(12)
                    .padding([4, 6]),
                row![
                    action_btn("Create", PaseoMsg::Sidebar(Msg::Create)),
                    action_btn("Cancel", PaseoMsg::Sidebar(Msg::Cancel)),
                    Space::with_width(Length::Fill),
                ]
                .spacing(6),
            ]
            .spacing(6),
        );
    }

    header = header.push(
        text_input("Search workspaces", &st.filter)
            .on_input(|s| msg(PaseoMsg::Sidebar(Msg::Filter(s))))
            .size(12)
            .padding([4, 6]),
    );

    let rows = visible(st);
    let count = rows.len();
    let mut list = column![].spacing(2);
    for (i, w) in rows {
        let active = st.active == Some(i);
        let accent = container(Space::with_width(2.0).height(28))
            .style(move |_| container::Style {
                background: Some((if active { theme::accent() } else { theme::LINE }).into()),
                ..Default::default()
            });
        list = list.push(
            button(
                row![
                    accent,
                    column![
                        text(w.name.clone())
                            .size(13)
                            .color(if active { theme::fg() } else { theme::fg_2() }),
                        text(w.path.clone()).size(11).color(theme::fg_3()),
                    ]
                    .spacing(1),
                    Space::with_width(Length::Fill),
                ]
                .spacing(8)
                .align_y(iced::alignment::Vertical::Center),
            )
            .on_press(msg(PaseoMsg::Sidebar(Msg::Select(i))))
            .padding([5, 8])
            .width(Length::Fill)
            .style(move |_: &iced::Theme, status: button::Status| button::Style {
                background: Some(
                    (if active {
                        theme::SURFACE_ALT
                    } else if matches!(status, button::Status::Hovered) {
                        theme::LINE_SOFT
                    } else {
                        theme::BG
                    })
                        .into(),
                ),
                text_color: theme::fg(),
                border: iced::Border::default(),
                shadow: iced::Shadow::default(),
            }),
        );
    }
    if count == 0 {
        list = list.push(text("No workspaces").size(12).color(theme::fg_3()));
    }

    let footer = container(
        column![
            text("Schedules & Agents").size(11).color(theme::fg_3()),
            agents::view(reg),
            row![
                text(format!("{running} running")).size(11).color(theme::OK),
                text(format!("{idle} idle")).size(11).color(theme::fg_2()),
                text(format!("{errored} error")).size(11).color(theme::ERR),
            ]
            .spacing(10),
        ]
        .spacing(4),
    )
    .width(Length::Fill)
    .padding([8, 10])
    .style(theme::pane_card_style);

    container(
        column![
            header,
            container(scrollable(list).height(Length::Fill)).padding([6, 0]),
            footer
        ]
        .spacing(8),
    )
    .width(240)
    .height(Length::Fill)
    .padding([10, 10])
    .style(theme::pane_style)
    .into()
}