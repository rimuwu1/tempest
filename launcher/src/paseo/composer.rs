//! The composer (`paseo-ref` `composer/`, `agent-controls/`): a multiline
//! prompt input, the model picker (from `models_catalog`), the effort picker,
//! Send / Stop buttons and the queued-prompt badge.

use iced::widget::{
    button, column, container, pick_list, row, text, text_editor, Space,
};
use iced::{Element, Font, Length};

use crate::models_catalog::InstalledModel;
use crate::theme;
use crate::{paseo::PaseoMsg, Message};

fn msg(m: PaseoMsg) -> Message {
    Message::Paseo(m)
}

pub const EFFORTS: [&str; 4] = ["off", "low", "high", "xhigh"];

#[derive(Debug)]
pub struct State {
    pub content: text_editor::Content,
    pub model: Option<String>,
    pub effort: String,
    pub busy: bool,
    pub queued: Vec<String>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            content: text_editor::Content::new(),
            model: None,
            effort: "high".into(),
            busy: false,
            queued: Vec::new(),
        }
    }
}

impl State {
    pub fn prompt(&self) -> String {
        self.content.text().trim().to_string()
    }

    pub fn clear(&mut self) {
        self.content = text_editor::Content::new();
    }
}

#[derive(Debug, Clone)]
pub enum ComposerMsg {
    Edit(text_editor::Action),
    Model(String),
    Effort(String),
    Send,
    Stop,
}

fn model_label(m: &InstalledModel) -> String {
    m.display_name.clone()
}

pub fn view<'a>(st: &'a State, models: &'a [InstalledModel]) -> Element<'a, Message> {
    let options: Vec<String> = models.iter().map(model_label).collect();
    let selected = st
        .model
        .clone()
        .or_else(|| options.first().cloned());

    let mut controls = row![].spacing(6);
    if !options.is_empty() {
        controls = controls.push(
            pick_list(options, selected, |m| msg(PaseoMsg::Composer(ComposerMsg::Model(m))))
                .text_size(12)
                .padding([3, 8])
                .width(290)
                .style(theme::pick_list_style),
        );
    }
    for e in EFFORTS {
        controls = controls.push(
            button(text(e).size(11).color(if st.effort == e { theme::fg() } else { theme::fg_3() }))
                .on_press(msg(PaseoMsg::Composer(ComposerMsg::Effort(e.to_string()))))
                .padding([3, 7])
                .style(theme::btn_subtab(st.effort == e)),
        );
    }

    if !st.queued.is_empty() {
        controls = controls.push(
            container(text(format!("{} queued", st.queued.len())).size(11).color(theme::accent()))
                .padding([2, 6])
                .style(|_| container::Style {
                    background: Some(theme::EMBER_LINE.into()),
                    border: iced::Border {
                        color: theme::accent(),
                        width: 1.0,
                        radius: 5.0.into(),
                    },
                    ..Default::default()
                }),
        );
    }

    controls = controls.push(Space::with_width(Length::Fill));
    controls = controls.push(
        button(
            text(if st.busy { "Stop" } else { "Send" })
                .size(13)
                .color(if st.busy { theme::GARNET } else { theme::accent() }),
        )
        .on_press(msg(PaseoMsg::Composer(if st.busy {
            ComposerMsg::Stop
        } else {
            ComposerMsg::Send
        })))
        .padding([5, 14])
        .style(if st.busy { theme::btn_danger } else { theme::btn_accent }),
    );

    container(
        column![
            container(
                text_editor(&st.content)
                    .placeholder("Ask the agent…")
                    .on_action(|a| msg(PaseoMsg::Composer(ComposerMsg::Edit(a))))
                    .size(13)
                    .font(Font::MONOSPACE)
                    .padding([6, 8])
                    .height(Length::Shrink),
            )
            .width(Length::Fill)
            .style(|_| container::Style {
                background: Some(theme::surface().into()),
                border: iced::Border { color: theme::fg_3(), width: 1.0, radius: 6.0.into() },
                ..Default::default()
            }),
            row![controls].spacing(6).align_y(iced::alignment::Vertical::Center),
        ]
        .spacing(6),
    )
    .width(Length::Fill)
    .padding([8, 0])
    .style(theme::pane_card_style)
    .into()
}