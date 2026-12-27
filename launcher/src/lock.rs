//! The API-key lock screen (`serve/web/lock.js`): shown while the server asks
//! for a key and the app has none (or a wrong one). The key is kept in the app
//! data dir (`main.rs` persists it) and sent as a bearer header.

use iced::widget::{button, column, container, row, text, text_input, Space};
use iced::{Element, Font, Length};

use crate::theme;
use crate::Message;

pub fn view(key_input: &str, refused: bool, base_url: &str) -> Element<'static, Message> {
    let host = base_url
        .trim_start_matches("http://")
        .trim_start_matches("https://")
        .trim_end_matches('/');

    let field = row![
        text_input("Key", key_input)
            .on_input(Message::KeyInputChanged)
            .on_submit(Message::SubmitKey)
            .secure(true)
            .size(20)
            .padding([0, 18])
            .width(Length::Fill),
        button(text("Connect").size(17).color(theme::ACCENT))
            .on_press(Message::SubmitKey)
            .padding([0, 28])
            .height(60)
            .style(theme::btn_accent),
    ]
    .spacing(12);

    let field = container(field)
        .width(620)
        .style(move |_| container::Style {
            background: Some(
                iced::Color::from_rgb(12.0 / 255.0, 15.0 / 255.0, 18.0 / 255.0).into(),
            ),
            border: iced::Border {
                color: if refused {
                    iced::Color::from_rgba(217.0 / 255.0, 58.0 / 255.0, 91.0 / 255.0, 0.6)
                } else {
                    theme::LINE
                },
                width: 1.0,
                radius: 6.0.into(),
            },
            ..Default::default()
        });

    let note: Element<'static, Message> = if refused {
        container(text("The server refused that key.").size(14).font(Font::MONOSPACE).color(theme::ERR))
            .padding([16, 0])
            .into()
    } else {
        Space::with_height(1).into()
    };

    container(
        column![
            row![
                text("🔒").size(12),
                text("API KEY")
                    .size(12)
                    .color(theme::FG_3)
                    .font(Font::MONOSPACE),
            ]
            .spacing(8)
            .align_y(iced::Alignment::Center),
            text("This server asks for a key")
                .size(44)
                .color(theme::FG),
            text("Paste the key it was started with (--api-key). It stays on this machine.")
                .size(16)
                .color(theme::FG_2),
            field,
            text(format!("→ {host}"))
                .size(12)
                .color(theme::FG_3)
                .font(Font::MONOSPACE),
            note,
        ]
        .spacing(18)
        .align_x(iced::Alignment::Center)
        .width(620),
    )
    .width(Length::Fill)
    .height(Length::Fill)
    .center_x(Length::Fill)
    .center_y(Length::Fill)
    .into()
}