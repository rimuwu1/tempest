//! The top bar (`serve/web/topbar.js`): the pixel-art Tempest mark from
//! `mark.svg`, the wordmark, the model picker with the live/offline state, the
//! nav tabs, Share and the "…" menu (server URL, reload/sleep/wake).
//! Popovers render in-flow under the bar in M1 (floating `.pp` overlays are a
//! noted gap).

use iced::widget::{
    button, column, container, row, scrollable, text, text_input, Row, Space,
};
use iced::{Color, Element, Font, Length};

use crate::api::{self, ModelRow};
use crate::theme;
use crate::{Message, MenuKind, Page};

const MARK_SVG: &str = include_str!("../../serve/web/mark.svg");

fn sep() -> Element<'static, Message> {
    container(Space::with_width(1).height(20))
        .style(|_| container::Style {
            background: Some(theme::LINE.into()),
            ..Default::default()
        })
        .into()
}

fn nav_btn<'a>(label: &'a str, page: Page, current: Page) -> Element<'a, Message> {
    let active = page == current;
    button(
        text(label)
            .size(14)
            .color(if active { theme::FG } else { theme::FG_3 }),
    )
    .on_press(Message::SwitchPage(page))
    .padding([8, 0])
    .style(move |_: &iced::Theme, status: button::Status| button::Style {
        background: Some(
            (if matches!(status, button::Status::Hovered) && !active {
                theme::FG_2
            } else {
                Color::TRANSPARENT
            })
                .into(),
        ),
        text_color: theme::FG,
        ..Default::default()
    })
    .into()
}

fn btn_accent_top<'a>(label: &'a str, msg: Message) -> Element<'a, Message> {
    button(text(label).size(13).color(theme::ACCENT))
        .on_press(msg)
        .padding([0, 14])
        .height(32)
        .style(theme::btn_accent)
        .into()
}

fn btn_quiet_top<'a>(label: &'a str, msg: Message) -> Element<'a, Message> {
    button(text(label).size(14).color(theme::FG_2))
        .on_press(msg)
        .padding([0, 10])
        .height(32)
        .style(theme::btn_quiet)
        .into()
}

/// The model picker's state word and dot colour (topbar.js `view()`).
fn status(web: &Option<api::StateSnapshot>, locked: bool) -> (&'static str, Color) {
    match web {
        None if locked => ("Locked", Color::from_rgb(196.0 / 255.0, 86.0 / 255.0, 107.0 / 255.0)),
        None => ("Connecting", theme::FG_3),
        Some(web) => match web.live.state.as_str() {
            "loading" => ("Loading", theme::WARN),
            "asleep" => ("Asleep", theme::FG_2),
            "unloaded" => ("Offline", Color::from_rgb(196.0 / 255.0, 86.0 / 255.0, 107.0 / 255.0)),
            _ => ("Ready", Color::from_rgb(157.0 / 255.0, 175.0 / 255.0, 85.0 / 255.0)),
        },
    }
}

fn model_name(web: &Option<api::StateSnapshot>) -> String {
    match web {
        None => String::new(),
        Some(web) => {
            if let Some(m) = web.models.iter().find(|m| m.status.value == "loading") {
                return m.id.clone();
            }
            web.engine.model.clone()
        }
    }
}

fn model_row(m: ModelRow, current: String, busy: bool) -> Element<'static, Message> {
    let on = m.id == current && m.status.value == "loaded" && !m.asleep.unwrap_or(false);
    let go = m.status.value == "unloaded"
        || (m.status.value == "failed" && m.status.error.is_none())
        || (m.status.value == "loaded" && m.asleep.unwrap_or(false));
    let (icon, icon_color) = if on {
        ("✓", theme::OK)
    } else if m.asleep.unwrap_or(false) && m.status.value == "loaded" {
        ("z", theme::FG_2)
    } else {
        match m.status.value.as_str() {
            "loading" => ("…", theme::WARN),
            "failed" => ("!", theme::ERR),
            "loaded" => ("✓", theme::OK),
            _ => ("⏻", theme::FG_3),
        }
    };
    let facts = {
        let mut v = Vec::new();
        if let Some(ctx) = m.context_length {
            v.push(crate::fmt_kt(ctx as f64));
        }
        if let Some(b) = &m.basalt {
            if let Some(gpus) = b.gpus {
                v.push(format!("{gpus} {}", if gpus > 1 { "GPUs" } else { "GPU" }));
            }
        }
        v.join("  ·  ")
    };
    let btn = button(
        row![
            column![
                text(m.id.clone()).size(13).color(theme::FG),
                text(facts).size(11).color(theme::FG_3).font(Font::MONOSPACE),
            ]
            .spacing(3)
            .width(Length::Fill),
            text(icon).size(15).color(icon_color),
        ]
        .spacing(10)
        .align_y(iced::Alignment::Center)
        .padding([8, 8]),
    )
    .width(Length::Fill)
    .style(move |_: &iced::Theme, status: button::Status| button::Style {
        background: Some(
            (if matches!(status, button::Status::Hovered) {
                theme::SURFACE_ALT
            } else {
                Color::TRANSPARENT
            })
                .into(),
        ),
        text_color: theme::FG_2,
        ..Default::default()
    });
    let btn = if go && !busy {
        btn.on_press(Message::PickModel(m.id.clone()))
    } else {
        btn
    };
    container(btn).width(Length::Fill).into()
}

fn popover<'a>(title: &'a str, body: Element<'a, Message>, width: f32) -> Element<'a, Message> {
    container(
        column![
            container(
                text(title)
                    .size(11)
                    .color(theme::FG_3)
                    .font(Font::MONOSPACE)
            )
                .padding(theme::pad(6.0, 14.0, 4.0, 14.0)),
            body,
        ]
        .padding([0, 8]),
    )
    .width(width)
    .style(theme::popover_style)
    .into()
}

pub fn view<'a>(
    page: Page,
    menu: Option<MenuKind>,
    web: &'a Option<api::StateSnapshot>,
    url_input: &'a str,
    locked: bool,
) -> Element<'a, Message> {
    let (word, dot) = status(web, locked);
    let name = model_name(web);
    let count = web
        .as_ref()
        .and_then(|w| w.live.slots.as_ref())
        .and_then(|s| s.active)
        .unwrap_or(0);
    let busy = web
        .as_ref()
        .map(|w| w.models.iter().any(|m| m.status.value == "loading" || m.status.value == "starting"))
        .unwrap_or(false);

    let mark: Element<'static, Message> = iced::widget::svg::Svg::new(
        iced::widget::svg::Handle::from_memory(MARK_SVG.as_bytes().to_vec()),
    )
    .width(28)
    .height(28)
    .into();

    let model_btn = button(
        row![
            text(if name.is_empty() { "Select a model".to_string() } else { name.clone() })
                .size(14)
                .color(if name.is_empty() { theme::FG_3 } else { theme::FG }),
            text(format!("· {word}")).size(13).color(dot),
        ]
        .spacing(6)
        .align_y(iced::Alignment::Center)
        .padding([0, 12]),
    )
    .height(32)
    .style(theme::btn_quiet)
    .on_press(Message::ToggleMenu(MenuKind::Model));

    let mut requests_tab: Row<'a, Message> = row![
        text("Requests").size(14).color(if page == Page::Requests { theme::FG } else { theme::FG_3 }),
    ];
    if count > 0 {
        requests_tab = requests_tab.push(
            text(format!(" {count}"))
                .size(12)
                .font(Font::MONOSPACE)
                .color(if page == Page::Requests { theme::FG_2 } else { theme::FG_3 }),
        );
    }
    let requests_btn: Element<'a, Message> = button(requests_tab)
        .on_press(Message::SwitchPage(Page::Requests))
        .padding([8, 0])
        .style(move |_: &iced::Theme, status: button::Status| button::Style {
            background: Some(
                (if matches!(status, button::Status::Hovered) {
                    theme::FG_2
                } else {
                    Color::TRANSPARENT
                })
                    .into(),
            ),
            text_color: theme::FG,
            ..Default::default()
        })
        .into();

    let bar = row![
        mark,
        text("Tempest").size(22).color(theme::FG),
        sep(),
        model_btn,
        Space::with_width(Length::Fill),
        nav_btn("Console", Page::Console, page),
        requests_btn,
        nav_btn("Chat", Page::Chat, page),
        nav_btn("Bench", Page::Bench, page),
        nav_btn("Harness", Page::Harness, page),
        nav_btn("Launcher", Page::Launcher, page),
        sep(),
        btn_accent_top("Share", Message::ToggleMenu(MenuKind::Share)),
        btn_quiet_top("⋯", Message::ToggleMenu(MenuKind::More)),
    ]
    .spacing(16)
    .align_y(iced::Alignment::Center)
    .padding([0, 28])
    .height(theme::HEAD_H);

    let pop: Option<Element<'a, Message>> = match menu {
        Some(MenuKind::Model) => {
            let models: Vec<ModelRow> = web.as_ref().map(|w| w.models.clone()).unwrap_or_default();
            let current = name.clone();
            let mut list = column![].spacing(0);
            if models.is_empty() {
                list = list.push(
                    container(text("No models").size(13).color(theme::FG_3)).padding([10, 14])
                );
            } else {
                for m in models {
                    list = list.push(model_row(m, current.clone(), busy));
                }
            }
            Some(popover(
                "MODELS",
                container(scrollable(list).height(Length::Shrink)).max_height(420).into(),
                290.0,
            ))
        }
        Some(MenuKind::Share) => Some(popover(
            "SHARE",
            column![
                button(text("Best this session").size(13).color(theme::FG_2))
                    .on_press(Message::OpenShare)
                    .width(Length::Fill)
                    .padding([8, 8])
                    .style(theme::btn_quiet),
                button(text("Benchmark").size(13).color(theme::FG_2))
                    .on_press(Message::SwitchPage(Page::Bench))
                    .width(Length::Fill)
                    .padding([8, 8])
                    .style(theme::btn_quiet),
            ]
            .spacing(4)
            .padding([0, 6])
            .into(),
            200.0,
        )),
        Some(MenuKind::More) => Some(popover(
            "SERVER",
            column![
                row![
                    text_input("http://127.0.0.1:11435", url_input)
                        .on_input(Message::UrlInputChanged)
                        .on_submit(Message::ApplyUrl)
                        .size(13)
                        .padding([8, 10])
                        .width(Length::Fill),
                    button(text("Apply").size(13).color(theme::ACCENT))
                        .on_press(Message::ApplyUrl)
                        .padding([8, 10])
                        .style(theme::btn_quiet),
                ]
                .spacing(8)
                .padding(theme::pad(0.0, 14.0, 8.0, 14.0)),
                container(Space::with_height(1))
                    .width(Length::Fill)
                    .style(|_| container::Style {
                        background: Some(theme::LINE_SOFT.into()),
                        ..Default::default()
                    }),
                column![
                    menu_item("Reload state", Message::ReloadState),
                    menu_item("Sleep", Message::SleepModel),
                    menu_item("Wake", Message::WakeModel),
                    menu_item("Unload model", Message::UnloadModel),
                ]
                .spacing(2)
                .padding([6, 6]),
            ]
            .into(),
            300.0,
        )),
        None => None,
    };

    match pop {
        Some(pop) => column![
            container(bar).width(Length::Fill).style(theme::topbar_style),
            container(pop).padding(theme::pad(8.0, 28.0, 0.0, 28.0)).width(Length::Fill),
        ]
        .spacing(0)
        .into(),
        None => container(bar).width(Length::Fill).style(theme::topbar_style).into(),
    }
}

fn menu_item<'a>(label: &'a str, msg: Message) -> Element<'a, Message> {
    button(text(label).size(13).color(theme::FG_2))
        .on_press(msg)
        .width(Length::Fill)
        .padding([7, 8])
        .style(theme::btn_quiet)
        .into()
}