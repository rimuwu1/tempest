//! The 36 px footer (`serve/web/index.html` footers + `app.js drawTotals` /
//! `drawTicker`): the newest log line, the session totals and the heart.

use iced::widget::{button, container, row, text, Space};
use iced::{Element, Font, Length};

use crate::api;
use crate::panels::LogPane;
use crate::theme;
use crate::Message;

fn usd(v: f64) -> String {
    if v == 0.0 {
        "$0".into()
    } else if v < 0.01 {
        format!("${v:.4}")
    } else if v < 1.0 {
        format!("${v:.3}")
    } else if v < 100.0 {
        format!("${v:.2}")
    } else {
        format!("${}", crate::fmt_kn(v))
    }
}

pub fn view(web: &Option<api::StateSnapshot>, logs: &LogPane) -> Element<'static, Message> {
    // the ticker: the newest log line, coloured by its level
    let (ticker_txt, ticker_color) = match &logs.last {
        Some(l) => (
            format!(
                "{}  {}  {}",
                crate::fmt_clock(l.t),
                l.src,
                crate::short_log(&l.msg)
            ),
            match l.lvl.as_str() {
                "warn" => theme::WARN,
                "err" => theme::ERR,
                _ => theme::FG_2,
            },
        ),
        None => (String::new(), theme::FG_3),
    };

    // the totals: cost, then requests and tokens (app.js drawTotals)
    let totals = match web.as_ref().and_then(|w| w.totals.requests).filter(|n| *n > 0) {
        Some(_) => {
            let t = &web.as_ref().unwrap().totals;
            let cost = t
                .cost_usd
                .filter(|c| *c > 0.0)
                .map(|c| format!("{} · ", usd(c)))
                .unwrap_or_default();
            format!(
                "{}{} requests · {} in / {} out",
                cost,
                t.requests.unwrap(),
                crate::fmt_big(t.prompt.unwrap_or(0) as f64),
                crate::fmt_big(t.written.unwrap_or(0) as f64),
            )
        }
        None => String::new(),
    };

    container(
        row![
            button(
                row![text(ticker_txt).size(12).font(Font::MONOSPACE).color(ticker_color)]
                    .width(Length::Fill)
            )
            .on_press(Message::SetTab(crate::panels::PaneTab::Logs))
            .width(Length::Fill)
            .padding(0)
            .style(|_: &iced::Theme, _: button::Status| button::Style {
                background: Some(iced::Color::TRANSPARENT.into()),
                ..Default::default()
        }),
        text(totals).size(12).font(Font::MONOSPACE).color(theme::FG_3),
        Space::with_width(24),
        text("♥").size(13).color(theme::FG_3),
    ]
    .spacing(24)
    .align_y(iced::Alignment::Center)
    .padding([0.0, theme::GUT])
    .height(theme::FOOT_H),
    )
    .width(Length::Fill)
    .style(theme::tail_style)
    .into()
}