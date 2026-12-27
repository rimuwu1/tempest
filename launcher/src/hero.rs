//! The hero row (`serve/web/index.html` + `app.js drawHero`/`drawExperts`):
//! DECODE (giant figure + 60 s chart) | PREFILL (same) | EXPERTS (VRAM % +
//! PCIe/CPU/SSD breakdown + the 576-cell hex map).

use iced::widget::{column, container, row, text, Canvas, Space};
use iced::{Color, Element, Font, Length};

use crate::api::{self, RequestRow};
use crate::charts::{self, MiniChart};
use crate::hexmap::{self, HexData, HexMap};
use crate::theme;
use crate::Message;

const HERO_FS: f32 = 60.0; // clamp(56, min(7.5vh, 5.2vw), 128) at 1280x800
const GAP: f32 = 56.0; // clamp(48, 4.5vw, 96)

fn k_label(main: impl Into<String>, note: impl Into<String>) -> Element<'static, Message> {
    row![
        text(main.into())
            .size(11)
            .color(theme::FG_2)
            .font(Font::MONOSPACE),
        container(text(note.into()).size(12).color(theme::FG_3)).padding([0, 10]),
    ]
    .spacing(0)
    .align_y(iced::Alignment::Center)
    .into()
}

fn figure<'a>(value: String, unit: &'a str, color: Color) -> Element<'a, Message> {
    row![
        text(value)
            .size(HERO_FS)
            .font(Font::MONOSPACE)
            .color(color),
        text(unit)
            .size(14)
            .font(Font::MONOSPACE)
            .color(theme::FG_3),
    ]
    .spacing(0)
    .align_y(iced::Alignment::End)
    .into()
}

fn sub(txt: String) -> Element<'static, Message> {
    text(txt).size(12).color(theme::FG_3).into()
}

fn swatch(color: Color, txt: String, value: String) -> Element<'static, Message> {
    row![
        container(Space::with_width(9).height(10)).style(move |_| container::Style {
            background: Some(color.into()),
            ..Default::default()
        }),
        text(format!("{txt} {value}"))
            .size(12)
            .color(theme::FG_2)
            .font(Font::MONOSPACE),
    ]
    .spacing(6)
    .align_y(iced::Alignment::Center)
    .into()
}

/// app.js `drawHero`: the decode column.
fn decode_col(web: &api::StateSnapshot) -> Element<'static, Message> {
    let live = &web.live;
    let generating = live.state == "generating";
    let live_dec = generating && live.tok_s.is_some();
    let last = web.requests.iter().find_map(|r| r.decode_tok_s);
    let dec = if live_dec { live.tok_s } else { last };
    let best = web.best.decode.as_ref().map(|b| b.tok_s).unwrap_or(0.0);
    let color = if live_dec {
        let top = crate::heat_top(best, dec.unwrap_or(0.0));
        theme::heat_at(((dec.unwrap_or(0.0) / top).clamp(0.56, 1.0)) as f32)
    } else {
        theme::FG
    };
    let note = if !live_dec && last.is_some() {
        "last request"
    } else {
        ""
    };
    let slots = live.slots.as_ref();
    let total = slots.and_then(|s| s.total).unwrap_or(1);
    let act = slots.and_then(|s| s.active).unwrap_or(0);
    let sub_txt = if total > 1 {
        if act > 0 {
            format!("{act} of {total} slots busy")
        } else {
            format!("{total} slots idle")
        }
    } else if act > 0 {
        "1 slot busy".into()
    } else {
        "1 slot idle".into()
    };
    column![
        k_label("DECODE", note),
        figure(
            dec.map(|d| format!("{d:.1}")).unwrap_or("-".into()),
            "tok/s",
            color
        ),
        sub(sub_txt),
        container(
            Canvas::new(MiniChart {
                data: charts::tail(&web.history.tok_s),
                accent: live_dec,
                shown: dec,
            })
            .width(Length::Fill)
            .height(Length::Fill)
        )
        .width(Length::Fill)
        .height(Length::Fill)
        .padding(theme::pad(18.0, 0.0, 0.0, 34.0)),
    ]
    .spacing(10)
    .width(Length::FillPortion(12))
    .into()
}

/// app.js `drawHero`: the prefill column.
fn prefill_col(web: &api::StateSnapshot) -> Element<'static, Message> {
    let live = &web.live;
    let reading = live.state == "reading";
    let rp = web.requests.iter().find(|r| crate::real_read(r));
    let last_pre = rp.and_then(crate::read_rate);
    let live_pre = reading
        && live
            .prefill_tok_s_mean
            .map(|v| v > 0.0)
            .unwrap_or(false);
    let pre = if live_pre { live.prefill_tok_s_mean } else { last_pre };
    let best = crate::best_read(Some(web)).map(|b| b.tok_s).unwrap_or(0.0);
    let color = if live_pre {
        let top = crate::heat_top(best, pre.unwrap_or(0.0));
        theme::heat_at(((pre.unwrap_or(0.0) / top).clamp(0.56, 1.0)) as f32)
    } else {
        theme::FG
    };
    let note = if !live_pre && last_pre.is_some() {
        if rp.map(|r| Some(r.id) == web.requests.first().map(|f| f.id)).unwrap_or(false) {
            "last request"
        } else {
            "last read"
        }
    } else {
        ""
    };
    // the last prompt's sub-line
    let r = web.requests.first();
    let sub_txt = match r.filter(|r| r.prompt_tokens.unwrap_or(0) > 0) {
        Some(r) => {
            let hit = r.reused.filter(|_| r.prompt_tokens.unwrap_or(0) > 0).map(|u| {
                (u as f64 / r.prompt_tokens.unwrap() as f64 * 100.0).round() as u32
            });
            match (r.prompt_ms, hit) {
                (Some(ms), Some(pct)) if ms > 0.0 => format!(
                    "{} tokens in {:.2} s · {}% cache hit",
                    crate::fmt_kn(r.prompt_tokens.unwrap() as f64),
                    ms / 1000.0,
                    pct
                ),
                (_ms, Some(pct)) => format!(
                    "{} tokens · {}% cache hit",
                    crate::fmt_kn(r.prompt_tokens.unwrap() as f64),
                    pct
                ),
                (Some(ms), None) if ms > 0.0 => format!(
                    "{} tokens in {:.2} s",
                    crate::fmt_kn(r.prompt_tokens.unwrap() as f64),
                    ms / 1000.0
                ),
                _ => format!("{} tokens", crate::fmt_kn(r.prompt_tokens.unwrap() as f64)),
            }
        }
        None => String::new(),
    };
    let pa: Vec<Option<f64>> = charts::tail(&web.history.prefill_tok_s_mean)
        .into_iter()
        .map(|v| v.filter(|v| *v >= 0.0))
        .collect();
    column![
        k_label("PREFILL", note),
        figure(
            pre.map(|p| crate::fmt_kn(p)).unwrap_or("-".into()),
            "tok/s",
            color
        ),
        sub(sub_txt),
        container(
            Canvas::new(MiniChart {
                data: pa,
                accent: live_pre,
                shown: pre,
            })
            .width(Length::Fill)
            .height(Length::Fill)
        )
        .width(Length::Fill)
        .height(Length::Fill)
        .padding(theme::pad(18.0, 0.0, 0.0, 34.0)),
    ]
    .spacing(10)
    .width(Length::FillPortion(10))
    .into()
}

/// app.js `drawExperts`: the VRAM % figure, the tier breakdown and the hex map.
fn experts_col(web: &api::StateSnapshot) -> Element<'static, Message> {
    let eng = &web.engine;
    let r: Option<&RequestRow> = web.requests.first();
    let resident = eng.spill.is_none()
        && eng.expert_slots.unwrap_or(0) > 0
        && eng.expert_total.unwrap_or(0) > 0
        && eng.expert_slots.unwrap() >= eng.expert_total.unwrap();
    let peer = r.and_then(|r| r.pcie_share).filter(|p| p.is_finite());
    let hit = if resident {
        Some(1.0)
    } else {
        r.and_then(|r| r.hit_rate).filter(|h| h.is_finite())
    };
    let spill = eng.spill.as_ref();
    let ssd = spill.map(|_| match r.and_then(|r| r.ssd_share) {
        Some(v) if v.is_finite() => v,
        _ => 0.0,
    });

    // the tier split of the last request's routed lookups
    let mut tiers: Vec<(&str, f64, Color)> = Vec::new();
    if let Some(hit) = hit {
        let peer_f = peer.unwrap_or(0.0);
        tiers.push((
            "VRAM",
            hit * (1.0 - peer_f),
            theme::T_VRAM,
        ));
        if peer.is_some() {
            tiers.push(("Peer", peer_f, theme::T_PEER));
        }
        let cpu = ((1.0 - hit) * (1.0 - peer_f) - ssd.unwrap_or(0.0)).max(0.0);
        tiers.push(("CPU", cpu, theme::T_CPU));
        if spill.is_some() {
            tiers.push(("SSD", ssd.unwrap_or(0.0), theme::WARN));
        }
    }

    let pct = |v: f64| format!("{:.1}%", v * 100.0);
    let head_val = tiers
        .first()
        .map(|(_, v, _)| pct(*v))
        .unwrap_or("-".into());

    // the map: the server's 576-cell map, else the split drawn as cells
    let data = match &web.experts_map {
        Some(map) => hexmap::map_data(map),
        None => {
            let splits: Vec<(f64, u8)> = tiers
                .iter()
                .enumerate()
                .map(|(i, (_, v, _))| (*v, i as u8))
                .collect();
            HexData {
                tiers: hexmap::split_cells(&splits, hexmap::MAP_CELLS),
                opacity: vec![0.85; hexmap::MAP_CELLS],
                miss: vec![false; hexmap::MAP_CELLS],
                routed: vec![],
            }
        }
    };

    let key_txt = if spill.is_some() {
        format!(
            "{} experts on the SSD ({} GiB)",
            spill.and_then(|s| s.experts).unwrap_or(0),
            spill.and_then(|s| s.bytes).map(|b| b / 1024.0_f64.powi(3)).unwrap_or(0.0)
        )
    } else if web.experts_map.is_some() {
        match &web.experts_map {
            Some(m) => format!(
                "{} of {} cells shown · {} per cell",
                m.tier.len(),
                m.total,
                (m.total as f64 / m.tier.len().max(1) as f64).round() as u64
            ),
            None => String::new(),
        }
    } else if resident {
        "All experts in VRAM".into()
    } else if hit.is_none() {
        if r.is_some() {
            "No lookups reported".into()
        } else {
            "No request yet".into()
        }
    } else {
        "Last request's lookups".into()
    };

    let legend = tiers
        .iter()
        .skip(1)
        .map(|(name, v, c)| swatch(*c, (*name).to_string(), pct(*v)))
        .collect::<Vec<_>>();

    let mut legend_row = row![].spacing(22);
    for s in legend {
        legend_row = legend_row.push(s);
    }

    column![
        k_label("EXPERTS", ""),
        figure(head_val, "", theme::FG),
        legend_row,
        container(
            Canvas::new(HexMap { data }).width(Length::Fill).height(Length::Fill)
        )
        .width(Length::Fill)
        .height(Length::Fill)
        .padding([10, 0]),
        sub(key_txt),
    ]
    .spacing(10)
    .width(380)
    .into()
}

pub fn view(web: &Option<api::StateSnapshot>) -> Element<'static, Message> {
    match web {
        None => column![
            container(text("Connecting to the server…").size(13).color(theme::FG_3)).padding([40, 0]),
        ]
        .into(),
        Some(web) => row![decode_col(web), Space::with_width(GAP), prefill_col(web), Space::with_width(GAP), experts_col(web)]
            .padding(theme::pad(24.0, 0.0, 20.0, 0.0))
            .height(Length::Fill)
            .into(),
    }
}