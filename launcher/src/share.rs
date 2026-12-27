//! The Share card (`serve/web/share.js`, lightweight): a 1200×630 cyan
//! contour card over the obsidian ground — Tempest wordmark, model, the best
//! decode/prefill figures (or the four Bench rows), GPU/VRAM/context and the
//! footer — in a modal with a Copy summary button. The contour field is a
//! seeded value-noise ridge with marching-squares level lines, grey fading
//! toward the left and cyan on the high ones, as `drawTerrain`.

use iced::mouse;
use iced::widget::canvas::{self, Frame, Path, Text};
use iced::widget::text::{LineHeight, Shaping};
use iced::widget::{button, column, container, row, text, Canvas, Space};
use iced::alignment::{Horizontal as HAlign, Vertical as VAlign};
use iced::{Alignment, Color, Element, Font, Length, Point, Rectangle};

use crate::theme;
use crate::Message;

pub const CW: f32 = 1200.0;
pub const CH: f32 = 630.0;

#[derive(Debug, Clone)]
pub struct ShareData {
    pub model: String,
    pub dec: Option<f64>,
    pub pre: Option<f64>,
    pub gpu: String,
    pub vram: Option<(f64, f64)>, // GiB used / total
    pub ctx: Option<u64>,
    pub bench: Option<Vec<(String, f64)>>, // label, tok/s
    pub date: String,
}

/// The card's summary text for the clipboard.
pub fn summary(d: &ShareData) -> String {
    let mut l = vec![format!("Tempest — {}", d.model)];
    match &d.bench {
        Some(rows) => {
            let p: Vec<String> = rows
                .iter()
                .map(|(k, v)| format!("{k} {v:.1} tok/s"))
                .collect();
            l.push(format!("Bench: {}", p.join(", ")));
        }
        None => {
            let mut p = Vec::new();
            if let Some(v) = d.dec {
                p.push(format!("Best decode {v:.0} tok/s"));
            }
            if let Some(v) = d.pre {
                p.push(format!("Best prefill {v:.0} tok/s"));
            }
            if !p.is_empty() {
                l.push(p.join(" · "));
            }
        }
    }
    let mut hw = Vec::new();
    if !d.gpu.is_empty() {
        hw.push(d.gpu.clone());
    }
    if let Some((u, t)) = d.vram {
        hw.push(format!("{u:.1} of {t:.1} GiB VRAM"));
    }
    if let Some(c) = d.ctx {
        hw.push(format!("context {c}"));
    }
    if !hw.is_empty() {
        l.push(hw.join(" · "));
    }
    l.push(format!("{} · github.com/rimuwu1/tempest", d.date));
    l.join("\n")
}

// ---- the contour field: seeded value noise + a ridge, marching squares ----

const SEED: u64 = 0x5EED_0910;

fn hash(ix: i64, iy: i64, seed: u64) -> f64 {
    let mut h = (ix as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (iy as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ seed.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    h = h.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    h ^= h >> 33;
    (h >> 11) as f64 / ((1u64 << 53) as f64)
}

fn smooth_t(t: f64) -> f64 {
    t * t * (3.0 - 2.0 * t)
}

fn vnoise(x: f64, y: f64) -> f64 {
    let xi = x.floor() as i64;
    let yi = y.floor() as i64;
    let fx = smooth_t(x - xi as f64);
    let fy = smooth_t(y - yi as f64);
    let g = |dx: i64, dy: i64| hash(xi + dx, yi + dy, SEED);
    (g(0, 0) * (1.0 - fx) + g(1, 0) * fx) * (1.0 - fy) + (g(0, 1) * (1.0 - fx) + g(1, 1) * fx) * fy
}

fn fbm(x: f64, y: f64) -> f64 {
    let mut a = 0.0;
    let mut amp = 0.5;
    let mut f = 1.0;
    for _ in 0..4 {
        a += amp * vnoise(x * f, y * f);
        f *= 2.0;
        amp *= 0.5;
    }
    a / 0.9375
}

/// The field height at (px, py) in 0..1 of the card: the elongated ridge kept
/// in the right half, clear of the text (`drawTerrain`'s ridge term).
fn field(px: f64, py: f64) -> f64 {
    let asp = (CW as f64 / CH as f64) / 1.9;
    let wx = (fbm(px * 2.1 * asp + 9.0, py * 2.1) - 0.5) * 0.5;
    let wy = (fbm(px * 2.1 * asp, py * 2.1 + 17.0) - 0.5) * 0.5;
    let mut h = fbm((px * asp + wx) * 3.4, (py + wy) * 3.4 * 0.6) * 0.62;
    let cx = 0.83;
    let cy = 0.50;
    let dx = (px - cx) * asp;
    let dy = (py - cy) * 1.35;
    let rot = dx * 0.8 + dy * 0.6;
    let ort = -dx * 0.6 + dy * 0.8;
    h += 0.5 * (-(rot * rot / 0.09 + ort * ort / 0.022)).exp();
    h += 0.22 * px;
    h
}

fn ramp(t: f64) -> [u8; 3] {
    // 0..1 : deep cyan -> cyan -> hot cyan (share.js `ramp`)
    let st = [
        (0.0, [2, 132, 199]),
        (0.5, [56, 189, 248]),
        (1.0, [125, 211, 252]),
    ];
    for i in 1..st.len() {
        if t <= st[i].0 {
            let a = st[i - 1];
            let b = st[i];
            let u = (t - a.0) / (b.0 - a.0);
            return [
                (a.1[0] as f64 + (b.1[0] as f64 - a.1[0] as f64) * u) as u8,
                (a.1[1] as f64 + (b.1[1] as f64 - a.1[1] as f64) * u) as u8,
                (a.1[2] as f64 + (b.1[2] as f64 - a.1[2] as f64) * u) as u8,
            ];
        }
    }
    st[2].1
}

fn fade(px: f64, hot: bool) -> f64 {
    if hot {
        1.0
    } else {
        0.22 + 0.78 * smooth_t(((px - 380.0) / 440.0).clamp(0.0, 1.0))
    }
}

pub struct Card {
    pub data: ShareData,
}

impl canvas::Program<Message> for Card {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &iced::Renderer,
        _theme: &iced::Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<canvas::Geometry<iced::Renderer>> {
        let w = bounds.width;
        let h = bounds.height;
        let mut frame = Frame::new(renderer, bounds.size());
        if w < 8.0 || h < 8.0 {
            return vec![frame.into_geometry()];
        }
        let s = (w / CW).min(h / CH);
        let ox = (w - CW * s) / 2.0;
        let oy = (h - CH * s) / 2.0;
        let x_of = |x: f32| ox + x * s;
        let y_of = |y: f32| oy + y * s;

        // base fill
        frame.fill(&Path::rectangle(Point::ORIGIN, bounds.size()), theme::BG);

        // the contour field on a CS=12 grid
        const CS: f32 = 12.0;
        const NL: usize = 16;
        let gw = (CW / CS) as usize + 2;
        let gh = (CH / CS) as usize + 2;
        let mut f = vec![0.0f64; gw * gh];
        for j in 0..gh {
            for i in 0..gw {
                let px = i as f64 * CS as f64 / CW as f64;
                let py = j as f64 * CS as f64 / CH as f64;
                f[j * gw + i] = field(px, py);
            }
        }
        let mut mn = f64::INFINITY;
        let mut mx = f64::NEG_INFINITY;
        for v in &f {
            if *v < mn {
                mn = *v;
            }
            if *v > mx {
                mx = *v;
            }
        }
        let mut level_segs: Vec<Vec<(Point, Point, f32)>> = vec![Vec::new(); NL];
        for l in 0..NL {
            let t = l as f64 / (NL - 1) as f64;
            let lv = (mn + (mx - mn) * (0.06 + 0.9 * t)) as f32;
            let hot = t >= 0.66;
            for j in 0..gh - 1 {
                for i in 0..gw - 1 {
                    let a = f[j * gw + i] as f32;
                    let b = f[j * gw + i + 1] as f32;
                    let c = f[(j + 1) * gw + i + 1] as f32;
                    let d = f[(j + 1) * gw + i] as f32;
                    let k = (if a > lv { 8 } else { 0 })
                        | (if b > lv { 4 } else { 0 })
                        | (if c > lv { 2 } else { 0 })
                        | (if d > lv { 1 } else { 0 });
                    if k == 0 || k == 15 {
                        continue;
                    }
                    let x0 = i as f32 * CS;
                    let y0 = j as f32 * CS;
                    let top = Point::new(x_of(x0 + CS * ((lv - a) / (b - a))), y_of(y0));
                    let right = Point::new(x_of(x0 + CS), y_of(y0 + CS * ((lv - b) / (c - b))));
                    let bottom = Point::new(x_of(x0 + CS * ((lv - d) / (c - d))), y_of(y0 + CS));
                    let left = Point::new(x_of(x0), y_of(y0 + CS * ((lv - a) / (d - a))));
                    let fd = fade((x0 / CW) as f64, hot) as f32;
                    let segs = &mut level_segs[l];
                    match k {
                        1 | 14 => segs.push((left, top, fd)),
                        2 | 13 => segs.push((top, right, fd)),
                        4 | 11 => segs.push((right, bottom, fd)),
                        8 | 7 => segs.push((bottom, left, fd)),
                        3 | 12 => segs.push((left, right, fd)),
                        6 | 9 => segs.push((top, bottom, fd)),
                        5 => {
                            segs.push((left, top, fd));
                            segs.push((right, bottom, fd));
                        }
                        10 => {
                            segs.push((top, right, fd));
                            segs.push((bottom, left, fd));
                        }
                        _ => {}
                    }
                }
            }
        }
        // one stroke per segment: grey fading toward the left, cyan on the high ones
        for l in 0..NL {
            let t = l as f64 / (NL - 1) as f64;
            let hot = t >= 0.66;
            let base = if hot {
                let u = ((t - 0.66) / 0.34).clamp(0.0, 1.0);
                let r = ramp(u);
                Color::from_rgba(
                    r[0] as f32 / 255.0,
                    r[1] as f32 / 255.0,
                    r[2] as f32 / 255.0,
                    (0.55 + 0.4 * u as f32).clamp(0.0, 1.0),
                )
            } else {
                let g = (70.0 + 60.0 * t as f32) as i32;
                Color::from_rgba(
                    (g - 8) as f32 / 255.0,
                    (g + 4) as f32 / 255.0,
                    (g + 16) as f32 / 255.0,
                    (0.28 + 0.35 * t as f32).clamp(0.0, 1.0),
                )
            };
            let width = if hot { 1.7 } else { 1.1 };
            for (a, b, fd) in &level_segs[l] {
                let path = Path::new(|p| {
                    p.move_to(*a);
                    p.line_to(*b);
                });
                frame.stroke(
                    &path,
                    canvas::Stroke {
                        width: width * s,
                        ..canvas::Stroke::default()
                    }
                    .with_color(base.scale_alpha(*fd)),
                );
            }
        }

        // text
        let font = |weight: iced::font::Weight, _size: f32| Font {
            weight,
            ..Font::DEFAULT
        };
        let mono = Font::MONOSPACE;
        frame.fill_text(Text {
            content: "Tempest".into(),
            position: Point::new(x_of(164.0), y_of(74.0)),
            color: Color::from_rgb(233.0 / 255.0, 236.0 / 238.0, 238.0 / 255.0),
            size: (44.0 * s).into(),
            font: font(iced::font::Weight::Bold, 44.0),
            line_height: LineHeight::Relative(1.0),
            horizontal_alignment: HAlign::Left,
            vertical_alignment: VAlign::Top,
            shaping: Shaping::Advanced,
        });
        frame.fill_text(Text {
            content: self.data.model.clone(),
            position: Point::new(x_of(72.0), y_of(170.0)),
            color: Color::from_rgb(233.0 / 255.0, 236.0 / 238.0, 238.0 / 255.0),
            size: (26.0 * s).into(),
            font: Font::DEFAULT,
            line_height: LineHeight::Relative(1.0),
            horizontal_alignment: HAlign::Left,
            vertical_alignment: VAlign::Top,
            shaping: Shaping::Advanced,
        });

        match &self.data.bench {
            Some(rows) => {
                for (i, (label, tps)) in rows.iter().enumerate() {
                    let y = 300.0 + i as f32 * 52.0;
                    frame.fill_text(Text {
                        content: label.clone(),
                        position: Point::new(x_of(72.0), y_of(y - 18.0)),
                        color: theme::FG_2,
                        size: (18.0 * s).into(),
                        font: Font::DEFAULT,
                        line_height: LineHeight::Relative(1.0),
                        horizontal_alignment: HAlign::Left,
                        vertical_alignment: VAlign::Top,
                        shaping: Shaping::Advanced,
                    });
                    frame.fill_text(Text {
                        content: format!("{tps:.1}"),
                        position: Point::new(x_of(460.0), y_of(y - 18.0)),
                        color: theme::FG,
                        size: (18.0 * s).into(),
                        font: mono,
                        line_height: LineHeight::Relative(1.0),
                        horizontal_alignment: HAlign::Right,
                        vertical_alignment: VAlign::Top,
                        shaping: Shaping::Advanced,
                    });
                    frame.fill_text(Text {
                        content: "tok/s".into(),
                        position: Point::new(x_of(472.0), y_of(y - 14.0)),
                        color: theme::FG_3,
                        size: (14.0 * s).into(),
                        font: mono,
                        line_height: LineHeight::Relative(1.0),
                        horizontal_alignment: HAlign::Left,
                        vertical_alignment: VAlign::Top,
                        shaping: Shaping::Advanced,
                    });
                }
            }
            None => {
                for (x, label, v) in [
                    (72.0, "BEST DECODE", self.data.dec),
                    (522.0, "BEST PREFILL", self.data.pre),
                ] {
                    frame.fill_text(Text {
                        content: label.to_string(),
                        position: Point::new(x_of(x), y_of(306.0)),
                        color: theme::FG_3,
                        size: (12.0 * s).into(),
                        font: mono,
                        line_height: LineHeight::Relative(1.0),
                        horizontal_alignment: HAlign::Left,
                        vertical_alignment: VAlign::Top,
                        shaping: Shaping::Advanced,
                    });
                    frame.fill_text(Text {
                        content: v.map(|v| format!("{v:.0}")).unwrap_or_else(|| "-".into()),
                        position: Point::new(x_of(x), y_of(342.0)),
                        color: theme::FG,
                        size: (56.0 * s).into(),
                        font: mono,
                        line_height: LineHeight::Relative(1.0),
                        horizontal_alignment: HAlign::Left,
                        vertical_alignment: VAlign::Top,
                        shaping: Shaping::Advanced,
                    });
                    frame.fill_text(Text {
                        content: "tok/s".into(),
                        position: Point::new(x_of(x + 220.0), y_of(384.0)),
                        color: theme::FG_3,
                        size: (14.0 * s).into(),
                        font: mono,
                        line_height: LineHeight::Relative(1.0),
                        horizontal_alignment: HAlign::Left,
                        vertical_alignment: VAlign::Top,
                        shaping: Shaping::Advanced,
                    });
                }
                if !self.data.gpu.is_empty() {
                    frame.fill_text(Text {
                        content: self.data.gpu.clone(),
                        position: Point::new(x_of(72.0), y_of(471.0)),
                        color: theme::FG_2,
                        size: (17.0 * s).into(),
                        font: Font::DEFAULT,
                        line_height: LineHeight::Relative(1.0),
                        horizontal_alignment: HAlign::Left,
                        vertical_alignment: VAlign::Top,
                        shaping: Shaping::Advanced,
                    });
                }
            }
        }
        let mut hw = Vec::new();
        if let Some((u, t)) = self.data.vram {
            hw.push(format!("{u:.1} of {t:.1} GiB VRAM"));
        }
        if let Some(c) = self.data.ctx {
            hw.push(format!("context {c}"));
        }
        if !hw.is_empty() {
            frame.fill_text(Text {
                content: hw.join(" · "),
                position: Point::new(x_of(72.0), y_of(509.0)),
                color: theme::FG_3,
                size: (13.0 * s).into(),
                font: mono,
                line_height: LineHeight::Relative(1.0),
                horizontal_alignment: HAlign::Left,
                vertical_alignment: VAlign::Top,
                shaping: Shaping::Advanced,
            });
        }

        // divider + footer
        frame.fill(
            &Path::rectangle(
                Point::new(x_of(72.0), y_of(560.0)),
                iced::Size::new((CW - 144.0) * s, 1.0),
            ),
            Color::from_rgba(46.0 / 255.0, 56.0 / 255.0, 66.0 / 255.0, 0.9),
        );
        frame.fill_text(Text {
            content: self.data.date.clone(),
            position: Point::new(x_of(72.0), y_of(580.0)),
            color: theme::FG_3,
            size: (12.0 * s).into(),
            font: mono,
            line_height: LineHeight::Relative(1.0),
            horizontal_alignment: HAlign::Left,
            vertical_alignment: VAlign::Top,
            shaping: Shaping::Advanced,
        });
        frame.fill_text(Text {
            content: "github.com/rimuwu1/tempest".into(),
            position: Point::new(x_of(CW - 72.0), y_of(580.0)),
            color: theme::FG_3,
            size: (12.0 * s).into(),
            font: mono,
            line_height: LineHeight::Relative(1.0),
            horizontal_alignment: HAlign::Right,
            vertical_alignment: VAlign::Top,
            shaping: Shaping::Advanced,
        });

        vec![frame.into_geometry()]
    }
}

/// The modal: the card over a dimmed ground, Copy summary and Close under it.
pub fn view(d: &ShareData) -> Element<'_, Message> {
    let card = container(
        Canvas::new(Card { data: d.clone() })
            .width(720)
            .height(378),
    )
    .style(theme::pane_card_style);

    column![
        Space::with_height(Length::FillPortion(1)),
        card,
        row![
            button(
                text("Copy summary").size(13).color(theme::ACCENT)
            )
            .on_press(Message::CopyShareSummary)
            .padding([8, 16])
            .style(theme::btn_accent),
            button(
                text("Close").size(13).color(theme::FG_2)
            )
            .on_press(Message::CloseShare)
            .padding([8, 16])
            .style(theme::btn_quiet),
        ]
        .spacing(10)
        .width(Length::Shrink),
        Space::with_height(Length::FillPortion(1)),
    ]
    .width(Length::Fill)
    .height(Length::Fill)
    .align_x(Alignment::Center)
    .into()
}
