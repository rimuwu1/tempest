//! Reusable iced `canvas` charts, ported from `serve/web/app.js`:
//! `miniChart` (a hero's one 60 s line + fill + top-of-axis tick), `sbChart`
//! (a hardware metric between lo and hi, optional dashed limit) and `spark`
//! (a slot's tiny rate line). Null samples break the line; the newest sample
//! sits at the right edge. Cyan accent gradient when live, slate when idle.

use iced::alignment::{Horizontal as HorizontalAlignment, Vertical as VerticalAlignment};
use iced::mouse;
use iced::widget::canvas::{self, Frame, Path, Text};
use iced::widget::text::{LineHeight, Shaping};
use iced::{Color, Font, Point, Rectangle};

use crate::theme;

pub const HIST: usize = 60;

/// The last `HIST` samples, padded at the start with `None` so the newest sits
/// at the right edge (app.js `tail`).
pub fn tail(a: &[Option<f64>]) -> Vec<Option<f64>> {
    let mut v: Vec<Option<f64>> = a.iter().rev().take(HIST).copied().collect();
    v.reverse();
    while v.len() < HIST {
        v.insert(0, None);
    }
    v
}

pub fn finite(v: Option<f64>) -> bool {
    v.map(|x| x.is_finite()).unwrap_or(false)
}

pub fn stats(a: &[Option<f64>]) -> Option<(f64, f64, f64, f64)> {
    // (min, max, avg, last)
    let v: Vec<f64> = a.iter().filter(|x| finite(**x)).map(|x| x.unwrap()).collect();
    if v.is_empty() {
        return None;
    }
    Some((
        v.iter().cloned().fold(f64::INFINITY, f64::min),
        v.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        v.iter().sum::<f64>() / v.len() as f64,
        *v.last().unwrap(),
    ))
}

const STEPS: &[f64] = &[
    10.0, 20.0, 50.0, 100.0, 120.0, 150.0, 160.0, 200.0, 250.0, 300.0, 400.0, 500.0, 600.0,
    800.0, 1000.0, 1200.0, 1500.0, 2000.0, 3000.0, 4000.0, 5000.0, 8000.0, 10000.0, 16000.0,
    20000.0, 32000.0, 50000.0,
];

/// app.js `nice`: the axis step above `v * 1.15`.
pub fn nice(v: f64) -> f64 {
    STEPS
        .iter()
        .find(|s| **s >= v * 1.15)
        .copied()
        .unwrap_or_else(|| (v * 1.15 / 10000.0).ceil() * 10000.0)
}

/// app.js `kt`: 41.2k, 262k, 1M.
pub fn tick(n: f64) -> String {
    if n >= 1e6 {
        format!("{}M", (n / 1e6).round() / 10.0)
    } else if n >= 1000.0 {
        format!("{}k", (n / 1000.0).round() / 10.0)
    } else {
        format!("{}", n.round() as i64)
    }
}

fn hex(c: Color) -> [u8; 3] {
    [
        (c.r * 255.0).round() as u8,
        (c.g * 255.0).round() as u8,
        (c.b * 255.0).round() as u8,
    ]
}

fn rgba(c: Color, a: f32) -> Color {
    let [r, g, b] = hex(c);
    Color::from_rgba(
        r as f32 / 255.0,
        g as f32 / 255.0,
        b as f32 / 255.0,
        a,
    )
}

/// Polyline segments in a 0..100 x 0..100 box; a `None` sample breaks the line
/// (app.js `lines`).
fn segments(a: &[Option<f64>], y: impl Fn(f64) -> f32) -> Vec<Vec<(f32, f32)>> {
    let mut out: Vec<Vec<(f32, f32)>> = Vec::new();
    let mut cur: Vec<(f32, f32)> = Vec::new();
    let n = a.len().saturating_sub(1).max(1) as f32;
    for (i, v) in a.iter().enumerate() {
        match v {
            Some(x) if x.is_finite() => {
                cur.push((i as f32 / n * 100.0, y(*x)));
            }
            _ => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn area_path(pts: &[(f32, f32)], h: f32) -> Path {
    let first = pts.first().map(|p| p.0).unwrap_or(0.0);
    let last = pts.last().map(|p| p.0).unwrap_or(0.0);
    Path::new(|b| {
        b.move_to(Point::new(first, h));
        for (x, y) in pts {
            b.line_to(Point::new(*x, *y));
        }
        b.line_to(Point::new(last, h));
        b.close();
    })
}

fn line_path(pts: &[(f32, f32)]) -> Path {
    Path::new(|b| {
        let mut iter = pts.iter();
        if let Some((x, y)) = iter.next() {
            b.move_to(Point::new(*x, *y));
        }
        for (x, y) in iter {
            b.line_to(Point::new(*x, *y));
        }
    })
}

/// One chart body drawn into a frame sized `w x h` pixels, data mapped through
/// `y` (0..100 box scaled to the frame). Shared by mini/sb/spark.
fn draw_chart(
    frame: &mut Frame,
    w: f32,
    h: f32,
    a: &[Option<f64>],
    y: impl Fn(f64) -> f32,
    accent: bool,
    top_stop: Color,
    bottom_stop: Color,
    line_width: f32,
) {
    let sx = w / 100.0;
    let sy = h / 100.0;
    // baseline (app.js baseLine)
    frame.stroke(
        &Path::line(Point::new(0.0, h), Point::new(w, h)),
        canvas::Stroke {
            width: 1.0,
            ..canvas::Stroke::default()
        }
        .with_color(theme::LINE),
    );
    let gradient = canvas::Gradient::Linear(
        canvas::gradient::Linear::new(Point::new(0.0, 0.0), Point::new(0.0, h))
            .add_stop(0.0, top_stop)
            .add_stop(1.0, bottom_stop),
    );
    for seg in segments(a, y) {
        let scaled: Vec<(f32, f32)> = seg
            .iter()
            .map(|(x, yv)| (x * sx, yv * sy))
            .collect();
        frame.fill(&area_path(&scaled, h), gradient);
        frame.stroke(
            &line_path(&scaled),
            canvas::Stroke {
                width: line_width,
                line_join: canvas::LineJoin::Round,
                ..canvas::Stroke::default()
            }
            .with_color(if accent {
                theme::ACCENT
            } else {
                theme::FG_2
            }),
        );
    }
}

/// app.js `miniChart`: one 60 s line with its fill, the top of the axis as the
/// only tick, and a peak marker on the largest sample.
#[derive(Debug, Clone)]
pub struct MiniChart {
    pub data: Vec<Option<f64>>,
    pub accent: bool,
    pub shown: Option<f64>,
}

impl canvas::Program<crate::Message> for MiniChart {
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
        let data_max = self
            .data
            .iter()
            .filter(|v| finite(**v))
            .map(|v| v.unwrap())
            .fold(0.0_f64, f64::max);
        let max = nice(40.0_f64.max(self.shown.filter(|v| v.is_finite()).unwrap_or(0.0)).max(data_max));
        let y = |v: f64| 100.0 - 3.0 - (v.clamp(0.0, max) / max * 90.0) as f32;
        draw_chart(
            &mut frame,
            w,
            h,
            &self.data,
            y,
            self.accent,
            rgba(theme::ACCENT, 0.14),
            rgba(theme::FG_2, 0.02),
            1.6,
        );
        // peak marker: a dot on the largest finite sample
        if let Some((pi, pv)) = self
            .data
            .iter()
            .enumerate()
            .filter(|(_, v)| finite(**v))
            .max_by(|x, y| x.1.unwrap().partial_cmp(&y.1.unwrap()).unwrap())
        {
            let n = self.data.len().saturating_sub(1).max(1) as f32;
            let px = pi as f32 / n * 100.0 * (w / 100.0);
            let py = y(pv.unwrap()) * (h / 100.0);
            frame.fill(
                &Path::circle(Point::new(px, py), 2.5),
                rgba(theme::ACCENT, if self.accent { 0.9 } else { 0.4 }),
            );
        }
        // the axis tick, top right (app.js `.tk`)
        frame.fill_text(Text {
            content: tick(max),
            position: Point::new(w, 0.0),
            color: theme::FG_3,
            size: 12.0.into(),
            line_height: LineHeight::Relative(1.0),
            font: Font::MONOSPACE,
            horizontal_alignment: HorizontalAlignment::Right,
            vertical_alignment: VerticalAlignment::Top,
            shaping: Shaping::Basic,
        });
        vec![frame.into_geometry()]
    }
}

/// app.js `sbChart`: a hardware metric between `lo` and `hi`, accent-tinted
/// gradient, optional dashed limit line at the top.
#[derive(Debug, Clone)]
pub struct SbChart {
    pub data: Vec<Option<f64>>,
    pub lo: f64,
    pub hi: f64,
    pub accent: bool,
    pub limit: Option<f64>,
}

impl canvas::Program<crate::Message> for SbChart {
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
        let span = (self.hi - self.lo).max(1e-9);
        let y = |v: f64| (100.0 - (v - self.lo) / span * 100.0).clamp(1.0, 99.0) as f32;
        let tint = if self.accent {
            theme::ACCENT
        } else {
            Color::from_rgb(147.0 / 255.0, 164.0 / 255.0, 184.0 / 255.0)
        };
        draw_chart(
            &mut frame,
            w,
            h,
            &self.data,
            y,
            self.accent,
            rgba(tint, 0.16),
            rgba(tint, 0.02),
            1.5,
        );
        if let Some(lim) = self.limit {
            if lim.is_finite() && lim > 0.0 {
                let ly = y(lim) * (h / 100.0);
                frame.stroke(
                    &Path::line(Point::new(0.0, ly), Point::new(w, ly)),
                    canvas::Stroke {
                        width: 1.0,
                        line_dash: canvas::LineDash {
                            segments: &[2.0, 3.0],
                            offset: 0,
                        },
                        ..canvas::Stroke::default()
                    }
                    .with_color(theme::RAISED),
                );
            }
        }
        vec![frame.into_geometry()]
    }
}

/// app.js `spark`: a slot's tiny rate line against its own max.
#[derive(Debug, Clone)]
pub struct Spark {
    pub data: Vec<Option<f64>>,
    pub max: f64,
}

impl canvas::Program<crate::Message> for Spark {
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
        let max = self.max.max(1e-9);
        let y = |v: f64| (100.0 - (v.min(max) / max * 96.0) - 2.0) as f32;
        draw_chart(
            &mut frame,
            w,
            h,
            &self.data,
            y,
            false,
            rgba(theme::FG_2, 0.08),
            rgba(theme::FG_2, 0.0),
            1.4,
        );
        vec![frame.into_geometry()]
    }
}