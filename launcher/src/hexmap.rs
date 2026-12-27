//! The 576-cell pointy-top hex expert map (`iced::widget::canvas`), ported
//! from `serve/web/app.js` `mapLayout`/`buildMap`/`drawExpertMap`: tier fills
//! `#B8C9DC`/`#818CF8`/`#475569`/`#FACC15`, a light `#8FA0AE` outline for a
//! lookup off the GPUs, `--raised` `#1B2433` for an inactive cell, and the
//! routing heat drawn over the tier colours (M1: a still frame from the
//! server's per-second `routed` rates — the animated sparks/ripples are M2).

use iced::mouse;
use iced::widget::canvas::{self, Frame, Path};
use iced::{Point, Rectangle};

use crate::api::ExpertMap;
use crate::theme;

pub const MAP_CELLS: usize = 576;
const MAP_SHAPES: &[usize] = &[72, 64, 48, 36, 32, 24, 18, 16, 12];

/// app.js `mapLayout` for the full 576 block: the column count whose cells
/// come out largest for the panel.
fn map_layout(n: usize, w: f32, h: f32, g: f32) -> (usize, usize, f32, f32) {
    let mut best: Option<(usize, usize, f32, f32)> = None;
    for &c in MAP_SHAPES {
        if c == 0 || n % c != 0 {
            continue;
        }
        let r = n / c;
        let w_w = w / (c as f32 + 0.5) - g;
        let w_h = ((h - r as f32 * g * 0.87) / (r as f32 * 0.75 + 0.25)) / 1.1547;
        let w = w_w.min(w_h).max(3.0);
        match best {
            None => best = Some((c, r, w, w * 1.1547)),
            Some((_, _, bw, _)) if w > bw + 0.01 => best = Some((c, r, w, w * 1.1547)),
            Some((_, _, bw, _)) if (w - bw).abs() <= 0.01 && c == 36 => {
                best = Some((c, r, w, w * 1.1547))
            }
            _ => {}
        }
    }
    best.unwrap_or((36, (n + 35) / 36, 8.0, 9.2))
}

fn hex_path(cx: f32, cy: f32, r: f32) -> Path {
    Path::new(|b| {
        for k in 0..6 {
            let a = std::f32::consts::PI / 3.0 * k as f32 - std::f32::consts::FRAC_PI_2;
            let p = Point::new(cx + a.cos() * r, cy + a.sin() * r);
            if k == 0 {
                b.move_to(p);
            } else {
                b.line_to(p);
            }
        }
        b.close();
    })
}

/// Everything the map draws: per-cell tier (0..3, or `None` for off), fill
/// opacity, miss outline flag, and the routing rate for the heat overlay.
#[derive(Debug, Clone, Default)]
pub struct HexData {
    pub tiers: Vec<Option<u8>>,
    pub opacity: Vec<f32>,
    pub miss: Vec<bool>,
    pub routed: Vec<f64>,
}

/// app.js `splitCells`: a tier split as cells, largest remainder so the cells
/// add up to `n`; no split leaves every cell an outline.
pub fn split_cells(tiers: &[(f64, u8)], n: usize) -> Vec<Option<u8>> {
    let tot: f64 = tiers.iter().map(|t| t.0.max(0.0)).sum();
    if tot <= 0.0 {
        return vec![None; n];
    }
    let share: Vec<f64> = tiers.iter().map(|t| t.0.max(0.0) / tot * n as f64).collect();
    let mut whole: Vec<usize> = share.iter().map(|s| (s.floor()) as usize).collect();
    let mut left = n - whole.iter().sum::<usize>();
    let mut order: Vec<usize> = (0..share.len()).collect();
    order.sort_by(|a, b| {
        (share[*b] - share[*b].floor())
            .partial_cmp(&(share[*a] - share[*a].floor()))
            .unwrap()
    });
    for &i in &order {
        if left == 0 {
            break;
        }
        whole[i] += 1;
        left -= 1;
    }
    let mut out = Vec::with_capacity(n);
    for (i, &k) in whole.iter().enumerate() {
        for _ in 0..k {
            out.push(Some(tiers[i].1));
        }
    }
    while out.len() < n {
        out.push(None);
    }
    out
}

/// app.js `drawExpertMap`'s cell opacities from the fading recent-lookup
/// counts against the median cell.
pub fn map_data(map: &ExpertMap) -> HexData {
    let mut recent = map.recent.clone();
    recent.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = recent.get(recent.len() / 2).copied().unwrap_or(1.0).max(1e-9);
    HexData {
        tiers: map.tier.iter().map(|t| Some(*t)).collect(),
        opacity: map
            .recent
            .iter()
            .map(|v| (0.14 + 0.26 * (1.0 - (-(*v as f64) / med / 6.0).exp())) as f32)
            .collect(),
        miss: vec![false; map.tier.len()],
        routed: map.routed.clone(),
    }
}

/// The heat target of cell `i` from its rate: 0 at the quieter cells (30th
/// percentile), 1 at the busy end (97th) — app.js `actFeed`'s scale.
fn heat_scale(routed: &[f64]) -> (f64, f64) {
    let mut all: Vec<f64> = routed.iter().map(|v| (*v).max(0.0)).collect();
    all.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if all.is_empty() {
        return (0.0, 1.0);
    }
    let base = all[(all.len() as f64 * 0.3) as usize];
    let busy = all[all.len().saturating_sub(1).min((all.len() as f64 * 0.97) as usize)];
    (base, (busy - base).max(1.0))
}

#[derive(Debug, Default)]
pub struct HexMap {
    pub data: HexData,
}

impl canvas::Program<crate::Message> for HexMap {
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
        let n = self.data.tiers.len();
        if n == 0 || w < 4.0 || h < 4.0 {
            return vec![frame.into_geometry()];
        }
        let g = 2.0_f32;
        let (c, r, hw, hh) = map_layout(n, w, h, g);
        let sx = hw + g;
        let sy = hh * 0.75 + g * 0.87;
        let used_h = r as f32 * sy + hh * 0.25;
        let ox = 1.0;
        let oy = (h - used_h) / 2.0;
        let (base, scale) = heat_scale(&self.data.routed);

        for i in 0..n {
            let row = i / c;
            let col = i % c;
            let cx = ox + hw / 2.0 + col as f32 * sx + if row % 2 == 1 { sx / 2.0 } else { 0.0 };
            let cy = oy + hh / 2.0 + row as f32 * sy;
            let path = hex_path(cx, cy, hh / 2.0 * 0.96);
            match self.data.tiers.get(i).copied().flatten() {
                Some(t) => {
                    let color = match t {
                        0 => theme::T_VRAM,
                        1 => theme::T_PEER,
                        2 => theme::T_CPU,
                        _ => theme::WARN,
                    };
                    let op = self.data.opacity.get(i).copied().unwrap_or(0.3);
                    frame.fill(&path, color.scale_alpha(op));
                }
                None => {
                    // inactive: no fill, a `--raised` outline (app.js `.off`)
                    frame.stroke(
                        &path,
                        canvas::Stroke {
                            width: 0.8,
                            ..canvas::Stroke::default()
                        }
                        .with_color(theme::RAISED),
                    );
                }
            }
            if self.data.miss.get(i).copied().unwrap_or(false) {
                frame.stroke(
                    &path,
                    canvas::Stroke {
                        width: 1.2,
                        ..canvas::Stroke::default()
                    }
                    .with_color(theme::MISS),
                );
            }
            // the routing heat over the tier colours
            let rate = self.data.routed.get(i).copied().unwrap_or(0.0);
            if rate > 0.0 {
                let heat = ((rate - base) / scale).clamp(0.0, 1.0) as f32;
                if heat > 0.04 {
                    frame.fill(&path, theme::heat_at(0.3 + 0.5 * heat).scale_alpha(heat.min(1.0) * 1.05));
                }
            }
        }
        vec![frame.into_geometry()]
    }
}