//! Software-rasterized RGBA visualizers (0 MiB VRAM, no canvas layer):
//! - Decode & Prefill hairline sparklines
//! - Basalt hexagonal MoE Expert Placement & Spill Map

use crate::theme;
use iced::Color;
use std::f32::consts::PI;

/// Resamples any tier vector length to exactly `EXPERT_MAP_CELLS` (576) so the
/// hex grid always fills its panel cleanly.
pub fn resample_tiers(src: &[u8], vram_ratio: f32, target: usize) -> Vec<u8> {
    if src.len() == target {
        return src.to_vec();
    }
    if !src.is_empty() {
        return (0..target)
            .map(|i| src[(i * src.len()) / target])
            .collect();
    }
    fallback_tiers(vram_ratio, target)
}

/// Computes per-cell heat combining server routing heat and a sweeping wave
/// when the engine is actively decoding or prefilling.
pub fn cell_heat(
    base_heat: f32,
    row: usize,
    rows: usize,
    col: usize,
    active: bool,
    anim_phase: f32,
) -> f32 {
    if !active {
        return base_heat.clamp(0.0, 1.0);
    }
    let rf = row as f32 / (rows.max(1) as f32);
    let wave_pos = (anim_phase * 0.55).fract();
    let mut dist = (rf - wave_pos).abs();
    if dist > 0.5 {
        dist = 1.0 - dist;
    }
    let band = (1.0 - dist / 0.22).max(0.0);
    let shimmer = 0.5 + 0.5 * ((col as f32 * 0.73 + row as f32 * 1.17 + anim_phase * 4.2).sin());
    let wave_heat = band * band * (0.45 + 0.55 * shimmer);
    base_heat.max(wave_heat).clamp(0.0, 1.0)
}

/// True when `heats` carries real per-cell routed-expert data: non-empty
/// and varying (not a flat dense/Glimmer signal). When true the renderer
/// lights individual cells from `heats` instead of the sweeping wave.
pub fn heats_are_routed(heats: &[f32]) -> bool {
    if heats.is_empty() { return false; }
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for &h in heats { lo = lo.min(h); hi = hi.max(h); }
    hi - lo > 0.05
}

pub const EXPERT_MAP_CELLS: usize = 576;
const MAP_SHAPES: &[usize] = &[72, 64, 48, 36, 32, 24, 18, 16, 12];

/// Port of `hexmap.rs`/`serve/web/app.js` `mapLayout`: pick the MAP_SHAPES
/// column count whose pointy-top cells come out largest for `w` x `h`.
pub fn map_layout(n: usize, w: f32, h: f32, g: f32) -> (usize, usize, f32, f32) {
    let mut best: Option<(usize, usize, f32, f32)> = None;
    for &c in MAP_SHAPES {
        if c == 0 || n % c != 0 { continue; }
        let r = n / c;
        let w_w = w / (c as f32 + 0.5) - g;
        let w_h = ((h - r as f32 * g * 0.87) / (r as f32 * 0.75 + 0.25)) / 1.1547;
        let w = w_w.min(w_h).max(3.0);
        match best {
            None => best = Some((c, r, w, w * 1.1547)),
            Some((_, _, bw, _)) if w > bw + 0.01 => best = Some((c, r, w, w * 1.1547)),
            Some((_, _, bw, _)) if (w - bw).abs() <= 0.01 && c == 36 => best = Some((c, r, w, w * 1.1547)),
            _ => {}
        }
    }
    best.unwrap_or((36, (n + 35) / 36, 8.0, 9.2))
}

/// Split of `n` cells between VRAM (tier 0) and CPU (tier 2) by `vram_ratio`,
/// mirroring `hexmap::split_cells` for the fallback map.
pub fn fallback_tiers(vram_ratio: f32, n: usize) -> Vec<u8> {
    let v = vram_ratio.clamp(0.0, 1.0);
    let mut vram = (v * n as f32) as usize;
    if v > 0.0 && vram == 0 && n > 0 { vram = 1; }
    if v < 1.0 && vram >= n && n > 0 { vram = n - 1; }
    let mut out = vec![0u8; vram.min(n)];
    out.resize(n, 2);
    out
}


fn heat_color(heat: f32) -> Color { let t=heat.clamp(0.0,1.0); Color::from_rgb(theme::SLIME.r+(theme::SLIME_HOT.r-theme::SLIME.r)*t, theme::SLIME.g+(theme::SLIME_HOT.g-theme::SLIME.g)*t, theme::SLIME.b+(theme::SLIME_HOT.b-theme::SLIME.b)*t) }
fn rgba(c: Color) -> [u8;4] { [(c.r*255.0).round() as u8,(c.g*255.0).round() as u8,(c.b*255.0).round() as u8,(c.a*255.0).round() as u8] }
fn blend(dst: &mut [u8;4], src: [u8;4]) {
    let a = src[3] as f32/255.0;
    for i in 0..3 { dst[i]=((src[i] as f32*a + dst[i] as f32*(1.0-a)).round()) as u8; }
    dst[3]=255;
}
fn put(buf:&mut [u8], w:usize, x:i32, y:i32, c:[u8;4]) {
    if x<0||y<0||x as usize>=w {return;}
    let i=(y as usize*w+x as usize)*4;
    if i+3>=buf.len() {return;}
    let mut d=[buf[i],buf[i+1],buf[i+2],buf[i+3]]; blend(&mut d,c); buf[i..i+4].copy_from_slice(&d);
}
fn fill(buf:&mut [u8], w:usize, h:usize, c:[u8;4]) { for y in 0..h { for x in 0..w { put(buf,w,x as i32,y as i32,c); } } }
fn line(buf:&mut [u8], w:usize, mut x0:i32, mut y0:i32, x1:i32, y1:i32, c:[u8;4]) {
    let dx=(x1-x0).abs(); let sx=if x0<x1{1}else{-1}; let dy=-(y1-y0).abs(); let sy=if y0<y1{1}else{-1}; let mut e=dx+dy;
    loop { put(buf,w,x0,y0,c); if x0==x1&&y0==y1{break;} let e2=2*e; if e2>=dy {e+=dy; x0+=sx;} if e2<=dx {e+=dx; y0+=sy;} }
}
fn hex_corners(cx:f32,cy:f32,r:f32)->[(f32,f32);6]{ let mut o=[(0.0,0.0);6]; for k in 0..6 { let a=PI/3.0*k as f32-PI/2.0; o[k]=(cx+r*a.cos(),cy+r*a.sin()); } o }
fn in_poly(x:f32,y:f32,p:&[(f32,f32);6])->bool{ let mut inside=false; let mut j=5; for i in 0..6 { if (p[i].1>y)!=(p[j].1>y) && x < (p[j].0-p[i].0)*(y-p[i].1)/(p[j].1-p[i].1)+p[i].0 { inside=!inside; } j=i; } inside }
fn fill_hex(buf:&mut [u8], w:usize, cx:f32, cy:f32, r:f32, c:[u8;4]) {
    let p=hex_corners(cx,cy,r);
    let x0=(cx-r).floor().max(0.0) as i32; let x1=(cx+r).ceil() as i32; let y0=(cy-r).floor().max(0.0) as i32; let y1=(cy+r).ceil() as i32;
    for y in y0..=y1 { for x in x0..=x1 { if in_poly(x as f32+0.5,y as f32+0.5,&p){ put(buf,w,x,y,c);} } }
}
fn stroke_hex(buf:&mut [u8], w:usize, cx:f32, cy:f32, r:f32, c:[u8;4]) { let p=hex_corners(cx,cy,r); for k in 0..6 { let a=p[k]; let b=p[(k+1)%6]; line(buf,w,a.0.round() as i32,a.1.round() as i32,b.0.round() as i32,b.1.round() as i32,c); } }

pub fn render_sparkline_rgba(w: u32, h: u32, values: &[f64], stroke_color: Color, online: bool) -> Vec<u8> {
    let (w, h) = (w as usize, h as usize);
    if w==0||h==0 { return Vec::new(); }
    let mut buf=vec![0u8; w*h*4];
    fill(&mut buf,w,h,rgba(theme::BG));
    let (wf,hf)=(w as f32,h as f32);
    line(&mut buf,w,0,(hf*0.5).round() as i32,w as i32-1,(hf*0.5).round() as i32,rgba(theme::LINE_SOFT));
    line(&mut buf,w,0,h as i32-1,w as i32-1,h as i32-1,rgba(theme::LINE_SOFT));
    if values.len()<2 { return buf; }
    let max_v=values.iter().copied().fold(0.0_f64,f64::max).max(10.0)*1.12;
    let pts:Vec<(f32,f32)>=values.iter().enumerate().map(|(i,&v)|{ let norm=(v.max(0.0)/max_v).clamp(0.0,1.0) as f32; (i as f32*(wf-1.0)/((values.len()-1) as f32), hf-4.0-norm*(hf-10.0).max(1.0)) }).collect();
    let lc=if online{stroke_color}else{theme::FG_3};
    // filled area: scan columns between curve and bottom
    for x in 0..w { let fx=x as f32; let seg=((fx/(wf-1.0))*((values.len()-1) as f32)).min((values.len()-1) as f32-1e-3); let i=seg as usize; let t=seg-i as f32; let y=pts[i].1*(1.0-t)+pts[i+1].1*t; for ypix in y as i32..h as i32 { let mut c=rgba(lc); c[3]=if online{36}else{13}; put(&mut buf,w,x as i32,ypix,c); } }
    let lc_rgba=rgba(lc);
    for pair in pts.windows(2) { line(&mut buf,w,pair[0].0.round() as i32,pair[0].1.round() as i32,pair[1].0.round() as i32,pair[1].1.round() as i32,lc_rgba); }
    buf
}

pub fn render_hex_map_rgba(w: u32, h: u32, tiers: &[u8], heats: &[f32], vram_ratio: f32, online: bool, active: bool, anim_phase: f32) -> Vec<u8> {
    let (w, h) = (w as usize, h as usize);
    if w==0||h==0 { return Vec::new(); }
    let mut buf=vec![0u8; w*h*4];
    fill(&mut buf,w,h,rgba(theme::BG));
    let tiers= resample_tiers(tiers, vram_ratio, EXPERT_MAP_CELLS);
    let n=tiers.len().max(1);
    let (c,r,hw,hh)=map_layout(n, w as f32, h as f32, 2.0);
    let sx=hw+2.0; let sy=hh*0.75+2.0*0.87;
    let grid_w=(c as f32-1.0)*sx+sx*0.5+hw; let grid_h=(r as f32-1.0)*sy+hh;
    let ox=((w as f32-grid_w)*0.5).max(0.0); let oy=((h as f32-grid_h)*0.5).max(0.0);
    let rad=hh/2.0*0.96;
    for i in 0..n {
        let row=i/c; let col=i%c;
        let cx=ox+hw/2.0+col as f32*sx+if row%2==1{sx/2.0}else{0.0};
        let cy=oy+hh/2.0+row as f32*sy;
        let base_heat=if online && !heats.is_empty(){ heats[(i*heats.len())/n].clamp(0.0,1.0) } else {0.0};
        // Routed (MoE) mode: per-cell heats only, no wave override.
        // Dense/flat mode: smooth sweeping wave via cell_heat.
        let heat=if !online { 0.0 } else if heats_are_routed(heats) { base_heat } else { cell_heat(base_heat,row,r,col,active,anim_phase) };
        let tier=tiers[i.min(tiers.len()-1)];
        if online && heat>0.5 { let mut c=rgba(heat_color(heat)); c[3]=((heat-0.5)*0.3*255.0).round() as u8; fill_hex(&mut buf,w,cx,cy,rad*2.0,c); }
        match tier {
            0=>{ let mut c=rgba(theme::TIER_VRAM); c[3]=if online{87}else{36}; fill_hex(&mut buf,w,cx,cy,rad,c); }
            1=>{ let mut c=rgba(theme::TIER_PEER); c[3]=122; fill_hex(&mut buf,w,cx,cy,rad,c); }
            3=>{ let mut c=rgba(theme::SULFUR); c[3]=183; fill_hex(&mut buf,w,cx,cy,rad,c); }
            _=>{ fill_hex(&mut buf,w,cx,cy,rad,rgba(theme::SURFACE)); stroke_hex(&mut buf,w,cx,cy,rad,rgba(theme::TIER_CPU)); }
        }
        if online && heat>0.04 {
            let mut c=rgba(heat_color(heat)); c[3]=((heat*1.05).min(1.0)*255.0).round() as u8; fill_hex(&mut buf,w,cx,cy,rad,c);
            if heat>0.6 { stroke_hex(&mut buf,w,cx,cy,rad,rgba(theme::SLIME)); }
            if heat>0.72 {
                let seed=(((i as u32).wrapping_mul(2654435761))>>24) as f32/255.0;
                let phase=(seed+if active{anim_phase*1.1}else{0.0}).fract();
                let mut rc=rgba(heat_color(0.7+0.16*(1.0-phase))); rc[3]=(0.28*(1.0-phase)*(1.0-phase)*255.0).round() as u8;
                stroke_hex(&mut buf,w,cx,cy,rad*(1.1+phase*2.4),rc);
            }
        }
    }
    buf
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparkline_rgba_has_expected_size_and_draws_pixels() {
        let px = render_sparkline_rgba(120, 40, &[1.0, 5.0, 3.0, 8.0, 2.0], theme::SLIME, true);
        assert_eq!(px.len(), 120 * 40 * 4);
        assert!(px.iter().any(|&b| b != 0), "expected colored pixels");
    }

    #[test]
    fn hex_map_rgba_animates_between_phases() {
        let tiers = fallback_tiers(0.5, EXPERT_MAP_CELLS);
        let heats = vec![0.2f32; EXPERT_MAP_CELLS];
        let a = render_hex_map_rgba(200, 100, &tiers, &heats, 0.5, true, true, 0.1);
        let b = render_hex_map_rgba(200, 100, &tiers, &heats, 0.5, true, true, 0.8);
        assert_eq!(a.len(), 200 * 100 * 4);
        assert_eq!(b.len(), 200 * 100 * 4);
        assert!(a.iter().any(|&x| x != 0));
        assert_ne!(a, b, "active animation must differ between phases");
    }

    #[test]
    fn hex_map_rgba_does_not_panic_when_ripples_clip_bottom_edge() {
        let tiers = vec![0u8; EXPERT_MAP_CELLS];
        let heats = vec![1.0f32; EXPERT_MAP_CELLS]; // forces halo (2x) and ripple (up to 3.5x) on every cell
        let px = render_hex_map_rgba(240, 120, &tiers, &heats, 1.0, true, true, 0.5);
        assert_eq!(px.len(), 240 * 120 * 4);
    }

    #[test]
    fn uses_per_cell_heat_when_routed_data_present() {
        assert!(!heats_are_routed(&[]));
        assert!(!heats_are_routed(&vec![0.2; 576]));
        let mut routed = vec![0.0f32; EXPERT_MAP_CELLS]; routed[0] = 0.9; routed[10] = 0.85;
        assert!(heats_are_routed(&routed));
        let tiers = fallback_tiers(0.5, EXPERT_MAP_CELLS);
        let a = render_hex_map_rgba(200, 100, &tiers, &routed, 0.5, true, true, 0.1);
        let flat = render_hex_map_rgba(200, 100, &tiers, &vec![0.2; EXPERT_MAP_CELLS], 0.5, true, true, 0.1);
        assert_ne!(a, flat, "routed per-cell heats must not collapse into the uniform wave");
        // Moving the hot cell changes the image (individual cells, not a stripe).
        let mut moved = vec![0.0f32; EXPERT_MAP_CELLS]; moved[300] = 0.9; moved[310] = 0.85;
        let b = render_hex_map_rgba(200, 100, &tiers, &moved, 0.5, true, true, 0.1);
        assert_ne!(a, b);
        // Peak ripple is phase-driven in routed mode too.
        let c = render_hex_map_rgba(200, 100, &tiers, &routed, 0.5, true, true, 0.8);
        assert_ne!(a, c);
    }
    #[test]
    fn map_layout_576_fits_and_divides() {
        for (w, h) in [(400.0, 104.0), (800.0, 300.0), (200.0, 80.0)] {
            let (c, r, hw, hh) = map_layout(EXPERT_MAP_CELLS, w, h, 2.0);
            assert_eq!(c * r, EXPERT_MAP_CELLS, "shape must divide 576");
            assert!(hw > 0.0 && hh > hw, "pointy-top hh = hw*1.1547");
            // Full grid (incl. odd-row half offset) fits horizontally.
            let grid_w = (c as f32 - 1.0) * (hw + 2.0) + (hw + 2.0) * 0.5 + hw;
            let grid_h = (r as f32 - 1.0) * (hh * 0.75 + 1.74) + hh;
            assert!(grid_w <= w + 0.01 && grid_h <= h + 0.01, "{w}x{h} -> {c}x{r} {grid_w}x{grid_h}");
        }
    }

    #[test]
    fn fallback_tiers_distribution() {
        assert_eq!(fallback_tiers(0.0, 576).iter().filter(|&&t| t == 0).count(), 0);
        assert_eq!(fallback_tiers(1.0, 576).iter().filter(|&&t| t == 0).count(), 576);
        let half = fallback_tiers(0.5, 576);
        assert_eq!(half.len(), 576);
        assert_eq!(half.iter().filter(|&&t| t == 0).count(), 288);
        assert_eq!(half.iter().filter(|&&t| t == 2).count(), 288);
        assert!(fallback_tiers(0.25, 576).iter().filter(|&&t| t == 0).count() == 144);
        assert!(!fallback_tiers(0.0, 576).is_empty());
    }

    #[test]
    fn resamples_tiers_to_576_cells() {
        let src = vec![0u8; 128];
        let out = resample_tiers(&src, 0.0, EXPERT_MAP_CELLS);
        assert_eq!(out.len(), EXPERT_MAP_CELLS);
        assert!(out.iter().all(|&t| t == 0));

        let empty = resample_tiers(&[], 0.5, EXPERT_MAP_CELLS);
        assert_eq!(empty.len(), EXPERT_MAP_CELLS);
        assert_eq!(empty.iter().filter(|&&t| t == 0).count(), EXPERT_MAP_CELLS / 2);
    }

    #[test]
    fn animated_wave_heat_moves_and_stays_bounded() {
        assert_eq!(cell_heat(0.2, 5, 16, 10, false, 0.0), 0.2);
        let h1 = cell_heat(0.0, 2, 16, 4, true, 0.25);
        let h2 = cell_heat(0.0, 2, 16, 4, true, 0.90);
        assert!((0.0..=1.0).contains(&h1));
        assert!((0.0..=1.0).contains(&h2));
        assert_ne!(h1, h2);
    }
}

