//! Tempest design tokens — obsidian slate + Rimuru slime cyan palette
//! from `docs/tempest-design-system.html` (flat obsidian ground, hairline rules,
//! hero mono figures, cyan accent underline) paired with a Paseo-inspired left rail.

use iced::widget::{button, container};
use iced::{Border, Color, Shadow};

/// Asymmetric padding — iced's `From` conversions only cover symmetric pairs.
pub fn pad(top: f32, right: f32, bottom: f32, left: f32) -> iced::padding::Padding {
    iced::padding::Padding { top, right, bottom, left }
}

pub const BG: Color = Color::from_rgb(8.0 / 255.0, 11.0 / 255.0, 16.0 / 255.0);           // #080B10
pub const SURFACE: Color = Color::from_rgb(12.0 / 255.0, 16.0 / 255.0, 23.0 / 255.0);     // #0C1017
pub const SURFACE_ALT: Color = Color::from_rgb(17.0 / 255.0, 23.0 / 255.0, 34.0 / 255.0); // #111722
pub const RAISED: Color = Color::from_rgb(27.0 / 255.0, 36.0 / 255.0, 51.0 / 255.0);      // #1B2433
pub const LINE: Color = Color::from_rgb(24.0 / 255.0, 32.0 / 255.0, 43.0 / 255.0);        // #18202B
pub const LINE_SOFT: Color = Color::from_rgb(18.0 / 255.0, 24.0 / 255.0, 33.0 / 255.0);   // #121821
pub const LOG_BG: Color = Color::from_rgb(6.0 / 255.0, 9.0 / 255.0, 14.0 / 255.0);        // #06090E

pub const FG: Color = Color::from_rgb(231.0 / 255.0, 238.0 / 255.0, 245.0 / 255.0);       // #E7EEF5
pub const FG_2: Color = Color::from_rgb(154.0 / 255.0, 168.0 / 255.0, 184.0 / 255.0);     // #9AA8B8
pub const FG_3: Color = Color::from_rgb(108.0 / 255.0, 123.0 / 255.0, 140.0 / 255.0);     // #6C7B8C

// Tempest slime cyan accent (aliased as EMBER/OLIVINE/SULFUR/GARNET for caller compatibility)
pub const SLIME: Color = Color::from_rgb(56.0 / 255.0, 189.0 / 255.0, 248.0 / 255.0);     // #38BDF8
pub const EMBER: Color = SLIME;
pub const EMBER_LINE: Color = Color::from_rgba(56.0 / 255.0, 189.0 / 255.0, 248.0 / 255.0, 0.42);
pub const OLIVINE: Color = Color::from_rgb(74.0 / 255.0, 222.0 / 255.0, 128.0 / 255.0);   // #4ADE80
pub const SULFUR: Color = Color::from_rgb(250.0 / 255.0, 204.0 / 255.0, 21.0 / 255.0);    // #FACC15
pub const GARNET: Color = Color::from_rgb(244.0 / 255.0, 63.0 / 255.0, 94.0 / 255.0);     // #F43F5E
pub const GLASS: Color = Color::from_rgb(129.0 / 255.0, 140.0 / 255.0, 248.0 / 255.0);    // #818CF8

// Web-console tokens (`serve/web/app.css`), exact hexes.
pub const ACCENT: Color = SLIME;                                                          // #38BDF8
pub const WARN: Color = SULFUR;                                                           // #FACC15
pub const ERR: Color = GARNET;                                                            // #F43F5E
pub const OK: Color = OLIVINE;                                                            // #4ADE80
pub const T_VRAM: Color = Color::from_rgb(184.0 / 255.0, 201.0 / 255.0, 220.0 / 255.0);   // #B8C9DC
pub const T_PEER: Color = GLASS;                                                          // #818CF8
pub const T_CPU: Color = Color::from_rgb(71.0 / 255.0, 85.0 / 255.0, 105.0 / 255.0);      // #475569
pub const MISS: Color = Color::from_rgb(143.0 / 255.0, 160.0 / 255.0, 174.0 / 255.0);     // #8FA0AE
pub const POPOVER: Color = Color::from_rgb(9.0 / 255.0, 11.0 / 255.0, 13.0 / 255.0);      // #090B0D (.pp)
pub const TAIL_BG: Color = Color::from_rgba(9.0 / 255.0, 11.0 / 255.0, 13.0 / 255.0, 0.94);

// Layout tokens (app.css :root): gut 40 px, head 60/64 px, foot 36 px.
pub const GUT: f32 = 40.0;
pub const HEAD_H: f32 = 60.0;
pub const FOOT_H: f32 = 36.0;
pub const PANEL_H: f32 = 380.0;   // clamp(360px, 40vh, 520px) at the 1280x800 target

// The heat scale: 0..400 tok/s and up (app.js HEAT); only live decode/prefill figures use it.
const HEAT: [(f32, [u8; 3]); 6] = [
    (0.0, [30, 41, 59]),
    (0.32, [12, 74, 110]),
    (0.54, [2, 132, 199]),
    (0.74, [56, 189, 248]),
    (0.88, [125, 211, 252]),
    (1.0, [224, 242, 254]),
];

pub fn heat_at(t: f32) -> Color {
    let t = t.clamp(0.0, 1.0);
    let i = HEAT.iter().position(|s| s.0 >= t).unwrap_or(HEAT.len() - 1);
    let b = HEAT[i.max(1)];
    let a = HEAT[i.saturating_sub(1)];
    let f = if b.0 == a.0 { 0.0 } else { (t - a.0) / (b.0 - a.0) };
    let mix = |k: usize| (a.1[k] as f32 + (b.1[k] as f32 - a.1[k] as f32) * f) / 255.0;
    Color::from_rgb(mix(0), mix(1), mix(2))
}

pub fn topbar_style(_theme: &iced::Theme) -> container::Style {
    container::Style {
        background: Some(BG.into()),
        border: Border {
            color: LINE_SOFT,
            width: 0.0,
            radius: 0.0.into(),
        },
        text_color: Some(FG),
        ..Default::default()
    }
}

pub fn tail_style(_theme: &iced::Theme) -> container::Style {
    container::Style {
        background: Some(TAIL_BG.into()),
        border: Border {
            color: LINE_SOFT,
            width: 1.0,
            radius: 0.0.into(),
        },
        text_color: Some(FG_3),
        ..Default::default()
    }
}

pub fn popover_style(_theme: &iced::Theme) -> container::Style {
    container::Style {
        background: Some(POPOVER.into()),
        border: Border {
            color: LINE,
            width: 1.0,
            radius: 6.0.into(),
        },
        text_color: Some(FG_2),
        ..Default::default()
    }
}

pub fn pane_card_style(_theme: &iced::Theme) -> container::Style {
    container::Style {
        background: Some(SURFACE.into()),
        border: Border {
            color: LINE_SOFT,
            width: 1.0,
            radius: 6.0.into(),
        },
        text_color: Some(FG),
        ..Default::default()
    }
}

pub fn pane_style(_theme: &iced::Theme) -> container::Style {
    container::Style {
        background: Some(Color::TRANSPARENT.into()),
        border: Border::default(),
        text_color: Some(FG_2),
        ..Default::default()
    }
}

pub fn hrule_style(_theme: &iced::Theme) -> container::Style {
    container::Style {
        background: Some(LINE_SOFT.into()),
        ..Default::default()
    }
}

pub fn log_pane_style(_theme: &iced::Theme) -> container::Style {
    container::Style {
        background: Some(LOG_BG.into()),
        border: Border {
            color: LINE_SOFT,
            width: 1.0,
            radius: 4.0.into(),
        },
        shadow: Shadow::default(),
        text_color: Some(FG_2),
    }
}

pub fn callout_style(_theme: &iced::Theme) -> container::Style {
    container::Style {
        background: Some(SURFACE.into()),
        border: Border {
            color: Color::from_rgba(250.0 / 255.0, 204.0 / 255.0, 21.0 / 255.0, 0.35),
            width: 1.0,
            radius: 6.0.into(),
        },
        shadow: Shadow::default(),
        text_color: Some(FG),
    }
}

pub fn flat_row_style(_theme: &iced::Theme) -> container::Style {
    container::Style {
        background: Some(Color::TRANSPARENT.into()),
        border: Border {
            color: LINE_SOFT,
            width: 0.0,
            radius: 0.0.into(),
        },
        ..Default::default()
    }
}

pub fn bubble_style(is_user: bool) -> impl Fn(&iced::Theme) -> container::Style {
    move |_theme| container::Style {
        background: Some((if is_user { SURFACE_ALT } else { Color::TRANSPARENT }).into()),
        border: Border {
            color: if is_user { LINE } else { Color::TRANSPARENT },
            width: if is_user { 1.0 } else { 0.0 },
            radius: 8.0.into(),
        },
        shadow: Shadow::default(),
        text_color: Some(FG),
    }
}

pub fn btn_accent(_theme: &iced::Theme, status: button::Status) -> button::Style {
    let bg = match status {
        button::Status::Hovered => Color::from_rgba(56.0 / 255.0, 189.0 / 255.0, 248.0 / 255.0, 0.16),
        button::Status::Pressed => Color::from_rgba(56.0 / 255.0, 189.0 / 255.0, 248.0 / 255.0, 0.24),
        _ => Color::from_rgba(56.0 / 255.0, 189.0 / 255.0, 248.0 / 255.0, 0.08),
    };
    button::Style {
        background: Some(bg.into()),
        text_color: EMBER,
        border: Border {
            color: EMBER_LINE,
            width: 1.0,
            radius: 7.0.into(),
        },
        shadow: Shadow::default(),
    }
}

pub fn btn_quiet(_theme: &iced::Theme, status: button::Status) -> button::Style {
    let (bg, fg) = match status {
        button::Status::Hovered => (SURFACE_ALT, FG),
        button::Status::Pressed => (RAISED, FG),
        _ => (Color::TRANSPARENT, FG_2),
    };
    button::Style {
        background: Some(bg.into()),
        text_color: fg,
        border: Border {
            color: LINE,
            width: 1.0,
            radius: 7.0.into(),
        },
        shadow: Shadow::default(),
    }
}

pub fn btn_danger(_theme: &iced::Theme, status: button::Status) -> button::Style {
    let bg = match status {
        button::Status::Hovered => Color::from_rgba(244.0 / 255.0, 63.0 / 255.0, 94.0 / 255.0, 0.20),
        button::Status::Pressed => Color::from_rgba(244.0 / 255.0, 63.0 / 255.0, 94.0 / 255.0, 0.28),
        _ => Color::from_rgba(244.0 / 255.0, 63.0 / 255.0, 94.0 / 255.0, 0.08),
    };
    button::Style {
        background: Some(bg.into()),
        text_color: GARNET,
        border: Border {
            color: Color::from_rgba(244.0 / 255.0, 63.0 / 255.0, 94.0 / 255.0, 0.45),
            width: 1.0,
            radius: 7.0.into(),
        },
        shadow: Shadow::default(),
    }
}

pub fn btn_subtab(active: bool) -> impl Fn(&iced::Theme, button::Status) -> button::Style {
    move |_theme, status| {
        let fg = if active {
            FG
        } else if matches!(status, button::Status::Hovered) {
            FG_2
        } else {
            FG_3
        };
        button::Style {
            background: Some(Color::TRANSPARENT.into()),
            text_color: fg,
            border: Border::default(),
            shadow: Shadow::default(),
        }
    }
}
