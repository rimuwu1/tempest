//! Tempest design tokens — 1:1 Basalt/Tempest obsidian slate + Rimuru slime cyan
//! hairline palette (`serve/web/app.css`) for pure-Rust `iced 0.13` (`tiny-skia`).

use crate::settings::ThemeMode;
use iced::widget::{button, checkbox, container, pick_list, scrollable, text_input};
use iced::{Border, Color, Shadow, Theme};
use std::sync::atomic::{AtomicBool, Ordering};

static LIGHT_MODE: AtomicBool = AtomicBool::new(false);

pub fn set_mode(mode: ThemeMode) {
    LIGHT_MODE.store(mode == ThemeMode::Light, Ordering::Relaxed);
}

pub fn is_light() -> bool {
    LIGHT_MODE.load(Ordering::Relaxed)
}

pub fn fg() -> Color { p().fg }
pub fn fg_2() -> Color { p().fg_2 }
pub fn fg_3() -> Color { p().fg_3 }
pub fn accent() -> Color { p().accent }
pub fn bg() -> Color { p().bg }
pub fn surface() -> Color { p().surface }

#[derive(Clone, Copy)]
struct Tokens {
    bg: Color,
    sidebar: Color,
    surface: Color,
    surface_alt: Color,
    raised: Color,
    line: Color,
    line_soft: Color,
    log_bg: Color,
    fg: Color,
    fg_2: Color,
    fg_3: Color,
    accent: Color,
    accent_line: Color,
}

fn p() -> Tokens {
    if is_light() {
        Tokens {
            bg: Color::from_rgb(244.0 / 255.0, 247.0 / 255.0, 250.0 / 255.0),
            sidebar: Color::from_rgb(236.0 / 255.0, 241.0 / 255.0, 246.0 / 255.0),
            surface: Color::from_rgb(255.0 / 255.0, 255.0 / 255.0, 255.0 / 255.0),
            surface_alt: Color::from_rgb(230.0 / 255.0, 237.0 / 255.0, 245.0 / 255.0),
            raised: Color::from_rgb(203.0 / 255.0, 213.0 / 255.0, 225.0 / 255.0),
            line: Color::from_rgb(203.0 / 255.0, 213.0 / 255.0, 225.0 / 255.0),
            line_soft: Color::from_rgb(226.0 / 255.0, 232.0 / 255.0, 240.0 / 255.0),
            log_bg: Color::from_rgb(241.0 / 255.0, 245.0 / 255.0, 249.0 / 255.0),
            fg: Color::from_rgb(15.0 / 255.0, 23.0 / 255.0, 42.0 / 255.0),
            fg_2: Color::from_rgb(51.0 / 255.0, 65.0 / 255.0, 85.0 / 255.0),
            fg_3: Color::from_rgb(100.0 / 255.0, 116.0 / 255.0, 139.0 / 255.0),
            accent: SLIME_DEEP,
            accent_line: Color::from_rgba(2.0 / 255.0, 132.0 / 255.0, 199.0 / 255.0, 0.45),
        }
    } else {
        Tokens {
            bg: BG,
            sidebar: SIDEBAR,
            surface: SURFACE,
            surface_alt: SURFACE_ALT,
            raised: RAISED,
            line: LINE,
            line_soft: LINE_SOFT,
            log_bg: LOG_BG,
            fg: FG,
            fg_2: FG_2,
            fg_3: FG_3,
            accent: SLIME,
            accent_line: EMBER_LINE,
        }
    }
}

pub const BG: Color = Color::from_rgb(8.0 / 255.0, 11.0 / 255.0, 16.0 / 255.0);           // #080B10
pub const SIDEBAR: Color = Color::from_rgb(10.0 / 255.0, 14.0 / 255.0, 20.0 / 255.0);     // #0A0E14
pub const SURFACE: Color = Color::from_rgb(12.0 / 255.0, 16.0 / 255.0, 23.0 / 255.0);     // #0C1017
pub const SURFACE_ALT: Color = Color::from_rgb(17.0 / 255.0, 23.0 / 255.0, 34.0 / 255.0); // #111722
pub const RAISED: Color = Color::from_rgb(27.0 / 255.0, 36.0 / 255.0, 51.0 / 255.0);      // #1B2433
pub const LINE: Color = Color::from_rgb(24.0 / 255.0, 32.0 / 255.0, 43.0 / 255.0);        // #18202B
pub const LINE_SOFT: Color = Color::from_rgb(18.0 / 255.0, 24.0 / 255.0, 33.0 / 255.0);   // #121821
pub const LOG_BG: Color = Color::from_rgb(6.0 / 255.0, 9.0 / 255.0, 14.0 / 255.0);        // #06090E

pub const FG: Color = Color::from_rgb(231.0 / 255.0, 238.0 / 255.0, 245.0 / 255.0);       // #E7EEF5
pub const FG_2: Color = Color::from_rgb(154.0 / 255.0, 168.0 / 255.0, 184.0 / 255.0);     // #9AA8B8
pub const FG_3: Color = Color::from_rgb(108.0 / 255.0, 123.0 / 255.0, 140.0 / 255.0);     // #6C7B8C

pub const SLIME: Color = Color::from_rgb(56.0 / 255.0, 189.0 / 255.0, 248.0 / 255.0);     // #38BDF8
pub const SLIME_HOT: Color = Color::from_rgb(125.0 / 255.0, 211.0 / 255.0, 252.0 / 255.0);// #7DD3FC
pub const SLIME_DEEP: Color = Color::from_rgb(2.0 / 255.0, 132.0 / 255.0, 199.0 / 255.0); // #0284C7
pub const EMBER: Color = SLIME;
pub const EMBER_LINE: Color = Color::from_rgba(56.0 / 255.0, 189.0 / 255.0, 248.0 / 255.0, 0.42);
pub const OLIVINE: Color = Color::from_rgb(74.0 / 255.0, 222.0 / 255.0, 128.0 / 255.0);   // #4ADE80
pub const SULFUR: Color = Color::from_rgb(250.0 / 255.0, 204.0 / 255.0, 21.0 / 255.0);    // #FACC15
pub const GARNET: Color = Color::from_rgb(244.0 / 255.0, 63.0 / 255.0, 94.0 / 255.0);     // #F43F5E
pub const GLASS: Color = Color::from_rgb(129.0 / 255.0, 140.0 / 255.0, 248.0 / 255.0);    // #818CF8

pub const ERR: Color = GARNET;
pub const OK: Color = OLIVINE;
pub const WARN: Color = SULFUR;

pub const TIER_VRAM: Color = Color::from_rgb(184.0 / 255.0, 201.0 / 255.0, 220.0 / 255.0);// #B8C9DC
pub const TIER_PEER: Color = GLASS;
pub const TIER_CPU: Color = Color::from_rgb(71.0 / 255.0, 85.0 / 255.0, 105.0 / 255.0);   // #475569

pub fn tempest_theme_for(mode: ThemeMode) -> Theme {
    set_mode(mode);
    let t = p();
    Theme::custom(
        if mode == ThemeMode::Light {
            "Tempest Light".into()
        } else {
            "Tempest".into()
        },
        iced::theme::Palette {
            background: t.bg,
            text: t.fg,
            primary: t.accent,
            success: OLIVINE,
            danger: GARNET,
        },
    )
}

pub fn topbar_style(_theme: &Theme) -> container::Style {
    let t = p();
    container::Style {
        background: Some(t.bg.into()),
        text_color: Some(t.fg),
        ..Default::default()
    }
}

pub fn footer_style(_theme: &Theme) -> container::Style {
    let t = p();
    container::Style {
        background: Some(t.log_bg.into()),
        text_color: Some(t.fg_3),
        ..Default::default()
    }
}

pub fn sidebar_style(_theme: &Theme) -> container::Style {
    let t = p();
    container::Style {
        background: Some(t.sidebar.into()),
        text_color: Some(t.fg),
        ..Default::default()
    }
}

pub fn surface_style(_theme: &Theme) -> container::Style {
    let t = p();
    container::Style {
        background: Some(t.surface.into()),
        border: Border {
            color: t.line_soft,
            width: 1.0,
            radius: 6.0.into(),
        },
        shadow: Shadow::default(),
        text_color: Some(t.fg),
    }
}

pub fn modal_style(_theme: &Theme) -> container::Style {
    let t = p();
    container::Style {
        background: Some(t.surface.into()),
        border: Border {
            color: t.accent_line,
            width: 1.0,
            radius: 8.0.into(),
        },
        shadow: Shadow::default(),
        text_color: Some(t.fg),
    }
}

pub fn vrule_style(_theme: &Theme) -> container::Style {
    container::Style {
        background: Some(p().line_soft.into()),
        ..Default::default()
    }
}

pub fn hrule_style(_theme: &Theme) -> container::Style {
    container::Style {
        background: Some(p().line_soft.into()),
        ..Default::default()
    }
}

pub fn accent_rule_style(_theme: &Theme) -> container::Style {
    container::Style {
        background: Some(p().accent.into()),
        ..Default::default()
    }
}

pub fn log_pane_style(_theme: &Theme) -> container::Style {
    let t = p();
    container::Style {
        background: Some(t.log_bg.into()),
        border: Border {
            color: t.line_soft,
            width: 1.0,
            radius: 4.0.into(),
        },
        shadow: Shadow::default(),
        text_color: Some(t.fg_2),
    }
}

pub fn callout_style(_theme: &Theme) -> container::Style {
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

pub fn bubble_style(is_user: bool) -> impl Fn(&Theme) -> container::Style {
    move |_theme| container::Style {
        background: Some((if is_user { SURFACE } else { Color::TRANSPARENT }).into()),
        border: Border {
            color: if is_user { LINE_SOFT } else { Color::TRANSPARENT },
            width: if is_user { 1.0 } else { 0.0 },
            radius: 6.0.into(),
        },
        shadow: Shadow::default(),
        text_color: Some(FG),
    }
}

pub fn dot_style(color: Color) -> impl Fn(&Theme) -> container::Style {
    move |_theme| container::Style {
        background: Some(color.into()),
        border: Border {
            color: Color::TRANSPARENT,
            width: 0.0,
            radius: 4.0.into(),
        },
        ..Default::default()
    }
}

pub fn btn_accent(_theme: &Theme, status: button::Status) -> button::Style {
    let t = p();
    let bg = match status {
        button::Status::Hovered => Color { a: 0.16, ..t.accent },
        button::Status::Pressed => Color { a: 0.24, ..t.accent },
        _ => Color { a: 0.08, ..t.accent },
    };
    button::Style {
        background: Some(bg.into()),
        text_color: t.accent,
        border: Border {
            color: t.accent_line,
            width: 1.0,
            radius: 6.0.into(),
        },
        shadow: Shadow::default(),
    }
}

pub fn btn_quiet(_theme: &Theme, status: button::Status) -> button::Style {
    let t = p();
    let (bg, fg) = match status {
        button::Status::Hovered => (t.surface_alt, t.fg),
        button::Status::Pressed => (t.raised, t.fg),
        _ => (Color::TRANSPARENT, t.fg_2),
    };
    button::Style {
        background: Some(bg.into()),
        text_color: fg,
        border: Border {
            color: t.line,
            width: 1.0,
            radius: 6.0.into(),
        },
        shadow: Shadow::default(),
    }
}

pub fn btn_danger(_theme: &Theme, status: button::Status) -> button::Style {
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
            radius: 6.0.into(),
        },
        shadow: Shadow::default(),
    }
}

pub fn btn_subtab(active: bool) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |_theme, status| {
        let t = p();
        button::Style {
            background: Some(if active { t.accent.into() } else { Color::TRANSPARENT.into() }),
            text_color: if active { t.bg } else if matches!(status, button::Status::Hovered) { t.fg } else { t.fg_2 },
            border: Border { color: if active { t.accent } else { t.line }, width: 1.0, radius: 6.0.into() },
            shadow: Shadow::default(),
        }
    }
}

pub fn pane_style(_theme: &Theme) -> container::Style {
    let t = p();
    container::Style { background: Some(t.surface.into()), border: Border { color: t.line, width: 1.0, radius: 6.0.into() }, shadow: Shadow::default(), text_color: Some(t.fg) }
}

pub fn pane_card_style(_theme: &Theme) -> container::Style {
    let t = p();
    container::Style { background: Some(t.surface_alt.into()), border: Border { color: t.line_soft, width: 1.0, radius: 6.0.into() }, shadow: Shadow::default(), text_color: Some(t.fg) }
}

pub fn btn_top_nav(active: bool) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |_theme, status| {
        let t = p();
        let fg = if active {
            t.fg
        } else if matches!(status, button::Status::Hovered) {
            t.fg_2
        } else {
            t.fg_3
        };
        button::Style {
            background: Some(Color::TRANSPARENT.into()),
            text_color: fg,
            border: Border::default(),
            shadow: Shadow::default(),
        }
    }
}

pub fn btn_row_item(active: bool) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |_theme, status| {
        let t = p();
        let bg = if active {
            t.surface_alt
        } else if matches!(status, button::Status::Hovered) {
            t.surface
        } else {
            Color::TRANSPARENT
        };
        button::Style {
            background: Some(bg.into()),
            text_color: if active { t.fg } else { t.fg_2 },
            border: Border {
                color: Color::TRANSPARENT,
                width: 0.0,
                radius: 6.0.into(),
            },
            shadow: Shadow::default(),
        }
    }
}

pub fn input_style(theme: &Theme, status: text_input::Status) -> text_input::Style {
    let t = p();
    let base = text_input::default(theme, status);
    let border_color = match status {
        text_input::Status::Focused => t.accent_line,
        text_input::Status::Hovered => t.raised,
        _ => t.line,
    };
    text_input::Style {
        background: t.surface.into(),
        border: Border {
            color: border_color,
            width: 1.0,
            radius: 6.0.into(),
        },
        placeholder: t.fg_3,
        value: t.fg,
        selection: SLIME_DEEP,
        ..base
    }
}

pub fn pick_list_style(theme: &Theme, status: pick_list::Status) -> pick_list::Style {
    let t = p();
    let _base = pick_list::default(theme, status);
    let border_color = match status {
        pick_list::Status::Opened => t.accent_line,
        pick_list::Status::Hovered => t.raised,
        _ => t.line,
    };
    pick_list::Style {
        text_color: t.fg,
        placeholder_color: t.fg_3,
        handle_color: t.fg_3,
        background: t.surface.into(),
        border: Border {
            color: border_color,
            width: 1.0,
            radius: 6.0.into(),
        },
    }
}

pub fn checkbox_style(theme: &Theme, status: checkbox::Status) -> checkbox::Style {
    let t = p();
    let _base = checkbox::primary(theme, status);
    let is_checked = matches!(
        status,
        checkbox::Status::Active { is_checked: true }
            | checkbox::Status::Hovered { is_checked: true }
            | checkbox::Status::Disabled { is_checked: true }
    );
    checkbox::Style {
        background: if is_checked { t.accent.into() } else { t.surface.into() },
        icon_color: t.bg,
        border: Border {
            color: if is_checked { t.accent } else { t.raised },
            width: 1.0,
            radius: 4.0.into(),
        },
        text_color: Some(t.fg_2),
    }
}

pub fn scrollable_style(theme: &Theme, status: scrollable::Status) -> scrollable::Style {
    let t = p();
    let mut base = scrollable::default(theme, status);
    base.vertical_rail.background = None;
    base.vertical_rail.scroller.color = t.raised;
    base.horizontal_rail.background = None;
    base.horizontal_rail.scroller.color = t.raised;
    base
}

#[cfg(test)]
mod tests {
    use super::*;
    fn luminance(c: Color) -> f32 {
        fn lin(x: f32) -> f32 { if x <= 0.03928 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) } }
        0.2126 * lin(c.r) + 0.7152 * lin(c.g) + 0.0722 * lin(c.b)
    }
    #[test]
    fn light_and_dark_themes_have_contrasting_fg_and_bg() {
        for mode in [ThemeMode::Dark, ThemeMode::Light] {
            set_mode(mode);
            assert!((luminance(fg()) - luminance(bg())).abs() > 0.4, "{:?} fg/bg luminance gap too small", mode);
        }
        set_mode(ThemeMode::Dark);
    }
}
