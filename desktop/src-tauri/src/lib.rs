//! Shared Tempest v0.2.0 Rust core consumed by both `tempest-desktop` and `tempest-ctl`.

pub mod core;
pub mod paseo_mgr;

// Re-export so existing `crate::settings` / `crate::win_proc` paths inside `core/*` work unchanged.
pub use core::{settings, win_proc};
