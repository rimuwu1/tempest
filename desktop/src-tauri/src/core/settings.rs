//! Persistent user preferences (`%APPDATA%\tempest\settings.json`) and CLI flag parser.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum ThemeMode {
    #[default]
    Dark,
    Light,
}

impl ThemeMode {
    pub fn label(self) -> &'static str {
        match self {
            ThemeMode::Dark => "Dark",
            ThemeMode::Light => "Light",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum CloseAction {
    #[default]
    Ask,
    Minimize,
    Quit,
}

impl CloseAction {
    pub fn label(self) -> &'static str {
        match self {
            CloseAction::Ask => "Ask every time",
            CloseAction::Minimize => "Minimize to tray",
            CloseAction::Quit => "Quit Tempest",
        }
    }

    pub fn from_label(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ask" | "ask every time" => Ok(CloseAction::Ask),
            "minimize" | "minimize to tray" => Ok(CloseAction::Minimize),
            "quit" | "quit tempest" => Ok(CloseAction::Quit),
            _ => Err(format!("Unknown close action: {s}")),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelDefaults {
    pub ctx: String,
    pub kv: String,
    pub budget: String,
    pub vision: String,
    pub spec: u32,
    #[serde(default = "default_pass_budget")]
    pub pass_budget: bool,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub extra_args: Vec<String>,
}

fn default_pass_budget() -> bool {
    true
}

impl Default for ModelDefaults {
    fn default() -> Self {
        Self {
            ctx: "256K".into(),
            kv: "nvfp4".into(),
            budget: "10".into(),
            vision: "dynamic".into(),
            spec: 8,
            pass_budget: true,
            env: BTreeMap::new(),
            extra_args: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TempestSettings {
    #[serde(default)]
    pub theme: ThemeMode,
    #[serde(default)]
    pub close_action: CloseAction,
    #[serde(default = "default_idle_mins")]
    pub idle_timeout_mins: u64,
    #[serde(default)]
    pub start_with_windows: bool,
    #[serde(default = "default_attach_model_to_app")]
    pub attach_model_to_app: bool,
    #[serde(default)]
    pub topbar_collapsed: bool,
    #[serde(default = "default_proxy_port")]
    pub proxy_port: u16,
    #[serde(default = "default_model_dirs")]
    pub model_dirs: Vec<String>,
    #[serde(default = "default_model_defaults")]
    pub model_defaults: BTreeMap<String, ModelDefaults>,
}

pub const DEFAULT_PROXY_PORT: u16 = 11434;

fn default_proxy_port() -> u16 {
    DEFAULT_PROXY_PORT
}

fn default_idle_mins() -> u64 {
    5
}

fn default_attach_model_to_app() -> bool {
    true
}

fn default_model_dirs() -> Vec<String> {
    vec![dirs::document_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("tempest")
        .join("models")
        .to_string_lossy()
        .to_string()]
}

pub fn default_model_defaults() -> BTreeMap<String, ModelDefaults> {
    let mut m = BTreeMap::new();
    m.insert(
        "qwen4-35b-a3b".into(),
        ModelDefaults {
            ctx: "256K".into(),
            kv: "nvfp4".into(),
            budget: "10".into(),
            vision: "dynamic".into(),
            spec: 8,
            pass_budget: true,
            env: BTreeMap::from([("BASALT_KRATER_MOE".into(), "1".into())]),
            extra_args: Vec::new(),
        },
    );
    m.insert(
        "muse-glimmer-1.5-30b".into(),
        ModelDefaults {
            ctx: "256K".into(),
            kv: "nvfp4".into(),
            budget: "10".into(),
            vision: "dynamic".into(),
            spec: 16,
            pass_budget: false,
            env: BTreeMap::from([
                ("BASALT_DXGI_BUDGET".into(), "0".into()),
                ("BASALT_KRATER_MOE".into(), "0".into()),
            ]),
            extra_args: Vec::new(),
        },
    );
    m
}

impl Default for TempestSettings {
    fn default() -> Self {
        Self {
            theme: ThemeMode::Dark,
            close_action: CloseAction::Ask,
            idle_timeout_mins: default_idle_mins(),
            start_with_windows: false,
            attach_model_to_app: default_attach_model_to_app(),
            topbar_collapsed: false,
            proxy_port: default_proxy_port(),
            model_dirs: default_model_dirs(),
            model_defaults: default_model_defaults(),
        }
    }
}

impl TempestSettings {
    pub fn defaults_for(&self, model_id: &str, fallback_spec: u32) -> ModelDefaults {
        self.model_defaults
            .get(model_id)
            .cloned()
            .unwrap_or(ModelDefaults {
                spec: fallback_spec,
                ..ModelDefaults::default()
            })
    }

    pub fn resolve_proxy_port(&self, env_override: Option<&str>) -> Result<u16, String> {
        if let Some(raw) = env_override.map(str::trim).filter(|s| !s.is_empty()) {
            let port = raw
                .parse::<u16>()
                .map_err(|_| format!("Invalid TEMPEST_PORT '{raw}' (expected 1..=65535)"))?;
            if port == 0 {
                return Err("Invalid TEMPEST_PORT '0' (expected 1..=65535)".into());
            }
            return Ok(port);
        }
        if self.proxy_port == 0 {
            return Err("Invalid proxy_port '0' in settings.json (expected 1..=65535)".into());
        }
        Ok(self.proxy_port)
    }

    pub fn idle_label(&self) -> String {
        match self.idle_timeout_mins {
            0 => "Idle: Off".into(),
            m => format!("Idle: {m}m"),
        }
    }

    pub fn model_dir_paths(&self) -> Vec<PathBuf> {
        self.model_dirs
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .collect()
    }
}

/// Base config directory. On Windows, honour `$APPDATA` first: `dirs::config_dir()`
/// resolves via `SHGetKnownFolderPath` and ignores the env var, which would make
/// the legacy-settings migration untestable in an isolated `APPDATA` sandbox.
/// In production `$APPDATA` is set by Windows to the same Roaming folder.
pub fn config_base_dir() -> PathBuf {
    #[cfg(windows)]
    if let Ok(appdata) = std::env::var("APPDATA") {
        let trimmed = appdata.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    dirs::config_dir().unwrap_or_else(|| PathBuf::from("."))
}

pub fn settings_file() -> PathBuf {
    config_base_dir().join("tempest").join("settings.json")
}

/// Legacy v0.1.x settings location (`%APPDATA%\tempest\settings.json` on Windows),
/// source for the one-time migration into `<TEMPEST_HOME>`.
pub fn legacy_settings_file() -> PathBuf {
    settings_file()
}

pub fn tempest_log_dir() -> PathBuf {
    config_base_dir().join("tempest").join("logs")
}

pub fn load_settings() -> TempestSettings {
    load_settings_from(&settings_file())
}

/// Loads settings from an explicit path (defaults when missing/corrupt).
/// Lets tests run against an isolated `APPDATA` without touching env vars.
pub fn load_settings_from(path: &std::path::Path) -> TempestSettings {
    if let Ok(raw) = std::fs::read_to_string(path) {
        if let Ok(s) = serde_json::from_str::<TempestSettings>(&raw) {
            return s;
        }
    }
    TempestSettings::default()
}

pub fn save_settings(settings: &TempestSettings) -> Result<(), String> {
    save_settings_to(&settings_file(), settings)
}

/// Writes settings atomically (temp file + rename) to an explicit path,
/// so a crash mid-write never leaves a truncated `settings.json` behind.
/// Touches only this one file — never `config.json` or `ui_state.json`.
pub fn save_settings_to(path: &std::path::Path, settings: &TempestSettings) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| {
            format!(
                "Failed to create settings directory {}: {e}",
                parent.display()
            )
        })?;
    }
    let json = serde_json::to_string_pretty(settings)
        .map_err(|e| format!("Failed to serialize settings: {e}"))?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, json)
        .map_err(|e| format!("Failed to write temp settings file {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path)
        .map_err(|e| format!("Failed to commit settings file {}: {e}", path.display()))?;
    Ok(())
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CliArgs {
    pub headless: bool,
    pub model: Option<String>,
    pub ctx: Option<String>,
    pub kv: Option<String>,
    pub budget: Option<String>,
    pub vision: Option<String>,
    pub spec: Option<u32>,
}

impl CliArgs {
    pub fn has_wake_request(&self) -> bool {
        self.model.is_some()
            || self.ctx.is_some()
            || self.kv.is_some()
            || self.budget.is_some()
            || self.vision.is_some()
            || self.spec.is_some()
    }

    pub fn parse_from<I, S>(iter: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let args: Vec<String> = iter.into_iter().map(Into::into).collect();
        let mut out = CliArgs::default();
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--headless" | "--tray" | "--minimized" => {
                    out.headless = true;
                }
                "--model" => {
                    if let Some(v) = args.get(i + 1) {
                        out.model = Some(v.clone());
                        i += 1;
                    }
                }
                "--ctx" => {
                    if let Some(v) = args.get(i + 1) {
                        out.ctx = Some(v.clone());
                        i += 1;
                    }
                }
                "--kv" => {
                    if let Some(v) = args.get(i + 1) {
                        out.kv = Some(v.clone());
                        i += 1;
                    }
                }
                "--budget" => {
                    if let Some(v) = args.get(i + 1) {
                        out.budget = Some(v.clone());
                        i += 1;
                    }
                }
                "--vision" => {
                    if let Some(v) = args.get(i + 1) {
                        out.vision = Some(v.clone());
                        i += 1;
                    }
                }
                "--spec" => {
                    if let Some(v) = args.get(i + 1) {
                        out.spec = v.parse().ok();
                        i += 1;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        out
    }

    pub fn from_env() -> Self {
        Self::parse_from(std::env::args().skip(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn close_action_from_label_accepts_short_and_full_labels() {
        assert_eq!(CloseAction::from_label("Ask"), Ok(CloseAction::Ask));
        assert_eq!(
            CloseAction::from_label("Ask every time"),
            Ok(CloseAction::Ask)
        );
        assert_eq!(
            CloseAction::from_label("Minimize"),
            Ok(CloseAction::Minimize)
        );
        assert_eq!(
            CloseAction::from_label("Minimize to tray"),
            Ok(CloseAction::Minimize)
        );
        assert_eq!(CloseAction::from_label("quit"), Ok(CloseAction::Quit));
        assert_eq!(
            CloseAction::from_label("Quit Tempest"),
            Ok(CloseAction::Quit)
        );
        assert!(CloseAction::from_label("invalid").is_err());
    }

    #[test]
    fn settings_roundtrip_and_defaults() {
        let s = TempestSettings::default();
        assert_eq!(s.theme, ThemeMode::Dark);
        assert_eq!(s.close_action, CloseAction::Ask);
        assert_eq!(s.defaults_for("qwen4-35b-a3b", 8).budget, "10");
        assert_eq!(s.defaults_for("muse-glimmer-1.5-30b", 16).spec, 16);

        let json = serde_json::to_string(&s).unwrap();
        let parsed: TempestSettings = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, s);
    }

    #[test]
    fn legacy_json_without_new_fields_deserializes_with_defaults() {
        let legacy = r#"{"theme":"dark","model_defaults":{"qwen4-35b-a3b":{"ctx":"256K","kv":"nvfp4","budget":"10","vision":"dynamic","spec":8}}}"#;
        let s: TempestSettings = serde_json::from_str(legacy).unwrap();
        let d = s.defaults_for("qwen4-35b-a3b", 8);
        assert!(d.pass_budget);
        assert!(d.env.is_empty());
        assert!(d.extra_args.is_empty());
        assert!(!s.start_with_windows);
        assert!(s.attach_model_to_app);
        assert!(!s.topbar_collapsed);
        assert_eq!(s.proxy_port, DEFAULT_PROXY_PORT);
    }

    #[test]
    fn resolve_proxy_port_prefers_env_and_validates() {
        let mut s = TempestSettings::default();
        assert_eq!(s.resolve_proxy_port(None), Ok(11434));
        assert_eq!(s.resolve_proxy_port(Some("")), Ok(11434));
        s.proxy_port = 11500;
        assert_eq!(s.resolve_proxy_port(None), Ok(11500));
        assert_eq!(s.resolve_proxy_port(Some("12345")), Ok(12345));
        assert!(s.resolve_proxy_port(Some("0")).is_err());
        assert!(s.resolve_proxy_port(Some("abc")).is_err());
        s.proxy_port = 0;
        assert!(s.resolve_proxy_port(None).is_err());
    }

    #[test]
    fn default_model_defaults_match_ps1_contracts() {
        let m = default_model_defaults();
        let q = &m["qwen4-35b-a3b"];
        assert_eq!(
            (
                q.ctx.as_str(),
                q.kv.as_str(),
                q.budget.as_str(),
                q.vision.as_str(),
                q.spec,
                q.pass_budget
            ),
            ("256K", "nvfp4", "10", "dynamic", 8, true)
        );
        assert_eq!(
            q.env.get("BASALT_KRATER_MOE").map(String::as_str),
            Some("1")
        );
        assert!(q.extra_args.is_empty());
        let g = &m["muse-glimmer-1.5-30b"];
        assert_eq!(
            (
                g.ctx.as_str(),
                g.kv.as_str(),
                g.budget.as_str(),
                g.vision.as_str(),
                g.spec,
                g.pass_budget
            ),
            ("256K", "nvfp4", "10", "dynamic", 16, false)
        );
        assert_eq!(
            g.env.get("BASALT_DXGI_BUDGET").map(String::as_str),
            Some("0")
        );
        assert_eq!(
            g.env.get("BASALT_KRATER_MOE").map(String::as_str),
            Some("0")
        );
        assert!(g.extra_args.is_empty());
    }

    #[test]
    fn parses_headless_and_override_cli_flags() {
        let cli = CliArgs::parse_from([
            "--headless",
            "--model",
            "qwen4-35b-a3b",
            "--ctx",
            "128K",
            "--kv",
            "int8",
            "--budget",
            "10",
            "--vision",
            "cpu",
            "--spec",
            "32",
        ]);
        assert!(cli.headless);
        assert!(cli.has_wake_request());
        assert_eq!(cli.model.as_deref(), Some("qwen4-35b-a3b"));
        assert_eq!(cli.ctx.as_deref(), Some("128K"));
        assert_eq!(cli.kv.as_deref(), Some("int8"));
        assert_eq!(cli.budget.as_deref(), Some("10"));
        assert_eq!(cli.vision.as_deref(), Some("cpu"));
        assert_eq!(cli.spec, Some(32));
    }
}
