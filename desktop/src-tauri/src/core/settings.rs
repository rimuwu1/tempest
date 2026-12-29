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

    pub fn from_label(s: &str) -> Self {
        match s {
            "Minimize to tray" => CloseAction::Minimize,
            "Quit Tempest" => CloseAction::Quit,
            _ => CloseAction::Ask,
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
    #[serde(default = "default_model_dirs")]
    pub model_dirs: Vec<String>,
    #[serde(default = "default_model_defaults")]
    pub model_defaults: BTreeMap<String, ModelDefaults>,
}

fn default_idle_mins() -> u64 {
    5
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

pub fn settings_file() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("tempest")
        .join("settings.json")
}

pub fn tempest_log_dir() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("tempest")
        .join("logs")
}

pub fn load_settings() -> TempestSettings {
    let path = settings_file();
    if let Ok(raw) = std::fs::read_to_string(&path) {
        if let Ok(s) = serde_json::from_str::<TempestSettings>(&raw) {
            return s;
        }
    }
    TempestSettings::default()
}

pub fn save_settings(settings: &TempestSettings) {
    let path = settings_file();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(settings) {
        let _ = std::fs::write(&path, json);
    }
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
