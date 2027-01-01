//! Data-driven `config.json` with schema export, validation, and dot-path get/set.

use crate::core::home::TempestHome;
use crate::core::settings::{self, TempestSettings};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

pub const CONFIG_SCHEMA_VERSION: u32 = 1;
pub const VALID_ROCM_MODES: &[&str] = &["isolated", "system"];
pub const VALID_KV_FORMATS: &[&str] = &["nvfp4", "int8", "k8v5", "k8v4", "q4_0", "fp16", "bf16"];
pub const VALID_VISION_MODES: &[&str] = &["dynamic", "cpu", "off"];
pub const VALID_PASEO_NODE_MODES: &[&str] = &["auto", "system", "isolated"];
pub const MIN_CONTEXT_TOKENS: u64 = 4_096;
pub const MAX_CONTEXT_TOKENS: u64 = 2_097_152;
pub const MAX_SPEC_TOKENS: u32 = 64;
pub const MAX_RESIDENT_BUDGET_GIB: u32 = 256;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PaseoConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_paseo_port")]
    pub port: u16,
    #[serde(default = "default_paseo_node_mode")]
    pub node_mode: String,
    #[serde(default)]
    pub auto_wire: bool,
}

fn default_paseo_port() -> u16 {
    6767
}

fn default_paseo_node_mode() -> String {
    "auto".into()
}

impl Default for PaseoConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            port: default_paseo_port(),
            node_mode: default_paseo_node_mode(),
            auto_wire: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TempestConfig {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default = "default_rocm_mode")]
    pub rocm_mode: String,
    #[serde(default = "default_kv")]
    pub kv: String,
    #[serde(default = "default_spec")]
    pub spec: u32,
    #[serde(default = "default_resident_budget_gib")]
    pub resident_budget_gib: u32,
    #[serde(default = "default_context")]
    pub context: u64,
    #[serde(default = "default_vision")]
    pub vision: String,
    #[serde(default)]
    pub control_vector: Option<String>,
    #[serde(default = "default_port")]
    pub port: u16,
    #[serde(default)]
    pub catalog_url: Option<String>,
    #[serde(default)]
    pub paseo: PaseoConfig,
}

fn default_schema_version() -> u32 {
    CONFIG_SCHEMA_VERSION
}
fn default_rocm_mode() -> String {
    "isolated".into()
}
fn default_kv() -> String {
    "nvfp4".into()
}
fn default_spec() -> u32 {
    8
}
fn default_resident_budget_gib() -> u32 {
    12
}
fn default_context() -> u64 {
    262_144
}
fn default_vision() -> String {
    "dynamic".into()
}
fn default_port() -> u16 {
    11434
}

impl Default for TempestConfig {
    fn default() -> Self {
        Self {
            schema_version: CONFIG_SCHEMA_VERSION,
            model: None,
            rocm_mode: default_rocm_mode(),
            kv: default_kv(),
            spec: default_spec(),
            resident_budget_gib: default_resident_budget_gib(),
            context: default_context(),
            vision: default_vision(),
            control_vector: None,
            port: default_port(),
            catalog_url: None,
            paseo: PaseoConfig::default(),
        }
    }
}

pub fn config_schema() -> Value {
    json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Tempest v0.2.0 Configuration",
        "type": "object",
        "schema_version": CONFIG_SCHEMA_VERSION,
        "properties": {
            "model": { "type": ["string", "null"], "description": "Active registered or catalog model id" },
            "rocm_mode": { "type": "string", "enum": VALID_ROCM_MODES, "default": "isolated" },
            "kv": { "type": "string", "enum": VALID_KV_FORMATS, "default": "nvfp4" },
            "spec": { "type": "integer", "minimum": 0, "maximum": MAX_SPEC_TOKENS, "default": 8 },
            "resident_budget_gib": { "type": "integer", "minimum": 0, "maximum": MAX_RESIDENT_BUDGET_GIB, "default": 12 },
            "context": { "type": "integer", "minimum": MIN_CONTEXT_TOKENS, "maximum": MAX_CONTEXT_TOKENS, "default": 262144 },
            "vision": { "type": "string", "enum": VALID_VISION_MODES, "default": "dynamic" },
            "control_vector": { "type": ["string", "null"], "description": "Optional control vector GGUF path (or FILE:SCALE)" },
            "port": { "type": "integer", "minimum": 1, "maximum": 65535, "default": 11434 },
            "catalog_url": { "type": ["string", "null"], "description": "Optional remote catalog URL for refresh" },
            "paseo.enabled": { "type": "boolean", "default": false },
            "paseo.port": { "type": "integer", "minimum": 1, "maximum": 65535, "default": 6767 },
            "paseo.node_mode": { "type": "string", "enum": VALID_PASEO_NODE_MODES, "default": "auto" },
            "paseo.auto_wire": { "type": "boolean", "default": true }
        }
    })
}

pub fn parse_context_value(raw: &str) -> Result<u64, String> {
    let norm = raw.trim().to_ascii_uppercase();
    if norm.is_empty() {
        return Err("context cannot be empty".into());
    }
    let val = if let Some(n) = norm.strip_suffix('K') {
        n.trim()
            .parse::<u64>()
            .ok()
            .and_then(|v| v.checked_mul(1_024))
    } else if let Some(n) = norm.strip_suffix('M') {
        n.trim()
            .parse::<u64>()
            .ok()
            .and_then(|v| v.checked_mul(1_048_576))
    } else {
        norm.parse::<u64>().ok()
    }
    .ok_or_else(|| format!("invalid context value '{raw}' (expected integer or <n>K/<n>M)"))?;
    if !(MIN_CONTEXT_TOKENS..=MAX_CONTEXT_TOKENS).contains(&val) {
        return Err(format!(
            "context {val} out of range ({MIN_CONTEXT_TOKENS}..={MAX_CONTEXT_TOKENS})"
        ));
    }
    Ok(val)
}

fn parse_bool(raw: &str, key: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        _ => Err(format!("invalid boolean '{raw}' for {key}")),
    }
}

fn parse_opt_string(raw: &str) -> Option<String> {
    let t = raw.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("null") || t.eq_ignore_ascii_case("none") {
        None
    } else {
        Some(t.to_string())
    }
}

pub fn validate_config(cfg: &TempestConfig) -> Result<(), String> {
    if !VALID_ROCM_MODES.contains(&cfg.rocm_mode.as_str()) {
        return Err(format!(
            "invalid rocm_mode '{}' (expected {:?})",
            cfg.rocm_mode, VALID_ROCM_MODES
        ));
    }
    if !VALID_KV_FORMATS.contains(&cfg.kv.as_str()) {
        return Err(format!(
            "invalid kv '{}' (expected {:?})",
            cfg.kv, VALID_KV_FORMATS
        ));
    }
    if !VALID_VISION_MODES.contains(&cfg.vision.as_str()) {
        return Err(format!(
            "invalid vision '{}' (expected {:?})",
            cfg.vision, VALID_VISION_MODES
        ));
    }
    if cfg.spec > MAX_SPEC_TOKENS {
        return Err(format!(
            "spec {} out of range (0..={MAX_SPEC_TOKENS})",
            cfg.spec
        ));
    }
    if cfg.resident_budget_gib > MAX_RESIDENT_BUDGET_GIB {
        return Err(format!(
            "resident_budget_gib {} out of range (0..={MAX_RESIDENT_BUDGET_GIB})",
            cfg.resident_budget_gib
        ));
    }
    if !(MIN_CONTEXT_TOKENS..=MAX_CONTEXT_TOKENS).contains(&cfg.context) {
        return Err(format!(
            "context {} out of range ({MIN_CONTEXT_TOKENS}..={MAX_CONTEXT_TOKENS})",
            cfg.context
        ));
    }
    if cfg.port == 0 {
        return Err("port must be in 1..=65535".into());
    }
    if cfg.paseo.port == 0 {
        return Err("paseo.port must be in 1..=65535".into());
    }
    if !VALID_PASEO_NODE_MODES.contains(&cfg.paseo.node_mode.as_str()) {
        return Err(format!(
            "invalid paseo.node_mode '{}' (expected {:?})",
            cfg.paseo.node_mode, VALID_PASEO_NODE_MODES
        ));
    }
    Ok(())
}

pub fn load_config(home: &TempestHome) -> Result<TempestConfig, String> {
    // One-time best-effort legacy migration (never fails config loading).
    let _ = migrate_legacy_settings(home, &settings::legacy_settings_file());
    let path = home.config_file();
    if !path.is_file() {
        return Ok(TempestConfig::default());
    }
    let raw = std::fs::read_to_string(&path)
        .map_err(|e| format!("Failed to read config {}: {e}", path.display()))?;
    let cfg: TempestConfig = serde_json::from_str(&raw)
        .map_err(|e| format!("Failed to parse config {}: {e}", path.display()))?;
    validate_config(&cfg)?;
    Ok(cfg)
}

pub fn save_config(home: &TempestHome, cfg: &TempestConfig) -> Result<(), String> {
    validate_config(cfg)?;
    home.ensure_layout()?;
    let path = home.config_file();
    let tmp = path.with_extension("json.tmp");
    let text = serde_json::to_string_pretty(cfg)
        .map_err(|e| format!("Failed to serialize config: {e}"))?;
    std::fs::write(&tmp, text)
        .map_err(|e| format!("Failed to write temp config {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, &path)
        .map_err(|e| format!("Failed to commit config {}: {e}", path.display()))?;
    Ok(())
}

pub fn get_value(cfg: &TempestConfig, key: Option<&str>) -> Result<Value, String> {
    let full = serde_json::to_value(cfg).map_err(|e| format!("serialize config: {e}"))?;
    let Some(k) = key.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(full);
    };
    let mut cur = &full;
    for part in k.split('.') {
        cur = cur
            .get(part)
            .ok_or_else(|| format!("unknown config key '{k}'"))?;
    }
    Ok(cur.clone())
}

pub fn set_value(cfg: &mut TempestConfig, key: &str, raw: &str) -> Result<Value, String> {
    let k = key.trim();
    match k {
        "model" => cfg.model = parse_opt_string(raw),
        "rocm_mode" => {
            let v = raw.trim().to_ascii_lowercase();
            if !VALID_ROCM_MODES.contains(&v.as_str()) {
                return Err(format!(
                    "invalid rocm_mode '{raw}' (expected {:?})",
                    VALID_ROCM_MODES
                ));
            }
            cfg.rocm_mode = v;
        }
        "kv" => {
            let v = raw.trim().to_ascii_lowercase();
            if !VALID_KV_FORMATS.contains(&v.as_str()) {
                return Err(format!(
                    "invalid kv '{raw}' (expected {:?})",
                    VALID_KV_FORMATS
                ));
            }
            cfg.kv = v;
        }
        "spec" => {
            let v: u32 = raw.trim().parse().map_err(|_| {
                format!("invalid spec '{raw}' (expected integer 0..={MAX_SPEC_TOKENS})")
            })?;
            cfg.spec = v;
        }
        "resident_budget_gib" => {
            let v: u32 = raw.trim().parse().map_err(|_| {
                format!("invalid resident_budget_gib '{raw}' (expected integer 0..={MAX_RESIDENT_BUDGET_GIB})")
            })?;
            cfg.resident_budget_gib = v;
        }
        "context" => {
            cfg.context = parse_context_value(raw)?;
        }
        "vision" => {
            let v = raw.trim().to_ascii_lowercase();
            if !VALID_VISION_MODES.contains(&v.as_str()) {
                return Err(format!(
                    "invalid vision '{raw}' (expected {:?})",
                    VALID_VISION_MODES
                ));
            }
            cfg.vision = v;
        }
        "control_vector" => cfg.control_vector = parse_opt_string(raw),
        "port" => {
            let v: u16 = raw
                .trim()
                .parse()
                .map_err(|_| format!("invalid port '{raw}' (expected 1..=65535)"))?;
            cfg.port = v;
        }
        "catalog_url" => cfg.catalog_url = parse_opt_string(raw),
        "paseo.enabled" => cfg.paseo.enabled = parse_bool(raw, k)?,
        "paseo.port" => {
            let v: u16 = raw
                .trim()
                .parse()
                .map_err(|_| format!("invalid paseo.port '{raw}' (expected 1..=65535)"))?;
            cfg.paseo.port = v;
        }
        "paseo.node_mode" => {
            let v = raw.trim().to_ascii_lowercase();
            if !VALID_PASEO_NODE_MODES.contains(&v.as_str()) {
                return Err(format!(
                    "invalid paseo.node_mode '{raw}' (expected {:?})",
                    VALID_PASEO_NODE_MODES
                ));
            }
            cfg.paseo.node_mode = v;
        }
        "paseo.auto_wire" => cfg.paseo.auto_wire = parse_bool(raw, k)?,
        _ => return Err(format!("unknown config key '{k}'")),
    }
    validate_config(cfg)?;
    get_value(cfg, Some(k))
}

/// Persists `model_dirs` into `<TEMPEST_HOME>\\ui_state.json`, preserving
/// every other key already present (theme, close_action, ...). Touches only
/// `ui_state.json` — never `config.json` or `settings.json`.
pub fn update_ui_state_model_dirs(home: &TempestHome, dirs: &[String]) -> Result<(), String> {
    let path = home.ui_state_file();
    let mut val: Value = std::fs::read_to_string(&path)
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_else(|| json!({}));
    if !val.is_object() {
        val = json!({});
    }
    val["model_dirs"] =
        serde_json::to_value(dirs).map_err(|e| format!("serialize model_dirs: {e}"))?;
    home.ensure_layout()?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(
        &tmp,
        serde_json::to_string_pretty(&val).map_err(|e| format!("serialize ui_state: {e}"))?,
    )
    .map_err(|e| format!("Failed to write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, &path)
        .map_err(|e| format!("Failed to commit {}: {e}", path.display()))?;
    Ok(())
}

/// Marker written after a successful legacy migration so it never re-runs
/// (and never clobbers later user edits).
pub fn legacy_migration_marker(home: &TempestHome) -> PathBuf {
    home.state_dir().join("legacy-migrated.json")
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LegacyMigrationReport {
    pub config_migrated: bool,
    pub ui_state_migrated: bool,
    pub legacy_path: String,
}

/// Maps legacy v0.1.x daemon/runtime fields onto a fresh `config.json`.
fn map_legacy_to_config(legacy: &TempestSettings) -> TempestConfig {
    let mut cfg = TempestConfig::default();
    if legacy.proxy_port >= 1 {
        cfg.port = legacy.proxy_port;
    }
    let entry = legacy
        .model_defaults
        .get("qwen4-35b-a3b")
        .or_else(|| legacy.model_defaults.values().next());
    if let Some(md) = entry {
        if VALID_KV_FORMATS.contains(&md.kv.as_str()) {
            cfg.kv = md.kv.clone();
        }
        if let Ok(ctx) = parse_context_value(&md.ctx) {
            cfg.context = ctx;
        }
        if md.spec <= MAX_SPEC_TOKENS {
            cfg.spec = md.spec;
        }
        if VALID_VISION_MODES.contains(&md.vision.as_str()) {
            cfg.vision = md.vision.clone();
        }
        if let Ok(b) = md.budget.trim().parse::<u32>() {
            if b <= MAX_RESIDENT_BUDGET_GIB {
                cfg.resident_budget_gib = b;
            }
        }
    }
    cfg
}

/// One-time idempotent migration of `%APPDATA%\tempest\settings.json` (legacy
/// v0.1.x) into `<TEMPEST_HOME>\config.json` (daemon/runtime fields) and
/// `<TEMPEST_HOME>\ui_state.json` (UI prefs).
///
/// - Skips entirely when the `state/legacy-migrated.json` marker exists.
/// - Missing or corrupt legacy file is a silent no-op (retryable, no marker).
/// - Never clobbers an existing `config.json` / `ui_state.json`.
pub fn migrate_legacy_settings(
    home: &TempestHome,
    legacy_path: &Path,
) -> Result<Option<LegacyMigrationReport>, String> {
    let marker = legacy_migration_marker(home);
    if marker.is_file() {
        return Ok(None);
    }
    let Ok(raw) = std::fs::read_to_string(legacy_path) else {
        return Ok(None);
    };
    let Ok(legacy) = serde_json::from_str::<TempestSettings>(&raw) else {
        return Ok(None);
    };

    home.ensure_layout()?;
    let mut config_migrated = false;
    let mut ui_state_migrated = false;

    if !home.config_file().is_file() {
        let cfg = map_legacy_to_config(&legacy);
        save_config(home, &cfg)?;
        config_migrated = true;
    }

    let ui_path = home.ui_state_file();
    if !ui_path.is_file() {
        let ui = json!({
            "theme": legacy.theme,
            "close_action": legacy.close_action,
            "idle_timeout_mins": legacy.idle_timeout_mins,
            "start_with_windows": legacy.start_with_windows,
            "attach_model_to_app": legacy.attach_model_to_app,
            "topbar_collapsed": legacy.topbar_collapsed,
            "model_dirs": legacy.model_dirs,
        });
        let text = serde_json::to_string_pretty(&ui)
            .map_err(|e| format!("Failed to serialize ui_state: {e}"))?;
        std::fs::write(&ui_path, text)
            .map_err(|e| format!("Failed to write {}: {e}", ui_path.display()))?;
        ui_state_migrated = true;
    }

    let marker_val = json!({
        "migrated_from_legacy": true,
        "legacy_path": legacy_path.to_string_lossy(),
        "migrated_at": std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
    });
    std::fs::write(
        &marker,
        serde_json::to_string_pretty(&marker_val).unwrap_or_default(),
    )
    .map_err(|e| format!("Failed to write migration marker: {e}"))?;

    Ok(Some(LegacyMigrationReport {
        config_migrated,
        ui_state_migrated,
        legacy_path: legacy_path.to_string_lossy().to_string(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_schema_exposes_all_required_keys() {
        let schema = config_schema();
        let props = schema["properties"].as_object().unwrap();
        for key in [
            "model",
            "rocm_mode",
            "kv",
            "spec",
            "resident_budget_gib",
            "context",
            "control_vector",
            "port",
            "paseo.enabled",
            "paseo.port",
            "paseo.node_mode",
            "paseo.auto_wire",
        ] {
            assert!(props.contains_key(key), "schema missing {key}");
        }
    }

    #[test]
    fn default_rocm_mode_is_isolated_even_when_system_rocm_is_detected() {
        // The default (and schema default) must stay "isolated": a detected
        // system ROCm install is opt-in only, never an implicit switch.
        let cfg = TempestConfig::default();
        assert_eq!(cfg.rocm_mode, "isolated");
        assert_eq!(
            config_schema()["properties"]["rocm_mode"]["default"],
            json!("isolated")
        );
        // An absent rocm_mode in a stored config also defaults to isolated.
        let parsed: TempestConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(parsed.rocm_mode, "isolated");

        // Even when resolve_runtime_env is given a detected system ROCm
        // path, an isolated config must not prepend its bin dir or report
        // a system mode.
        let tmp = std::env::temp_dir().join(format!("tempest_rocm_default_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let sys_rocm = tmp.join("system-rocm");
        std::fs::create_dir_all(sys_rocm.join("bin")).unwrap();
        let home = TempestHome::from_override(Some(&tmp));
        let env = crate::core::runtime::resolve_runtime_env(
            &home,
            &cfg.rocm_mode,
            "C:\\Windows\\System32",
            Some(sys_rocm.to_str().unwrap()),
        );
        assert_eq!(
            env.iter()
                .find(|(k, _)| k == "TEMPEST_ROCM_MODE")
                .map(|(_, v)| v.as_str()),
            Some("isolated")
        );
        let path = env
            .iter()
            .find(|(k, _)| k == "PATH")
            .map(|(_, v)| v.as_str())
            .unwrap_or("");
        assert!(!path.contains(sys_rocm.to_str().unwrap()));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn config_set_validates_and_roundtrips() {
        let tmp = std::env::temp_dir().join(format!("tempest_cfg_rt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let home = TempestHome::from_override(Some(&tmp));
        let mut cfg = load_config(&home).unwrap();
        assert_eq!(cfg.rocm_mode, "isolated");

        set_value(&mut cfg, "model", "swift-qwen4-35b-a3b-nvfp4").unwrap();
        set_value(&mut cfg, "rocm_mode", "system").unwrap();
        set_value(&mut cfg, "kv", "q4_0").unwrap();
        set_value(&mut cfg, "spec", "16").unwrap();
        set_value(&mut cfg, "resident_budget_gib", "10").unwrap();
        set_value(&mut cfg, "context", "128K").unwrap();
        set_value(&mut cfg, "control_vector", "vec.gguf:0.5").unwrap();
        set_value(&mut cfg, "port", "11440").unwrap();
        set_value(&mut cfg, "paseo.enabled", "true").unwrap();
        set_value(&mut cfg, "paseo.port", "6770").unwrap();
        set_value(&mut cfg, "paseo.node_mode", "isolated").unwrap();
        save_config(&home, &cfg).unwrap();

        let loaded = load_config(&home).unwrap();
        assert_eq!(loaded, cfg);
        assert_eq!(get_value(&loaded, Some("context")).unwrap(), json!(131072));
        assert_eq!(get_value(&loaded, Some("paseo.port")).unwrap(), json!(6770));

        assert!(set_value(&mut cfg, "rocm_mode", "bogus").is_err());
        assert!(set_value(&mut cfg, "kv", "fp99").is_err());
        assert!(set_value(&mut cfg, "spec", "99").is_err());
        assert!(set_value(&mut cfg, "port", "0").is_err());
        assert!(set_value(&mut cfg, "context", "1024").is_err());
        assert!(set_value(&mut cfg, "paseo.node_mode", "weird").is_err());
        assert!(set_value(&mut cfg, "nonexistent", "1").is_err());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    const LEGACY_SETTINGS_JSON: &str = r#"{
        "theme": "light",
        "close_action": "minimize",
        "idle_timeout_mins": 15,
        "start_with_windows": true,
        "attach_model_to_app": false,
        "topbar_collapsed": true,
        "proxy_port": 11500,
        "model_defaults": {
            "qwen4-35b-a3b": {
                "ctx": "128K",
                "kv": "q4_0",
                "budget": "8",
                "vision": "cpu",
                "spec": 16
            }
        }
    }"#;

    fn legacy_test_home(tag: &str) -> TempestHome {
        let tmp = std::env::temp_dir().join(format!("tempest_mig_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        TempestHome::from_override(Some(&tmp))
    }

    #[test]
    fn legacy_migration_maps_config_and_ui_state_once() {
        let home = legacy_test_home("maps");
        let tmp = home.root().to_path_buf();
        let legacy = tmp.join("legacy-settings.json");
        std::fs::write(&legacy, LEGACY_SETTINGS_JSON).unwrap();

        let report = migrate_legacy_settings(&home, &legacy)
            .unwrap()
            .expect("migrated");
        assert!(report.config_migrated && report.ui_state_migrated);

        let cfg: TempestConfig =
            serde_json::from_str(&std::fs::read_to_string(home.config_file()).unwrap()).unwrap();
        assert_eq!(cfg.port, 11500);
        assert_eq!(cfg.kv, "q4_0");
        assert_eq!(cfg.context, 131_072);
        assert_eq!(cfg.spec, 16);
        assert_eq!(cfg.vision, "cpu");
        assert_eq!(cfg.resident_budget_gib, 8);

        let ui: Value =
            serde_json::from_str(&std::fs::read_to_string(home.ui_state_file()).unwrap()).unwrap();
        assert_eq!(ui["theme"], json!("light"));
        assert_eq!(ui["close_action"], json!("minimize"));
        assert_eq!(ui["idle_timeout_mins"], json!(15));
        assert_eq!(ui["start_with_windows"], json!(true));
        assert_eq!(ui["attach_model_to_app"], json!(false));
        assert_eq!(ui["topbar_collapsed"], json!(true));

        let marker: Value =
            serde_json::from_str(&std::fs::read_to_string(legacy_migration_marker(&home)).unwrap())
                .unwrap();
        assert_eq!(marker["migrated_from_legacy"], json!(true));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn legacy_migration_is_idempotent_and_never_clobbers() {
        let home = legacy_test_home("idem");
        let tmp = home.root().to_path_buf();
        let legacy = tmp.join("legacy-settings.json");
        std::fs::write(&legacy, LEGACY_SETTINGS_JSON).unwrap();
        migrate_legacy_settings(&home, &legacy).unwrap();

        // User edits after migration must survive a second run.
        let mut cfg = load_config(&home).unwrap();
        cfg.port = 12345;
        save_config(&home, &cfg).unwrap();

        assert!(migrate_legacy_settings(&home, &legacy).unwrap().is_none());
        assert_eq!(load_config(&home).unwrap().port, 12345);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn legacy_migration_missing_and_corrupt_are_noops() {
        let home = legacy_test_home("missing");
        let tmp = home.root().to_path_buf();
        assert!(migrate_legacy_settings(&home, &tmp.join("nope.json"))
            .unwrap()
            .is_none());
        assert!(!home.config_file().is_file());
        assert!(!home.ui_state_file().is_file());
        assert!(!legacy_migration_marker(&home).is_file());

        let legacy = tmp.join("legacy-settings.json");
        std::fs::write(&legacy, "{not json").unwrap();
        assert!(migrate_legacy_settings(&home, &legacy).unwrap().is_none());
        assert!(!home.config_file().is_file());
        assert!(!legacy_migration_marker(&home).is_file());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn legacy_migration_keeps_existing_config_and_writes_ui_state() {
        let home = legacy_test_home("exists");
        let tmp = home.root().to_path_buf();
        let cfg = TempestConfig {
            port: 11999,
            ..Default::default()
        };
        save_config(&home, &cfg).unwrap();
        let legacy = tmp.join("legacy-settings.json");
        std::fs::write(&legacy, LEGACY_SETTINGS_JSON).unwrap();

        let report = migrate_legacy_settings(&home, &legacy)
            .unwrap()
            .expect("migrated");
        assert!(!report.config_migrated);
        assert!(report.ui_state_migrated);
        assert_eq!(load_config(&home).unwrap().port, 11999);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn load_config_auto_runs_legacy_migration_when_wired() {
        // Auto-wiring uses the real %APPDATA% legacy path; assert load_config
        // itself still succeeds and yields valid config on a fresh home.
        let home = legacy_test_home("autoload");
        let cfg = load_config(&home).unwrap();
        assert!(cfg.port >= 1);
        let _ = std::fs::remove_dir_all(home.root());
    }

    #[test]
    fn settings_config_ui_state_restart_roundtrip_no_clobber() {
        // Simulates write -> fresh reload from disk across all three files
        // in an isolated home (explicit paths only, no env vars touched):
        // editing one file must never clobber another.
        let tmp = std::env::temp_dir().join(format!(
            "tempest_roundtrip_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let home = TempestHome::from_override(Some(&tmp));
        home.ensure_layout().unwrap();
        // Disable legacy migration so load_config cannot seed files from
        // the real %APPDATA% legacy settings.json mid-test.
        std::fs::write(legacy_migration_marker(&home), "{}").unwrap();
        let settings_path = tmp.join("appdata").join("tempest").join("settings.json");

        // Initial writes: distinct sentinel values in each file.
        let mut settings = TempestSettings {
            proxy_port: 11500,
            model_dirs: vec![r"D:\Models A".into()],
            ..Default::default()
        };
        settings.model_defaults.insert(
            "qwen4-35b-a3b".into(),
            settings::ModelDefaults {
                ctx: "128K".into(),
                kv: "q4_0".into(),
                budget: "8".into(),
                vision: "cpu".into(),
                spec: 16,
                pass_budget: true,
                env: std::collections::BTreeMap::from([("BASALT_KRATER_MOE".into(), "1".into())]),
                extra_args: vec!["--live".into()],
            },
        );
        settings::save_settings_to(&settings_path, &settings).unwrap();
        let cfg = TempestConfig {
            port: 11434,
            kv: "nvfp4".into(),
            ..Default::default()
        };
        save_config(&home, &cfg).unwrap();
        std::fs::write(
            home.ui_state_file(),
            serde_json::to_string_pretty(&json!({
                "theme": "light",
                "close_action": "minimize",
                "idle_timeout_mins": 15,
                "model_dirs": [r"D:\Models A"],
            }))
            .unwrap(),
        )
        .unwrap();

        // 1. core_config_set equivalent: change only config.kv, reload all.
        let mut cfg = load_config(&home).unwrap();
        set_value(&mut cfg, "kv", "int8").unwrap();
        save_config(&home, &cfg).unwrap();
        assert_eq!(load_config(&home).unwrap().kv, "int8");
        assert_eq!(load_config(&home).unwrap().port, 11434);
        let s = settings::load_settings_from(&settings_path);
        assert_eq!(
            s.proxy_port, 11500,
            "config edit clobbered settings proxy_port"
        );
        assert_eq!(
            s.defaults_for("qwen4-35b-a3b", 8).kv,
            "q4_0",
            "config edit clobbered model_defaults"
        );
        assert_eq!(
            s.defaults_for("qwen4-35b-a3b", 8).extra_args,
            vec!["--live".to_string()]
        );
        let ui: Value =
            serde_json::from_str(&std::fs::read_to_string(home.ui_state_file()).unwrap()).unwrap();
        assert_eq!(
            ui["theme"],
            json!("light"),
            "config edit clobbered ui_state"
        );

        // 2. save_settings equivalent: change only theme, reload all.
        let mut s = settings::load_settings_from(&settings_path);
        s.theme = settings::ThemeMode::Dark;
        settings::save_settings_to(&settings_path, &s).unwrap();
        let reloaded = settings::load_settings_from(&settings_path);
        assert_eq!(reloaded.theme, settings::ThemeMode::Dark);
        assert_eq!(reloaded.proxy_port, 11500);
        assert_eq!(
            reloaded.defaults_for("qwen4-35b-a3b", 8).spec,
            16,
            "settings edit clobbered model_defaults"
        );
        assert_eq!(
            load_config(&home).unwrap().kv,
            "int8",
            "settings edit clobbered config.json"
        );
        assert_eq!(load_config(&home).unwrap().port, 11434);
        let ui: Value =
            serde_json::from_str(&std::fs::read_to_string(home.ui_state_file()).unwrap()).unwrap();
        assert_eq!(
            ui["theme"],
            json!("light"),
            "settings edit clobbered ui_state"
        );

        // 3. ui_state model_dirs update: other keys + other files survive.
        update_ui_state_model_dirs(&home, &[r"D:\Models A".into(), r"E:\Models B".into()]).unwrap();
        let ui: Value =
            serde_json::from_str(&std::fs::read_to_string(home.ui_state_file()).unwrap()).unwrap();
        assert_eq!(ui["theme"], json!("light"));
        assert_eq!(ui["close_action"], json!("minimize"));
        assert_eq!(ui["idle_timeout_mins"], json!(15));
        assert_eq!(ui["model_dirs"], json!([r"D:\Models A", r"E:\Models B"]));
        assert_eq!(
            settings::load_settings_from(&settings_path).proxy_port,
            11500
        );
        assert_eq!(load_config(&home).unwrap().kv, "int8");
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
