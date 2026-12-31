//! Data-driven `config.json` with schema export, validation, and dot-path get/set.

use crate::core::home::TempestHome;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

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
            let v: u32 = raw
                .trim()
                .parse()
                .map_err(|_| format!("invalid spec '{raw}' (expected integer 0..={MAX_SPEC_TOKENS})"))?;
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
}
