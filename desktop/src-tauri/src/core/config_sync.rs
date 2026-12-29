//! Atomic JSON config sync for OpenCode and pi ONLY (no Claude Code).
//! Writes a `.bak` backup before replacing via temp file + rename.

use serde_json::Value;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct SyncReport {
    pub target: String,
    pub path: String,
    pub summary: String,
    pub ok: bool,
}

pub fn opencode_config_path() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".config")
        .join("opencode")
        .join("opencode.json")
}

pub fn pi_models_path() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".pi")
        .join("agent")
        .join("models.json")
}

fn atomic_write_with_backup(path: &Path, content: &str) -> std::io::Result<()> {
    if path.exists() {
        let bak = path.with_extension("json.tempest-bak");
        let _ = std::fs::copy(path, bak);
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, content.as_bytes())?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

pub fn patch_opencode_json(
    raw: &str,
    model_id: &str,
    context_len: u64,
    base_url: &str,
) -> Result<(String, String), String> {
    let mut doc: Value = serde_json::from_str(raw).map_err(|e| format!("Invalid JSON: {e}"))?;
    let mut touched = Vec::new();

    for root_key in ["providers", "provider"] {
        if let Some(providers) = doc.get_mut(root_key).and_then(|v| v.as_object_mut()) {
            if let Some(local) = providers.get_mut("local").and_then(|v| v.as_object_mut()) {
                if let Some(settings) = local.get_mut("settings").and_then(|v| v.as_object_mut()) {
                    settings.insert("baseURL".into(), Value::String(base_url.into()));
                    touched.push(format!("{root_key}.local.settings.baseURL={base_url}"));
                }
                if let Some(models) = local.get_mut("models").and_then(|v| v.as_object_mut()) {
                    if let Some(m) = models.get_mut(model_id).and_then(|v| v.as_object_mut()) {
                        let limit = m
                            .entry("limit")
                            .or_insert_with(|| Value::Object(serde_json::Map::new()));
                        if let Some(lo) = limit.as_object_mut() {
                            lo.insert("context".into(), Value::Number(context_len.into()));
                            touched.push(format!(
                                "{root_key}.local.models.{model_id}.limit.context={context_len}"
                            ));
                        }
                    }
                }
            }
        }
    }

    if touched.is_empty() {
        return Err(format!("No local provider entry found for '{model_id}'"));
    }
    let out = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?;
    Ok((out, touched.join(", ")))
}

pub fn patch_pi_models_json(
    raw: &str,
    model_id: &str,
    context_len: u64,
    base_url: &str,
) -> Result<(String, String), String> {
    let mut doc: Value = serde_json::from_str(raw).map_err(|e| format!("Invalid JSON: {e}"))?;
    let mut touched = Vec::new();

    if let Some(providers) = doc.get_mut("providers").and_then(|v| v.as_object_mut()) {
        for (pname, pval) in providers.iter_mut() {
            let is_local_url = pval
                .get("baseUrl")
                .and_then(|v| v.as_str())
                .map(|s| {
                    s.contains("127.0.0.1:11434")
                        || s.contains("localhost:11434")
                        || s.contains("127.0.0.1:11435")
                        || s.contains("localhost:11435")
                })
                .unwrap_or(false);
            if !is_local_url && pname != "local" && pname != "tempest" {
                continue;
            }
            if let Some(obj) = pval.as_object_mut() {
                obj.insert("baseUrl".into(), Value::String(base_url.into()));
            }
            if let Some(models) = pval.get_mut("models").and_then(|v| v.as_array_mut()) {
                for m in models.iter_mut() {
                    if m.get("id").and_then(|v| v.as_str()) == Some(model_id) {
                        if let Some(mo) = m.as_object_mut() {
                            mo.insert("contextWindow".into(), Value::Number(context_len.into()));
                            touched.push(format!(
                                "providers.{pname}.{model_id}.contextWindow={context_len}"
                            ));
                        }
                    }
                }
            }
        }
    }

    if touched.is_empty() {
        return Err(format!("No local pi model entry found for '{model_id}'"));
    }
    let out = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?;
    Ok((out, touched.join(", ")))
}

pub fn sync_opencode(model_id: &str, context_len: u64, base_url: &str) -> SyncReport {
    let path = opencode_config_path();
    let raw = match std::fs::read_to_string(&path) {
        Ok(r) => r,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return SyncReport {
                target: "OpenCode".into(),
                path: path.to_string_lossy().into(),
                summary: "Not installed (skipped)".into(),
                ok: true,
            }
        }
        Err(e) => {
            return SyncReport {
                target: "OpenCode".into(),
                path: path.to_string_lossy().into(),
                summary: format!("Read error: {e}"),
                ok: false,
            }
        }
    };
    match patch_opencode_json(&raw, model_id, context_len, base_url) {
        Ok((updated, msg)) => match atomic_write_with_backup(&path, &updated) {
            Ok(()) => SyncReport {
                target: "OpenCode".into(),
                path: path.to_string_lossy().into(),
                summary: msg,
                ok: true,
            },
            Err(e) => SyncReport {
                target: "OpenCode".into(),
                path: path.to_string_lossy().into(),
                summary: format!("Write error: {e}"),
                ok: false,
            },
        },
        Err(e) => SyncReport {
            target: "OpenCode".into(),
            path: path.to_string_lossy().into(),
            summary: e,
            ok: false,
        },
    }
}

pub fn sync_pi(model_id: &str, context_len: u64, base_url: &str) -> SyncReport {
    let path = pi_models_path();
    let raw = match std::fs::read_to_string(&path) {
        Ok(r) => r,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return SyncReport {
                target: "pi".into(),
                path: path.to_string_lossy().into(),
                summary: "Not installed (skipped)".into(),
                ok: true,
            }
        }
        Err(e) => {
            return SyncReport {
                target: "pi".into(),
                path: path.to_string_lossy().into(),
                summary: format!("Read error: {e}"),
                ok: false,
            }
        }
    };
    match patch_pi_models_json(&raw, model_id, context_len, base_url) {
        Ok((updated, msg)) => match atomic_write_with_backup(&path, &updated) {
            Ok(()) => SyncReport {
                target: "pi".into(),
                path: path.to_string_lossy().into(),
                summary: msg,
                ok: true,
            },
            Err(e) => SyncReport {
                target: "pi".into(),
                path: path.to_string_lossy().into(),
                summary: format!("Write error: {e}"),
                ok: false,
            },
        },
        Err(e) => SyncReport {
            target: "pi".into(),
            path: path.to_string_lossy().into(),
            summary: e,
            ok: false,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patches_opencode_context_only() {
        let sample = r#"{
            "providers": {
                "local": {
                    "settings": { "apiKey": "local", "baseURL": "http://old:8081/v1" },
                    "models": {
                        "qwen4-35b-a3b": { "limit": { "context": 65536, "output": 8192 } }
                    }
                },
                "other": { "keep": true }
            }
        }"#;
        let (out, _msg) =
            patch_opencode_json(sample, "qwen4-35b-a3b", 262144, "http://127.0.0.1:11434/v1")
                .unwrap();
        let v: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(
            v["providers"]["local"]["models"]["qwen4-35b-a3b"]["limit"]["context"],
            262144
        );
        assert_eq!(
            v["providers"]["local"]["models"]["qwen4-35b-a3b"]["limit"]["output"],
            8192
        );
        assert_eq!(
            v["providers"]["local"]["settings"]["baseURL"],
            "http://127.0.0.1:11434/v1"
        );
        assert_eq!(v["providers"]["other"]["keep"], true);
    }

    #[test]
    fn patches_pi_context_window() {
        let sample = r#"{
            "providers": {
                "custom-local": {
                    "baseUrl": "http://127.0.0.1:11434/v1",
                    "models": [
                        { "id": "qwen4-35b-a3b", "contextWindow": 131072, "maxTokens": 16384 },
                        { "id": "muse-glimmer-1.5-30b", "contextWindow": 131072, "maxTokens": 16384 }
                    ]
                }
            }
        }"#;
        let (out, _msg) = patch_pi_models_json(
            sample,
            "muse-glimmer-1.5-30b",
            262144,
            "http://127.0.0.1:11434/v1",
        )
        .unwrap();
        let v: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(
            v["providers"]["custom-local"]["models"][1]["contextWindow"],
            262144
        );
        assert_eq!(
            v["providers"]["custom-local"]["models"][0]["contextWindow"],
            131072
        );
    }
}
