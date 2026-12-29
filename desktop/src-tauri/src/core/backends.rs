//! Data-driven backend engine manifest. Default ships Tempest (our fork),
//! while letting users plug in Basalt, Caldera, Krater, Valinor, Strata, or llama.cpp.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BackendSpec {
    pub id: String,
    pub name: String,
    pub executable: String,
    pub default_port: u16,
    pub style: String, // "basalt" | "strata" | "llamacpp"
    pub notes: String,
}

impl fmt::Display for BackendSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.name)
    }
}

pub fn default_backends() -> Vec<BackendSpec> {
    vec![
        BackendSpec {
            id: "tempest".into(),
            name: "Tempest (default fork)".into(),
            executable: r"C:\Users\joash\Documents\llm\caldera-tempest\bin\tempest.exe".into(),
            default_port: 11435,
            style: "basalt".into(),
            notes: "Windows-first RX 9070 XT gfx1201 Basalt port with DXGI VRAM budget clamp, fused multi-token router, and cyan Tempest console UI.".into(),
        },
        BackendSpec {
            id: "basalt".into(),
            name: "Basalt (upstream)".into(),
            executable: "basalt.exe".into(),
            default_port: 11435,
            style: "basalt".into(),
            notes: "Drop-in upstream Basalt executable.".into(),
        },
        BackendSpec {
            id: "caldera".into(),
            name: "Caldera (upstream)".into(),
            executable: "caldera.exe".into(),
            default_port: 11435,
            style: "basalt".into(),
            notes: "Upstream Caldera HIP build.".into(),
        },
        BackendSpec {
            id: "krater".into(),
            name: "Krater".into(),
            executable: "krater.exe".into(),
            default_port: 11435,
            style: "basalt".into(),
            notes: "AMD-tuned Caldera fork.".into(),
        },
        BackendSpec {
            id: "valinor".into(),
            name: "Valinor (llama.cpp RDNA4)".into(),
            executable: "valinor-server.exe".into(),
            default_port: 11435,
            style: "llamacpp".into(),
            notes: "MIT-licensed RDNA4 llama.cpp fork.".into(),
        },
        BackendSpec {
            id: "strata".into(),
            name: "Strata".into(),
            executable: r"C:\Users\joash\Documents\llm\strata-v0238\build-hip-win\strata.exe".into(),
            default_port: 11436,
            style: "strata".into(),
            notes: "Optional Strata backend for GGUF IQ quants.".into(),
        },
        BackendSpec {
            id: "llamacpp".into(),
            name: "llama.cpp".into(),
            executable: "llama-server.exe".into(),
            default_port: 11435,
            style: "llamacpp".into(),
            notes: "Standard GGUF llama-server backend.".into(),
        },
    ]
}

pub fn backends_file() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("tempest")
        .join("backends.json")
}

pub fn load_or_init_backends() -> Vec<BackendSpec> {
    let path = backends_file();
    if let Ok(raw) = std::fs::read_to_string(&path) {
        if let Ok(list) = serde_json::from_str::<Vec<BackendSpec>>(&raw) {
            if !list.is_empty() {
                return list;
            }
        }
    }
    let defaults = default_backends();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(&defaults) {
        let _ = std::fs::write(&path, json);
    }
    defaults
}
