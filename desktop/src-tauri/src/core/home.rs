//! Isolated Tempest home directory resolver (`--home`, `TEMPEST_HOME`, or `%LOCALAPPDATA%\Tempest`).

use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct TempestHome {
    root: PathBuf,
}

impl Default for TempestHome {
    /// Resolves `TEMPEST_HOME` (when set) or the default `%LOCALAPPDATA%\Tempest`.
    fn default() -> Self {
        Self::from_override(None)
    }
}

impl TempestHome {
    /// Alias for [`Self::default`]: `TEMPEST_HOME` when set, else the default home.
    pub fn from_env_or_default() -> Self {
        Self::default()
    }

    pub fn from_override(explicit: Option<&Path>) -> Self {
        if let Some(p) = explicit {
            return Self {
                root: p.to_path_buf(),
            };
        }
        if let Ok(env) = std::env::var("TEMPEST_HOME") {
            let trimmed = env.trim();
            if !trimmed.is_empty() {
                return Self {
                    root: PathBuf::from(trimmed),
                };
            }
        }
        Self {
            root: default_home_dir(),
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn config_file(&self) -> PathBuf {
        self.root.join("config.json")
    }

    pub fn models_dir(&self) -> PathBuf {
        self.root.join("models")
    }

    pub fn models_registry_file(&self) -> PathBuf {
        self.root.join("models.json")
    }

    pub fn runtime_dir(&self) -> PathBuf {
        self.root.join("runtime")
    }

    pub fn runtime_manifest_file(&self) -> PathBuf {
        self.runtime_dir().join("manifest.json")
    }

    pub fn tools_dir(&self) -> PathBuf {
        self.root.join("tools")
    }

    pub fn node_dir(&self) -> PathBuf {
        self.tools_dir().join("node")
    }

    pub fn paseo_dir(&self) -> PathBuf {
        self.tools_dir().join("paseo")
    }

    pub fn python_dir(&self) -> PathBuf {
        self.tools_dir().join("python")
    }

    pub fn python_manifest_file(&self) -> PathBuf {
        self.python_dir().join("python-manifest.json")
    }

    pub fn python_requirements_marker(&self) -> PathBuf {
        self.python_dir().join("requirements.ok")
    }

    pub fn ui_state_file(&self) -> PathBuf {
        self.root.join("ui_state.json")
    }

    pub fn state_dir(&self) -> PathBuf {
        self.root.join("state")
    }

    pub fn daemon_state_file(&self) -> PathBuf {
        self.state_dir().join("daemon.json")
    }

    pub fn daemon_serve_config_file(&self) -> PathBuf {
        self.state_dir().join("tempest-serve.json")
    }

    pub fn logs_dir(&self) -> PathBuf {
        self.root.join("logs")
    }

    pub fn cache_dir(&self) -> PathBuf {
        self.root.join("cache")
    }

    pub fn catalog_cache_file(&self) -> PathBuf {
        self.cache_dir().join("catalog.json")
    }

    pub fn ensure_layout(&self) -> Result<(), String> {
        for dir in [
            self.root.as_path(),
            self.models_dir().as_path(),
            self.runtime_dir().as_path(),
            self.tools_dir().as_path(),
            self.state_dir().as_path(),
            self.logs_dir().as_path(),
            self.cache_dir().as_path(),
        ] {
            std::fs::create_dir_all(dir)
                .map_err(|e| format!("Failed to create directory {}: {e}", dir.display()))?;
        }
        Ok(())
    }
}

pub fn default_home_dir() -> PathBuf {
    #[cfg(windows)]
    {
        if let Some(local) = dirs::data_local_dir() {
            return local.join("Tempest");
        }
    }
    dirs::data_local_dir()
        .or_else(dirs::config_dir)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("Tempest")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_home_matches_from_override_none() {
        let d = TempestHome::default();
        let n = TempestHome::from_override(None);
        assert_eq!(d.root(), n.root());
        assert_eq!(d.config_file(), default_home_dir().join("config.json"));
    }

    #[test]
    fn explicit_home_overrides_layout_paths() {
        let root = PathBuf::from("tempest_sandbox_test");
        let h = TempestHome::from_override(Some(&root));
        assert_eq!(h.root(), root.as_path());
        assert_eq!(h.config_file(), root.join("config.json"));
        assert_eq!(h.runtime_dir(), root.join("runtime"));
        assert_eq!(h.node_dir(), root.join("tools").join("node"));
        assert_eq!(h.paseo_dir(), root.join("tools").join("paseo"));
        assert_eq!(
            h.daemon_state_file(),
            root.join("state").join("daemon.json")
        );
        assert_eq!(h.python_dir(), root.join("tools").join("python"));
        assert_eq!(
            h.python_manifest_file(),
            root.join("tools")
                .join("python")
                .join("python-manifest.json")
        );
        assert_eq!(h.ui_state_file(), root.join("ui_state.json"));
    }
}
