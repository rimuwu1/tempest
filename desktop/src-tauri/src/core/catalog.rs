//! Data-driven model catalog (`catalog/models.json`), deterministic hardware fit engine,
//! local model registry (`<home>\models.json`), and resumable HTTP Range + SHA256 downloader.

use crate::core::home::TempestHome;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::Duration;
use tokio::io::AsyncWriteExt;

pub const BUNDLED_CATALOG_JSON: &str = include_str!("../../../../catalog/models.json");

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CatalogDefaultArgs {
    #[serde(default = "default_ctx")]
    pub context: u64,
    #[serde(default = "default_kv")]
    pub kv: String,
    #[serde(default = "default_spec")]
    pub spec: u32,
    #[serde(default = "default_vision")]
    pub vision: String,
    #[serde(default)]
    pub media_cache: bool,
    #[serde(default = "default_true")]
    pub fit_max_tokens: bool,
}

fn default_ctx() -> u64 {
    262_144
}
fn default_kv() -> String {
    "nvfp4".into()
}
fn default_spec() -> u32 {
    8
}
fn default_vision() -> String {
    "dynamic".into()
}
fn default_true() -> bool {
    true
}

impl Default for CatalogDefaultArgs {
    fn default() -> Self {
        Self {
            context: default_ctx(),
            kv: default_kv(),
            spec: default_spec(),
            vision: default_vision(),
            media_cache: false,
            fit_max_tokens: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CatalogModelEntry {
    pub id: String,
    pub name: String,
    pub family: String,
    pub variant: String,
    pub quant: String,
    #[serde(default = "default_format")]
    pub format: String,
    pub size_gib: f64,
    pub min_vram_gib: u32,
    pub min_ram_gib: u32,
    pub recommended_vram_gib: u32,
    pub recommended_ram_gib: u32,
    #[serde(default)]
    pub default_args: CatalogDefaultArgs,
    pub hf_repo: String,
    pub filename: String,
    #[serde(default)]
    pub sha256: String,
    pub tier: String, // "verified" | "compatible"
    #[serde(default)]
    pub notes: String,
}

fn default_format() -> String {
    "basalt".into()
}

impl CatalogModelEntry {
    pub fn resolve_url(&self, override_url: Option<&str>) -> String {
        if let Some(u) = override_url.map(str::trim).filter(|s| !s.is_empty()) {
            return u.to_string();
        }
        format!(
            "https://huggingface.co/{}/resolve/main/{}",
            self.hf_repo, self.filename
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CatalogFile {
    #[serde(default = "default_cat_version")]
    pub version: u32,
    #[serde(default)]
    pub updated_at: String,
    pub models: Vec<CatalogModelEntry>,
}

fn default_cat_version() -> u32 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RegisteredModel {
    pub id: String,
    pub name: String,
    pub path: String,
    pub size_gib: f64,
    pub sha256: Option<String>,
    pub source: String, // "registered" | "downloaded"
    pub catalog_id: Option<String>,
    pub family: Option<String>,
    pub default_spec: u32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FitStatus {
    Recommended,
    FitsTight,
    TooLarge,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelFit {
    pub id: String,
    pub name: String,
    pub family: String,
    pub quant: String,
    pub tier: String,
    pub size_gib: f64,
    pub fit: FitStatus,
    pub resident_budget_gib: u32,
    pub recommended_kv: String,
    pub recommended_context: u64,
    pub recommended_spec: u32,
    pub installed: bool,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DownloadOutcome {
    pub dest: String,
    pub bytes_total: u64,
    pub resumed_from: u64,
    pub sha256: String,
    pub sha256_verified: bool,
}

fn download_client() -> Result<&'static reqwest::Client, String> {
    static CLIENT: OnceLock<Result<reqwest::Client, String>> = OnceLock::new();
    match CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .pool_max_idle_per_host(2)
            .build()
            .map_err(|e| format!("Failed to build HTTP client: {e}"))
    }) {
        Ok(c) => Ok(c),
        Err(e) => Err(e.clone()),
    }
}

pub fn load_bundled_catalog() -> Result<CatalogFile, String> {
    serde_json::from_str(BUNDLED_CATALOG_JSON)
        .map_err(|e| format!("Failed to parse bundled catalog/models.json: {e}"))
}

pub fn load_catalog(home: &TempestHome) -> Result<CatalogFile, String> {
    let cache = home.catalog_cache_file();
    if cache.is_file() {
        if let Ok(raw) = std::fs::read_to_string(&cache) {
            if let Ok(cat) = serde_json::from_str::<CatalogFile>(&raw) {
                if !cat.models.is_empty() {
                    return Ok(cat);
                }
            }
        }
    }
    load_bundled_catalog()
}

pub async fn refresh_catalog(home: &TempestHome, url: &str) -> Result<CatalogFile, String> {
    let client = download_client()?;
    let resp = client
        .get(url)
        .timeout(Duration::from_secs(20))
        .send()
        .await
        .map_err(|e| format!("Catalog refresh request failed ({url}): {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("Catalog refresh HTTP {} from {url}", resp.status()));
    }
    let body = resp
        .text()
        .await
        .map_err(|e| format!("Catalog refresh read failed: {e}"))?;
    let cat: CatalogFile =
        serde_json::from_str(&body).map_err(|e| format!("Remote catalog JSON invalid: {e}"))?;
    if cat.models.is_empty() {
        return Err("Remote catalog contains zero models".into());
    }
    home.ensure_layout()?;
    let path = home.catalog_cache_file();
    std::fs::write(&path, &body)
        .map_err(|e| format!("Failed to cache catalog {}: {e}", path.display()))?;
    Ok(cat)
}

pub fn load_registry(home: &TempestHome) -> Result<Vec<RegisteredModel>, String> {
    let path = home.models_registry_file();
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let raw = std::fs::read_to_string(&path)
        .map_err(|e| format!("Failed to read model registry {}: {e}", path.display()))?;
    let list: Vec<RegisteredModel> = serde_json::from_str(&raw)
        .map_err(|e| format!("Failed to parse model registry {}: {e}", path.display()))?;
    Ok(list)
}

pub fn save_registry(home: &TempestHome, list: &[RegisteredModel]) -> Result<(), String> {
    home.ensure_layout()?;
    let path = home.models_registry_file();
    let tmp = path.with_extension("json.tmp");
    let text = serde_json::to_string_pretty(list)
        .map_err(|e| format!("Failed to serialize model registry: {e}"))?;
    std::fs::write(&tmp, text)
        .map_err(|e| format!("Failed to write temp registry {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, &path)
        .map_err(|e| format!("Failed to commit registry {}: {e}", path.display()))?;
    Ok(())
}

pub fn register_local_model(
    home: &TempestHome,
    local_path: &Path,
    id: &str,
    catalog_id: Option<&str>,
    source: &str,
    sha256: Option<String>,
) -> Result<RegisteredModel, String> {
    let id = id.trim();
    if id.is_empty() {
        return Err("model id cannot be empty".into());
    }
    if !local_path.is_file() {
        return Err(format!("Model file not found: {}", local_path.display()));
    }
    let abs = std::fs::canonicalize(local_path).unwrap_or_else(|_| local_path.to_path_buf());
    let len = std::fs::metadata(&abs)
        .map_err(|e| format!("Failed to stat {}: {e}", abs.display()))?
        .len();
    let cat = load_catalog(home).ok();
    let matched = cat.as_ref().and_then(|c| {
        c.models
            .iter()
            .find(|m| catalog_id == Some(m.id.as_str()) || m.id == id)
    });
    let file_name = abs
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(id)
        .to_string();
    let lower = file_name.to_ascii_lowercase();
    let inferred_family = matched.map(|m| m.family.clone()).or_else(|| {
        if lower.contains("qwen4") {
            Some("qwen4exp".into())
        } else if lower.contains("glimmer") {
            Some("museglimmer".into())
        } else {
            None
        }
    });
    let default_spec = matched
        .map(|m| m.default_args.spec)
        .unwrap_or(if lower.contains("glimmer") { 16 } else { 8 });
    let entry = RegisteredModel {
        id: id.to_string(),
        name: matched.map(|m| m.name.clone()).unwrap_or_else(|| {
            Path::new(&file_name)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(&file_name)
                .to_string()
        }),
        path: normalize_win_path(&abs),
        size_gib: len as f64 / (1024.0 * 1024.0 * 1024.0),
        sha256,
        source: source.to_string(),
        catalog_id: matched
            .map(|m| m.id.clone())
            .or_else(|| catalog_id.map(str::to_string)),
        family: inferred_family,
        default_spec,
    };

    let mut list = load_registry(home)?;
    list.retain(|m| m.id != entry.id);
    list.push(entry.clone());
    list.sort_by(|a, b| a.id.cmp(&b.id));
    save_registry(home, &list)?;
    Ok(entry)
}

fn normalize_win_path(p: &Path) -> String {
    let s = p.to_string_lossy().to_string();
    if let Some(stripped) = s.strip_prefix(r"\\?\") {
        stripped.to_string()
    } else {
        s
    }
}

pub fn remove_model(home: &TempestHome, id: &str) -> Result<bool, String> {
    let mut list = load_registry(home)?;
    let before = list.len();
    let models_dir = home.models_dir();
    let removed: Vec<RegisteredModel> = list.iter().filter(|m| m.id == id).cloned().collect();
    list.retain(|m| m.id != id);
    if list.len() == before {
        return Ok(false);
    }
    for m in removed {
        if m.source == "downloaded" {
            let p = PathBuf::from(&m.path);
            if p.starts_with(&models_dir) && p.is_file() {
                let _ = std::fs::remove_file(&p);
            }
        }
    }
    save_registry(home, &list)?;
    Ok(true)
}

/// Pure, deterministic hardware fit calculator for a catalog entry.
/// `arch_family`: "rdna4" | "rdna3" | "unsupported"
pub fn compute_safe_resident_budget_gib(vram_gib: u32, ram_gib: u32, model_size_gib: f64) -> u32 {
    if ram_gib < 16 {
        return 0;
    }
    // Leave generous OS/browser headroom (~10-12 GiB on 32 GB, ~8 GiB on 16 GB, ~16 GiB on 64 GB+).
    let max_host_budget = if ram_gib >= 60 {
        ram_gib.saturating_sub(16).min(32)
    } else if ram_gib >= 28 {
        if vram_gib >= 20 {
            14
        } else {
            12
        }
    } else if ram_gib >= 20 {
        8
    } else {
        6
    };
    let needed = (model_size_gib - (vram_gib.saturating_sub(3) as f64))
        .ceil()
        .max(0.0) as u32;
    if needed == 0 {
        // Pure-VRAM pack still gets a small safety budget only if RAM is roomy.
        max_host_budget.min(4)
    } else {
        needed.min(max_host_budget)
    }
}

pub fn evaluate_fit(
    entry: &CatalogModelEntry,
    arch_family: &str,
    vram_gib: u32,
    ram_gib: u32,
    installed: bool,
) -> ModelFit {
    let budget = compute_safe_resident_budget_gib(vram_gib, ram_gib, entry.size_gib);
    if arch_family == "unsupported" {
        return ModelFit {
            id: entry.id.clone(),
            name: entry.name.clone(),
            family: entry.family.clone(),
            quant: entry.quant.clone(),
            tier: entry.tier.clone(),
            size_gib: entry.size_gib,
            fit: FitStatus::TooLarge,
            resident_budget_gib: 0,
            recommended_kv: entry.default_args.kv.clone(),
            recommended_context: entry.default_args.context,
            recommended_spec: entry.default_args.spec,
            installed,
            reason: "Unsupported GPU architecture (Tempest supports AMD RDNA 3 gfx110x and RDNA 4 gfx120x).".into(),
        };
    }

    let (fit, rec_kv, rec_ctx, rec_spec, reason) = if vram_gib >= entry.recommended_vram_gib
        && ram_gib >= entry.recommended_ram_gib
    {
        let kv = if arch_family == "rdna3" && entry.default_args.kv == "nvfp4" && vram_gib >= 20 {
            "int8".to_string()
        } else if arch_family == "rdna3" && entry.default_args.kv == "nvfp4" {
            "q4_0".to_string()
        } else {
            entry.default_args.kv.clone()
        };
        (
            FitStatus::Recommended,
            kv,
            entry.default_args.context,
            entry.default_args.spec,
            format!(
                "Meets recommended {}/{} GiB ({arch_family})",
                entry.recommended_vram_gib, entry.recommended_ram_gib
            ),
        )
    } else if vram_gib >= entry.min_vram_gib && ram_gib >= entry.min_ram_gib {
        let kv = "q4_0".to_string();
        let ctx = if vram_gib <= 8 {
            entry.default_args.context.min(65_536)
        } else {
            entry.default_args.context.min(131_072)
        };
        let spec = if vram_gib <= 8 {
            entry.default_args.spec.min(4)
        } else {
            entry.default_args.spec.min(8)
        };
        (
            FitStatus::FitsTight,
            kv,
            ctx,
            spec,
            format!(
                "Fits tight at {vram_gib}/{ram_gib} GiB (min {}/{} GiB; reduced ctx/KV recommended)",
                entry.min_vram_gib, entry.min_ram_gib
            ),
        )
    } else {
        (
            FitStatus::TooLarge,
            "q4_0".to_string(),
            65_536,
            4,
            format!(
                "Needs at least {} GiB VRAM / {} GiB RAM (detected {vram_gib}/{ram_gib} GiB)",
                entry.min_vram_gib, entry.min_ram_gib
            ),
        )
    };

    ModelFit {
        id: entry.id.clone(),
        name: entry.name.clone(),
        family: entry.family.clone(),
        quant: entry.quant.clone(),
        tier: entry.tier.clone(),
        size_gib: entry.size_gib,
        fit,
        resident_budget_gib: budget,
        recommended_kv: rec_kv,
        recommended_context: rec_ctx,
        recommended_spec: rec_spec,
        installed,
        reason,
    }
}

/// `model_dirs` from `<TEMPEST_HOME>\\ui_state.json` (empty when absent/corrupt).
pub fn model_dirs_from_ui_state(home: &TempestHome) -> Vec<PathBuf> {
    let Ok(raw) = std::fs::read_to_string(home.ui_state_file()) else {
        return Vec::new();
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return Vec::new();
    };
    val.get("model_dirs")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
                .collect()
        })
        .unwrap_or_default()
}

/// `model_dirs` from legacy `%APPDATA%\\tempest\\settings.json` (empty when absent/corrupt).
pub fn model_dirs_from_settings_file() -> Vec<PathBuf> {
    let Ok(raw) = std::fs::read_to_string(crate::core::settings::legacy_settings_file()) else {
        return Vec::new();
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return Vec::new();
    };
    val.get("model_dirs")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
                .collect()
        })
        .unwrap_or_default()
}

/// All directories that may hold installed packs: `<home>\\models`, then
/// `ui_state.json` `model_dirs`, then legacy `settings.json` `model_dirs`.
/// Deduplicated case-insensitively, preserving first-seen order.
pub fn configured_model_dirs(home: &TempestHome) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    for dir in std::iter::once(home.models_dir())
        .chain(model_dirs_from_ui_state(home))
        .chain(model_dirs_from_settings_file())
    {
        let key = dir.to_string_lossy().to_ascii_lowercase();
        if !seen.contains(&key) {
            seen.push(key);
            out.push(dir);
        }
    }
    out
}

/// Lowercased file names of `.basalt`/`.caldera` packs directly inside `dirs`.
pub fn collect_model_filenames(dirs: &[PathBuf]) -> std::collections::HashSet<String> {
    let mut names = std::collections::HashSet::new();
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            let ext = p
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if ext == "basalt" || ext == "caldera" {
                if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                    names.insert(name.to_ascii_lowercase());
                }
            }
        }
    }
    names
}

/// Installed when registered (by id/catalog_id) or when a file matching the
/// entry's `filename` exists in any scanned directory (home `models/` or any
/// configured `model_dirs`).
pub fn is_catalog_entry_installed(
    entry: &CatalogModelEntry,
    registry: &[RegisteredModel],
    present_filenames: &std::collections::HashSet<String>,
) -> bool {
    registry
        .iter()
        .any(|r| r.id == entry.id || r.catalog_id.as_deref() == Some(entry.id.as_str()))
        || present_filenames.contains(&entry.filename.to_ascii_lowercase())
}

pub fn recommend_models_with_dirs(
    home: &TempestHome,
    arch_family: &str,
    vram_gib: u32,
    ram_gib: u32,
    model_dirs: &[PathBuf],
) -> Result<Vec<ModelFit>, String> {
    let cat = load_catalog(home)?;
    let reg = load_registry(home).unwrap_or_default();
    let mut dirs: Vec<PathBuf> = vec![home.models_dir()];
    dirs.extend(model_dirs.iter().cloned());
    let present = collect_model_filenames(&dirs);
    let mut fits: Vec<ModelFit> = cat
        .models
        .iter()
        .map(|entry| {
            let inst = is_catalog_entry_installed(entry, &reg, &present);
            evaluate_fit(entry, arch_family, vram_gib, ram_gib, inst)
        })
        .collect();
    fits.sort_by_key(|m| {
        let fit_rank = match m.fit {
            FitStatus::Recommended => 0,
            FitStatus::FitsTight => 1,
            FitStatus::TooLarge => 2,
        };
        let tier_rank = if m.tier == "verified" { 0 } else { 1 };
        (fit_rank, tier_rank, m.id.clone())
    });
    Ok(fits)
}

pub fn recommend_models(
    home: &TempestHome,
    arch_family: &str,
    vram_gib: u32,
    ram_gib: u32,
) -> Result<Vec<ModelFit>, String> {
    let dirs = configured_model_dirs(home);
    recommend_models_with_dirs(home, arch_family, vram_gib, ram_gib, &dirs)
}

pub fn sha256_file_hex(path: &Path) -> Result<String, String> {
    let mut f = std::fs::File::open(path)
        .map_err(|e| format!("Failed to open {} for SHA256: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("Failed reading {} for SHA256: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(bytes_to_hex(&hasher.finalize()))
}

pub fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub fn part_path_for(dest: &Path) -> PathBuf {
    let mut name = dest.file_name().unwrap_or_default().to_os_string();
    name.push(".part");
    dest.with_file_name(name)
}

fn parse_content_range_header(raw: &str) -> Option<(Option<u64>, u64)> {
    let range = raw.trim().strip_prefix("bytes ")?;
    let (span, total) = range.split_once('/')?;
    if total.trim() == "*" {
        return None;
    }
    let total: u64 = total.trim().parse().ok()?;
    // `bytes */total` (416) has no start; `bytes start-end/total` does.
    let start = if span.trim() == "*" {
        None
    } else {
        let (start, _end) = span.split_once('-')?;
        Some(start.trim().parse().ok()?)
    };
    Some((start, total))
}

fn parse_content_range_total(resp: &reqwest::Response) -> Option<u64> {
    let raw = resp
        .headers()
        .get(reqwest::header::CONTENT_RANGE)?
        .to_str()
        .ok()?;
    parse_content_range_header(raw).map(|(_, total)| total)
}

fn parse_content_range_start(resp: &reqwest::Response) -> Option<u64> {
    let raw = resp
        .headers()
        .get(reqwest::header::CONTENT_RANGE)?
        .to_str()
        .ok()?;
    parse_content_range_header(raw).and_then(|(start, _)| start)
}

/// Resumable HTTP Range downloader writing to `<dest>.part`, moving atomically to `<dest>`
/// only after full transfer and SHA256 verification (when `expected_sha256` is non-empty).
pub async fn download_with_resume(
    url: &str,
    dest: &Path,
    expected_sha256: Option<&str>,
) -> Result<DownloadOutcome, String> {
    static NEVER_CANCEL: AtomicBool = AtomicBool::new(false);
    download_with_resume_with_progress(url, dest, expected_sha256, &NEVER_CANCEL, |_, _| {}).await
}

/// Cancellable, progress-reporting variant of [`download_with_resume`].
/// `on_progress(downloaded_bytes, total_bytes)` fires after each chunk; `total`
/// is `None` when the server does not advertise a length. Cancellation keeps
/// the `<dest>.part` file so a later download can resume from it.
pub async fn download_with_resume_with_progress(
    url: &str,
    dest: &Path,
    expected_sha256: Option<&str>,
    cancel: &AtomicBool,
    on_progress: impl Fn(u64, Option<u64>),
) -> Result<DownloadOutcome, String> {
    if cancel.load(Ordering::SeqCst) {
        return Err(format!("Download cancelled: {url}"));
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
    }
    let part = part_path_for(dest);
    let mut existing = if part.is_file() {
        std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0)
    } else {
        0
    };

    let client = download_client()?;
    let mut req = client.get(url);
    if existing > 0 {
        req = req.header("Range", format!("bytes={existing}-"));
    }
    let mut resp = req
        .send()
        .await
        .map_err(|e| format!("Download request failed ({url}): {e}"))?;

    let status = resp.status();
    if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE && existing > 0 {
        // 416 with a known total that does not match our .part means the
        // partial file is corrupt/oversized: discard it instead of hashing
        // garbage or renaming it as a complete download.
        if let Some(total) = parse_content_range_total(&resp) {
            if existing != total {
                let _ = std::fs::remove_file(&part);
                return Err(format!(
                    "Download range not satisfiable for {url}: .part has {existing} bytes but server total is {total}; partial file discarded"
                ));
            }
        }
    }
    let total: Option<u64> = if status == reqwest::StatusCode::PARTIAL_CONTENT {
        parse_content_range_total(&resp)
            .or_else(|| resp.content_length().map(|remaining| existing + remaining))
    } else {
        resp.content_length()
    };
    let mut downloaded: u64 = existing;
    if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE && existing > 0 {
        // Server says our .part already covers EOF; proceed to hash verification.
    } else if status == reqwest::StatusCode::PARTIAL_CONTENT {
        // Trust Content-Range, not the requested offset: a server may
        // answer 206 starting earlier than requested (truncate) or later
        // (gap -> corrupt partial, discard and fail).
        if let Some(start) = parse_content_range_start(&resp) {
            if start > existing {
                let _ = std::fs::remove_file(&part);
                return Err(format!(
                    "Download range start {start} is ahead of .part ({existing} bytes) for {url}; partial file discarded"
                ));
            }
            downloaded = start;
        }
        let f = tokio::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&part)
            .await
            .map_err(|e| format!("Failed to open .part {}: {e}", part.display()))?;
        let mut std_f = f.into_std().await;
        if downloaded < existing {
            std_f
                .set_len(downloaded)
                .map_err(|e| format!("Failed to truncate .part {}: {e}", part.display()))?;
        }
        std_f
            .seek(SeekFrom::Start(downloaded))
            .map_err(|e| format!("Failed to seek .part {}: {e}", part.display()))?;
        let mut out_f = tokio::fs::File::from_std(std_f);
        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| format!("Download stream interrupted: {e}"))?
        {
            if cancel.load(Ordering::SeqCst) {
                return Err(format!("Download cancelled: {url}"));
            }
            out_f
                .write_all(&chunk)
                .await
                .map_err(|e| format!("Failed writing .part: {e}"))?;
            downloaded += chunk.len() as u64;
            on_progress(downloaded, total);
        }
        if cancel.load(Ordering::SeqCst) {
            return Err(format!("Download cancelled: {url}"));
        }
        out_f
            .flush()
            .await
            .map_err(|e| format!("Failed flushing .part: {e}"))?;
    } else if status.is_success() {
        // Server returned 200 OK (ignored Range or fresh download) -> start clean.
        existing = 0;
        downloaded = 0;
        let mut out_f = tokio::fs::File::create(&part)
            .await
            .map_err(|e| format!("Failed to create .part {}: {e}", part.display()))?;
        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| format!("Download stream interrupted: {e}"))?
        {
            if cancel.load(Ordering::SeqCst) {
                return Err(format!("Download cancelled: {url}"));
            }
            out_f
                .write_all(&chunk)
                .await
                .map_err(|e| format!("Failed writing .part: {e}"))?;
            downloaded += chunk.len() as u64;
            on_progress(downloaded, total);
        }
        if cancel.load(Ordering::SeqCst) {
            return Err(format!("Download cancelled: {url}"));
        }
        out_f
            .flush()
            .await
            .map_err(|e| format!("Failed flushing .part: {e}"))?;
    } else {
        return Err(format!("Download failed: HTTP {status} from {url}"));
    }

    let total_bytes = std::fs::metadata(&part)
        .map_err(|e| format!("Failed to stat {}: {e}", part.display()))?
        .len();
    on_progress(total_bytes, Some(total_bytes));
    let actual_sha = sha256_file_hex(&part)?;
    let mut verified = false;
    if let Some(exp) = expected_sha256.map(str::trim).filter(|s| !s.is_empty()) {
        if !actual_sha.eq_ignore_ascii_case(exp) {
            // Drop both the corrupt partial and any stale final file so a
            // retry starts fresh and callers never see a bad dest.
            let _ = std::fs::remove_file(&part);
            let _ = std::fs::remove_file(dest);
            return Err(format!(
                "SHA256 mismatch for {url}: expected {exp}, got {actual_sha}"
            ));
        }
        verified = true;
    }

    if dest.exists() {
        let _ = std::fs::remove_file(dest);
    }
    std::fs::rename(&part, dest).map_err(|e| {
        format!(
            "Failed to move {} -> {}: {e}",
            part.display(),
            dest.display()
        )
    })?;
    // Ensure clean flush even on existing handles isn't needed after rename, done.
    Ok(DownloadOutcome {
        dest: normalize_win_path(dest),
        bytes_total: total_bytes,
        resumed_from: existing,
        sha256: actual_sha,
        sha256_verified: verified,
    })
}

pub async fn install_model(
    home: &TempestHome,
    id: &str,
    url_override: Option<&str>,
    sha256_override: Option<&str>,
) -> Result<(RegisteredModel, DownloadOutcome), String> {
    static NEVER_CANCEL: AtomicBool = AtomicBool::new(false);
    download_model(
        home,
        id,
        url_override,
        sha256_override,
        &NEVER_CANCEL,
        |_, _| {},
    )
    .await
}

/// Cancellable, progress-reporting catalog download: resolves `id` against the
/// catalog, downloads (resumably, SHA256-verified) into `<home>/models`, and
/// registers the result. `cancel` is shared with the caller (e.g. an
/// `Arc<AtomicBool>` kept in Tauri `AppState`); `on_progress` fires per chunk.
pub async fn download_model(
    home: &TempestHome,
    id: &str,
    url_override: Option<&str>,
    sha256_override: Option<&str>,
    cancel: &AtomicBool,
    on_progress: impl Fn(u64, Option<u64>),
) -> Result<(RegisteredModel, DownloadOutcome), String> {
    let cat = load_catalog(home)?;
    let entry = cat
        .models
        .iter()
        .find(|m| m.id == id)
        .ok_or_else(|| format!("Unknown catalog model id '{id}'"))?;
    home.ensure_layout()?;
    let url = entry.resolve_url(url_override);
    let expected = sha256_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            let s = entry.sha256.trim();
            if s.is_empty() {
                None
            } else {
                Some(s)
            }
        });
    let dest = home.models_dir().join(&entry.filename);
    let dl = download_with_resume_with_progress(&url, &dest, expected, cancel, on_progress).await?;
    let reg = register_local_model(
        home,
        &dest,
        &entry.id,
        Some(&entry.id),
        "downloaded",
        Some(dl.sha256.clone()),
    )?;
    Ok((reg, dl))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn bundled_catalog_parses_and_has_required_fields() {
        let cat = load_bundled_catalog().unwrap();
        assert!(cat.models.len() >= 4);
        for m in &cat.models {
            assert!(!m.id.is_empty());
            assert!(!m.family.is_empty());
            assert!(!m.hf_repo.is_empty());
            assert!(!m.filename.is_empty());
            assert!(m.tier == "verified" || m.tier == "compatible");
            assert!(m.min_vram_gib > 0 && m.min_ram_gib > 0);
        }
    }

    #[test]
    fn fit_engine_matrix_across_vram_ram_and_arches() {
        let cat = load_bundled_catalog().unwrap();
        let swift = cat
            .models
            .iter()
            .find(|m| m.id == "swift-qwen4-35b-a3b-nvfp4")
            .unwrap();
        let compact = cat
            .models
            .iter()
            .find(|m| m.id == "qwen4-35b-a3b-stq-200bpw-8gb")
            .unwrap();
        let qwen_stq = cat
            .models
            .iter()
            .find(|m| m.id == "qwen4-35b-a3b-stq-300bpw")
            .unwrap();

        // Unsupported arch always TooLarge
        for vram in [8, 12, 16, 24] {
            for ram in [16, 32, 64] {
                let f = evaluate_fit(swift, "unsupported", vram, ram, false);
                assert_eq!(f.fit, FitStatus::TooLarge);
            }
        }

        // RDNA 4 matrix for Swift NVFP4 (min 12/24, rec 16/32)
        assert_eq!(
            evaluate_fit(swift, "rdna4", 8, 16, false).fit,
            FitStatus::TooLarge
        );
        assert_eq!(
            evaluate_fit(swift, "rdna4", 8, 32, false).fit,
            FitStatus::TooLarge
        );
        assert_eq!(
            evaluate_fit(swift, "rdna4", 12, 16, false).fit,
            FitStatus::TooLarge
        );
        assert_eq!(
            evaluate_fit(swift, "rdna4", 12, 32, false).fit,
            FitStatus::FitsTight
        );
        assert_eq!(
            evaluate_fit(swift, "rdna4", 16, 16, false).fit,
            FitStatus::TooLarge
        );
        let r9070 = evaluate_fit(swift, "rdna4", 16, 32, false);
        assert_eq!(r9070.fit, FitStatus::Recommended);
        assert_eq!(r9070.resident_budget_gib, 12);
        assert_eq!(r9070.recommended_kv, "nvfp4");
        assert_eq!(
            evaluate_fit(swift, "rdna4", 24, 64, false).fit,
            FitStatus::Recommended
        );

        // RDNA 3 selects q4_0 at 16 GB and int8 at 24 GB for nvfp4-default models
        let r7800 = evaluate_fit(swift, "rdna3", 16, 32, false);
        assert_eq!(r7800.fit, FitStatus::Recommended);
        assert_eq!(r7800.recommended_kv, "q4_0");
        let r7900 = evaluate_fit(swift, "rdna3", 24, 32, false);
        assert_eq!(r7900.fit, FitStatus::Recommended);
        assert_eq!(r7900.recommended_kv, "int8");

        // 8/16 fits compact/stq models tight
        let c8 = evaluate_fit(compact, "rdna4", 8, 16, false);
        assert_eq!(c8.fit, FitStatus::FitsTight);
        assert_eq!(c8.recommended_context, 65_536);
        assert_eq!(
            evaluate_fit(qwen_stq, "rdna3", 16, 16, false).fit,
            FitStatus::Recommended
        );
    }

    #[test]
    fn external_model_dirs_file_marks_catalog_row_installed() {
        let tmp = std::env::temp_dir().join(format!("tempest_cat_ext_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let home = TempestHome::from_override(Some(&tmp.join("home")));
        let external = tmp.join("external-models");
        std::fs::create_dir_all(&external).unwrap();
        let cat = load_bundled_catalog().unwrap();
        let entry = cat
            .models
            .iter()
            .find(|m| m.id == "swift-qwen4-35b-a3b-nvfp4")
            .unwrap();
        // No registration, no home\\models file: only the external folder has it.
        std::fs::write(external.join(&entry.filename), b"fake pack").unwrap();
        let fits =
            recommend_models_with_dirs(&home, "rdna4", 16, 32, std::slice::from_ref(&external))
                .unwrap();
        let hit = fits.iter().find(|f| f.id == entry.id).unwrap();
        assert!(
            hit.installed,
            "external model_dirs file should mark installed"
        );
        let other = fits.iter().find(|f| f.id != entry.id).unwrap();
        assert!(!other.installed);
        // ui_state.json model_dirs alone (via recommend_models) must also work.
        std::fs::create_dir_all(home.root()).unwrap();
        std::fs::write(
            home.ui_state_file(),
            serde_json::json!({ "model_dirs": [external.to_string_lossy().to_string()] })
                .to_string(),
        )
        .unwrap();
        let fits2 = recommend_models(&home, "rdna4", 16, 32).unwrap();
        assert!(fits2.iter().find(|f| f.id == entry.id).unwrap().installed);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn parse_content_range_header_extracts_start_and_total() {
        assert_eq!(
            parse_content_range_header("bytes 40000-131071/131072"),
            Some((Some(40_000), 131_072))
        );
        assert_eq!(
            parse_content_range_header("bytes */131072"),
            Some((None, 131_072))
        );
        assert_eq!(parse_content_range_header("garbage"), None);
        assert_eq!(parse_content_range_header("bytes 0-9/*"), None);
    }

    #[tokio::test]
    async fn sha256_mismatch_deletes_stale_dest_and_part() {
        let payload = b"hello tempest".to_vec();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf).await.unwrap();
            sock.write_all(
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    payload.len()
                )
                .as_bytes(),
            )
            .await
            .unwrap();
            sock.write_all(&payload).await.unwrap();
            sock.flush().await.unwrap();
        });
        let tmp = std::env::temp_dir().join(format!("tempest_dl_sha_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let dest = tmp.join("model.basalt");
        std::fs::write(&dest, b"stale good-looking file").unwrap();
        let err =
            download_with_resume(&format!("http://{addr}/m"), &dest, Some("0000000000000000"))
                .await
                .unwrap_err();
        assert!(err.contains("SHA256 mismatch"));
        assert!(!dest.exists(), "stale dest must be removed on mismatch");
        assert!(!part_path_for(&dest).exists());
        srv.abort();
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn range_206_starting_before_part_truncates_instead_of_appending() {
        let payload: Vec<u8> = (0..32_000u32).map(|i| (i % 251) as u8).collect();
        let mut hasher = Sha256::new();
        hasher.update(&payload);
        let good_sha = bytes_to_hex(&hasher.finalize());
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let data = payload.clone();
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf).await.unwrap();
            // Server ignores the requested offset and restarts at 0.
            sock.write_all(format!("HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-{}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", data.len() - 1, data.len(), data.len()).as_bytes()).await.unwrap();
            sock.write_all(&data).await.unwrap();
            sock.flush().await.unwrap();
        });
        let tmp = std::env::temp_dir().join(format!("tempest_dl_206_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let dest = tmp.join("model.basalt");
        // Stale partial with extra garbage beyond the real payload.
        std::fs::write(
            part_path_for(&dest),
            [
                payload[..40_000.min(payload.len())].to_vec(),
                b"GARBAGE".to_vec(),
            ]
            .concat(),
        )
        .unwrap();
        let out = download_with_resume(&format!("http://{addr}/m"), &dest, Some(&good_sha))
            .await
            .unwrap();
        assert_eq!(out.bytes_total, payload.len() as u64);
        assert_eq!(std::fs::read(&dest).unwrap(), payload);
        srv.abort();
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn range_416_with_oversized_part_discards_partial() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf).await.unwrap();
            sock.write_all(b"HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */100\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await.unwrap();
            sock.flush().await.unwrap();
        });
        let tmp = std::env::temp_dir().join(format!("tempest_dl_416_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let dest = tmp.join("model.basalt");
        std::fs::write(part_path_for(&dest), vec![0u8; 110]).unwrap();
        let err = download_with_resume(&format!("http://{addr}/m"), &dest, None)
            .await
            .unwrap_err();
        assert!(err.contains("range not satisfiable"), "{err}");
        assert!(!part_path_for(&dest).exists());
        assert!(!dest.exists());
        srv.abort();
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn resumable_range_download_and_sha256_verification() {
        let payload: Vec<u8> = (0..131_072u32)
            .map(|i| (i.wrapping_mul(31) % 251) as u8)
            .collect();
        let mut hasher = Sha256::new();
        hasher.update(&payload);
        let good_sha = bytes_to_hex(&hasher.finalize());

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_data = payload.clone();
        let srv = tokio::spawn(async move {
            for _ in 0..2 {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 2048];
                let n = sock.read(&mut buf).await.unwrap();
                let req = String::from_utf8_lossy(&buf[..n]);
                let start: usize = req
                    .lines()
                    .find_map(|l| {
                        let lower = l.to_ascii_lowercase();
                        lower
                            .strip_prefix("range: bytes=")
                            .and_then(|r| r.split('-').next())
                            .and_then(|s| s.trim().parse().ok())
                    })
                    .unwrap_or(0);
                let slice = &server_data[start..];
                let hdr = if start > 0 {
                    format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {}-{}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        start,
                        server_data.len() - 1,
                        server_data.len(),
                        slice.len()
                    )
                } else {
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        slice.len()
                    )
                };
                sock.write_all(hdr.as_bytes()).await.unwrap();
                sock.write_all(slice).await.unwrap();
                sock.flush().await.unwrap();
            }
        });

        let tmp = std::env::temp_dir().join(format!("tempest_dl_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let dest = tmp.join("model.basalt");
        let part = part_path_for(&dest);
        // Simulate interrupted download with first 40,000 bytes already on disk.
        std::fs::write(&part, &payload[..40_000]).unwrap();

        let url = format!("http://{addr}/model.basalt");
        let out = download_with_resume(&url, &dest, Some(&good_sha))
            .await
            .unwrap();
        assert_eq!(out.resumed_from, 40_000);
        assert_eq!(out.bytes_total, payload.len() as u64);
        assert!(out.sha256_verified);
        assert_eq!(out.sha256, good_sha);
        assert_eq!(std::fs::read(&dest).unwrap(), payload);
        assert!(!part.exists());

        // Corrupt SHA256 must fail and remove .part cleanly.
        let bad =
            download_with_resume(&url, &tmp.join("bad.basalt"), Some("0000000000000000")).await;
        assert!(bad.is_err());
        assert!(bad.unwrap_err().contains("SHA256 mismatch"));
        assert!(!tmp.join("bad.basalt.part").exists());

        srv.abort();
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
