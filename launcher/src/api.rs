//! Tempest server client: HTTP posts + a hand-rolled SSE reader mirroring
//! `serve/web/logs.js` `createLogParser` (`\n\n` frames, `data: ` lines) over
//! reqwest's byte stream. Every snapshot struct is `#[serde(default)]`-lenient:
//! a partial or missing key never panics, it just reads as absent.
//!
//! Endpoints (mirrors `serve/web/topbar.js` + `shell.js`):
//! `GET /api/state/stream`, `GET /api/logs/stream` (resumable `?after=&instance=`),
//! `GET /api/logs`, `POST /v1/load`, `POST /v1/unload`, `POST /sleep`, `POST /wake`.
//! The bearer key goes in the `Authorization` header, never the URL; a 401 reads
//! as `Locked`. Default base URL `http://127.0.0.1:8080` (configurable to 11435/11434).

use iced::futures::{SinkExt, Stream, StreamExt};
use iced::stream;
use serde::Deserialize;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

pub const DEFAULT_BASE_URL: &str = "http://127.0.0.1:11435";

/// Shared pooled HTTP client for SSE streams and API calls (bounded idle pool, no total read timeout for SSE).
pub(crate) fn shared_http_client() -> Option<&'static reqwest::Client> {
    static CLIENT: OnceLock<Option<reqwest::Client>> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            reqwest::Client::builder()
                .connect_timeout(Duration::from_secs(5))
                .pool_max_idle_per_host(2)
                .pool_idle_timeout(Duration::from_secs(30))
                .build()
                .ok()
        })
        .as_ref()
}

/// Deserialize a JSON string or null into `String` (empty on null).
fn null_str<'de, D: serde::Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    Option::<String>::deserialize(d).map(|o| o.unwrap_or_default())
}

/// Probe local Tempest/Caldera/Basalt ports and return the active backend URL.
/// Prefers the router at :11434 (which reports the active backend `port`), then
/// probes 11435 (Qwen4), 11436 (Glimmer), 8080, and 8081 directly.
async fn discover_backend(client: &reqwest::Client) -> Option<String> {
    let quick = Duration::from_millis(450);
    if let Ok(resp) = client
        .get("http://127.0.0.1:11434/v1/models")
        .timeout(quick)
        .send()
        .await
    {
        if resp.status().is_success() {
            if let Ok(v) = resp.json::<serde_json::Value>().await {
                if let Some(port) = v
                    .get("data")
                    .and_then(|d| d.as_array())
                    .and_then(|a| a.first())
                    .and_then(|m| m.get("port"))
                    .and_then(|p| p.as_u64())
                {
                    return Some(format!("http://127.0.0.1:{port}"));
                }
            }
        }
    }
    for port in [11435u16, 11436, 8080, 8081] {
        let candidate = format!("http://127.0.0.1:{port}");
        if let Ok(resp) = client
            .get(format!("{candidate}/v1/models"))
            .timeout(quick)
            .send()
            .await
        {
            if resp.status().is_success() {
                return Some(candidate);
            }
        }
    }
    None
}

#[derive(Debug, Clone)]
pub struct ApiConfig {
    pub base_url: String,
    pub api_key: Option<String>,
}

impl Default for ApiConfig {
    fn default() -> Self {
        Self {
            base_url: DEFAULT_BASE_URL.into(),
            api_key: None,
        }
    }
}

/// The log stream's resume cursor, shared between the app and the stream task.
#[derive(Debug, Clone, Default)]
pub struct LogCursor {
    pub last: Option<u64>,
    pub instance: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamStatus {
    Connecting,
    Live,
    Offline,
    Locked,
}

#[derive(Debug, Clone)]
pub enum ApiEvent {
    State(StateSnapshot),
    Logs(LogBatch),
    Status(StreamStatus),
}

// ---- the SSE reader: one GET, `\n\n`-delimited frames, `data: ` lines joined ----

async fn sse_frames(
    client: &reqwest::Client,
    url: &str,
    api_key: &Option<String>,
) -> Result<impl Stream<Item = Result<serde_json::Value, ()>>, String> {
    let mut req = client.get(url);
    if let Some(k) = api_key {
        req = req.bearer_auth(k);
    }
    let resp = req.send().await.map_err(|e| e.to_string())?;
    if resp.status() == reqwest::StatusCode::UNAUTHORIZED {
        return Err("locked".into());
    }
    if !resp.status().is_success() {
        return Err(format!("HTTP {}", resp.status()));
    }
    let byte_stream = Box::pin(resp.bytes_stream());
    Ok(iced::futures::stream::unfold(
        (byte_stream, Vec::<u8>::new()),
        |(mut rd, mut buf)| async move {
        loop {
            if let Some((pos, delim)) = find_frames(&buf) {
                let frame: Vec<u8> = buf[..pos].to_vec();
                buf.drain(..pos + delim);
                if let Some(json) = parse_frame(&frame) {
                    return Some((Ok(json), (rd, buf)));
                }
                continue;
            }
            match rd.next().await {
                Some(Ok(chunk)) => buf.extend_from_slice(&chunk),
                Some(Err(_)) | None => return None,
            }
        }
        }
    ))
}

/// Index and delimiter length of the first `\n\n` or `\r\n\r\n` in the buffer.
fn find_frames(buf: &[u8]) -> Option<(usize, usize)> {
    let lf = buf.windows(2).position(|w| w == b"\n\n");
    let crlf = buf.windows(4).position(|w| w == b"\r\n\r\n");
    match (lf, crlf) {
        (Some(a), Some(b)) if b < a => Some((b, 4)),
        (Some(a), _) => Some((a, 2)),
        (None, Some(b)) => Some((b, 4)),
        (None, None) => None,
    }
}

fn parse_frame(frame: &[u8]) -> Option<serde_json::Value> {
    let text = String::from_utf8_lossy(frame);
    let mut data: Vec<&str> = Vec::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("data:") {
            data.push(rest.trim_start_matches(' '));
        }
    }
    if data.is_empty() {
        return None; // a comment (": heartbeat") or an event line only
    }
    serde_json::from_str(&data.join("\n")).ok()
}

// ---- the two long-lived streams, each a channel the app's Task::stream runs ----

pub fn state_stream(
    cfg: Arc<Mutex<ApiConfig>>,
    gen: Arc<AtomicU32>,
) -> impl Stream<Item = ApiEvent> {
    stream::channel(32, move |mut tx| async move {
        let my_gen = gen.load(Ordering::SeqCst);
        let Some(client) = shared_http_client() else {
            let _ = tx.send(ApiEvent::Status(StreamStatus::Offline)).await;
            return;
        };
        loop {
            if gen.load(Ordering::SeqCst) != my_gen {
                return;
            }
            let (base, key) = {
                let c = cfg.lock().unwrap();
                (c.base_url.clone(), c.api_key.clone())
            };
            let _ = tx.send(ApiEvent::Status(StreamStatus::Connecting)).await;
            let url = format!("{}/api/state/stream", base.trim_end_matches('/'));
            match sse_frames(client, &url, &key).await {
                Ok(frames) => {
                    let mut frames = Box::pin(frames);
                    let _ = tx.send(ApiEvent::Status(StreamStatus::Live)).await;
                    loop {
                        if gen.load(Ordering::SeqCst) != my_gen {
                            return;
                        }
                        match frames.next().await {
                            Some(Ok(v)) => match serde_json::from_value::<StateSnapshot>(v) {
                                Ok(snap) => {
                                    let _ = tx.send(ApiEvent::State(snap)).await;
                                }
                                Err(err) => {
                                    eprintln!("[tempest-launcher] state parse error: {err}");
                                }
                            },
                            Some(Err(())) | None => break,
                        }
                    }
                }
                Err(e) if e == "locked" => {
                    let _ = tx.send(ApiEvent::Status(StreamStatus::Locked)).await;
                    return; // waits for the key screen; the app respawns on submit
                }
                Err(_) => {
                    if let Some(found) = discover_backend(client).await {
                        if found != base {
                            cfg.lock().unwrap().base_url = found;
                            continue;
                        }
                    }
                    let _ = tx.send(ApiEvent::Status(StreamStatus::Offline)).await;
                }
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
    })
}

pub fn logs_stream(
    cfg: Arc<Mutex<ApiConfig>>,
    gen: Arc<AtomicU32>,
    cursor: Arc<Mutex<LogCursor>>,
) -> impl Stream<Item = ApiEvent> {
    stream::channel(32, move |mut tx| async move {
        let my_gen = gen.load(Ordering::SeqCst);
        let Some(client) = shared_http_client() else {
            let _ = tx.send(ApiEvent::Status(StreamStatus::Offline)).await;
            return;
        };
        loop {
            if gen.load(Ordering::SeqCst) != my_gen {
                return;
            }
            let (base, key) = {
                let c = cfg.lock().unwrap();
                (c.base_url.clone(), c.api_key.clone())
            };
            let (last, instance) = {
                let c = cursor.lock().unwrap();
                (c.last, c.instance)
            };
            let _ = tx.send(ApiEvent::Status(StreamStatus::Connecting)).await;
            let mut url = format!("{}/api/logs/stream", base.trim_end_matches('/'));
            let mut q = Vec::new();
            if let Some(id) = last {
                q.push(format!("after={id}"));
            }
            if let Some(i) = instance {
                q.push(format!("instance={i}"));
            }
            if !q.is_empty() {
                url.push('?');
                url.push_str(&q.join("&"));
            }
            match sse_frames(client, &url, &key).await {
                Ok(frames) => {
                    let mut frames = Box::pin(frames);
                    let _ = tx.send(ApiEvent::Status(StreamStatus::Live)).await;
                    loop {
                        if gen.load(Ordering::SeqCst) != my_gen {
                            return;
                        }
                        match frames.next().await {
                            Some(Ok(v)) => {
                                if let Ok(batch) = serde_json::from_value::<LogBatch>(v) {
                                    if batch.reset == Some(true) {
                                        cursor.lock().unwrap().last = None;
                                    }
                                    cursor.lock().unwrap().instance = batch.instance_id;
                                    if let Some(next) = batch.next {
                                        cursor.lock().unwrap().last = Some(next);
                                    }
                                    let _ = tx.send(ApiEvent::Logs(batch)).await;
                                }
                            }
                            Some(Err(())) | None => break,
                        }
                    }
                }
                Err(e) if e == "locked" => {
                    let _ = tx.send(ApiEvent::Status(StreamStatus::Locked)).await;
                    return;
                }
                Err(_) => {
                    let _ = tx.send(ApiEvent::Status(StreamStatus::Offline)).await;
                }
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
    })
}

// ---- one-shot GET /api/logs (the web's initial primer + the reload path) ----

pub async fn fetch_logs(
    client: &reqwest::Client,
    cfg: &ApiConfig,
    after: Option<u64>,
) -> Result<LogBatch, String> {
    let mut url = format!("{}/api/logs", cfg.base_url.trim_end_matches('/'));
    if let Some(id) = after {
        url.push_str(&format!("?after={id}"));
    }
    let mut req = client.get(&url);
    if let Some(k) = &cfg.api_key {
        req = req.bearer_auth(k);
    }
    let resp = req.send().await.map_err(|e| e.to_string())?;
    if resp.status() == reqwest::StatusCode::UNAUTHORIZED {
        return Err("locked".into());
    }
    if !resp.status().is_success() {
        return Err(format!("HTTP {}", resp.status()));
    }
    resp.json::<LogBatch>().await.map_err(|e| e.to_string())
}

// ---- the control posts ----

pub async fn post(
    client: &reqwest::Client,
    cfg: &ApiConfig,
    path: &str,
    body: serde_json::Value,
) -> Result<(), String> {
    let url = format!("{}{path}", cfg.base_url.trim_end_matches('/'));
    let mut req = client.post(&url).json(&body);
    if let Some(k) = &cfg.api_key {
        req = req.bearer_auth(k);
    }
    let resp = req.send().await.map_err(|e| e.to_string())?;
    if resp.status() == reqwest::StatusCode::UNAUTHORIZED {
        return Err("locked".into());
    }
    if !resp.status().is_success() {
        let status = resp.status();
        let msg = resp
            .json::<serde_json::Value>()
            .await
            .ok()
            .and_then(|v| {
                v.get("error")
                    .and_then(|e| e.get("message"))
                    .and_then(|m| m.as_str())
                    .map(|s| s.to_string())
            });
        return Err(msg.unwrap_or_else(|| format!("HTTP {status}")));
    }
    Ok(())
}

/// POST `path` with a JSON body and stream the reply's SSE frames, one
/// `serde_json::Value` per `data:` payload (`[DONE]` and unparsable frames are
/// skipped). Mirrors `chat.js` `chatFrames` over reqwest's byte stream.
pub async fn post_sse(
    client: &reqwest::Client,
    cfg: &ApiConfig,
    path: &str,
    body: serde_json::Value,
) -> Result<impl Stream<Item = Result<serde_json::Value, ()>>, String> {
    let url = format!("{}{path}", cfg.base_url.trim_end_matches('/'));
    let mut req = client.post(&url).json(&body);
    if let Some(k) = &cfg.api_key {
        req = req.bearer_auth(k);
    }
    let resp = req.send().await.map_err(|e| e.to_string())?;
    if resp.status() == reqwest::StatusCode::UNAUTHORIZED {
        return Err("locked".into());
    }
    if !resp.status().is_success() {
        let status = resp.status();
        let msg = resp
            .json::<serde_json::Value>()
            .await
            .ok()
            .and_then(|v| {
                v.get("error")
                    .and_then(|e| e.get("message"))
                    .and_then(|m| m.as_str())
                    .map(|s| s.to_string())
            });
        return Err(msg.unwrap_or_else(|| format!("HTTP {status}")));
    }
    let byte_stream = Box::pin(resp.bytes_stream());
    Ok(iced::futures::stream::unfold(
        (byte_stream, Vec::<u8>::new()),
        |(mut rd, mut buf)| async move {
            loop {
                if let Some((pos, delim)) = find_frames(&buf) {
                    let frame: Vec<u8> = buf[..pos].to_vec();
                    buf.drain(..pos + delim);
                    if let Some(json) = parse_frame(&frame) {
                        return Some((Ok(json), (rd, buf)));
                    }
                    continue;
                }
                match rd.next().await {
                    Some(Ok(chunk)) => buf.extend_from_slice(&chunk),
                    Some(Err(_)) | None => return None,
                }
            }
        },
    ))
}

// ---- the request monitor (`serve/web/monitor.js`) ----

/// `GET /api/monitor`: the recent requests' summaries, newest first.
pub async fn monitor_list(
    client: &reqwest::Client,
    cfg: &ApiConfig,
) -> Result<serde_json::Value, String> {
    let url = format!("{}/api/monitor", cfg.base_url.trim_end_matches('/'));
    let mut req = client.get(&url);
    if let Some(k) = &cfg.api_key {
        req = req.bearer_auth(k);
    }
    let resp = req.send().await.map_err(|e| e.to_string())?;
    if resp.status() == reqwest::StatusCode::UNAUTHORIZED {
        return Err("locked".into());
    }
    if !resp.status().is_success() {
        return Err(format!("HTTP {}", resp.status()));
    }
    resp.json::<serde_json::Value>().await.map_err(|e| e.to_string())
}

/// `GET /api/monitor?id=…`: one request in full.
pub async fn monitor_detail(
    client: &reqwest::Client,
    cfg: &ApiConfig,
    id: &str,
) -> Result<serde_json::Value, String> {
    let url = format!(
        "{}/api/monitor?id={}",
        cfg.base_url.trim_end_matches('/'),
        id
    );
    let mut req = client.get(&url);
    if let Some(k) = &cfg.api_key {
        req = req.bearer_auth(k);
    }
    let resp = req.send().await.map_err(|e| e.to_string())?;
    if resp.status() == reqwest::StatusCode::UNAUTHORIZED {
        return Err("locked".into());
    }
    if !resp.status().is_success() {
        return Err(format!("HTTP {}", resp.status()));
    }
    resp.json::<serde_json::Value>().await.map_err(|e| e.to_string())
}

/// `POST /api/monitor/clear`.
pub async fn monitor_clear(client: &reqwest::Client, cfg: &ApiConfig) -> Result<(), String> {
    post(client, cfg, "/api/monitor/clear", serde_json::json!({})).await
}

pub async fn load_model(client: &reqwest::Client, cfg: &ApiConfig, model: &str) -> Result<(), String> {
    post(client, cfg, "/v1/load", serde_json::json!({ "model": model })).await
}

#[allow(dead_code)] // wired in M2 (topbar unload action)
pub async fn unload_model(client: &reqwest::Client, cfg: &ApiConfig, model: &str) -> Result<(), String> {
    post(client, cfg, "/v1/unload", serde_json::json!({ "model": model })).await
}

pub async fn sleep_server(client: &reqwest::Client, cfg: &ApiConfig) -> Result<(), String> {
    post(client, cfg, "/sleep", serde_json::json!({})).await
}

pub async fn wake_server(client: &reqwest::Client, cfg: &ApiConfig) -> Result<(), String> {
    post(client, cfg, "/wake", serde_json::json!({})).await
}

// ---- the state snapshot: mirrors `service.py metrics()` keys, all lenient ----

#[derive(Debug, Clone, Default, Deserialize)]
pub struct StateSnapshot {
    #[serde(default)]
    pub engine: EngineInfo,
    #[serde(default)]
    pub live: LiveState,
    #[serde(default)]
    pub requests: Vec<RequestRow>,
    #[serde(default)]
    pub best: BestMap,
    #[serde(default)]
    pub experts_map: Option<ExpertMap>,
    #[serde(default)]
    pub gaps: Option<serde_json::Value>,
    #[serde(default)]
    pub totals: Totals,
    #[serde(default)]
    pub conversation: Conversation,
    #[serde(default)]
    pub hardware: Hardware,
    #[serde(default)]
    pub hardware_static: HardwareStatic,
    #[serde(default)]
    pub history: History,
    #[serde(default)]
    pub slots: Vec<SlotRow>,
    #[serde(default)]
    pub models: Vec<ModelRow>,
    #[serde(default)]
    pub startup: Option<Startup>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct EngineInfo {
    #[serde(default, deserialize_with = "null_str")]
    pub model: String,
    #[serde(default)]
    pub max_context: Option<u64>,
    #[serde(default)]
    pub expert_slots: Option<u64>,
    #[serde(default)]
    pub expert_total: Option<u64>,
    #[serde(default)]
    pub gpu_weight_bytes: Option<f64>,
    #[serde(default)]
    pub host_weight_bytes: Option<f64>,
    #[serde(default)]
    pub host_embedding_bytes: Option<f64>,
    #[serde(default)]
    pub host_vision_bytes: Option<f64>,
    #[serde(default)]
    pub version: Option<String>,
    #[serde(default)]
    pub commit: Option<String>,
    #[serde(default)]
    pub spill: Option<Spill>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Spill {
    #[serde(default)]
    pub experts: Option<u64>,
    #[serde(default)]
    pub bytes: Option<f64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct LiveState {
    #[serde(default, deserialize_with = "null_str")]
    pub state: String,
    #[serde(default)]
    pub load: Option<LoadProgress>,
    #[serde(default)]
    pub queued: Option<u64>,
    #[serde(default)]
    pub slots: Option<SlotsInfo>,
    #[serde(default)]
    pub queue: Vec<QueueItem>,
    #[serde(default)]
    pub prompt_tokens: Option<u64>,
    #[serde(default)]
    pub generated: Option<u64>,
    #[serde(default)]
    pub elapsed_s: Option<f64>,
    #[serde(default)]
    pub tok_s: Option<f64>,
    #[serde(default)]
    pub phase: Option<String>,
    #[serde(default)]
    pub prefill_tok_s_mean: Option<f64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct LoadProgress {
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub percent: Option<f64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct SlotsInfo {
    #[serde(default)]
    pub total: Option<u64>,
    #[serde(default)]
    pub active: Option<u64>,
    #[serde(default)]
    pub queue_depth: Option<u64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct QueueItem {
    #[serde(default)]
    pub api: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub prompt_tokens: Option<u64>,
    #[serde(default)]
    pub waited_s: Option<f64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct RequestRow {
    #[serde(default)]
    pub id: u64,
    #[serde(default)]
    pub time: f64,
    #[serde(default)]
    pub slot: Option<u64>,
    #[serde(default)]
    pub api: Option<String>,
    #[serde(default, deserialize_with = "null_str")]
    pub path: String,
    #[serde(default)]
    pub output_tokens: Option<u64>,
    #[serde(default)]
    pub decode_tok_s: Option<f64>,
    #[serde(default)]
    pub duration_s: Option<f64>,
    #[serde(default)]
    pub finish: Option<String>,
    #[serde(default)]
    pub prompt_tokens: Option<u64>,
    #[serde(default)]
    pub reused: Option<u64>,
    #[serde(default)]
    pub prompt_ms: Option<f64>,
    #[serde(default)]
    pub ttft_s: Option<f64>,
    #[serde(default)]
    pub hit_rate: Option<f64>,
    #[serde(default)]
    pub ssd_share: Option<f64>,
    #[serde(default)]
    pub pcie_share: Option<f64>,
    #[serde(default)]
    pub drafts_offered: Option<u64>,
    #[serde(default)]
    pub drafts_accepted: Option<u64>,
    #[serde(default)]
    pub draft_len: Option<f64>,
}

impl RequestRow {
    pub fn accept_pct(&self) -> Option<u32> {
        match (self.drafts_offered, self.drafts_accepted) {
            (Some(offered), Some(accepted)) if offered > 20 => {
                Some((accepted as f64 / offered as f64 * 100.0).round() as u32)
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct BestMap {
    #[serde(default)]
    pub decode: Option<BestEntry>,
    #[serde(default)]
    pub prefill: Option<BestEntry>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct BestEntry {
    #[serde(default)]
    pub tok_s: f64,
    #[serde(default)]
    pub id: u64,
    #[serde(default)]
    pub time: f64,
    #[serde(default)]
    pub output_tokens: Option<u64>,
    #[serde(default)]
    pub read_tokens: Option<u64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ExpertMap {
    #[serde(default, deserialize_with = "null_str")]
    pub kind: String,
    #[serde(default)]
    pub total: u64,
    #[serde(default)]
    pub tier: Vec<u8>,
    #[serde(default)]
    pub recent: Vec<f64>,
    #[serde(default)]
    pub routed: Vec<f64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Totals {
    #[serde(default)]
    pub since: Option<u64>,
    #[serde(default)]
    pub requests: Option<u64>,
    #[serde(default)]
    pub prompt: Option<u64>,
    #[serde(default)]
    pub reused: Option<u64>,
    #[serde(default)]
    pub written: Option<u64>,
    #[serde(default)]
    pub prompt_ms: Option<f64>,
    #[serde(default)]
    pub decode_ms: Option<f64>,
    #[serde(default)]
    pub cost_usd: Option<f64>,
    #[serde(default)]
    pub cost_input_per_million: Option<f64>,
    #[serde(default)]
    pub cost_output_per_million: Option<f64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Conversation {
    #[serde(default)]
    pub parked: Option<u64>,
    #[serde(default)]
    pub bytes: Option<f64>,
    #[serde(default)]
    pub evictions: Option<u64>,
    #[serde(default)]
    pub refused: Option<u64>,
    #[serde(default)]
    pub restored: Option<u64>,
    #[serde(default)]
    pub restored_ms: Option<f64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Hardware {
    #[serde(default)]
    pub gpus: Vec<GpuReading>,
    #[serde(default)]
    pub ram_used: Option<f64>,
    #[serde(default)]
    pub ram_total: Option<f64>,
    #[serde(default)]
    pub ram_parts: Option<RamParts>,
    #[serde(default)]
    pub cpu: Option<f64>,
    #[serde(default)]
    pub cpu_ccd: Option<Vec<Option<f64>>>,
    #[serde(default)]
    pub disk_read_mb: Option<f64>,
    #[serde(default)]
    pub disk_hist: Option<Vec<Option<f64>>>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct GpuReading {
    #[serde(default)]
    pub index: u64,
    #[serde(default)]
    pub util: Option<f64>,
    #[serde(default)]
    pub mem_used: Option<f64>,
    #[serde(default)]
    pub mem_total: Option<f64>,
    #[serde(default)]
    pub temp: Option<f64>,
    #[serde(default)]
    pub power: Option<f64>,
    #[serde(default)]
    pub power_limit: Option<f64>,
    #[serde(default)]
    pub pcie_gen: Option<u64>,
    #[serde(default)]
    pub pcie_gen_max: Option<u64>,
    #[serde(default)]
    pub pcie_width: Option<u64>,
    #[serde(default)]
    pub sm_clock: Option<f64>,
    #[serde(default)]
    pub mem_clock: Option<f64>,
    #[serde(default)]
    pub h2d_gbps: Option<f64>,
    #[serde(default)]
    pub expert_slots: Option<u64>,
    #[serde(default)]
    pub pcie_rx_mb: Option<f64>,
    #[serde(default)]
    pub pcie_tx_mb: Option<f64>,
    #[serde(default)]
    pub throttle: Option<String>,
    #[serde(default)]
    pub vram_parts: Option<VramParts>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct VramParts {
    #[serde(default)]
    pub experts: Option<f64>,
    #[serde(default)]
    pub kv: Option<f64>,
    #[serde(default)]
    pub other: Option<f64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct RamParts {
    #[serde(default)]
    pub experts: Option<f64>,
    #[serde(default)]
    pub page_cache: Option<f64>,
    #[serde(default)]
    pub other: Option<f64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct HardwareStatic {
    #[serde(default)]
    pub gpus: Vec<GpuStatic>,
    #[serde(default, deserialize_with = "null_str")]
    pub cpu_name: String,
    #[serde(default, deserialize_with = "null_str")]
    pub driver: String,
    #[serde(default, deserialize_with = "null_str")]
    pub cuda: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct GpuStatic {
    #[serde(default)]
    pub index: u64,
    #[serde(default)]
    pub name: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct History {
    #[serde(default)]
    pub tok_s: Vec<Option<f64>>,
    #[serde(default)]
    pub prefill_tok_s_mean: Vec<Option<f64>>,
    #[serde(default)]
    pub slot_tok_s: Vec<Vec<Option<f64>>>,
    #[serde(default)]
    pub gpus: Vec<GpuHist>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct GpuHist {
    #[serde(default)]
    pub index: u64,
    #[serde(default)]
    pub util: Vec<Option<f64>>,
    #[serde(default)]
    pub power: Vec<Option<f64>>,
    #[serde(default)]
    pub temp: Vec<Option<f64>>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct SlotRow {
    #[serde(default)]
    pub id: u64,
    #[serde(default)]
    pub n_ctx: Option<u64>,
    #[serde(default)]
    pub is_processing: bool,
    #[serde(default, deserialize_with = "null_str")]
    pub state: String,
    #[serde(default)]
    pub api: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub prompt_tokens: Option<u64>,
    #[serde(default)]
    pub reused: Option<u64>,
    #[serde(default)]
    pub generated: Option<u64>,
    #[serde(default)]
    pub max_tokens: Option<u64>,
    #[serde(default)]
    pub tok_s: Option<f64>,
    #[serde(default)]
    pub ttft_s: Option<f64>,
    #[serde(default)]
    pub prefill_done: Option<u64>,
    #[serde(default)]
    pub drafts_offered: Option<u64>,
    #[serde(default)]
    pub drafts_accepted: Option<u64>,
    #[serde(default)]
    pub draft_len: Option<f64>,
    #[serde(default)]
    pub started: Option<f64>,
    #[serde(default)]
    pub ctx_used: Option<u64>,
    #[serde(default)]
    pub accept_pos: Option<Vec<f64>>,
    #[serde(default)]
    pub accept_hist: Option<Vec<Option<u64>>>,
    #[serde(default)]
    pub hit: Option<SlotHit>,
}

impl SlotRow {
    pub fn accept_pct(&self) -> Option<u32> {
        match (self.drafts_offered, self.drafts_accepted) {
            (Some(offered), Some(accepted)) if offered > 20 => {
                Some((accepted as f64 / offered as f64 * 100.0).round() as u32)
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct SlotHit {
    #[serde(default)]
    pub vram: Option<f64>,
    #[serde(default)]
    pub peer: Option<f64>,
    #[serde(default)]
    pub cpu: Option<f64>,
    #[serde(default)]
    pub lookups_s: Option<f64>,
    #[serde(default)]
    pub peer_s: Option<f64>,
    #[serde(default)]
    pub ram_s: Option<f64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ModelRow {
    #[serde(default, deserialize_with = "null_str")]
    pub id: String,
    #[serde(default)]
    pub status: ModelStatus,
    #[serde(default)]
    pub asleep: Option<bool>,
    #[serde(default)]
    pub parked_mib: Option<u64>,
    #[serde(default)]
    pub context_length: Option<u64>,
    #[serde(default)]
    pub basalt: Option<BasaltFacts>,
    #[serde(default)]
    pub architecture: Option<Architecture>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ModelStatus {
    #[serde(default, deserialize_with = "null_str")]
    pub value: String,
    #[serde(default)]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct BasaltFacts {
    #[serde(default)]
    pub gpus: Option<u64>,
    #[serde(default)]
    pub kv: Option<String>,
    #[serde(default)]
    pub slots: Option<u64>,
    #[serde(default)]
    pub video: Option<bool>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Architecture {
    #[serde(default)]
    pub input_modalities: Vec<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Startup {
    #[serde(default, deserialize_with = "null_str")]
    pub state: String,
    #[serde(default)]
    pub checked: Option<u64>,
    #[serde(default)]
    pub total: Option<u64>,
    #[serde(default)]
    pub failed: Vec<StartupFailure>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct StartupFailure {
    #[serde(default, deserialize_with = "null_str")]
    pub model: String,
    #[serde(default)]
    pub error: String,
}

// ---- the log stream ----

#[derive(Debug, Clone, Default, Deserialize)]
pub struct LogBatch {
    #[serde(default)]
    pub lines: Vec<LogLine>,
    #[serde(default)]
    pub next: Option<u64>,
    #[serde(default)]
    pub instance_id: Option<u64>,
    #[serde(default)]
    pub dropped: Option<bool>,
    #[serde(default)]
    pub reset: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LogLine {
    #[serde(default)]
    pub id: u64,
    #[serde(default)]
    pub t: f64,
    #[serde(default)]
    pub src: String,
    #[serde(default)]
    pub lvl: String,
    #[serde(default)]
    pub msg: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_live_11436_state_frame() {
        let path = r"C:\Users\joash\.gemini\antigravity\brain\de27aede-88bc-4185-bc9d-7089be2fc9b5\scratch\live_state_11436.txt";
        let raw = std::fs::read(path).expect("live fixture present");
        let (pos, delim) = find_frames(&raw).expect("SSE frame delimiter");
        let v = parse_frame(&raw[..pos]).expect("parsed JSON frame");
        assert!(delim == 2 || delim == 4);
        let snap: StateSnapshot =
            serde_json::from_value(v).expect("StateSnapshot must deserialize live frame");
        assert_eq!(snap.engine.model, "muse-glimmer-1.5-30b");
        assert_eq!(snap.models.len(), 1);
        assert_eq!(snap.models[0].status.value, "loaded");
        assert!(snap.hardware_static.driver.is_empty());
        assert!(snap.hardware_static.cuda.is_empty());
    }
}