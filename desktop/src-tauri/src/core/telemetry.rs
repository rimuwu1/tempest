//! Live telemetry poller for Tempest/Basalt `GET /metrics` (JSON) and `GET /health`.
//! Matches `serve/service.py::metrics()` fields 1:1 without waking a sleeping daemon.

use serde_json::Value;
use std::sync::OnceLock;
use std::time::Duration;

#[derive(Debug, Clone, Default)]
pub struct TelemetryRequest {
    pub id: String,
    pub endpoint: String,
    pub prompt_tokens: u64,
    pub reused: u64,
    pub output_tokens: u64,
    pub prompt_tps: f64,
    pub decode_tps: f64,
    pub expert_hit_pct: Option<f64>,
}

#[derive(Debug, Clone, Default)]
pub struct TelemetrySlot {
    pub id: String,
    pub state: String,
    pub context_used: u64,
    pub context_max: u64,
    pub tok_s: f64,
}

#[derive(Debug, Clone, Default)]
pub struct GpuTelemetry {
    pub name: String,
    pub temp_c: Option<f64>,
    pub vram_used_gib: f64,
    pub vram_total_gib: f64,
    pub power_w: Option<f64>,
}

#[derive(Debug, Clone, Default)]
pub struct TelemetrySnapshot {
    pub online: bool,
    pub state: String, // "idle" | "generating" | "reading" | "loading" | "unloaded"
    pub model_name: String,
    pub max_context: u64,
    pub decode_tok_s: Option<f64>,
    pub prefill_tok_s: Option<f64>,
    pub best_decode_tok_s: Option<f64>,
    pub best_prefill_tok_s: Option<f64>,
    pub queued: u64,
    pub expert_slots: u64,
    pub expert_total: u64,
    pub expert_hit_pct: Option<f64>,
    pub spill_experts: u64,
    pub spill_gib: f64,
    /// Per-cell tier from `experts_map.tier`: 0=VRAM, 1=peer, 2=RAM, 3=SSD
    pub map_tiers: Vec<u8>,
    /// Per-cell routing heat (0.0..=1.0)
    pub map_heats: Vec<f32>,
    pub total_requests: u64,
    pub total_prompt: u64,
    pub total_reused: u64,
    pub total_output: u64,
    pub recent_requests: Vec<TelemetryRequest>,
    pub slots: Vec<TelemetrySlot>,
    pub gpu: Option<GpuTelemetry>,
}

pub async fn fetch_metrics_any(ports: &[u16]) -> TelemetrySnapshot {
    for &port in ports {
        let url = format!("http://127.0.0.1:{port}");
        let snap = fetch_metrics(&url).await;
        if snap.online {
            return snap;
        }
    }
    TelemetrySnapshot::default()
}

fn shared_client() -> Option<&'static reqwest::Client> {
    static CLIENT: OnceLock<Option<reqwest::Client>> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            reqwest::Client::builder()
                .timeout(Duration::from_millis(900))
                .pool_max_idle_per_host(2)
                .pool_idle_timeout(Duration::from_secs(30))
                .build()
                .ok()
        })
        .as_ref()
}

pub async fn fetch_metrics(base_url: &str) -> TelemetrySnapshot {
    let Some(client) = shared_client() else {
        return TelemetrySnapshot::default();
    };

    let url = format!("{}/metrics", base_url.trim_end_matches('/'));
    let resp = match client
        .get(&url)
        .header("Accept", "application/json")
        .send()
        .await
    {
        Ok(r) if r.status().is_success() => r,
        _ => return TelemetrySnapshot::default(),
    };

    let Ok(v) = resp.json::<Value>().await else {
        return TelemetrySnapshot::default();
    };

    parse_metrics_value(&v)
}

pub fn parse_metrics_value(v: &Value) -> TelemetrySnapshot {
    let mut snap = TelemetrySnapshot {
        online: true,
        state: v["live"]["state"].as_str().unwrap_or("idle").to_string(),
        model_name: v["engine"]["model"].as_str().unwrap_or("").to_string(),
        max_context: v["engine"]["max_context"].as_u64().unwrap_or(0),
        decode_tok_s: v["live"]["tok_s"].as_f64(),
        prefill_tok_s: v["live"]["prefill_tok_s_mean"].as_f64(),
        best_decode_tok_s: v["best"]["decode"]["tok_s"].as_f64(),
        best_prefill_tok_s: v["best"]["prefill"]["tok_s"].as_f64(),
        queued: v["live"]["queued"].as_u64().unwrap_or(0),
        expert_slots: v["engine"]["expert_slots"].as_u64().unwrap_or(0),
        expert_total: v["engine"]["expert_total"].as_u64().unwrap_or(0),
        total_requests: v["totals"]["requests"].as_u64().unwrap_or(0),
        total_prompt: v["totals"]["prompt"].as_u64().unwrap_or(0),
        total_reused: v["totals"]["reused"].as_u64().unwrap_or(0),
        total_output: v["totals"]["output"].as_u64().unwrap_or(0),
        ..Default::default()
    };

    if let Some(spill) = v["engine"]["spill"].as_object() {
        snap.spill_experts = spill.get("experts").and_then(|x| x.as_u64()).unwrap_or(0);
        let bytes = spill.get("bytes").and_then(|x| x.as_f64()).unwrap_or(0.0);
        snap.spill_gib = bytes / (1024.0 * 1024.0 * 1024.0);
    }

    if let Some(em) = v["experts_map"].as_object() {
        if let Some(tiers) = em.get("tier").and_then(|x| x.as_array()) {
            snap.map_tiers = tiers
                .iter()
                .map(|x| x.as_u64().unwrap_or(0) as u8)
                .collect();
        }
        if let Some(heats) = em.get("heat").and_then(|x| x.as_array()) {
            let max_h = heats
                .iter()
                .filter_map(|x| x.as_f64())
                .fold(0.0_f64, f64::max)
                .max(1.0);
            snap.map_heats = heats
                .iter()
                .map(|x| (x.as_f64().unwrap_or(0.0) / max_h) as f32)
                .collect();
        }
    }

    if let Some(reqs) = v["requests"].as_array() {
        for r in reqs.iter().take(12) {
            let prompt_tokens = r["prompt_tokens"].as_u64().unwrap_or(0);
            let reused = r["reused"].as_u64().unwrap_or(0);
            let output_tokens = r["output_tokens"].as_u64().unwrap_or(0);
            let prompt_ms = r["prompt_ms"].as_f64().unwrap_or(0.0);
            let read_tok = prompt_tokens.saturating_sub(reused);
            let prompt_tps = if prompt_ms > 0.0 && read_tok > 0 {
                read_tok as f64 / (prompt_ms / 1000.0)
            } else {
                0.0
            };
            let decode_tps = r["decode_tok_s"].as_f64().unwrap_or(0.0);
            let hit = r["expert_hit_rate"]
                .as_f64()
                .or_else(|| r["vram_hit_rate"].as_f64())
                .map(|h| if h <= 1.0 { h * 100.0 } else { h });

            if snap.decode_tok_s.is_none() && decode_tps > 0.0 {
                snap.decode_tok_s = Some(decode_tps);
            }
            if snap.prefill_tok_s.is_none() && prompt_tps > 0.0 {
                snap.prefill_tok_s = Some(prompt_tps);
            }
            if snap.expert_hit_pct.is_none() && hit.is_some() {
                snap.expert_hit_pct = hit;
            }

            snap.recent_requests.push(TelemetryRequest {
                id: r["id"].as_str().unwrap_or("-").to_string(),
                endpoint: r["endpoint"]
                    .as_str()
                    .unwrap_or("chat")
                    .replace("/v1/", "")
                    .replace("chat/completions", "chat"),
                prompt_tokens,
                reused,
                output_tokens,
                prompt_tps,
                decode_tps,
                expert_hit_pct: hit,
            });
        }
    }

    if snap.expert_hit_pct.is_none() && snap.expert_total > 0 {
        let pct =
            (snap.expert_slots.min(snap.expert_total) as f64 / snap.expert_total as f64) * 100.0;
        snap.expert_hit_pct = Some(pct);
    }

    if let Some(slots) = v["slots"].as_array() {
        for (i, s) in slots.iter().enumerate() {
            snap.slots.push(TelemetrySlot {
                id: format!("slot {i}"),
                state: if s["is_processing"].as_bool().unwrap_or(false) {
                    "active".into()
                } else {
                    s["state"].as_str().unwrap_or("idle").into()
                },
                context_used: s["n_past"]
                    .as_u64()
                    .or_else(|| s["tokens"].as_u64())
                    .unwrap_or(0),
                context_max: snap.max_context,
                tok_s: s["tok_s"].as_f64().unwrap_or(0.0),
            });
        }
    }

    if let Some(gpus) = v["hardware"]["gpus"].as_array() {
        if let Some(g) = gpus.first() {
            let used_mb = g["vram_used_mb"]
                .as_f64()
                .or_else(|| g["mem_used_mib"].as_f64())
                .unwrap_or(0.0);
            let total_mb = g["vram_total_mb"]
                .as_f64()
                .or_else(|| g["mem_total_mib"].as_f64())
                .unwrap_or(16384.0);
            snap.gpu = Some(GpuTelemetry {
                name: g["name"].as_str().unwrap_or("AMD Radeon GPU").to_string(),
                temp_c: g["temp_c"].as_f64().or_else(|| g["temperature"].as_f64()),
                vram_used_gib: used_mb / 1024.0,
                vram_total_gib: total_mb / 1024.0,
                power_w: g["power_w"].as_f64(),
            });
        }
    }

    snap
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_basic_metrics_json() {
        let v = serde_json::json!({
            "live": { "state": "generating", "tok_s": 142.5, "prefill_tok_s_mean": 3100.0, "queued": 1 },
            "engine": { "model": "qwen4-35b-a3b", "max_context": 262144, "expert_slots": 64, "expert_total": 128 },
            "totals": { "requests": 5, "prompt": 1000, "reused": 400, "output": 250 }
        });
        let snap = parse_metrics_value(&v);
        assert!(snap.online);
        assert_eq!(snap.state, "generating");
        assert_eq!(snap.model_name, "qwen4-35b-a3b");
        assert_eq!(snap.max_context, 262144);
        assert_eq!(snap.decode_tok_s, Some(142.5));
        assert_eq!(snap.prefill_tok_s, Some(3100.0));
        assert_eq!(snap.queued, 1);
        assert_eq!(snap.total_requests, 5);
    }
}
