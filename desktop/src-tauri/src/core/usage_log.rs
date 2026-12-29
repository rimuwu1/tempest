//! Lightweight JSONL API usage & timing logger (EasyCLIAPIProxy-style).

use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiLogEntry {
    pub ts: String,
    pub model: String,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub prompt_tps: f64,
    pub decode_tps: f64,
    pub draft_acc_pct: Option<f64>,
    pub wall_s: f64,
    pub status: u16,
}

#[derive(Debug, Clone, Default)]
pub struct UsageSummary {
    pub requests: usize,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub avg_prompt_tps: f64,
    pub avg_decode_tps: f64,
}

pub fn log_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("tempest")
        .join("usage.jsonl")
}

pub fn append_entry(entry: &ApiLogEntry) {
    let p = log_path();
    if let Some(parent) = p.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(line) = serde_json::to_string(entry) {
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&p)
        {
            let _ = writeln!(f, "{line}");
        }
    }
}

pub fn load_entries(limit: usize) -> Vec<ApiLogEntry> {
    let Ok(raw) = std::fs::read_to_string(log_path()) else {
        return vec![];
    };
    let mut rows: Vec<ApiLogEntry> = raw
        .lines()
        .filter_map(|l| serde_json::from_str::<ApiLogEntry>(l).ok())
        .collect();
    rows.reverse(); // newest first
    rows.truncate(limit);
    rows
}

pub fn summarize(entries: &[ApiLogEntry]) -> UsageSummary {
    let n = entries.len();
    if n == 0 {
        return UsageSummary::default();
    }
    let tp: u64 = entries.iter().map(|e| e.prompt_tokens).sum();
    let tc: u64 = entries.iter().map(|e| e.completion_tokens).sum();
    let pp_vals: Vec<f64> = entries
        .iter()
        .map(|e| e.prompt_tps)
        .filter(|v| *v > 0.0)
        .collect();
    let tg_vals: Vec<f64> = entries
        .iter()
        .map(|e| e.decode_tps)
        .filter(|v| *v > 0.0)
        .collect();
    let avg_pp = if pp_vals.is_empty() {
        0.0
    } else {
        pp_vals.iter().sum::<f64>() / pp_vals.len() as f64
    };
    let avg_tg = if tg_vals.is_empty() {
        0.0
    } else {
        tg_vals.iter().sum::<f64>() / tg_vals.len() as f64
    };
    UsageSummary {
        requests: n,
        total_prompt_tokens: tp,
        total_completion_tokens: tc,
        avg_prompt_tps: avg_pp,
        avg_decode_tps: avg_tg,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summarizes_usage_entries() {
        let rows = vec![
            ApiLogEntry {
                ts: "2026-12-26T12:00:00Z".into(),
                model: "qwen4-35b-a3b".into(),
                prompt_tokens: 1000,
                completion_tokens: 200,
                prompt_tps: 4000.0,
                decode_tps: 200.0,
                draft_acc_pct: Some(80.0),
                wall_s: 1.25,
                status: 200,
            },
            ApiLogEntry {
                ts: "2026-12-26T12:05:00Z".into(),
                model: "muse-glimmer-1.5-30b".into(),
                prompt_tokens: 500,
                completion_tokens: 100,
                prompt_tps: 1000.0,
                decode_tps: 100.0,
                draft_acc_pct: Some(50.0),
                wall_s: 1.5,
                status: 200,
            },
        ];
        let s = summarize(&rows);
        assert_eq!(s.requests, 2);
        assert_eq!(s.total_prompt_tokens, 1500);
        assert_eq!(s.total_completion_tokens, 300);
        assert!((s.avg_prompt_tps - 2500.0).abs() < 1e-6);
        assert!((s.avg_decode_tps - 150.0).abs() < 1e-6);
    }
}
