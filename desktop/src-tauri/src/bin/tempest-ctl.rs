//! Headless CLI (`tempest-ctl`) sharing 100% of `tempest_desktop::core`.

use serde_json::{json, Value};
use std::path::PathBuf;
use tempest_desktop::core::{
    catalog, config, daemon_ctl, home::TempestHome, paseo, probe, python_env, runtime,
};

struct GlobalFlags {
    home: Option<PathBuf>,
    json: bool,
    rest: Vec<String>,
}

fn parse_global_flags(raw: Vec<String>) -> Result<GlobalFlags, String> {
    let mut home = None;
    let mut json_out = false;
    let mut rest = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        match raw[i].as_str() {
            "--home" => {
                let val = raw
                    .get(i + 1)
                    .ok_or_else(|| "--home requires a directory path".to_string())?;
                home = Some(PathBuf::from(val));
                i += 2;
            }
            "--json" => {
                json_out = true;
                i += 1;
            }
            other => {
                rest.push(other.to_string());
                i += 1;
            }
        }
    }
    Ok(GlobalFlags {
        home,
        json: json_out,
        rest,
    })
}

fn take_flag(args: &[String], flag: &str) -> Result<(Option<String>, Vec<String>), String> {
    let mut found = None;
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == flag {
            let v = args
                .get(i + 1)
                .ok_or_else(|| format!("{flag} requires a value"))?;
            found = Some(v.clone());
            i += 2;
        } else {
            out.push(args[i].clone());
            i += 1;
        }
    }
    Ok((found, out))
}

fn take_bool_flag(args: &[String], flag: &str) -> (bool, Vec<String>) {
    let mut found = false;
    let mut out = Vec::new();
    for a in args {
        if a == flag {
            found = true;
        } else {
            out.push(a.clone());
        }
    }
    (found, out)
}

fn emit_ok(val: Value, as_json: bool) {
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&val).unwrap_or_else(|_| "{}".into())
        );
    } else {
        println!(
            "{}",
            serde_json::to_string_pretty(&val).unwrap_or_else(|_| "{}".into())
        );
    }
}

fn emit_err(msg: &str, as_json: bool) -> ! {
    if as_json {
        let obj = json!({ "ok": false, "error": msg });
        println!("{}", serde_json::to_string_pretty(&obj).unwrap());
    } else {
        eprintln!("error: {msg}");
    }
    std::process::exit(1);
}

fn usage_value() -> Value {
    json!({
        "name": "tempest-ctl",
        "version": env!("CARGO_PKG_VERSION"),
        "global_flags": ["--home <DIR>", "--json"],
        "commands": [
            "probe",
            "config schema",
            "config get [key]",
            "config set <key> <value>",
            "model list [--refresh]",
            "model recommend [--refresh]",
            "model install <id> [--url <override>] [--sha256 <hex>]",
            "model register <local.basalt> --id <id>",
            "model remove <id>",
            "runtime status",
            "runtime install [--arch auto|rdna4|rdna3] [--rocm-mode isolated|system] [--source <zip-or-url>] [--sha256 <hex>] [--with-python]",
            "runtime install-python [--source <zip-or-url>] [--sha256 <hex>]",
            "paseo status",
            "paseo install [--dry-run] [--node-source <zip-or-url>] [--node-sha256 <hex>]",
            "paseo start [--port <u16>]",
            "paseo stop",
            "daemon start [--timeout-secs <N>]",
            "daemon status",
            "daemon stop"
        ]
    })
}

async fn run(args: &[String], home: &TempestHome) -> Result<Value, String> {
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" || args[0] == "help" {
        return Ok(usage_value());
    }

    match args[0].as_str() {
        "probe" => {
            let report = probe::run_probe(home)?;
            serde_json::to_value(report).map_err(|e| format!("serialize probe: {e}"))
        }
        "config" => {
            let sub = args.get(1).map(String::as_str).unwrap_or("");
            match sub {
                "schema" => Ok(config::config_schema()),
                "get" => {
                    let cfg = config::load_config(home)?;
                    let key = args.get(2).map(String::as_str);
                    let val = config::get_value(&cfg, key)?;
                    Ok(json!({ "ok": true, "key": key, "value": val }))
                }
                "set" => {
                    let key = args
                        .get(2)
                        .ok_or_else(|| "usage: config set <key> <value>".to_string())?;
                    let raw = args
                        .get(3)
                        .ok_or_else(|| "usage: config set <key> <value>".to_string())?;
                    let mut cfg = config::load_config(home)?;
                    let val = config::set_value(&mut cfg, key, raw)?;
                    config::save_config(home, &cfg)?;
                    Ok(json!({ "ok": true, "key": key, "value": val }))
                }
                _ => Err("usage: tempest-ctl config <schema|get|set>".into()),
            }
        }
        "model" => {
            let sub = args.get(1).map(String::as_str).unwrap_or("");
            let tail = if args.len() > 2 { &args[2..] } else { &[] };
            match sub {
                "list" => {
                    let (refresh, _) = take_bool_flag(tail, "--refresh");
                    let cfg = config::load_config(home)?;
                    let cat = if refresh {
                        let url = cfg.catalog_url.as_deref().ok_or_else(|| {
                            "No catalog_url configured; set one via `config set catalog_url <url>`".to_string()
                        })?;
                        catalog::refresh_catalog(home, url).await?
                    } else {
                        catalog::load_catalog(home)?
                    };
                    let reg = catalog::load_registry(home)?;
                    Ok(json!({
                        "ok": true,
                        "catalog": cat.models,
                        "registered": reg
                    }))
                }
                "recommend" => {
                    let (refresh, _) = take_bool_flag(tail, "--refresh");
                    let cfg = config::load_config(home)?;
                    if refresh {
                        let url = cfg.catalog_url.as_deref().ok_or_else(|| {
                            "No catalog_url configured; set one via `config set catalog_url <url>`".to_string()
                        })?;
                        let _ = catalog::refresh_catalog(home, url).await?;
                    }
                    let report = probe::run_probe(home)?;
                    Ok(json!({
                        "ok": true,
                        "hardware": report.hardware,
                        "recommendations": report.recommendations
                    }))
                }
                "install" => {
                    let (url_ovr, rest1) = take_flag(tail, "--url")?;
                    let (sha_ovr, rest2) = take_flag(&rest1, "--sha256")?;
                    let id = rest2
                        .first()
                        .ok_or_else(|| "usage: model install <id> [--url <override>] [--sha256 <hex>]".to_string())?;
                    let (reg, dl) = catalog::install_model(
                        home,
                        id,
                        url_ovr.as_deref(),
                        sha_ovr.as_deref(),
                    )
                    .await?;
                    Ok(json!({
                        "ok": true,
                        "model": reg,
                        "download": dl
                    }))
                }
                "register" => {
                    let (id_opt, rest) = take_flag(tail, "--id")?;
                    let id = id_opt
                        .ok_or_else(|| "usage: model register <local.basalt> --id <id>".to_string())?;
                    let path_s = rest
                        .first()
                        .ok_or_else(|| "usage: model register <local.basalt> --id <id>".to_string())?;
                    let reg = catalog::register_local_model(
                        home,
                        std::path::Path::new(path_s),
                        &id,
                        None,
                        "registered",
                        None,
                    )?;
                    Ok(json!({ "ok": true, "model": reg }))
                }
                "remove" => {
                    let id = tail
                        .first()
                        .ok_or_else(|| "usage: model remove <id>".to_string())?;
                    let removed = catalog::remove_model(home, id)?;
                    if !removed {
                        return Err(format!("Model id '{id}' is not registered"));
                    }
                    Ok(json!({ "ok": true, "removed": id }))
                }
                _ => Err("usage: tempest-ctl model <list|recommend|install|register|remove>".into()),
            }
        }
        "runtime" => {
            let sub = args.get(1).map(String::as_str).unwrap_or("");
            let tail = if args.len() > 2 { &args[2..] } else { &[] };
            let cfg = config::load_config(home)?;
            match sub {
                "status" => {
                    let st = runtime::inspect_runtime(home, &cfg.rocm_mode);
                    Ok(json!({ "ok": true, "runtime": st }))
                }
                "install" => {
                    let (arch_opt, r1) = take_flag(tail, "--arch")?;
                    let (mode_opt, r2) = take_flag(&r1, "--rocm-mode")?;
                    let (src_opt, r3) = take_flag(&r2, "--source")?;
                    let (sha_opt, r4) = take_flag(&r3, "--sha256")?;
                    let (with_python, _) = take_bool_flag(&r4, "--with-python");
                    let rocm_mode = mode_opt.unwrap_or_else(|| cfg.rocm_mode.clone());
                    let arch_req = arch_opt.unwrap_or_else(|| "auto".into());
                    let arch = if arch_req == "auto" {
                        let rep = probe::run_probe(home)?;
                        runtime::resolve_runtime_arch(&arch_req, &rep.hardware.arch_family)?
                    } else {
                        runtime::resolve_runtime_arch(&arch_req, "")?
                    };
                    // `--source` override wins; otherwise resolve the latest GitHub release asset.
                    let (source, release_sha) = match src_opt {
                        Some(s) => (s, None),
                        None => {
                            let asset = runtime::fetch_latest_release_asset(&arch).await?;
                            (asset.url, asset.sha256)
                        }
                    };
                    let expected_sha = sha_opt.as_deref().or(release_sha.as_deref());
                    let st = runtime::install_runtime(
                        home,
                        &arch,
                        &rocm_mode,
                        &source,
                        expected_sha,
                    )
                    .await?;
                    let mut out = json!({ "ok": true, "runtime": st, "source": source });
                    if with_python {
                        let py = python_env::install_python(home, None, None).await?;
                        out["python"] = json!(py);
                        out["runtime"] = json!(runtime::inspect_runtime(home, &rocm_mode));
                    }
                    Ok(out)
                }
                "install-python" => {
                    let (src_opt, r1) = take_flag(tail, "--source")?;
                    let (sha_opt, _) = take_flag(&r1, "--sha256")?;
                    let py = python_env::install_python(
                        home,
                        src_opt.as_deref(),
                        sha_opt.as_deref(),
                    )
                    .await?;
                    Ok(json!({ "ok": true, "python": py }))
                }
                _ => Err("usage: tempest-ctl runtime <status|install|install-python>".into()),
            }
        }
        "paseo" => {
            let sub = args.get(1).map(String::as_str).unwrap_or("");
            let tail = if args.len() > 2 { &args[2..] } else { &[] };
            match sub {
                "status" => {
                    let st = paseo::inspect_paseo(home);
                    Ok(json!({ "ok": true, "paseo": st }))
                }
                "install" => {
                    let (dry_run, r1) = take_bool_flag(tail, "--dry-run");
                    let (node_src, r2) = take_flag(&r1, "--node-source")?;
                    let (node_sha, _) = take_flag(&r2, "--node-sha256")?;
                    let res = paseo::install_paseo(
                        home,
                        dry_run,
                        node_src.as_deref(),
                        node_sha.as_deref(),
                    )
                    .await?;
                    Ok(json!({ "ok": true, "paseo": res }))
                }
                "start" => {
                    let (port_opt, _) = take_flag(tail, "--port")?;
                    let port: Option<u16> = match port_opt {
                        Some(v) => {
                            let p: u16 = v
                                .parse()
                                .map_err(|_| format!("invalid --port '{v}' (expected 1..=65535)"))?;
                            if p == 0 {
                                return Err(format!("invalid --port '{v}' (expected 1..=65535)"));
                            }
                            Some(p)
                        }
                        None => None,
                    };
                    let res = paseo::start_paseo(home, port)?;
                    Ok(json!({ "ok": true, "paseo": res }))
                }
                "stop" => {
                    let res = paseo::stop_paseo(home);
                    Ok(json!({ "ok": true, "paseo": res }))
                }
                _ => Err("usage: tempest-ctl paseo <status|install|start|stop>".into()),
            }
        }
        "daemon" => {
            let sub = args.get(1).map(String::as_str).unwrap_or("");
            let tail = if args.len() > 2 { &args[2..] } else { &[] };
            match sub {
                "start" => {
                    let (timeout_opt, _) = take_flag(tail, "--timeout-secs")?;
                    let timeout_secs: u64 = timeout_opt
                        .as_deref()
                        .unwrap_or("120")
                        .parse()
                        .map_err(|_| "invalid --timeout-secs value".to_string())?;
                    let cfg = config::load_config(home)?;
                    let st = daemon_ctl::start_daemon(home, &cfg, timeout_secs).await?;
                    Ok(json!({ "ok": true, "daemon": st }))
                }
                "status" => {
                    let st = daemon_ctl::status_daemon(home).await;
                    Ok(json!({ "ok": true, "daemon": st }))
                }
                "stop" => {
                    let st = daemon_ctl::stop_daemon(home).await?;
                    Ok(json!({ "ok": true, "daemon": st }))
                }
                "logs" => {
                    let logs = daemon_ctl::read_daemon_logs(home);
                    Ok(json!({ "ok": true, "logs": logs }))
                }
                _ => Err("usage: tempest-ctl daemon <start|status|stop|logs>".into()),
            }
        }
        other => Err(format!("unknown command '{other}' (run `tempest-ctl --help`)")),
    }
}

#[tokio::main]
async fn main() {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let gf = match parse_global_flags(raw) {
        Ok(g) => g,
        Err(e) => emit_err(&e, true),
    };
    let home = TempestHome::from_override(gf.home.as_deref());
    match run(&gf.rest, &home).await {
        Ok(v) => emit_ok(v, gf.json),
        Err(e) => emit_err(&e, gf.json),
    }
}
