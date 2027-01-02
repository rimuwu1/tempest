const invoke = (...a) => {
  if (!window.__TAURI__?.core?.invoke) {
    return Promise.reject(new Error("Tauri IPC unavailable (withGlobalTauri missing)"));
  }
  return window.__TAURI__.core.invoke(...a);
};
const listen = (ev, fn) => window.__TAURI__?.event?.listen?.(ev, fn);
const $ = id => document.getElementById(id);

let state = null;
let loadedModelKey = null;
let settingsLoaded = false;
let paseoAutoStarted = false;
let lastSyncedPaseoTheme = null;
let hwPresetsData = null;
let lastDaemonLogs = null;
let lastStartupErrorShown = "";
let copyDiagTimer = null;

function switchTab(tab) {
  document.querySelectorAll("#tabs button").forEach(x => x.classList.toggle("active", x.dataset.tab === tab));
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("active", t.id === "tab-" + tab));
  if (tab === "agents") ensurePaseo(true);
  if (tab === "memory") refreshMemory();
  if (tab === "models") { loadHardwarePresets(); refreshCatalogViews(); }
  if (tab === "settings" && !engineConfigLoaded) loadEngineConfig();
}
document.querySelectorAll("#tabs button").forEach(b => b.addEventListener("click", () => switchTab(b.dataset.tab)));

async function refresh() {
  try {
    state = await invoke("get_state");
  } catch (err) {
    $("model-name").textContent = "IPC ERROR";
    $("phase").textContent = String(err.message || err);
    $("status-dot").className = "dot error";
    return;
  }
  const snap = state.snapshot || {};
  const live = state.live || {};
  const online = live.online || snap.phase === "Ready";
  const activePort = live.online ? live.port : snap.backend_port;
  const activeName = (live.online && live.model_name) ? live.model_name : (snap.model_name || "—");

  $("model-name").textContent = activeName;
  $("phase").textContent = live.online
    ? `ready · :${activePort}`
    : (snap.phase || "Idle").toLowerCase();
  $("status-dot").className = "dot " + (online ? "ready" : snap.phase === "Starting" ? "starting" : "");

  const idleEl = $("console-idle-state");
  if (idleEl) {
    const isStarting = snap.phase === "Starting";
    const startupError = snap.phase === "Error" ? (snap.last_error || snap.last_event || "Startup failed") : (snap.last_error || "");
    idleEl.hidden = online || isStarting;
    if (online) lastStartupErrorShown = "";
    if (!online && !isStarting && startupError) {
      revealStartupLogs(startupError);
    }
  }

  const frame = $("console-frame");
  const wantSrc = online && activePort
    ? `http://127.0.0.1:${activePort}/`
    : "/console/index.html";
  if (frame.getAttribute("data-src") !== wantSrc) {
    // Replace the iframe element instead of mutating src in place: WebView2 retains
    // the previous dead origin (e.g. :11436) for subresource fetches on src swaps.
    const next = document.createElement("iframe");
    next.id = "console-frame";
    next.setAttribute("data-src", wantSrc);
    next.addEventListener("load", () => {
      syncFrameTheme("console-frame", document.documentElement.dataset.theme || "dark");
    });
    next.src = wantSrc;
    frame.replaceWith(next);
  }

  if (state.settings?.theme) {
    document.documentElement.dataset.theme = state.settings.theme;
    $("theme-select").value = state.settings.theme;
    syncConsoleTheme(state.settings.theme);
  }
  applyTopbarCollapsed(Boolean(state.settings?.topbar_collapsed));
  syncIdleControls(state.settings?.idle_timeout_mins ?? 5, !settingsLoaded);

  if (!settingsLoaded && state.settings) {
    settingsLoaded = true;
    const ca = String(state.settings.close_action || "ask").toLowerCase();
    $("close-select").value = ca === "minimize" ? "Minimize" : ca === "quit" ? "Quit" : "Ask";
    $("startup-toggle").checked = Boolean(state.settings.start_with_windows);
    $("attach-model-toggle").checked = state.settings.attach_model_to_app !== false;
    const pp = $("proxy-port");
    if (pp) pp.value = String(state.settings.proxy_port ?? 11434);
    if (Array.isArray(state.settings.model_dirs)) {
      $("model-dirs").value = state.settings.model_dirs.join("\n");
    }
  }
  const ppNote = $("proxy-port-note");
  if (ppNote) {
    const envPort = state.tempest_port_env;
    const paseoPort = state.paseo_port;
    const parts = [];
    if (envPort) parts.push(`TEMPEST_PORT=${envPort} overrides`);
    else parts.push("Restart to apply");
    if (paseoPort) parts.push(`Paseo :${paseoPort}`);
    ppNote.textContent = parts.join(" · ");
  }
  if (state.models) {
    renderModels(state.models, false);
    renderModelPickerMenu(state.models);
    renderConsoleModelSelect(state.models);
  }
}

function applyTopbarCollapsed(collapsed) {
  document.body.classList.toggle("topbar-collapsed", collapsed);
  const btn = $("topbar-toggle");
  if (btn) {
    btn.textContent = collapsed ? "Expand ▾" : "Pill ▴";
    btn.title = collapsed ? "Expand full top bar" : "Collapse to floating pill";
    btn.setAttribute("aria-label", btn.title);
  }
}

function renderModelPickerMenu(models) {
  const menu = $("model-picker-menu");
  if (!menu) return;
  const idx = state?.selected_model_idx || 0;
  menu.replaceChildren();
  if (!models.length) {
    const empty = document.createElement("div");
    empty.style.cssText = "padding:8px 10px;color:var(--fg-3);font-size:12px";
    empty.textContent = "No models found";
    menu.append(empty);
    return;
  }
  models.forEach((m, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.setAttribute("role", "option");
    b.setAttribute("aria-selected", i === idx ? "true" : "false");
    if (i === idx) b.className = "selected";
    const name = document.createElement("span");
    name.textContent = m.display_name;
    name.style.cssText = "overflow:hidden;text-overflow:ellipsis;white-space:nowrap";
    const meta = document.createElement("span");
    meta.className = "meta mono";
    meta.textContent = `:${m.port}`;
    b.append(name, meta);
    b.onclick = async () => {
      closeModelPickerMenu();
      try {
        await invoke("select_model", { index: i });
        loadedModelKey = null;
        await refresh();
        if (state?.models) renderModels(state.models, true);
      } catch (err) {
        $("phase").textContent = `error: ${err}`;
        $("status-dot").className = "dot error";
      }
    };
    menu.append(b);
  });
}

function renderConsoleModelSelect(models) {
  const sel = $("console-model-select");
  if (!sel) return;
  sel.replaceChildren();
  if (!models || !models.length) {
    sel.disabled = true;
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "No models found";
    sel.append(opt);
    return;
  }
  sel.disabled = false;
  models.forEach((m, i) => {
    const opt = document.createElement("option");
    opt.value = String(i);
    opt.textContent = m.display_name;
    sel.append(opt);
  });
  const idx = state?.selected_model_idx || 0;
  sel.value = String(Math.min(Math.max(idx, 0), models.length - 1));
}

function closeModelPickerMenu() {
  const menu = $("model-picker-menu");
  const btn = $("model-picker-btn");
  if (menu) menu.hidden = true;
  if (btn) btn.setAttribute("aria-expanded", "false");
}

$("model-picker-btn").onclick = e => {
  e.stopPropagation();
  const menu = $("model-picker-menu");
  const open = menu.hidden;
  menu.hidden = !open;
  $("model-picker-btn").setAttribute("aria-expanded", String(open));
};
document.addEventListener("click", e => {
  if (!e.target.closest?.(".model-picker")) closeModelPickerMenu();
});
document.addEventListener("keydown", e => {
  if (e.key === "Escape") closeModelPickerMenu();
});
$("topbar-toggle").onclick = async () => {
  const next = !document.body.classList.contains("topbar-collapsed");
  applyTopbarCollapsed(next);
  try {
    await invoke("save_settings", { topbar_collapsed: next });
  } catch (err) {
    $("phase").textContent = `error: ${err}`;
  }
};

function renderModels(models, forceForm) {
  const idx = state?.selected_model_idx || 0;
  const listEl = $("model-list");
  listEl.replaceChildren();
  models.forEach((m, i) => {
    const b = document.createElement("button");
    b.dataset.i = String(i);
    if (i === idx) b.className = "selected";
    b.append(document.createTextNode(`${m.display_name} `));
    const meta = document.createElement("span");
    meta.className = "mono";
    meta.style.color = "var(--fg-3)";
    meta.textContent = `(${m.id} · :${m.port})`;
    b.append(meta);
    b.onclick = async () => {
      try {
        await invoke("select_model", { index: i });
        loadedModelKey = null;
        await refresh();
        if (state?.models) renderModels(state.models, true);
      } catch (err) {
        $("defaults-msg").textContent = `Select failed: ${err}`;
      }
    };
    listEl.append(b);
  });

  const sel = models[idx];
  if (!sel) return;
  const key = `${idx}:${sel.id}`;
  if (!forceForm && loadedModelKey === key) return;
  loadedModelKey = key;
  const d = state.defaults || {};
  $("f-ctx").value = d.ctx || "";
  $("f-kv").value = d.kv || "";
  $("f-budget").value = d.budget || "";
  $("f-vision").value = d.vision || "";
  $("f-spec").value = d.spec ?? sel.default_spec;
  $("f-pass-budget").checked = d.pass_budget !== false;
  $("f-env").value = JSON.stringify(d.env || {}, null, 2);
  $("f-extra-args").value = (d.extra_args || []).join("\n");
}

function daemonLogsFallbackText(fallbackError) {
  const hw = coreProbe?.hardware || {};
  const header = `GPU: ${hw.gpu_name || "Unknown GPU"} (${hw.gpu_arch || "unsupported"}) \u00b7 rocm_mode: ${coreProbe?.config?.rocm_mode || "isolated"}`;
  const parts = [header];
  if (fallbackError) parts.push("", `Error: ${fallbackError}`);
  parts.push("", "--- daemon.err (last 60) ---", "(no daemon logs available)", "", "--- daemon.out (last 60) ---", "(no daemon logs available)");
  return parts.join("\n");
}
function buildDaemonLogsBody(logs, fallbackError) {
  const parts = [];
  if (logs?.summary) parts.push(logs.summary);
  else if (logs) parts.push(`GPU: ${logs.gpu_name || "Unknown GPU"} (${logs.gpu_arch || "unsupported"}) \u00b7 rocm_mode: ${logs.rocm_mode || "isolated"}`);
  if (fallbackError) parts.push("", `Error: ${fallbackError}`);
  parts.push("", "--- daemon.err (last 60) ---", logs?.stderr_tail || "(no stderr log)", "", "--- daemon.out (last 60) ---", logs?.stdout_tail || "(no stdout log)");
  return parts.join("\n");
}
function renderStartupLogs(logs, fallbackError) {
  const details = $("console-startup-logs");
  const body = $("console-logs-body");
  if (!details || !body) return;
  lastDaemonLogs = logs || null;
  body.textContent = logs ? buildDaemonLogsBody(logs, fallbackError) : daemonLogsFallbackText(fallbackError);
  const idleEl = $("console-idle-state");
  if (idleEl) idleEl.hidden = false;
  details.hidden = false;
  details.open = true;
}
async function revealStartupLogs(fallbackError) {
  const errText = String(fallbackError || "");
  if (errText && errText === lastStartupErrorShown) return;
  lastStartupErrorShown = errText;
  try {
    const logs = await invoke("core_daemon_logs");
    if (logs && (logs.stdout_tail || logs.stderr_tail || logs.summary)) {
      renderStartupLogs(logs, fallbackError);
    } else {
      renderStartupLogs(null, fallbackError);
    }
  } catch (err) {
    renderStartupLogs(null, fallbackError || String(err));
  }
}
if ($("console-model-select")) $("console-model-select").onchange = async e => {
  const idx = Number(e.target.value);
  if (!Number.isInteger(idx) || idx < 0 || !state?.models?.length) return;
  try {
    await invoke("select_model", { index: idx });
    loadedModelKey = null;
    await refresh();
    if (state?.models) renderModels(state.models, true);
  } catch (err) {
    $("phase").textContent = `error: ${err}`;
    $("status-dot").className = "dot error";
  }
};
async function wakeModel() {
  // Commit the Console picker's selection before waking, so Wake loads the
  // model shown in #console-model-select even if its change handler has not
  // run (or failed) yet.
  try {
    const sel = $("console-model-select");
    const idx = sel ? Number(sel.value) : NaN;
    if (Number.isInteger(idx) && idx >= 0 && state?.models?.length && idx !== (state.selected_model_idx || 0)) {
      await invoke("select_model", { index: idx });
      loadedModelKey = null;
      await refresh();
    }
  } catch (err) {
    $("phase").textContent = `error: ${err}`;
    $("status-dot").className = "dot error";
    return;
  }
  const btn = $("wake-btn");
  const consoleBtn = $("console-wake-btn");
  if (btn) { btn.disabled = true; btn.textContent = "Waking…"; }
  if (consoleBtn) { consoleBtn.disabled = true; consoleBtn.textContent = "Waking…"; }
  $("phase").textContent = "starting…";
  $("status-dot").className = "dot starting";
  try {
    await invoke("wake_model");
  } catch (err) {
    $("phase").textContent = `error: ${err}`;
    $("status-dot").className = "dot error";
    if (btn) btn.title = String(err);
    await revealStartupLogs(String(err));
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = "Wake"; }
    if (consoleBtn) { consoleBtn.disabled = false; consoleBtn.textContent = "Wake"; }
  }
  await refresh();
}
$("wake-btn").onclick = wakeModel;
if ($("console-wake-btn")) $("console-wake-btn").onclick = wakeModel;
if ($("console-copy-diag")) $("console-copy-diag").onclick = async () => {
  const btn = $("console-copy-diag");
  const feedback = $("console-copy-feedback");
  const text = lastDaemonLogs
    ? [lastDaemonLogs.summary || "", "", "--- daemon.err (last 60) ---", lastDaemonLogs.stderr_tail || "", "", "--- daemon.out (last 60) ---", lastDaemonLogs.stdout_tail || ""].join("\n")
    : ($("console-logs-body")?.textContent || "");
  try {
    await navigator.clipboard.writeText(text);
  } catch (err) {
    if (feedback) feedback.textContent = "Copy failed";
    return;
  }
  btn.textContent = "Copied!";
  if (feedback) feedback.textContent = "Copied!";
  if (copyDiagTimer) clearTimeout(copyDiagTimer);
  copyDiagTimer = setTimeout(() => { btn.textContent = "Copy Diagnostics"; if (feedback) feedback.textContent = ""; }, 1500);
};
$("unload-btn").onclick = async () => {
  const btn = $("unload-btn");
  btn.disabled = true;
  btn.textContent = "Stopping…";
  try {
    await invoke("unload_model");
  } catch (err) {
    $("phase").textContent = `unload error: ${err}`;
    $("status-dot").className = "dot error";
    btn.title = String(err);
  } finally {
    btn.disabled = false;
    btn.textContent = "Unload";
  }
  await refresh();
};
function syncIdleControls(mins, syncSettingsForm) {
  const secs = String(Math.round(mins) * 60);
  const presets = new Set(["0", "300", "900", "1800"]);
  const isPreset = presets.has(secs);
  const topSel = $("idle-select");
  const topCust = $("idle-custom-top");
  if (document.activeElement !== topCust) {
    topSel.value = isPreset ? secs : "custom";
    topCust.hidden = isPreset;
    if (!isPreset) topCust.value = String(mins);
  }
  if (syncSettingsForm) {
    const sSel = $("idle-settings");
    const sCust = $("idle-custom-settings");
    sSel.value = isPreset ? secs : "custom";
    sCust.hidden = isPreset;
    if (!isPreset) sCust.value = String(mins);
  }
}

function parseCustomIdleMins(raw) {
  if (typeof raw !== "string" || raw.trim() === "") return null;
  const mins = Number(raw.trim());
  if (!Number.isFinite(mins) || !Number.isInteger(mins) || mins < 0 || mins > 1440) return null;
  return mins;
}

$("idle-select").onchange = async e => {
  const cust = $("idle-custom-top");
  if (e.target.value === "custom") {
    cust.hidden = false;
    if (!cust.value) cust.value = String(state?.settings?.idle_timeout_mins ?? 5);
    cust.focus();
    cust.select();
    return;
  }
  cust.hidden = true;
  await invoke("save_settings", { idle_timeout_secs: +e.target.value });
  await refresh();
};
$("idle-custom-top").onchange = async e => {
  const mins = parseCustomIdleMins(e.target.value);
  if (mins === null) {
    $("phase").textContent = "Invalid idle timeout: enter whole minutes 0-1440";
    $("status-dot").className = "dot error";
    return;
  }
  e.target.value = String(mins);
  await invoke("save_settings", { idle_timeout_secs: mins * 60 });
  await refresh();
};
$("idle-settings").onchange = e => {
  const cust = $("idle-custom-settings");
  if (e.target.value === "custom") {
    cust.hidden = false;
    if (!cust.value) cust.value = String(state?.settings?.idle_timeout_mins ?? 5);
    cust.focus();
  } else {
    cust.hidden = true;
  }
};

$("save-defaults").onclick = async () => {
  let env;
  try {
    env = JSON.parse($("f-env").value || "{}");
  } catch (err) {
    $("defaults-msg").textContent = `Invalid JSON env: ${err.message}`;
    return;
  }
  try {
    await invoke("save_model_defaults", {
      ctx: $("f-ctx").value.trim(),
      kv: $("f-kv").value.trim(),
      budget: $("f-budget").value.trim(),
      vision: $("f-vision").value.trim(),
      spec: +$("f-spec").value,
      pass_budget: $("f-pass-budget").checked,
      env,
      extra_args: $("f-extra-args").value.split(/\r?\n/).map(s => s.trim()).filter(Boolean),
    });
    $("defaults-msg").textContent = "Saved to settings.json";
  } catch (err) {
    $("defaults-msg").textContent = `Save failed: ${err}`;
  }
};

async function loadHardwarePresets() {
  if (hwPresetsData) {
    updatePresetButtons();
    return hwPresetsData;
  }
  try {
    hwPresetsData = await invoke("get_hardware_presets");
    const det = hwPresetsData?.detected;
    if (det && det.vram_gib > 0 && det.matched_preset_id) {
      $("preset-note").textContent = `Detected: ${det.gpu_name} (${det.vram_gib} GB VRAM / ${det.ram_gib} GB RAM). Pick VRAM & RAM size, then context level.`;
    } else if (det) {
      $("preset-note").textContent = `Could not detect GPU VRAM (${det.gpu_name}). Select VRAM and RAM manually below.`;
    }
    updatePresetButtons();
  } catch (err) {
    $("preset-note").textContent = `Could not detect hardware presets: ${err}`;
  }
  return hwPresetsData;
}

function findPresetForVram(vramChoice, ramChoice) {
  const presets = hwPresetsData?.presets || [];
  if (!presets.length) return null;
  const det = hwPresetsData?.detected;
  if (vramChoice === "auto" && (!ramChoice || ramChoice === "auto")) {
    if (!det?.matched_preset_id) return null;
    return presets.find(p => p.id === det.matched_preset_id) || null;
  }
  const v = vramChoice === "auto" ? det?.vram_gib : Number(vramChoice);
  const r = (!ramChoice || ramChoice === "auto") ? det?.ram_gib : Number(ramChoice);
  if (!v || !r) return null;
  // Strict VRAM+RAM-tier match only. 64 GB+ uses the 32 GB tier preset (no 64 GB presets exist).
  const ramTier = r >= 24 ? 32 : 16;
  return presets.find(p => p.vram_gib === v && p.ram_gib === ramTier) || null;
}

function ctxLabelFromTokens(tokens) {
  if (tokens >= 524288) return "512K";
  if (tokens >= 262144) return "256K";
  if (tokens >= 131072) return "128K";
  return "64K";
}

function updatePresetButtons() {
  const preset = findPresetForVram($("preset-vram").value, $("preset-ram").value);
  if (!preset) return;
  const recCtx = ctxLabelFromTokens(preset.recommended_ctx);
  const currentCtx = $("f-ctx").value.trim().toUpperCase();
  document.querySelectorAll("#preset-ctx-group button").forEach(b => {
    const c = b.dataset.ctx;
    b.classList.toggle("recommended", c === recCtx);
    b.classList.toggle("active", c === currentCtx);
    b.title = c === recCtx ? `Recommended for ${preset.vram_gib} GB VRAM / ${preset.ram_gib} GB RAM` : `Apply ${c} recipe for ${preset.vram_gib} GB VRAM / ${preset.ram_gib} GB RAM`;
  });
}

function stripKvDiskFlags(args) {
  const out = [];
  for (let i = 0; i < args.length; i++) {
    if (args[i] === "--kv-disk" || args[i] === "--kv-resident") {
      if (args[i + 1] && !args[i + 1].startsWith("--")) i++;
      continue;
    }
    out.push(args[i]);
  }
  return out;
}

function applyPreset(vramChoice, ramChoice, ctxChoice) {
  const preset = findPresetForVram(vramChoice, ramChoice);
  if (!preset) {
    $("preset-note").textContent = "No matching preset — select VRAM and RAM manually.";
    return;
  }
  const ctx = ctxChoice || ctxLabelFromTokens(preset.recommended_ctx);
  const selModel = (state?.models || [])[state?.selected_model_idx || 0];
  const isGlimmer = String(selModel?.id || "").toLowerCase().includes("glimmer");

  const existingArgs = $("f-extra-args").value.split(/\r?\n/).map(s => s.trim()).filter(Boolean);
  let extraArgs = stripKvDiskFlags(existingArgs);
  let kv = preset.kv_format;
  let spec = isGlimmer ? preset.spec_glimmer : preset.spec_qwen;

  if (ctx === "512K") {
    kv = preset.vram_gib >= 24 ? "nvfp4" : "q4_0";
    spec = isGlimmer ? Math.min(preset.spec_glimmer, 16) : Math.min(preset.spec_qwen, 8);
    if (preset.vram_gib < 24) {
      extraArgs.push("--kv-disk", "auto", "--kv-resident", "auto");
    }
  }

  $("f-ctx").value = ctx;
  $("f-kv").value = kv;
  $("f-budget").value = String(preset.resident_budget_gib);
  $("f-vision").value = preset.vision_mode;
  $("f-spec").value = String(spec);
  $("f-pass-budget").checked = !isGlimmer;
  $("f-extra-args").value = extraArgs.join("\n");
  $("preset-note").textContent = `${preset.label} · ${ctx} (${kv}, budget ${preset.resident_budget_gib} GiB, spec ${spec}) — Unsaved, click Save Default to persist.`;
  $("defaults-msg").textContent = "Preset applied (unsaved)";
  updatePresetButtons();
}

function onHardwarePresetSelectChange() {
  updatePresetButtons();
  const preset = findPresetForVram($("preset-vram").value, $("preset-ram").value);
  if (preset) {
    $("preset-note").textContent = `${preset.label} · Recommended: ${ctxLabelFromTokens(preset.recommended_ctx)}. ${preset.notes}`;
  }
}
$("preset-vram").onchange = onHardwarePresetSelectChange;
$("preset-ram").onchange = onHardwarePresetSelectChange;
document.querySelectorAll("#preset-ctx-group button").forEach(b => {
  b.onclick = async () => {
    await loadHardwarePresets();
    applyPreset($("preset-vram").value, $("preset-ram").value, b.dataset.ctx);
  };
});
$("preset-auto-btn").onclick = async () => {
  await loadHardwarePresets();
  $("preset-vram").value = "auto";
  $("preset-ram").value = "auto";
  applyPreset("auto", "auto", null);
};

function fmtGib1(v) {
  return Number.isFinite(Number(v)) ? `${Math.round(Number(v) * 10) / 10} GiB` : "—";
}
function parseFitThresholds(fit) {
  // Prefer explicit fields when present; otherwise parse the backend's
  // reason string, which embeds the same min / recommended values.
  const num = v => (Number.isFinite(Number(v)) && Number(v) > 0 ? Number(v) : null);
  const t = {
    minVram: num(fit?.min_vram_gib), minRam: num(fit?.min_ram_gib),
    recVram: num(fit?.recommended_vram_gib), recRam: num(fit?.recommended_ram_gib),
  };
  const reason = String(fit?.reason || "");
  let m = reason.match(/min\s+(\d+)\s*\/\s*(\d+)\s*GiB/i);
  if (m) { t.minVram ??= Number(m[1]); t.minRam ??= Number(m[2]); }
  m = reason.match(/recommended\s+(\d+)\s*\/\s*(\d+)\s*GiB/i);
  if (m) { t.recVram ??= Number(m[1]); t.recRam ??= Number(m[2]); }
  m = reason.match(/Needs at least\s+(\d+)\s*GiB VRAM\s*\/\s*(\d+)\s*GiB RAM/i);
  if (m) { t.minVram ??= Number(m[1]); t.minRam ??= Number(m[2]); }
  return t;
}
function updateMemoryFitDiag(s) {
  const elDiag = $("memory-fit-diag");
  if (!elDiag) return;
  if (!s || s.error) { elDiag.textContent = s?.error ? `Model fit: unavailable (${s.error})` : "Model fit: unavailable — refresh memory first."; return; }
  const selected = (state?.models || [])[state?.selected_model_idx || 0];
  if (!selected) { elDiag.textContent = "Model fit: no model selected — pick one in the top bar or Console."; return; }
  const fit = (coreProbe?.recommendations || []).find(r => r.id === selected.id || r.name === selected.display_name) || null;
  const t = parseFitThresholds(fit);
  const totalRam = Number.isFinite(Number(s.ram_total_gib)) ? s.ram_total_gib : null;
  const freeRam = totalRam != null && Number.isFinite(Number(s.ram_used_gib)) ? totalRam - s.ram_used_gib : null;
  const totalVram = coreProbe?.hardware?.vram_gib || (coreProbe?.hardware?.vram_mib ? coreProbe.hardware.vram_mib / 1024 : null);
  const freeVram = totalVram && Number.isFinite(Number(s.adapter_vram_mib)) ? totalVram - s.adapter_vram_mib / 1024 : null;
  const sizeGib = Number.isFinite(Number(selected.size_gib)) ? Number(selected.size_gib) : null;
  // Catalog min_ram_gib / recommended_ram_gib are TOTAL system RAM requirements,
  // not live free RAM; compare free RAM against the expected resident budget.
  const needTotalRam = t.minRam;
  const needFreeVram = t.minVram || (sizeGib != null ? Math.min(sizeGib, totalVram || sizeGib) : null);
  const needFreeRam = Number.isFinite(Number(fit?.resident_budget_gib))
    ? Number(fit.resident_budget_gib)
    : (sizeGib != null && needFreeVram != null && sizeGib > needFreeVram ? Math.min(12, Math.ceil(sizeGib - needFreeVram)) : 2);
  const name = selected.display_name || selected.id;
  const shortVram = (needFreeVram != null && freeVram != null) ? Math.max(0, needFreeVram - freeVram) : 0;
  const shortRam = (needFreeRam != null && freeRam != null) ? Math.max(0, needFreeRam - freeRam) : 0;
  const shortTotalRam = (needTotalRam != null && totalRam != null) ? Math.max(0, needTotalRam - totalRam) : 0;
  const freeText = `free ${freeVram != null ? fmtGib1(freeVram) : "?"} VRAM / ${freeRam != null ? fmtGib1(freeRam) : "?"} RAM`;
  const isTooLarge = fit?.fit === "too_large" || fit?.fit === "TooLarge";
  const isTightFit = fit?.fit === "fits_tight" || fit?.fit === "FitsTight";
  if (isTooLarge || shortVram > 0 || shortRam > 0 || shortTotalRam > 0) {
    const needs = [];
    if (shortVram > 0) needs.push(`free ~${fmtGib1(shortVram)} more VRAM`);
    if (shortRam > 0) needs.push(`free ~${fmtGib1(shortRam)} more RAM`);
    if (shortTotalRam > 0) needs.push(`system needs >= ${fmtGib1(needTotalRam)} total RAM`);
    if (!needs.length && isTooLarge) needs.push(`needs at least ${t.minVram ? fmtGib1(t.minVram) : "?"} VRAM / ${t.minRam ? fmtGib1(t.minRam) : "?"} total RAM`);
    elDiag.textContent = `Tight / likely spill: ${name} — ${needs.join(" and ")} (${freeText}).`;
    return;
  }
  const belowRec = (t.recVram != null && freeVram != null && freeVram < t.recVram - 2) || (t.recRam != null && totalRam != null && totalRam < t.recRam);
  if (isTightFit || belowRec) {
    elDiag.textContent = `Tight: ${name} fits, but only just (${freeText})${fit?.reason ? ` — ${fit.reason}` : ""}.`;
    return;
  }
  elDiag.textContent = `Ready: ${name} fits cleanly (${freeText}).`;
}
async function refreshMemory() {
  try {
    if (!coreProbe) { try { await loadCoreProbe(); } catch (_) { /* diagnostic falls back to selected model size */ } }
    const s = await invoke("get_memory_snapshot");
    $("memory-summary").textContent = `RAM ${s.ram_used_gib.toFixed(1)}/${s.ram_total_gib.toFixed(1)} GiB · VRAM ${s.adapter_vram_mib} MiB ${s.error || ""}`;
    const tbody = $("memory-rows");
    tbody.replaceChildren();
    (s.processes || []).forEach(p => {
      const tr = document.createElement("tr");
      const tdCheck = document.createElement("td");
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.dataset.pid = String(p.pid);
      cb.dataset.name = String(p.name);
      cb.disabled = p.tier === "Critical";
      tdCheck.append(cb);

      const tdName = document.createElement("td");
      tdName.textContent = String(p.name);

      const tdPid = document.createElement("td");
      tdPid.className = "mono";
      tdPid.textContent = String(p.pid);

      const tdVram = document.createElement("td");
      tdVram.className = "mono";
      tdVram.textContent = String(p.vram_mib);

      const tdTier = document.createElement("td");
      tdTier.textContent = String(p.tier);

      tr.append(tdCheck, tdName, tdPid, tdVram, tdTier);
      tbody.append(tr);
    });
    updateMemoryFitDiag(s);
  } catch (err) {
    $("memory-summary").textContent = `Error: ${err}`;
    updateMemoryFitDiag(null);
  }
}
$("memory-refresh").onclick = refreshMemory;
let adminCmdCopyTimer = null;
function hideAdminCmdModal() {
  const modal = $("admin-cmd-modal");
  if (!modal) return;
  modal.classList.remove("open");
  modal.hidden = true;
}
async function copyAdminCmd() {
  const btn = $("admin-cmd-copy");
  const text = $("admin-cmd-text")?.value || "";
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
  } catch (err) {
    if (btn) btn.textContent = "Copy failed";
    return;
  }
  if (btn) {
    btn.textContent = "Copied";
    if (adminCmdCopyTimer) clearTimeout(adminCmdCopyTimer);
    adminCmdCopyTimer = setTimeout(() => { if (btn) btn.textContent = "Copy Command"; }, 1500);
  }
}
function showAdminCmdModal(command, failedElevated) {
  const modal = $("admin-cmd-modal");
  const textEl = $("admin-cmd-text");
  const explainEl = $("admin-cmd-explain");
  if (!modal || !textEl) return;
  const names = (failedElevated || []).map(entry => Array.isArray(entry) ? String(entry[1] || "") : String(entry?.name || "")).filter(Boolean);
  const restartable = names.filter(n => ["dwm", "explorer", "radeonsoftware", "amdrsserv"].includes(n.toLowerCase()));
  let explain = "Some selected apps would not close normally, so they still hold GPU memory. Run the exact command below in an elevated (Run as administrator) PowerShell terminal, then come back and refresh.";
  if (restartable.length) {
    explain += ` These include Windows / GPU background helpers (${restartable.join(", ")}) — running it in an elevated (Administrator) PowerShell terminal restarts them cleanly to reclaim VRAM${restartable.some(n => n.toLowerCase() === "dwm") ? " (dwm may briefly flicker the screen)" : ""}.`;
  }
  if (explainEl) explainEl.textContent = explain;
  textEl.value = command;
  modal.hidden = false;
  modal.classList.add("open");
  // Auto-copy so the command is ready to paste; never block the modal on it.
  try { navigator.clipboard?.writeText(command)?.catch(() => {}); } catch (_) { /* clipboard unavailable */ }
}
if ($("admin-cmd-copy")) $("admin-cmd-copy").addEventListener("click", copyAdminCmd);
if ($("admin-cmd-done")) $("admin-cmd-done").addEventListener("click", () => { hideAdminCmdModal(); refreshMemory(); });
$("memory-close").onclick = async () => {
  const targets = [...document.querySelectorAll("#memory-rows input:checked")].map(c => [+c.dataset.pid, c.dataset.name]);
  const r = await invoke("close_vram_apps", { targets });
  if (r?.admin_command) {
    showAdminCmdModal(r.admin_command, r.failed_elevated);
    return;
  }
  refreshMemory();
};

async function ensurePaseo(autoStart) {
  const barEl = document.querySelector("#tab-agents .paseo-bar");
  const stEl = $("paseo-status");
  const btn = $("paseo-action");
  const frame = $("paseo-frame");
  const install = $("paseo-install");
  stEl.classList.remove("err");
  barEl?.classList.add("has-issue");
  let p;
  try {
    p = await invoke("get_paseo_status");
  } catch (err) {
    stEl.textContent = `Paseo status error: ${err}`;
    stEl.classList.add("err");
    return;
  }
  if (!p.installed) {
    stEl.textContent = "Paseo CLI not found";
    install.hidden = false;
    frame.hidden = true;
    btn.textContent = "Re-check";
    btn.onclick = () => ensurePaseo(false);
    return;
  }
  install.hidden = true;
  if (!p.running && autoStart && !paseoAutoStarted) {
    paseoAutoStarted = true;
    stEl.textContent = `Starting Paseo on :${p.port}…`;
    btn.disabled = true;
    try {
      p = await invoke("start_paseo");
    } catch (err) {
      btn.disabled = false;
      stEl.textContent = `Paseo failed: ${err}`;
      stEl.classList.add("err");
      btn.textContent = "Retry Paseo";
      btn.onclick = () => { paseoAutoStarted = false; ensurePaseo(true); };
      return;
    }
    btn.disabled = false;
  }
  if (p.running) {
    barEl?.classList.remove("has-issue");
    stEl.textContent = `Paseo running at ${p.web_url}`;
    if (frame.getAttribute("data-src") !== p.web_url) {
      frame.setAttribute("data-src", p.web_url);
      frame.src = p.web_url;
    }
    frame.hidden = false;
    btn.textContent = "Stop Paseo";
    btn.onclick = async () => {
      try {
        await invoke("stop_paseo");
        paseoAutoStarted = false;
        ensurePaseo(false);
      } catch (err) {
        stEl.textContent = `Stop failed: ${err}`;
        stEl.classList.add("err");
      }
    };
  } else {
    stEl.textContent = p.note || "Paseo installed, not running";
    frame.hidden = true;
    btn.textContent = "Start Paseo";
    btn.onclick = () => { paseoAutoStarted = false; ensurePaseo(true); };
  }
}

function syncFrameTheme(id, theme) {
  const f = $(id);
  if (!f) return;
  try {
    f.contentWindow?.postMessage({ type: "tempest-theme", theme }, "*");
  } catch (err) {
    console.error("Failed to sync frame theme:", err);
  }
}
function syncConsoleTheme(theme) {
  syncFrameTheme("console-frame", theme);
  const paseoFrame = $("paseo-frame");
  if (paseoFrame && !paseoFrame.hidden && theme !== lastSyncedPaseoTheme) {
    lastSyncedPaseoTheme = theme;
    syncFrameTheme("paseo-frame", theme);
  }
}
$("console-frame").addEventListener("load", () => {
  syncFrameTheme("console-frame", document.documentElement.dataset.theme || "dark");
});
$("paseo-frame").addEventListener("load", () => { const t = document.documentElement.dataset.theme || "dark"; lastSyncedPaseoTheme = t; syncFrameTheme("paseo-frame", t); });
window.addEventListener("message", e => {
  if (e.source !== $("paseo-frame")?.contentWindow && e.source !== $("console-frame")?.contentWindow) return;
  if (!e.data || typeof e.data !== "object") return;
  if (e.data.type === "tempest-open-external" && typeof e.data.url === "string") {
    invoke("open_external_url", { url: e.data.url }).catch(err => {
      const stEl = $("paseo-status");
      if (stEl) {
        stEl.textContent = `Open link failed: ${err}`;
        stEl.classList.add("err");
      }
    });
  }
});
$("theme-select").onchange = async e => {
  const prev = document.documentElement.dataset.theme || "dark";
  document.documentElement.dataset.theme = e.target.value;
  syncConsoleTheme(e.target.value);
  try {
    await invoke("save_settings", { theme: e.target.value });
    $("settings-msg").textContent = "Saved";
  } catch (err) {
    document.documentElement.dataset.theme = prev;
    e.target.value = prev;
    syncConsoleTheme(prev);
    $("settings-msg").textContent = `Failed: ${err}`;
  }
};
$("close-select").onchange = async e => {
  try {
    await invoke("save_settings", { close_action: e.target.value });
    $("settings-msg").textContent = "Saved";
    await refresh();
  } catch (err) {
    $("settings-msg").textContent = `Failed: ${err}`;
  }
};
$("startup-toggle").onchange = async e => {
  const want = e.target.checked;
  try {
    await invoke("save_settings", { start_with_windows: want });
    $("settings-msg").textContent = "Saved";
    await refresh();
  } catch (err) {
    e.target.checked = !want;
    $("settings-msg").textContent = `Failed: ${err}`;
  }
};
$("attach-model-toggle").onchange = async e => {
  const want = e.target.checked;
  try {
    await invoke("save_settings", { attach_model_to_app: want });
    $("settings-msg").textContent = "Saved";
    await refresh();
  } catch (err) {
    e.target.checked = !want;
    $("settings-msg").textContent = `Failed: ${err}`;
  }
};
$("save-settings").onclick = async () => {
  try {
    let idleSecs;
    if ($("idle-settings").value === "custom") {
      const mins = parseCustomIdleMins($("idle-custom-settings").value);
      if (mins === null) {
        $("settings-msg").textContent = "Invalid idle timeout: enter whole minutes 0-1440";
        return;
      }
      idleSecs = mins * 60;
    } else {
      idleSecs = +$("idle-settings").value;
    }
    const rawPort = $("proxy-port")?.value?.trim() ?? "";
    const portNum = Number(rawPort);
    if (!rawPort || !Number.isInteger(portNum) || portNum < 1 || portNum > 65535) {
      $("settings-msg").textContent = "Invalid proxy port: enter a whole number 1-65535";
      return;
    }
    await invoke("save_settings", {
      close_action: $("close-select").value,
      idle_timeout_secs: idleSecs,
      start_with_windows: $("startup-toggle").checked,
      attach_model_to_app: $("attach-model-toggle").checked,
      proxy_port: portNum,
      model_dirs: $("model-dirs").value.split(/\r?\n/).map(s => s.trim()).filter(Boolean),
    });
    $("settings-msg").textContent = "Saved (restart Tempest if port changed)";
    await refresh();
  } catch (err) {
    $("settings-msg").textContent = `Failed: ${err}`;
  }
};
$("rescan-btn").onclick = async () => {
  await invoke("rescan_models");
  loadedModelKey = null;
  refresh();
};
const getCurrentWin = () => window.__TAURI__?.window?.getCurrentWindow?.();
$("win-min")?.addEventListener("click", () => getCurrentWin()?.minimize());
$("win-max")?.addEventListener("click", () => getCurrentWin()?.toggleMaximize());
$("win-close")?.addEventListener("click", () => getCurrentWin()?.close());
$("titlebar")?.addEventListener("dblclick", e => {
  if (!e.target.closest?.("button")) getCurrentWin()?.toggleMaximize();
});

$("modal-cancel").onclick = () => $("close-modal").classList.remove("open");
$("modal-tray").onclick = async () => {
  if ($("dont-ask").checked) await invoke("save_settings", { close_action: "Minimize" });
  await invoke("hide_to_tray");
  $("close-modal").classList.remove("open");
};
$("modal-quit").onclick = async () => {
  if ($("dont-ask").checked) await invoke("save_settings", { close_action: "Quit" });
  await invoke("quit_app");
};
if (listen) {
  listen("tempest-close-requested", () => $("close-modal").classList.add("open"));
}
let pollTimer = null;
function startPolling() {
  if (pollTimer !== null) return;
  pollTimer = setInterval(() => {
    if (!document.hidden) refresh();
  }, 3000);
}
function stopPolling() {
  if (pollTimer !== null) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
}
document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    stopPolling();
  } else {
    refresh();
    startPolling();
  }
});
refresh();
if (!document.hidden) startPolling();

/* ------------------------------------------------------------------ */
/* Step 2B: core_* Tauri commands — thin UI over tempest_desktop::core */
/* ------------------------------------------------------------------ */
function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function el(tag, text, cls) {
  const n = document.createElement(tag);
  if (text != null) n.textContent = String(text);
  if (cls) n.className = cls;
  return n;
}
function fmtBytes(n) {
  if (!Number.isFinite(n) || n < 0) return "—";
  if (n < 1024) return `${n} B`;
  const units = ["KiB", "MiB", "GiB", "TiB"];
  let v = n / 1024, i = 0;
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
  return `${v.toFixed(v >= 10 ? 0 : 1)} ${units[i]}`;
}
function fmtGiB(v) { return `${Number(v ?? 0).toFixed(v != null && Math.abs(v % 1) > 0.001 ? 1 : 0)} GiB`; }
function fitLabel(fit) {
  if (fit === "fits_tight" || fit === "FitsTight") return "Fits Tight";
  if (fit === "too_large" || fit === "TooLarge") return "Too Large";
  return "Recommended";
}
function fitBadgeClass(fit) {
  if (fit === "fits_tight" || fit === "FitsTight") return "badge badge-warn";
  if (fit === "too_large" || fit === "TooLarge") return "badge badge-err";
  return "badge badge-ok";
}
function paseoStrategyLabel(strategy) {
  switch (String(strategy || "").toLowerCase()) {
    case "already_installed": return "already installed";
    case "use_system_npm":
    case "system_npm": return "system npm";
    case "install_portable_node":
    case "portable_node": return "portable Node";
    default: return strategy ? String(strategy) : "unknown";
  }
}
function ipcUnavailable(err) {
  return !window.__TAURI__ || String(err || "").includes("Tauri IPC unavailable");
}

let coreProbe = null;
let engineConfigLoaded = false;
let onboardingChecked = false;
let runtimeListenerRegistered = false;
let downloadListenerRegistered = false;
let autoRuntimeBusy = false;
const downloadUIs = new Map(); // id -> Set<{ fill, status, downloadBtn, cancelBtn }>
let catalogHfRepos = null; // Map<id, hf_repo> from core_catalog_list (ModelFit has no hf_repo)
let catalogHfReposPromise = null;

async function loadCoreProbe() {
  try {
    coreProbe = await invoke("core_probe");
  } catch (err) {
    if (ipcUnavailable(err)) coreProbe = null;
    throw err;
  }
  renderOnboardingProbe(coreProbe);
  return coreProbe;
}

function setOnboardingStep(step) {
  const isTour = step === "tour";
  const setupBtn = $("ob-step-setup");
  const tourBtn = $("ob-step-tour");
  const setupPane = $("ob-pane-setup");
  const tourPane = $("ob-pane-tour");
  if (setupBtn) { setupBtn.classList.toggle("active", !isTour); setupBtn.setAttribute("aria-selected", String(!isTour)); }
  if (tourBtn) { tourBtn.classList.toggle("active", isTour); tourBtn.setAttribute("aria-selected", String(isTour)); }
  if (setupPane) setupPane.hidden = isTour;
  if (tourPane) tourPane.hidden = !isTour;
}
function showOnboarding() {
  const modal = $("onboarding-modal");
  if (!modal) return;
  setOnboardingStep("setup");
  modal.hidden = false;
  modal.classList.add("open");
  loadCoreProbe().then(() => refreshCatalogViews()).catch(err => {
    const s = $("ob-paseo-status");
    if (s) s.textContent = `Probe failed: ${err}`;
  });
}
function hideOnboarding() {
  const modal = $("onboarding-modal");
  if (!modal) return;
  modal.classList.remove("open");
  modal.hidden = true;
}
async function maybeShowOnboarding() {
  if (onboardingChecked) return;
  onboardingChecked = true;
  try {
    const probe = await loadCoreProbe();
    // Already-configured users: at least one discovered model AND a working
    // runtime means no blocking Welcome modal on launch.
    const hasModel = Boolean(
      (probe?.registered_models || []).length > 0
      || (probe?.recommendations || []).some(r => r.installed)
      || (state?.models || []).length > 0
    );
    // A detected system ROCm install alone does not satisfy runtime readiness:
    // only count it when the user has explicitly opted into rocm_mode "system".
    const hasRuntime = Boolean(
      probe?.runtime?.installed
      || (probe?.system_rocm_path && probe?.config?.rocm_mode === "system")
      || state?.live?.online
      || state?.snapshot?.phase === "Ready"
    );
    if (hasModel && hasRuntime) return;
    // Model present but runtime/Python still missing: handle silently in
    // the background instead of trapping the user in the modal.
    if (hasModel) { ensureRuntimeInBackground().catch(() => {}); return; }
    showOnboarding();
  } catch (err) {
    console.warn("Onboarding probe failed:", err);
  }
}

function renderOnboardingProbe(probe) {
  if (!probe) return;
  const hw = probe.hardware || {};
  const paseo = probe.paseo || {};
  const set = (id, text) => { const n = $(id); if (n) n.textContent = text; };
  set("ob-gpu", hw.gpu_name || "Unknown GPU");
  set("ob-arch", [hw.gpu_arch, hw.arch_family].filter(Boolean).join(" · ") || "—");
  set("ob-vram", `${hw.vram_gib ?? "—"} GiB (${hw.vram_mib ?? 0} MiB)`);
  const usable = hw.ram_usable_mib != null ? Math.round(hw.ram_usable_mib / 1024) : null;
  set("ob-ram", `${usable ?? "—"} / ${hw.ram_gib ?? "—"} GiB`);
  const paseoEl = $("ob-paseo");
  if (paseoEl) {
    const detail = paseo.installed
      ? `connected (${paseoStrategyLabel(paseo.strategy)})${paseo.paseo_binary ? ` · ${paseo.paseo_binary}` : ""}`
      : `not installed (${paseoStrategyLabel(paseo.strategy)})`;
    paseoEl.textContent = paseo.installed ? "Connected" : detail;
    paseoEl.title = detail;
  }
  const installBtn = $("ob-install-paseo");
  if (installBtn) {
    if (paseo.installed) {
      installBtn.classList.remove("primary");
      installBtn.disabled = true;
      installBtn.textContent = "Connected";
    } else {
      installBtn.classList.add("primary");
      installBtn.disabled = false;
      installBtn.textContent = "Install / Connect Paseo";
    }
  }
  const ps = $("ob-paseo-status");
  if (ps && !ps.dataset.busy) ps.textContent = paseo.installed ? "" : `Will install via ${paseoStrategyLabel(paseo.strategy)}.`;
}

// Runtime setup is automatic behind the scenes:
// - If an isolated or system runtime already exists, reuse it silently.
// - Otherwise download a temporary isolated copy under %LOCALAPPDATA%\Tempest\
//   (removed automatically by the uninstaller).
async function ensureRuntimeInBackground() {
  if (autoRuntimeBusy) return true;
  let probe = coreProbe;
  if (!probe) {
    try { probe = await loadCoreProbe(); } catch (_) { probe = null; }
  }
  if (probe?.runtime?.installed) return true;
  // Never auto-switch to system ROCm: mismatched Windows ROCm versions can
  // crash HIP/rocBLAS at launch. Only reuse a detected system install when
  // the user has explicitly opted into rocm_mode "system" in Settings.
  // Otherwise fall through to isolated auto-setup, leaving rocm_mode as-is.
  if (probe?.config?.rocm_mode === "system" && probe?.system_rocm_path) return true;
  autoRuntimeBusy = true;
  const wrap = $("ob-runtime-wrap");
  const status = $("ob-runtime-status");
  const fill = $("ob-runtime-progress");
  if (wrap) wrap.hidden = false;
  if (status) { status.dataset.busy = "1"; status.textContent = "Setting up temporary runtime…"; }
  if (fill) { fill.className = "progress-fill indeterminate"; fill.style.width = ""; }
  try {
    await invoke("core_runtime_install", { arch: null, rocm_mode: "isolated", source: null, sha256: null });
    if (status) status.textContent = "Runtime ready.";
    if (fill) { fill.className = "progress-fill done"; fill.style.width = "100%"; }
    await loadCoreProbe();
    return true;
  } catch (err) {
    if (status) status.textContent = `Auto-setup failed: ${err}`;
    if (fill) { fill.className = "progress-fill error"; fill.style.width = "0%"; }
    return false;
  } finally {
    autoRuntimeBusy = false;
    if (status) delete status.dataset.busy;
  }
}

async function installPaseoFromUI() {
  const btn = $("ob-install-paseo");
  const status = $("ob-paseo-status");
  if (!btn || btn.disabled) return;
  btn.disabled = true;
  if (status) { status.dataset.busy = "1"; status.textContent = "Installing / connecting Paseo…"; }
  try {
    const res = await invoke("core_paseo_install", { dry_run: false });
    if (status) status.textContent = `Paseo: ${paseoStrategyLabel(res?.strategy)} — ${res?.note || (res?.installed_binary || "ready")}`;
    await loadCoreProbe();
    await ensureRuntimeInBackground();
  } catch (err) {
    if (status) status.textContent = `Paseo setup failed: ${err}`;
  } finally {
    btn.disabled = false;
    if (status) delete status.dataset.busy;
  }
}

function registerRuntimeProgressListener() {
  if (runtimeListenerRegistered) return;
  runtimeListenerRegistered = true;
  const unlisten = listen("core://runtime-progress", ev => {
    const p = ev?.payload || {};
    const wrap = $("ob-runtime-wrap");
    const status = $("ob-runtime-status");
    const fill = $("ob-runtime-progress");
    if (wrap) wrap.hidden = false;
    if (status) {
      status.dataset.busy = "1";
      status.textContent = p.error ? String(p.error) : (p.message || `Stage: ${p.stage || "working"}`);
    }
    if (fill) {
      fill.className = "progress-fill" + (p.error ? " error" : p.done ? " done" : " indeterminate");
      fill.style.width = p.done ? "100%" : "";
    }
    if (p.done) {
      if (status) delete status.dataset.busy;
      if (!p.error) loadCoreProbe().catch(() => {});
    }
  });
  if (unlisten && typeof unlisten.then === "function") unlisten.catch(() => {});
}

async function loadCatalogHfRepos() {
  if (catalogHfRepos) return catalogHfRepos;
  if (catalogHfReposPromise) return catalogHfReposPromise;
  catalogHfReposPromise = (async () => {
    try {
      const cat = await invoke("core_catalog_list");
      const map = new Map();
      (cat?.models || []).forEach(m => {
        if (m?.id && typeof m.hf_repo === "string" && m.hf_repo.trim()) map.set(m.id, m.hf_repo.trim());
      });
      catalogHfRepos = map;
      return map;
    } catch {
      catalogHfReposPromise = null;
      return new Map();
    }
  })();
  return catalogHfReposPromise;
}

/* Shared catalog renderer (Onboarding + Models tab) */
function renderCatalogRows(container, fits, hfReposById) {
  if (!container) return;
  container.replaceChildren();
  if (!fits || !fits.length) {
    container.append(el("p", "No catalog recommendations available.", "preset-note"));
    return;
  }
  fits.forEach(fit => {
    const row = el("div", null, "catalog-row");
    const left = el("div");
    left.append(el("div", fit.name || fit.id, "catalog-name"));
    const badges = el("div", null, "catalog-meta");
    badges.append(el("span", fitLabel(fit.fit), fitBadgeClass(fit.fit)));
    badges.append(el("span", String(fit.tier || "compatible"), fit.tier === "verified" ? "badge badge-accent" : "badge"));
    badges.append(el("span", `${fit.quant || ""} · ${fmtGiB(fit.size_gib)} · budget ${fit.resident_budget_gib ?? "—"} GiB`, "mono"));
    if (fit.installed) badges.append(el("span", "installed", "badge badge-ok"));
    left.append(badges);
    row.append(left);
    const mid = el("div");
    mid.append(el("div", fit.reason || "", "catalog-reason"));
    mid.append(el("div", `kv ${fit.recommended_kv || "—"} · ctx ${fit.recommended_context ?? "—"} · spec ${fit.recommended_spec ?? "—"}`, "mono"));
    row.append(mid);
    const actions = el("div", null, "catalog-actions");
    const bar = el("div", null, "progress");
    const fill = el("div", null, "progress-fill");
    bar.append(fill);
    const dlBtn = el("button", fit.installed ? "Installed" : "Download", "primary");
    dlBtn.type = "button";
    dlBtn.disabled = Boolean(fit.installed);
    const cancelBtn = el("button", "Cancel");
    cancelBtn.type = "button";
    cancelBtn.hidden = true;
    const status = el("span", "", "catalog-status mono");
    dlBtn.addEventListener("click", () => startDownload(fit.id, { fill, status, downloadBtn: dlBtn, cancelBtn }));
    cancelBtn.addEventListener("click", () => cancelDownload(fit.id));
    let hfRepo = "";
    if (typeof fit.hf_repo === "string" && fit.hf_repo.trim()) hfRepo = fit.hf_repo.trim();
    else if (hfReposById instanceof Map) hfRepo = hfReposById.get(fit.id) || "";
    else if (hfReposById && typeof hfReposById === "object") hfRepo = hfReposById[fit.id] || "";
    let hfBtn = null;
    if (hfRepo) {
      hfBtn = el("button", "HF \u2197", "hf-link");
      hfBtn.type = "button";
      hfBtn.title = `https://huggingface.co/${hfRepo}`;
      hfBtn.setAttribute("aria-label", `Open ${fit.name || fit.id} on Hugging Face`);
      hfBtn.addEventListener("click", async () => {
        try {
          await invoke("open_external_url", { url: `https://huggingface.co/${hfRepo}` });
        } catch (err) {
          status.textContent = `Open Hugging Face failed: ${err}`;
        }
      });
    }
    actions.append(dlBtn);
    if (hfBtn) actions.append(hfBtn);
    actions.append(cancelBtn, bar, status);
    row.append(actions);
    container.append(row);
    if (!fit.installed) {
      if (!downloadUIs.has(fit.id)) downloadUIs.set(fit.id, new Set());
      downloadUIs.get(fit.id).add({ fill, status, downloadBtn: dlBtn, cancelBtn });
    }
  });
}
function renderRegisteredRows(container, registered) {
  if (!container) return;
  container.replaceChildren();
  if (!registered || !registered.length) {
    container.append(el("p", "No registered models yet.", "preset-note"));
    return;
  }
  registered.forEach(m => {
    const row = el("div", null, "registered-row");
    const grow = el("div", null, "grow");
    grow.append(el("div", m.name || m.id, "catalog-name"));
    grow.append(el("div", `${m.id} · ${fmtGiB(m.size_gib)} · ${m.source || "registered"}`, "mono"));
    const removeBtn = el("button", "Remove", "danger");
    removeBtn.type = "button";
    removeBtn.addEventListener("click", async () => {
      removeBtn.disabled = true;
      try {
        await invoke("core_model_remove", { id: m.id });
        await refreshCatalogViews();
      } catch (err) {
        grow.append(el("div", `Remove failed: ${err}`, "field-error"));
        removeBtn.disabled = false;
      }
    });
    row.append(grow, removeBtn);
    container.append(row);
  });
}
async function refreshCatalogViews() {
  downloadUIs.clear();
  let probe = coreProbe;
  if (!probe) {
    try { probe = await loadCoreProbe(); } catch (err) { probe = null; }
  }
  const fits = probe?.recommendations || [];
  let hfReposById = null;
  try { hfReposById = await loadCatalogHfRepos(); } catch { hfReposById = null; }
  renderCatalogRows($("catalog-list"), fits, hfReposById);
  renderCatalogRows($("onboarding-catalog"), fits, hfReposById);
  renderRegisteredRows($("registered-list"), probe?.registered_models || []);
}
async function startDownload(id, ui) {
  if (!id || !ui || ui.downloadBtn.disabled) return;
  ui.downloadBtn.disabled = true;
  ui.cancelBtn.hidden = false;
  ui.status.textContent = "Downloading…";
  ui.fill.className = "progress-fill indeterminate";
  try {
    await invoke("core_model_download", { id, url: null });
    ui.status.textContent = "Downloaded.";
    ui.fill.className = "progress-fill done";
    ui.fill.style.width = "100%";
    await refreshCatalogViews();
  } catch (err) {
    ui.status.textContent = String(err).startsWith("Download cancelled") ? "Cancelled." : `Download failed: ${err}`;
    ui.fill.className = "progress-fill error";
  } finally {
    ui.cancelBtn.hidden = true;
    ui.downloadBtn.disabled = false;
    downloadUIs.delete(id);
  }
}
async function cancelDownload(id) {
  try { await invoke("core_model_cancel_download", { id }); } catch (err) { console.warn("cancel failed:", err); }
}
function registerDownloadProgressListener() {
  if (downloadListenerRegistered) return;
  downloadListenerRegistered = true;
  const unlisten = listen("core://download-progress", ev => {
    const p = ev?.payload || {};
    const set = downloadUIs.get(p.id);
    if (!set) return;
    set.forEach(ui => {
      if (p.done) {
        ui.fill.className = "progress-fill" + (p.error ? " error" : " done");
        ui.fill.style.width = "100%";
        ui.status.textContent = p.error ? `Error: ${p.error}` : "Downloaded.";
        return;
      }
      ui.status.textContent = p.total ? `${fmtBytes(p.downloaded)} / ${fmtBytes(p.total)}` : fmtBytes(p.downloaded);
      if (p.total) {
        ui.fill.className = "progress-fill";
        ui.fill.style.width = `${Math.min(100, (p.downloaded / p.total) * 100)}%`;
      } else {
        ui.fill.className = "progress-fill indeterminate";
      }
    });
  });
  if (unlisten && typeof unlisten.then === "function") unlisten.catch(() => {});
}
async function pickModelsFolder(msgEl) {
  try {
    const res = await invoke("pick_models_folder");
    if (!res?.folder) return;
    if (msgEl) msgEl.textContent = `Added folder ${res.folder} (${res.added_models ?? 0} model${res.added_models === 1 ? "" : "s"})`;
    // Backend already persisted to settings.json + ui_state.json, scanned
    // .basalt/.caldera files, and rescanned installed models. Refresh the
    // single source of truth (#model-dirs), topbar picker, Console picker,
    // Models list, and catalog Installed badges from the new state.
    await refresh().catch(() => {});
    const dirsEl = $("model-dirs");
    if (dirsEl && Array.isArray(state?.settings?.model_dirs)) {
      dirsEl.value = state.settings.model_dirs.join("\n");
    }
    await refreshCatalogViews();
  } catch (err) {
    if (msgEl) msgEl.textContent = `Select folder failed: ${err}`;
  }
}

/* Engine config (config.json) */
function parseControlVector(raw) {
  const idx = raw.lastIndexOf(":");
  if (idx > 0 && Number.isFinite(Number(raw.slice(idx + 1))) && raw.slice(idx + 1).trim() !== "") {
    return { path: raw.slice(0, idx), scale: raw.slice(idx + 1) };
  }
  return { path: raw, scale: "" };
}
async function loadEngineConfig() {
  let cfg;
  try { cfg = await invoke("core_config_get"); } catch (err) {
    const e = $("engine-error"); if (e) { e.hidden = false; e.textContent = `Failed to load config: ${err}`; }
    return;
  }
  engineConfigLoaded = true;
  const set = (id, v) => { const n = $(id); if (n) n.value = v ?? ""; };
  set("cfg-rocm-mode", cfg.rocm_mode);
  // Hint only: never overwrite the user's rocm_mode based on detection.
  let hintProbe = coreProbe;
  if (!hintProbe) {
    try { hintProbe = await loadCoreProbe(); } catch (_) { hintProbe = null; }
  }
  const hint = $("cfg-rocm-hint");
  if (hint) {
    if (hintProbe?.system_rocm_path) {
      hint.textContent = `Detected system ROCm: ${hintProbe.system_rocm_path} (opt-in only; isolated is safer default)`;
      hint.hidden = false;
    } else {
      hint.textContent = "";
      hint.hidden = true;
    }
  }
  set("cfg-kv", cfg.kv);
  set("cfg-spec", cfg.spec);
  set("cfg-budget", cfg.resident_budget_gib);
  set("cfg-context", cfg.context);
  set("cfg-port", cfg.port);
  const cv = parseControlVector(cfg.control_vector || "");
  set("cfg-control-path", cv.path);
  set("cfg-control-scale", cv.scale);
  const e = $("engine-error"); if (e) { e.hidden = true; e.textContent = ""; }
}
async function saveEngineConfig() {
  const errEl = $("engine-error");
  const msgEl = $("engine-msg");
  const entries = [
    ["rocm_mode", $("cfg-rocm-mode")?.value ?? ""],
    ["kv", $("cfg-kv")?.value ?? ""],
    ["spec", $("cfg-spec")?.value ?? ""],
    ["resident_budget_gib", $("cfg-budget")?.value ?? ""],
    ["context", $("cfg-context")?.value ?? ""],
    ["port", $("cfg-port")?.value ?? ""],
  ];
  const path = ($("cfg-control-path")?.value ?? "").trim();
  const scale = ($("cfg-control-scale")?.value ?? "").trim();
  entries.push(["control_vector", path ? (scale ? `${path}:${scale}` : path) : ""]);
  for (const [key, value] of entries) {
    try {
      await invoke("core_config_set", { key, value });
    } catch (err) {
      if (errEl) { errEl.hidden = false; errEl.textContent = `Invalid ${key}: ${err}`; }
      if (msgEl) msgEl.textContent = "";
      return;
    }
  }
  if (errEl) { errEl.hidden = true; errEl.textContent = ""; }
  if (msgEl) msgEl.textContent = "Saved to config.json";
  await loadEngineConfig();
}

/* Wire Step 2B controls (addEventListener only, no inline handlers) */
$("ob-step-setup")?.addEventListener("click", () => setOnboardingStep("setup"));
$("ob-step-tour")?.addEventListener("click", () => setOnboardingStep("tour"));
$("ob-install-paseo")?.addEventListener("click", installPaseoFromUI);
$("ob-refresh-probe")?.addEventListener("click", () => loadCoreProbe().then(refreshCatalogViews).catch(err => { const s = $("ob-paseo-status"); if (s) s.textContent = `Probe failed: ${err}`; }));
$("ob-continue")?.addEventListener("click", async () => {
  await ensureRuntimeInBackground();
  hideOnboarding();
  switchTab("console");
});
$("ob-skip")?.addEventListener("click", hideOnboarding);
$("ob-pick-models-folder")?.addEventListener("click", () => pickModelsFolder($("ob-catalog-msg")));
$("catalog-manage-folders")?.addEventListener("click", () => {
  switchTab("settings");
  const dirsEl = $("model-dirs");
  if (dirsEl) dirsEl.focus();
});
$("settings-add-folder")?.addEventListener("click", () => pickModelsFolder($("settings-folder-msg")));
$("catalog-refresh")?.addEventListener("click", () => refreshCatalogViews().then(() => { const m = $("catalog-msg"); if (m) m.textContent = "Catalog refreshed"; }));
$("engine-setup")?.addEventListener("click", showOnboarding);
$("engine-save")?.addEventListener("click", saveEngineConfig);
/* GitHub Releases update check & 1-click installer (explicit click only) */
let pendingUpdate = null;
let updateBusy = false;

async function handleCheckForUpdates() {
  if (updateBusy) return;
  const checkBtn = $("btn-check-updates");
  const installBtn = $("btn-install-update");
  const statusEl = $("update-status");
  const verEl = $("update-current-ver");
  const linkEl = $("update-release-link");
  updateBusy = true;
  if (checkBtn) checkBtn.disabled = true;
  if (installBtn) { installBtn.hidden = true; installBtn.disabled = true; }
  if (linkEl) linkEl.hidden = true;
  if (statusEl) statusEl.textContent = "Checking GitHub Releases…";
  try {
    const res = await invoke("check_for_updates");
    pendingUpdate = res;
    if (verEl && res.current_version) verEl.textContent = `v${String(res.current_version).replace(/^v/i, "")}`;
    if (linkEl && res.release_url) {
      linkEl.href = res.release_url;
      linkEl.hidden = false;
    }
    if (res.update_available) {
      const tag = res.latest_version || "latest";
      if (res.installer_asset) {
        if (statusEl) statusEl.textContent = `${tag} available`;
        if (installBtn) {
          installBtn.textContent = `Install ${tag}`;
          installBtn.hidden = false;
          installBtn.disabled = false;
        }
      } else {
        if (statusEl) statusEl.textContent = `${tag} available (no Windows installer asset yet)`;
      }
    } else {
      if (statusEl) statusEl.textContent = "Up to date";
    }
  } catch (err) {
    pendingUpdate = null;
    if (statusEl) statusEl.textContent = `Check failed: ${err}`;
  } finally {
    updateBusy = false;
    if (checkBtn) checkBtn.disabled = false;
  }
}

async function handleInstallAppUpdate() {
  if (updateBusy || !pendingUpdate || !pendingUpdate.installer_asset) return;
  const checkBtn = $("btn-check-updates");
  const installBtn = $("btn-install-update");
  const statusEl = $("update-status");
  updateBusy = true;
  if (checkBtn) checkBtn.disabled = true;
  if (installBtn) installBtn.disabled = true;
  if (statusEl) statusEl.textContent = "Downloading installer…";
  try {
    await invoke("install_app_update", {
      asset: pendingUpdate.installer_asset,
      latestVersion: pendingUpdate.latest_version,
    });
    if (statusEl) statusEl.textContent = "Launching installer…";
  } catch (err) {
    if (statusEl) statusEl.textContent = `Install failed: ${err}`;
    updateBusy = false;
    if (checkBtn) checkBtn.disabled = false;
    if (installBtn) installBtn.disabled = false;
  }
}

$("btn-check-updates")?.addEventListener("click", handleCheckForUpdates);
$("btn-install-update")?.addEventListener("click", handleInstallAppUpdate);
$("update-release-link")?.addEventListener("click", async (e) => {
  e.preventDefault();
  const url = pendingUpdate?.release_url;
  if (!url) return;
  try {
    await invoke("open_external_url", { url });
  } catch (err) {
    const statusEl = $("update-status");
    if (statusEl) statusEl.textContent = `Open release notes failed: ${err}`;
  }
});

registerRuntimeProgressListener();
registerDownloadProgressListener();
maybeShowOnboarding();
