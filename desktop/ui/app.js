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

document.querySelectorAll("#tabs button").forEach(b => b.onclick = () => {
  const tab = b.dataset.tab;
  document.querySelectorAll("#tabs button").forEach(x => x.classList.toggle("active", x === b));
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("active", t.id === "tab-" + tab));
  if (tab === "agents") ensurePaseo(true);
  if (tab === "memory") refreshMemory();
});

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

  const frame = $("console-frame");
  const wantSrc = online && activePort
    ? `http://127.0.0.1:${activePort}/`
    : "console/index.html";
  if (frame.getAttribute("data-src") !== wantSrc) {
    frame.setAttribute("data-src", wantSrc);
    frame.src = wantSrc;
  }

  if (state.settings?.theme) {
    document.documentElement.dataset.theme = state.settings.theme;
    $("theme-select").value = state.settings.theme;
  }
  $("idle-select").value = String((state.settings?.idle_timeout_mins ?? 5) * 60);

  if (!settingsLoaded && state.settings) {
    settingsLoaded = true;
    $("close-select").value = state.settings.close_action || "Ask";
    $("idle-settings").value = String((state.settings.idle_timeout_mins ?? 5) * 60);
    if (Array.isArray(state.settings.model_dirs)) {
      $("model-dirs").value = state.settings.model_dirs.join("\n");
    }
  }
  if (state.models) renderModels(state.models, false);
}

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

$("wake-btn").onclick = async () => {
  $("phase").textContent = "starting…";
  try {
    await invoke("wake_model");
  } catch (err) {
    $("phase").textContent = `error: ${err}`;
    $("status-dot").className = "dot error";
  }
  refresh();
};
$("unload-btn").onclick = async () => {
  await invoke("unload_model");
  refresh();
};
$("idle-select").onchange = e => invoke("save_settings", { idle_timeout_secs: +e.target.value });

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

async function refreshMemory() {
  try {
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
  } catch (err) {
    $("memory-summary").textContent = `Error: ${err}`;
  }
}
$("memory-refresh").onclick = refreshMemory;
$("memory-close").onclick = async () => {
  const targets = [...document.querySelectorAll("#memory-rows input:checked")].map(c => [+c.dataset.pid, c.dataset.name]);
  const r = await invoke("close_vram_apps", { targets });
  if (r?.admin_command) $("admin-cmd").value = r.admin_command;
  refreshMemory();
};

async function ensurePaseo(autoStart) {
  const stEl = $("paseo-status");
  const btn = $("paseo-action");
  const frame = $("paseo-frame");
  const install = $("paseo-install");
  stEl.classList.remove("err");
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

$("theme-select").onchange = e => {
  document.documentElement.dataset.theme = e.target.value;
  invoke("save_settings", { theme: e.target.value });
};
$("save-settings").onclick = async () => {
  try {
    await invoke("save_settings", {
      close_action: $("close-select").value,
      idle_timeout_secs: +$("idle-settings").value,
      model_dirs: $("model-dirs").value.split(/\r?\n/).map(s => s.trim()).filter(Boolean),
    });
    $("settings-msg").textContent = "Saved";
  } catch (err) {
    $("settings-msg").textContent = `Failed: ${err}`;
  }
};
$("rescan-btn").onclick = async () => {
  await invoke("rescan_models");
  loadedModelKey = null;
  refresh();
};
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
listen("tempest-close-requested", () => $("close-modal").classList.add("open"));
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
