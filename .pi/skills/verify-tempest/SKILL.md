---
name: verify-tempest
description: Verify Tempest v0.2.0 end-to-end from a blank isolated TEMPEST_HOME (cold-start runtime, Paseo, catalog downloads, daemon wake, UI/IPC contract) using only tempest-ctl, HTTP, cargo tests, and the IPC audit helper. Use when asked to verify, smoke-test, or prove the v0.2.0 backend on Windows.
---

# verify-tempest

Verify the Tempest v0.2.0 backend on Windows with `tempest-ctl` only. Every
check runs against a fresh, disposable home — never against the real
`%LOCALAPPDATA%\Tempest` or `%APPDATA%\tempest` — and never kills or restarts
a user-owned `tempest.exe`/`tempest-launcher` (the local model may be serving
on `:11434`).

Ground truth for every flag, env var, and event name below is the repo code:
`desktop/src-tauri/src/core/` (`home.rs`, `config.rs`, `settings.rs`,
`catalog.rs`, `runtime.rs`, `python_env.rs`, `paseo.rs`, `daemon_ctl.rs`,
`probe.rs`), `desktop/src-tauri/src/main.rs`, `desktop/src-tauri/src/bin/tempest-ctl.rs`,
`desktop/ui/` (`app.js`, `index.html`, `styles.css`, `tokens.css`),
`desktop/scripts/build_nsis.ps1`, `desktop/src-tauri/nsis/hooks.nsh`, and
`scripts/ci_guards.py`. If a flag is not in `tempest-ctl.rs`, do not invent it.

Placeholders: `<REPO>` = repo root, `<TEMPEST_HOME>` = the disposable home,
`<evidence_dir>` = a directory **outside** the disposable home, kept after
cleanup. PowerShell 5.1 only: use `;` as statement separator, never `&&` or `||`.

## Launch

Build both release binaries first (`desktop/src-tauri/Cargo.toml` defines
`[[bin]] tempest-desktop` and `[[bin]] tempest-ctl`):

```powershell
cargo build --release --bins --manifest-path <REPO>\desktop\src-tauri\Cargo.toml
```

The CLI is `<REPO>\desktop\src-tauri\target\release\tempest-ctl.exe`. It takes
global flags `--home <DIR>` and `--json` (see `parse_global_flags` in
`tempest-ctl.rs`); the verified cold-start runs pass **no** `--home` and rely
on `TEMPEST_HOME` alone (`TempestHome::from_override` in `core/home.rs`), so
resolution is exercised exactly as in production. Default home when neither
is set is `%LOCALAPPDATA%\Tempest` (`default_home_dir`) — never use it in tests.

Launch from a blank home whose path contains a space, e.g.
`%TEMP%\Tempest E2E Clean Room`, with an isolated `APPDATA` beneath it:

```powershell
$clean = Join-Path $env:TEMP 'Tempest E2E Clean Room'
$appData = Join-Path $clean 'appdata'
if (Test-Path $clean) { Remove-Item -Recurse -Force $clean }
New-Item -ItemType Directory -Force $clean | Out-Null
$env:TEMPEST_HOME = $clean
$env:APPDATA = $appData
```

`APPDATA` isolation matters for the legacy migration: `core/settings.rs`
`config_base_dir()` honours `$APPDATA` first on Windows (because
`dirs::config_dir()` uses `SHGetKnownFolderPath` and ignores the env var), then
falls back to `dirs::config_dir()`. Seed only `$appData\tempest\settings.json`
— never the real `%APPDATA%\tempest\settings.json`.

Hostile/poisoned environment (the cold-start must survive all of it):
`core/runtime.rs` `isolated_rocm_unset_vars` / `resolve_runtime_env` strip
`ROCM_PATH`, `HIP_PATH`, `HIP_PATH_*`, `HSA_OVERRIDE_GFX_VERSION`,
`MIOPEN_*`, `HIP_VISIBLE_DEVICES`, `PYTHONPATH`, and `PYTHONHOME`, and remove
ROCm/TheRock/HIP entries from `PATH` in `isolated` mode. Poison the child env
exactly like the verified clean-room run:

```powershell
$fakeRock = Join-Path $env:TEMP 'Tempest Fake TheRock\bin'
$fakePy = Join-Path $env:TEMP 'Tempest Poison Py'
New-Item -ItemType Directory -Force $fakeRock, $fakePy | Out-Null
[IO.File]::WriteAllBytes((Join-Path $fakeRock 'amdhip64_7.dll'), [Text.Encoding]::ASCII.GetBytes('CORRUPT-DLL-POISON'))
Set-Content (Join-Path $fakePy 'sitecustomize.py') 'raise RuntimeError("poisoned")'
$env:ROCM_PATH = Split-Path -Parent $fakeRock
$env:HIP_PATH = $env:ROCM_PATH
$env:HIP_PATH_70 = $env:ROCM_PATH
$env:HSA_OVERRIDE_GFX_VERSION = '99.9.9'
$env:MIOPEN_FIND_MODE = 'POISON'
$env:HIP_VISIBLE_DEVICES = '99'
$env:PYTHONPATH = $fakePy
$env:PYTHONHOME = $fakePy
$env:PATH = "$fakeRock;C:\Windows\System32;C:\Windows;C:\Windows\System32\WindowsPowerShell\v1.0"
```

Delete the fake TheRock and poison-Python trees in cleanup, alongside the
clean room. `HIP_PATH_70` is poisoned for symmetry with `HIP_PATH_*` (the
`HIP_PATH_` prefix family is stripped by `isolated_rocm_unset_vars`); the code
does not special-case a bare `HIP_PATH_70` constant.

## Doctor

Read-only health/version/port/env checks — safe on any home, no writes except
the `load_config` legacy-migration side effect (see `features/catalog-downloads.md`):

```powershell
<REPO>\desktop\src-tauri\target\release\tempest-ctl.exe --json probe
<REPO>\desktop\src-tauri\target\release\tempest-ctl.exe --json runtime status
<REPO>\desktop\src-tauri\target\release\tempest-ctl.exe --json paseo status
<REPO>\desktop\src-tauri\target\release\tempest-ctl.exe --json daemon status
<REPO>\desktop\src-tauri\target\release\tempest-ctl.exe --json config get
<REPO>\desktop\src-tauri\target\release\tempest-ctl.exe --json config schema
```

What to expect, grounded in the code:

- `probe` (`core/probe.rs` `run_probe`) returns `tempest_home`, `hardware`
  (`gpu_name`, `gpu_arch`, `arch_family`, `vram_gib`, `ram_gib`,
  `matched_preset_id`), `system_rocm_path`, `runtime`, `paseo`,
  `registered_models`, `recommendations`, and `config`. `config.rocm_mode`
  defaults to `"isolated"` (`core/config.rs` `default_rocm_mode`); a detected
  system ROCm is opt-in only, never an implicit switch.
- `runtime status` (`core/runtime.rs` `inspect_runtime`) reports `installed`,
  `exe_path`, `arch`, `rocm_mode`, `version`, `dll_count`, `has_serve_dir`,
  `sha256`, `python_installed`, `python_version`, `requirements_installed`.
- `paseo status` (`core/paseo.rs` `inspect_paseo`) reports `installed`,
  `paseo_binary`, `isolated_paseo`, `system_node_version`, `strategy`
  (`already_installed` / `use_system_npm` / `install_portable_node`).
- `daemon status` (`core/daemon_ctl.rs` `status_daemon`) reports `running`,
  `healthy`, `pid`, `port`, `managed_pids`, and `orphan_tempest_pids` (only
  unmanaged `tempest.exe` PIDs, partitioned by `partition_tempest_pids`).
  `healthy` is a live `GET http://127.0.0.1:<port>/health` (`probe_health`).
- `config get [key]` returns the whole `TempestConfig` (dot-path keys such as
  `paseo.port`) or one value. Do not use `config set` for a doctor pass.

Lingering-process check — read-only, scoped to the clean room, never a kill:

```powershell
Get-CimInstance Win32_Process -Filter "Name='tempest.exe'" -ErrorAction SilentlyContinue
Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
  Where-Object { $_.ExecutablePath -like '*Tempest E2E Clean Room*' }
```

A doctor pass must show **zero** `tempest.exe` and **zero** clean-room
`python.exe` when no daemon was started. `daemon stop` is the only sanctioned
way to end a daemon this skill started; it kills only the recorded state PID's
tree (`taskkill /PID <pid> /T`, then `/F` if still alive — `stop_daemon`).

## Drive

Drive the real features, in this order: `features/cold-start-runtime.md`,
`features/paseo-onboarding.md`, `features/catalog-downloads.md`,
`features/daemon-wake-and-logs.md`, `features/ui-ipc-contract.md`.

### tempest-ctl + HTTP

Only the subcommands in `tempest-ctl.rs` `usage_value()` exist — do not invent
`paseo start`/`stop` (they are a recorded GAP), `daemon logs` is real
(`daemon_ctl::read_daemon_logs`), and there is no `config` subcommand beyond
`schema`/`get`/`set`:

```powershell
# Cold start (no --source: GitHub releases/latest, SHA256 verified)
<ctl> --json runtime install --arch auto --rocm-mode isolated --with-python
# Paseo (portable-Node fallback when no Node/npm on PATH)
<ctl> --json paseo install
<ctl> --json paseo status
# Catalog / model
<ctl> --json model recommend
<ctl> --json model register <local.basalt> --id <id>
<ctl> --json config set model <id>
# Daemon
<ctl> --json daemon start --timeout-secs 180
<ctl> --json daemon status
```

Replace `<ctl>` with the full `tempest-ctl.exe` path. `daemon start` fails
fast with no model ("No model configured or registered…", `daemon_ctl.rs`)
and pre-flights the port with a real `TcpListener::bind` before spawning
(`check_port_available`: "Port <port> is already in use by another process").

Once healthy, prove the HTTP surface directly on `http://127.0.0.1:<port>`
(default `port` 11434 from `config.json`; use a non-default port in tests so
the user's `:11434` is untouched):

```powershell
Invoke-RestMethod http://127.0.0.1:<port>/health
$body = @{ model = '<id>'; messages = @(@{ role = 'user'; content = 'What is 17 * 23? Answer with just the number.' }); max_tokens = 32; temperature = 0.0; reasoning_effort = 'none' } | ConvertTo-Json -Depth 5
Invoke-RestMethod -Uri http://127.0.0.1:<port>/v1/chat/completions -Method Post -ContentType 'application/json' -Body $body
```

Expect a content string containing `391`.

### IPC contract audit

```powershell
python .pi\skills\verify-tempest\helpers\audit_ipc.py
python -m py_compile .pi\skills\verify-tempest\helpers\audit_ipc.py
```

The helper (repo root discovered by walking up from the script) extracts every
`invoke("...")` with its arg keys, every `#[tauri::command]` fn + params
(excluding injected `State`/`AppHandle`/`Window`), `generate_handler![]`
registrations, `listen()` vs `.emit()`, and `$("id")` vs `id="..."` in
`desktop/ui/index.html`. It enforces the Tauri v2 casing rule: Rust
`snake_case` params become `camelCase` on the JS side unless
`#[tauri::command(rename_all = "snake_case")]` is present. Exit 0 = no
mismatches; exit 1 lists each `CASING/ARG`, `MISSING-ARG`, `EVENT-…`, or
`DOM-ID-MISSING` problem. See `features/ui-ipc-contract.md`.

### GUI-path checks (do not rely on `tempest-ctl` alone)

`tempest-ctl` exercises `core::daemon_ctl` / `core::paseo`, but the GUI uses
different code paths: `core::daemon::DaemonHandle` (`main.rs` `wake_model` /
`unload_model`) and `paseo_mgr` (Agents tab `get_paseo_status` /
`start_paseo` / `stop_paseo`). Verify those directly with the `#[ignore]`
live tests — they need a GPU and a real install, so they are manual, never
CI, and must never run against the real `%LOCALAPPDATA%\Tempest`:

```powershell
# Paseo (Agents tab): isolated tools\paseo + tools\node only, bare PATH.
# Install into a disposable home first: tempest-ctl --home <home> paseo install
$env:TEMPEST_LIVE_PASEO_HOME = '<disposable home>'
cargo test --lib gui_paseo_mgr_live_isolated -- --ignored --nocapture

# Daemon (Wake): DaemonHandle::ensure_ready -> chat -> unload_now -> re-wake.
$env:TEMPEST_LIVE_MODEL = '<path to .basalt pack>'
$env:TEMPEST_LIVE_RUNTIME_DIR = '<dir containing bin\tempest.exe>'
cargo test --lib gui_daemon_live -- --ignored --nocapture
```

- `paseo_mgr::tests::gui_paseo_mgr_live_isolated` sets `TEMPEST_HOME` +
  `PASEO_PORT` (free port) and a bare OS `PATH`, then checks
  `probe_status()` (installed, not running) -> `start_paseo()` -> HTTP 200
  on `web_url` -> `stop_paseo()` -> `probe_status()` (`running: false`).
  It only passes because `paseo_mgr` resolves `<TEMPEST_HOME>\tools\paseo`
  via `core::paseo::locate_paseo_binary` and prepends
  `<TEMPEST_HOME>\tools\node` to child `PATH` (`build_paseo_child_path`).
  Without `TEMPEST_LIVE_PASEO_HOME` (fallback: `TEMPEST_HOME`) it fails
  with an actionable message.
- `core::daemon::tests::gui_daemon_live` uses a fresh home with spaces in
  its path, copies the runtime from `TEMPEST_LIVE_RUNTIME_DIR` into
  `<home>\runtime`, writes `rocm_mode: "isolated"` in `config.json`, and
  poisons the env (`ROCM_PATH`, `HIP_PATH`, `HIP_PATH_70`,
  `HSA_OVERRIDE_GFX_VERSION=99.9.9`, `MIOPEN_FIND_MODE=POISON`,
  `HIP_VISIBLE_DEVICES=99`, `PYTHONPATH`, `PYTHONHOME`) with a fake
  `TheRock\bin` (corrupt `amdhip64_7.dll`) + poison `sitecustomize.py` at
  the front of `PATH`. It builds a `LaunchRecipe` (`ctx=32768`,
  `kv=nvfp4`, `spec=8`, `vision=off`, free port e.g. 11457), wakes via
  `ensure_ready()`, asserts the isolated `runtime\bin\tempest.exe` is
  running and `17 * 23` answers `391`, unloads with
  `unload_now("test unload")` (port closed, 0 `tempest.exe` from the test
  home), re-wakes with `set_attach_model_to_app(true)`, then tears down
  and asserts 0 lingering processes. Env vars are restored and the home
  is removed by a Drop guard. Without `TEMPEST_LIVE_MODEL` /
  `TEMPEST_LIVE_RUNTIME_DIR` it fails with an actionable message.
- Settings/config/`ui_state` restart round-trip is **not** ignored:
  `core::config::tests::settings_config_ui_state_restart_roundtrip_no_clobber`
  runs in plain `cargo test --lib` against explicit paths and proves
  editing `config.json`, `settings.json`, or `ui_state.json` never clobbers
  the other two (including `model_defaults` surviving a `config` edit and
  `ui_state` key preservation on `model_dirs` updates). See
  `features/daemon-wake-and-logs.md` and `features/paseo-onboarding.md`.

### Static gates

```powershell
python scripts\ci_guards.py
node --check desktop\ui\app.js
cargo test --lib --manifest-path desktop\src-tauri\Cargo.toml
cargo test --bins --manifest-path desktop\src-tauri\Cargo.toml
cargo check --release --bins --manifest-path desktop\src-tauri\Cargo.toml
```

`scripts/ci_guards.py` runs 8 checks (personal paths, reqwest singletons,
no `innerHTML` in `app.js`, `TEMPEST_FORK.md` markers, no stale `launcher/`
refs, blocklisted SHAs, forbidden regression patterns, protected 6afbcf6
guards) — expect 8 `PASS:` lines and `ci_guards: all checks passed.`
`node --check` validates `app.js` syntax without executing it. `cargo test
--lib` covers `core::catalog` download/resume tests, `core::config` migration
tests, `core::runtime` staging tests, and `core::daemon_ctl` port/log tests.

## Evidence

Evidence must survive cleanup, so copy it **before** deleting the clean room:

- Daemon logs live at `<TEMPEST_HOME>\logs\daemon.out` and
  `<TEMPEST_HOME>\logs\daemon.err` (`daemon_ctl::daemon_log_paths`,
  `DAEMON_LOG_TAIL_LINES = 60`). `tempest-ctl --json daemon logs` returns the
  last 60 lines of each; a missing file yields an empty string, not an error.
- Copy `daemon.out`, `daemon.err`, `<TEMPEST_HOME>\config.json`,
  `<TEMPEST_HOME>\ui_state.json`, and `<TEMPEST_HOME>\state\daemon.json` into
  `<evidence_dir>` (e.g. `%TEMP%\Tempest E2E Evidence\`) before deleting
  `<TEMPEST_HOME>`. Keep `<evidence_dir>` outside the clean room and never
  delete it during cleanup.
- Record every step as `name | PASS|FAIL | elapsed | detail` (the verified
  clean-room and Pass 2 scripts print `[STEP N] PASS|FAIL (Xs) -- …` lines and
  a final `SUMMARY` + `GAP` list). Capture stdout/stderr of `tempest-ctl`
  runs verbatim; on failure, `daemon logs` output is the primary diagnostic.
- If a step is skipped because a prerequisite failed, record it as skipped
  with the reason — do not silently drop it.

## Cleanup

Strict, in this order:

1. Stop only what this run started: `tempest-ctl --json daemon stop` (state
   PID tree only — `stop_daemon`), then `daemon status` and confirm
   `running: false`, `managed_pids: []`, and `orphan_tempest_pids: []`.
   A non-empty `orphan_tempest_pids` means an unmanaged `tempest.exe` exists:
   investigate before deleting anything; do not kill it blindly.
2. Never kill unrelated user processes. In particular: never stop
   Antigravity, browsers, or any `node.exe` whose `ExecutablePath` is outside
   `<TEMPEST_HOME>` (e.g. a user's own Node install). The only `node.exe`
   this skill may terminate are those under `<TEMPEST_HOME>\tools\node\` —
   and only if they are still running after `paseo install`/`status`, matched
   by `ExecutablePath -like '<TEMPEST_HOME>\tools\node\*'`.
3. Never kill or restart a `tempest.exe`/`tempest-launcher` that was not
   started by this run (the user's model on `:11434` included). Use
   `daemon stop` on the disposable home, never a global process sweep
   (`core/win_proc.rs` `stop_engine_processes` is for the app itself, not for
   verification).
4. Copy evidence out (see ## Evidence), then delete only the disposable
   trees: `<TEMPEST_HOME>` (`%TEMP%\Tempest E2E Clean Room`), the fake
   TheRock tree (`%TEMP%\Tempest Fake TheRock`), and the poison Python tree
   (`%TEMP%\Tempest Poison Py`). Never delete `<evidence_dir>`, the real
   `%LOCALAPPDATA%\Tempest`, or the real `%APPDATA%\tempest`.
5. Re-run the read-only doctor process check: zero `tempest.exe`, zero
   clean-room `python.exe`, zero clean-room `node.exe`.

## Helpers

- `.pi/skills/verify-tempest/helpers/audit_ipc.py` — the programmatic IPC /
  event / DOM contract audit described in ## Drive. Self-contained, no
  personal paths, repo root auto-discovered. Verified: `python -m py_compile`
  passes and a run exits 0 with `=== NO IPC/EVENT/DOM MISMATCHES ===` on
  `feat/v0.2.0-backend` (`ecbe0616e`).
- Repo-tracked scripts this skill references (do not copy them into the
  skill; run them in place): `scripts/ci_guards.py` (8 checks),
  `desktop/scripts/build_nsis.ps1` (NSIS packaging; needs `cargo-tauri` and
  `makensis` — see `features/ui-ipc-contract.md` for why a compiled installer
  is currently unverified), and the feature docs under `features/`.
