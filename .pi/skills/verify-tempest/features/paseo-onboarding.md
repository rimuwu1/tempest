# Paseo onboarding

## Sub-features

- `paseo status` / `paseo install` (`core/paseo.rs` `inspect_paseo` /
  `install_paseo`) with **no Node and no npm on `PATH`** — the portable-Node
  fallback (`InstallPortableNode`): downloads
  `https://nodejs.org/dist/v22.14.0/node-v22.14.0-win-x64.zip` into
  `<TEMPEST_HOME>\tools\node\`, then `npm install --prefix
  <TEMPEST_HOME>\tools\paseo --no-save @getpaseo/cli` (`PASEO_NPM_PACKAGE`,
  `MIN_NODE_MAJOR = 20`).
- Strategy decision tree (`plan_paseo_strategy`): `AlreadyInstalled` if any
  `paseo` is found, `UseSystemNpm` if system Node ≥ v20 with npm (or a
  portable Node is already present), otherwise `InstallPortableNode`.
- Isolated install layout: portable Node at `<TEMPEST_HOME>\tools\node\`
  (`node.exe`, `npm.cmd`), Paseo at `<TEMPEST_HOME>\tools\paseo\`
  (`node_modules\.bin\paseo.cmd` preferred by `locate_isolated_paseo`).
  `paseo status` must report `installed: true`, `isolated_paseo: true`, and
  `paseo_binary` under `<TEMPEST_HOME>`.
- `--dry-run` reports the planned commands without downloading or installing
  (`PaseoInstallResult.dry_run: true`, `installed_binary: null`).
- `paseo start [--port <u16>]` / `paseo stop` (`core/paseo.rs`
  `start_paseo` / `stop_paseo`, sharing `paseo_mgr::build_start_spec` /
  `build_config_commands` / `DEFAULT_PASEO_PORT`). `start` defaults to
  `cfg.paseo.port` (else 6767), configures `daemon.listen` +
  `features.webUi.enabled`, spawns detached with logs in
  `<TEMPEST_HOME>\logs\paseo.{out,err}` and state in
  `<TEMPEST_HOME>\state\paseo.json`, and polls `http://127.0.0.1:<port>/`
  (30s). A second `start` on the same port returns the existing running
  status (`already_running: true`); a different port errors telling the
  user to run `paseo stop` first. `stop` kills only the managed PID/tree
  from `paseo.json` (`taskkill /PID <pid> /T`, then `/T /F`) and is
  idempotent when already stopped. `paseo status` reports `running`,
  `pid`, `port`, and `web_url` from `paseo.json` (stale dead PIDs are
  cleared and reported `running: false`).

## How to get to it (user POV)

On the onboarding screen (or the Agents tab) the user clicks "Install /
connect Paseo": Tempest should work on a machine with no Node installed at
all, bootstrapping a private Node and a private Paseo into its own home so
nothing global is installed. The verifier reproduces the CLI half of that
with a deliberately stripped `PATH`.

## Driving it with tempest-ctl / HTTP / scripts

Use a fresh disposable home and strip `PATH` to bare Windows + PowerShell so
no system Node/npm/Paseo can leak in:

```powershell
$env:PATH = 'C:\Windows\System32;C:\Windows;C:\Windows\System32\WindowsPowerShell\v1.0'
<ctl> --json paseo status
<ctl> --json paseo install --dry-run
<ctl> --json paseo install
<ctl> --json paseo status
```

`<ctl>` is `<REPO>\desktop\src-tauri\target\release\tempest-ctl.exe`.
Expect the first `status` to report `strategy: "install_portable_node"`,
`installed: false`; the install (allow up to 300s) to return rc=0 with
`paseo.installed_binary` under `<TEMPEST_HOME>\tools\paseo\`; and the final
`status` to report `installed: true`, `isolated_paseo: true`,
`portable_node_binary` set. Verify `<TEMPEST_HOME>\tools\node\node.exe` and
`<TEMPEST_HOME>\tools\node\npm.cmd` exist, and that no `node.exe` whose
`ExecutablePath` is under `<TEMPEST_HOME>` is still running afterwards.

Then drive the managed daemon lifecycle:

```powershell
<ctl> --json paseo start --port 6767   # rc=0, paseo.running: true, pid/port/web_url set
<ctl> --json paseo status              # running: true with pid/port/web_url
<ctl> --json paseo start --port 6767   # rc=0, already_running: true (no second copy)
<ctl> --json paseo start --port 7777   # rc=1, "already running ... run `tempest-ctl paseo stop` first"
<ctl> --json paseo stop                # rc=0, paseo.running: false, stopped: true
<ctl> --json paseo stop                # rc=0 again, stopped: false (idempotent no-op)
<ctl> --json paseo status              # running: false, pid/port/web_url: null
```

Verify `<TEMPEST_HOME>\state\paseo.json` exists while running (with
`pid`, `port`, `web_url`, `binary`, `log_out`, `log_err`) and is deleted
by `stop`; verify `<TEMPEST_HOME>\logs\paseo.out` / `paseo.err` exist;
verify no unrelated `node.exe` processes were killed by `stop`.

Unit-level backup: `cargo test --lib core::paseo::tests` (node-major parsing,
the strategy decision tree, state roundtrip / stale-PID handling, the
`start` idempotency guard, `stop` no-op, and portable-Node `PATH` prepend).

## GUI path: `paseo_mgr` (Agents tab) — `gui_paseo_mgr_live_isolated`

The Agents tab does **not** use `core::paseo` / `tempest-ctl`; it calls
`paseo_mgr::probe_status()` / `start_paseo()` / `stop_paseo()` from
`main.rs`. Verify that path with the `#[ignore]` test
`paseo_mgr::tests::gui_paseo_mgr_live_isolated` (manual; install into a
disposable home first, then):

```powershell
<ctl> --home <home> paseo install
$env:TEMPEST_LIVE_PASEO_HOME = '<home>'
cargo test --lib gui_paseo_mgr_live_isolated -- --ignored --nocapture
```

It sets `TEMPEST_HOME` + `PASEO_PORT` (free port) and a bare OS `PATH`
(no Node/npm/paseo), then checks `probe_status()` (installed, not
running) -> `start_paseo()` -> HTTP 200 on `web_url` -> `stop_paseo()` ->
`probe_status()` (`running: false`). This only passes because
`paseo_mgr` now delegates to `core::paseo::locate_paseo_binary` /
`build_paseo_child_path` (isolated `tools\paseo` first, `tools\node`
prepended to child `PATH`) instead of PATH-only `detect_paseo_binary` /
hardcoded `cmd /C paseo daemon stop`. Without `TEMPEST_LIVE_PASEO_HOME`
(fallback: `TEMPEST_HOME`) it fails with an actionable message. The
non-ignored `isolated_binary_resolution_prepends_portable_node_path`
unit test covers the resolution/prepend logic in `cargo test --lib`.

## Gotchas

- If `paseo install` reports `strategy: "use_system_npm"`, your `PATH` was
  not stripped — a system Node leaked in and the portable-Node path was
  never exercised. Re-run with the stripped `PATH` above.
- `AlreadyInstalled` can be a **global** `paseo` on `PATH`, not the isolated
  one: require `isolated_paseo: true` and a `paseo_binary` under
  `<TEMPEST_HOME>\tools\paseo\`, not just `installed: true`.
- `--node-source` / `--node-sha256` override the default Node zip; a wrong
  `--node-sha256` fails the local-file path before extraction, and a URL
  source goes through `download_with_resume` (same Range/SHA rules as the
  catalog — see `catalog-downloads.md`).
- `paseo install` only installs; it never starts a server. A Paseo
  process/port appears only after `paseo start` (the UI's `start_paseo`
  in `main.rs` / `paseo_mgr` is a separate, in-process path — do not
  confuse its `PaseoStatus` with `core::paseo`'s `PaseoProbe`). Prove the
  GUI path with `gui_paseo_mgr_live_isolated`, not only `paseo start`.
