# UI / IPC contract

## Sub-features

- Every `invoke("...")` in `desktop/ui/app.js` (multiline arg objects,
  shorthand `{ index: i }`, `{ targets }`) matches a `#[tauri::command]`
  fn in `desktop/src-tauri/src/main.rs`, registered in
  `tauri::generate_handler![]`, with exactly the expected arg keys —
  excluding injected `State`/`AppHandle`/`Window` params.
- Every `listen("...")` in `app.js` has a matching `.emit("...")` in
  `main.rs`/`core/`: `tempest-close-requested` (close modal),
  `core://runtime-progress` (`core_runtime_install`), and
  `core://download-progress` (`core_model_download`).
- Every `$("id")` in `app.js` exists as `id="..."` in `desktop/ui/index.html`
  or is created dynamically (`next.id = "console-frame"`); the rest of the
  DOM is built with `document.createElement` / the `el()` helper.
- Tauri v2 casing rule: by default `#[tauri::command]` converts Rust
  `snake_case` params to `camelCase` on the JS side. Commands whose JS
  callers use `snake_case` keys must carry
  `#[tauri::command(rename_all = "snake_case")]`. Two such commands were
  fixed in `ecbe0616e`:
  - `core_runtime_install` — `rocm_mode` (JS `app.js` passes
    `{ arch, rocm_mode, source, sha256 }`; without the attribute Rust
    expected `rocmMode` and silently fell back to the config value).
  - `core_paseo_install` — `dry_run` (non-`Option` `bool`; without the
    attribute the JS `dry_run: false` was missing under the expected
    `dryRun` name and the invoke would fail).
  `save_settings` and `save_model_defaults` already carried
  `rename_all = "snake_case"`.
- `desktop/ui/tokens.css` is present in the tree (theme custom properties)
  but is **not** linked from `index.html` — only `styles.css` is. This
  verification leaves `tokens.css` untouched and does not depend on it;
  do not "fix" the missing `<link>` as part of a verification pass.
- No `innerHTML` in `app.js` (`ci_guards.py` `check_no_inner_html`); all
  rendering goes through `textContent` / `createElement` / `el()`.
- NSIS packaging: `desktop/scripts/build_nsis.ps1` builds
  `tempest-ctl` as a release bin, stages it as an `externalBin` sidecar
  (`binaries/tempest-ctl-x86_64-pc-windows-msvc.exe`) with a temporary
  `--config` override, and runs `cargo tauri build --bundles nsis`. The
  post-uninstall hook `desktop/src-tauri/nsis/hooks.nsh`
  (`NSIS_HOOK_POSTUNINSTALL`, `installMode: currentUser` in
  `tauri.conf.json`) asks: **Yes** → delete `%LOCALAPPDATA%\Tempest`
  entirely; **No** (`hook_keep_models`) → keep
  `%LOCALAPPDATA%\Tempest\models\` and remove `runtime`, `tools`, `logs`,
  `state`, `cache`, `config.json`, `models.json`, `ui_state.json`.

## How to get to it (user POV)

The user opens the Tempest window: model picker, wake/unload, settings,
hardware presets, memory/VRAM panel, Paseo panel, catalog downloads, and
the close-to-tray prompt all work through the Tauri IPC bridge. A casing
mismatch is invisible in the UI until the wrong value is silently dropped
(e.g. a runtime install ignoring the requested `rocm_mode`) or an invoke
fails outright (`core_paseo_install`), which is why this contract is
checked programmatically, not by clicking.

## Driving it with tempest-ctl / HTTP / scripts

Static, no daemon needed:

```powershell
python .pi\skills\verify-tempest\helpers\audit_ipc.py
python -m py_compile .pi\skills\verify-tempest\helpers\audit_ipc.py
python scripts\ci_guards.py
node --check desktop\ui\app.js
cargo test --lib --manifest-path desktop\src-tauri\Cargo.toml
```

Expect: audit exit 0 (`=== NO IPC/EVENT/DOM MISMATCHES ===`),
`ci_guards.py` 8/8 `PASS:` (personal paths, reqwest singletons,
no `innerHTML`, `TEMPEST_FORK.md` markers, no stale `launcher/` refs,
blocklisted SHAs, forbidden patterns, protected 6afbcf6 guards),
`node --check` exit 0, and all lib tests passing. A `CASING/ARG` or
`MISSING-ARG` report for a `snake_case` key on a command without
`rename_all` is the exact failure mode fixed in `ecbe0616e` — fix it by
adding `rename_all = "snake_case"` to the Rust command (matching the JS
callers), not by renaming the JS keys.

For the NSIS "No" branch, drive `hooks.nsh` logic on a disposable home
only: seed `%LOCALAPPDATA%\Tempest`-shaped trees under a test home with a
dummy `models\dummy.basalt` plus `runtime/`, `tools/`, `logs/`, `state/`,
`cache/`, `config.json`, `models.json`, `ui_state.json`, then delete
exactly the `hook_keep_models` targets and assert the dummy model
survives. Do not run a real uninstaller against the real
`%LOCALAPPDATA%\Tempest`.

## Gotchas

- **Unverified / manual items — do not claim these as verified:**
  - A compiled NSIS `.exe` install/uninstall: `build_nsis.ps1` requires
    `cargo-tauri` and `makensis` (fallback paths `C:\Program Files
    (x86)\NSIS\makensis.exe` / `C:\Program Files\NSIS\makensis.exe`); both
    are absent on the verification machine, so the script exits 1 at the
    tool check. The `hooks.nsh` logic is verified only by the disposable
    simulation above.
  - Manual GUI click-through: model picker, wake/unload buttons, settings
    saves, close modal (`tempest-close-requested`), and the Agents/Paseo
    panel are exercised by a human, not by any script here. The IPC audit
    proves the bridge contract, not that a button looks right.
  - `tokens.css` is unlinked; if a theme regression appears, check
    `styles.css` first — do not assume `tokens.css` is loaded.
- Adding a new `#[tauri::command]` without registering it in
  `generate_handler![]` (or vice versa) fails the audit as
  `INVOKE-UNREGISTERED`/`UNREGISTERED` — the audit checks both directions.
- The audit's `.emit` scan only counts `receiver.emit("...")` calls; the
  local `emit(...)` closure inside `core_runtime_install` is a helper that
  ultimately emits `core://runtime-progress` — do not "fix" it by adding a
  second event name.
