# verify-tempest — feature index

Drive the features in this exact order. Each feature file has the same four
sections: `## Sub-features`, `## How to get to it (user POV)`,
`## Driving it with tempest-ctl` (or `... / HTTP / scripts`), `## Gotchas`.
A feature is only "verified" when its driving steps pass against a fresh,
disposable `TEMPEST_HOME` (see `../SKILL.md` ## Launch / ## Cleanup) — never
against the real `%LOCALAPPDATA%\Tempest` or `%APPDATA%\tempest`.

| # | Feature | File | Status (at `ecbe0616e`) | Depends on |
|---|---|---|---|---|
| 1 | Cold-start runtime | [cold-start-runtime.md](cold-start-runtime.md) | PASS — live GitHub latest-release install, SHA256 + embeddable Python 3.12 under poisoned env; failure-over-good preserved | — (first) |
| 2 | Paseo onboarding | [paseo-onboarding.md](paseo-onboarding.md) | PASS — portable-Node install works with no Node/npm on `PATH`; `paseo start`/`stop` manage the daemon via `state/paseo.json` | 1 |
| 3 | Catalog downloads | [catalog-downloads.md](catalog-downloads.md) | PASS — Range resume, corrupt `206`/`416` recovery, SHA256 deletion, local register/remove, legacy migration | 1 |
| 4 | Daemon wake & logs | [daemon-wake-and-logs.md](daemon-wake-and-logs.md) | PASS — no-model fail-fast, port-in-use pre-flight, live `17*23 → 391`, `daemon logs`, orphan check | 1, 3 (registered model) |
| 5 | UI / IPC contract | [ui-ipc-contract.md](ui-ipc-contract.md) | PASS (static) — IPC audit exit 0, `ci_guards.py` 8/8, `node --check`; compiled NSIS installer + GUI click-through **unverified/manual** | — (static; run last) |
| 6 | GUI-path live tests | [daemon-wake-and-logs.md](daemon-wake-and-logs.md), [paseo-onboarding.md](paseo-onboarding.md) | MANUAL (GPU + real installs) — `#[ignore]` `gui_daemon_live` (`DaemonHandle`) and `gui_paseo_mgr_live_isolated` (`paseo_mgr`); settings round-trip is non-ignored in `cargo test --lib` | 1, 2, 4 |

## Order to drive them

1. **Build** (`../SKILL.md` ## Launch): `cargo build --release --bins`, then
   create a blank `%TEMP%\Tempest E2E Clean Room` with isolated `APPDATA`
   and the poisoned env.
2. **Cold-start** (`cold-start-runtime.md`): `runtime install --arch auto
   --rocm-mode isolated --with-python` from live GitHub latest, then
   `runtime status` / `probe`.
3. **Paseo** (`paseo-onboarding.md`): `paseo install` with no Node/npm on
   `PATH`, then `paseo status`, `paseo start` / `paseo stop`.
4. **Catalog** (`catalog-downloads.md`): `model recommend` / `model list`,
   local `.basalt` register/remove, legacy `settings.json` migration into
   `config.json` + `ui_state.json`, and the download-failure unit tests.
5. **Daemon** (`daemon-wake-and-logs.md`): negative checks first (no model,
   port occupied), then live wake on a non-default port, `17*23 → 391`,
   `daemon logs`, `daemon stop` with `orphan_tempest_pids: []`.
6. **UI/IPC** (`ui-ipc-contract.md`): `python .pi/skills/verify-tempest/helpers/audit_ipc.py`,
   `python scripts/ci_guards.py`, `node --check desktop/ui/app.js`,
   `cargo test --lib`.
7. **GUI-path live tests** (manual, GPU required — never CI):
   `TEMPEST_LIVE_PASEO_HOME=<home> cargo test --lib gui_paseo_mgr_live_isolated -- --ignored --nocapture`
   and `TEMPEST_LIVE_MODEL=<.basalt> TEMPEST_LIVE_RUNTIME_DIR=<runtime dir> cargo test --lib gui_daemon_live -- --ignored --nocapture`.
   These cover the paths `tempest-ctl` cannot: `paseo_mgr` (Agents tab)
   and `DaemonHandle` (Wake). The settings/config/`ui_state` restart
   round-trip (`settings_config_ui_state_restart_roundtrip_no_clobber`)
   is covered by step 6's `cargo test --lib`.

Stop after each feature and copy evidence out (`../SKILL.md` ## Evidence)
before the next one — a later failure must not destroy earlier proof.
Never commit from this skill; the orchestrator proves it live end-to-end and
commits locally.
