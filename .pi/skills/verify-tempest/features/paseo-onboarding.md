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
- Real gap: `tempest-ctl` has **no `paseo start` or `paseo stop` subcommand**
  — `usage_value()` lists only `paseo status` and `paseo install`
  (`--dry-run`, `--node-source`, `--node-sha256`). Starting/stopping Paseo
  is done from the UI (`start_paseo`/`stop_paseo` Tauri commands in
  `main.rs`), not the CLI.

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

Record the gap explicitly (do not fail the feature for it):

```powershell
<ctl> --json paseo start   # expect rc=1, usage: tempest-ctl paseo <status|install>
<ctl> --json paseo stop    # expect rc=1, same
```

Unit-level backup: `cargo test --lib core::paseo::tests` (node-major parsing
and the strategy decision tree).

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
- `paseo install` only installs; it never starts a server. Do not write a
  test that expects a Paseo process or port after install — that is the
  recorded `start`/`stop` GAP, and the UI owns it via `start_paseo`.
