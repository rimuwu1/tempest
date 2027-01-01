# Cold-start runtime

## Sub-features

- Blank, empty `TEMPEST_HOME` whose path contains spaces
  (`%TEMP%\Tempest E2E Clean Room`), resolved via `TEMPEST_HOME` alone
  (no `--home` flag), with an isolated `APPDATA` beneath it.
- Live GitHub latest-release runtime install **without `--source`**: the CLI
  resolves `https://api.github.com/repos/rimuwu1/tempest/releases/latest`
  (`core/runtime.rs` `LATEST_RELEASE_API` / `fetch_latest_release_asset`) and
  picks the `tempest*-windows-{arch}.zip` asset (`resolve_release_asset`).
- SHA256 verification of the downloaded zip (`catalog::download_with_resume`
  with the release asset's `sha256:` digest, written to `runtime/manifest.json`
  by `install_runtime`).
- Embeddable Python 3.12 (`--with-python`, `core/python_env.rs`): downloads
  `python-3.12.8-embed-amd64.zip`, enables `import site` in
  `python312._pth`, and inserts the relative `..\..\runtime` entry so
  `python.exe -m serve.server` finds `<TEMPEST_HOME>\runtime\serve\` while
  staying isolated from host `PYTHONPATH`/`PYTHONHOME`. Marker:
  `<TEMPEST_HOME>\tools\python\requirements.ok`.
- Hostile environment survival: poisoned `ROCM_PATH`, `HIP_PATH`,
  `HIP_PATH_70`, `HSA_OVERRIDE_GFX_VERSION`, `MIOPEN_*`, `HIP_VISIBLE_DEVICES`,
  `PYTHONPATH`, `PYTHONHOME`, a fake TheRock `bin\amdhip64_7.dll` (corrupt),
  and a poison `sitecustomize.py` that raises — all stripped in `isolated`
  mode by `resolve_runtime_env` / `isolated_rocm_unset_vars` and the isolated
  Python env (`apply_isolated_python_env` removes `PYTHONPATH`/`PYTHONHOME`).
- Failure-over-good-install preservation: a failed install (bad SHA256 or
  corrupt zip) must clean `cache\runtime-download.zip[.part]` and
  `cache\runtime-staging` and leave a pre-existing working
  `<TEMPEST_HOME>\runtime\` untouched (`install_runtime` stages into
  `cache\runtime-staging` and only swaps on success).

## How to get to it (user POV)

A brand-new user double-clicks Tempest (or the first `tempest-ctl` run) with
no prior install: Tempest must detect the GPU, download the isolated ROCm
runtime for that GPU family, install an isolated Python, and report itself
ready — without touching the machine's ROCm, Node, or Python installs. The
verifier reproduces that first-run exactly: an empty home, a poisoned
environment that would break a naive launcher, and no `--source` shortcut.

## Driving it with tempest-ctl / HTTP / scripts

Build first (`cargo build --release --bins`), then launch the clean room
exactly as in `../SKILL.md` ## Launch (blank `%TEMP%\Tempest E2E Clean Room`,
isolated `APPDATA`, poisoned env, no `--home`):

```powershell
<ctl> --json probe
<ctl> --json runtime install --arch auto --rocm-mode isolated --with-python
<ctl> --json runtime status
<ctl> --json probe
```

`<ctl>` is `<REPO>\desktop\src-tauri\target\release\tempest-ctl.exe`.
Expect `runtime install` rc=0 with `runtime.installed: true`,
`runtime.python_installed: true`, `runtime.requirements_installed: true`,
`python_version: "3.12"`, and a `sha256` matching the release asset; the
second `probe` must report `hardware.gpu_arch`/`arch_family` consistent with
`--arch auto` (e.g. `gfx1201`/`rdna4` on the reference machine) and
`config.rocm_mode: "isolated"`. Allow up to 600s for the download.

Then prove failure-over-good preservation in a **separate** disposable home:
seed `<TEMPEST_HOME>\runtime\bin\tempest.exe` plus a marker file, serve a
corrupt zip (or pass a wrong `--sha256`), run

```powershell
<ctl> --json runtime install --arch rdna4 --rocm-mode isolated --source <bad-zip> --sha256 0000000000000000000000000000000000000000000000000000000000000000
```

Expect rc≠0, `cache\runtime-download.zip` and `.part` absent,
`cache\runtime-staging` absent, and the seeded `tempest.exe` + marker
byte-identical. `--source` is a local path or `http(s)://` URL.

Unit-level backup: `cargo test --lib core::runtime::tests` (includes
`install_runtime_extract_failure_preserves_working_runtime` and the
`_pth` / isolated-env tests in `core::python_env::tests`).

## Gotchas

- `--arch auto` calls `probe::run_probe` and fails with "Auto arch detection
  found unsupported GPU" on non-RDNA4/RDNA3 hardware — pass `--arch rdna4`
  or `--arch rdna3` explicitly instead of treating it as an install bug.
- No `--source` means live network to `api.github.com` + the release asset
  host; a failure there says "GitHub release API unreachable…" and is a
  network/environment failure, not a code failure — retry or pass `--source`
  explicitly and record which path was used.
- `runtime install` alone does **not** install Python; only `--with-python`
  (CLI) runs `python_env::install_python`. The UI `core_runtime_install`
  command installs Python itself, so the two paths differ on purpose.
- A stale `state\daemon.json` or a foreign server on the port is irrelevant
  here, but `runtime status` reads the real `runtime/manifest.json` — a
  hand-seeded `runtime\` without a manifest reports `arch`/`version` as
  `null` even when `installed: true`.
- Do not "fix" a poison failure by removing the poison: the point is that
  `isolated` mode strips `ROCM_PATH`/`HIP_PATH`/`HIP_PATH_*`/`MIOPEN_*`/
  `HSA_OVERRIDE_GFX_VERSION`/`HIP_VISIBLE_DEVICES` and any TheRock/HIP `PATH`
  entries, and that embeddable Python ignores `PYTHONPATH`/`PYTHONHOME`.
