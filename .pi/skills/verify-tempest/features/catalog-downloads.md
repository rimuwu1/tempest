# Catalog downloads

## Sub-features

- Bundled catalog `catalog/models.json` (embedded via `include_str!` in
  `core/catalog.rs` `BUNDLED_CATALOG_JSON`): every entry carries `id`,
  `hf_repo`, `filename`, `sha256`, `tier` (`verified`/`compatible`), and
  `min_*`/`recommended_*` VRAM/RAM; downloads verify the file against the
  entry's `sha256` (`install_model` / `download_model`, `sha256_override`
  wins over the entry value).
- Fit engine (`evaluate_fit` / `recommend_models`): deterministic
  VRAM/RAM/arch matrix — unsupported arch is always `TooLarge`, RDNA4 vs
  RDNA3 picks different `recommended_kv` (e.g. `nvfp4` vs `q4_0`/`int8`).
  `model recommend` and `model list [--refresh]` surface it; `--refresh`
  requires `config catalog_url` set.
- HTTP `Range` resume downloader (`download_with_resume` /
  `download_with_resume_with_progress`): writes `<dest>.part`, sends
  `Range: bytes=<existing>-`, trusts `Content-Range` over the requested
  offset, and only atomically renames `.part` → `<dest>` after a full
  transfer and (when expected) SHA256 verification.
- Corrupt `206`/`416` recovery: a `206` starting before the `.part` offset
  truncates instead of appending; a `206` starting ahead of the `.part`
  discards it and fails; a `416` whose total ≠ `.part` size discards the
  `.part` and fails; a `416` whose total equals the `.part` size proceeds
  to hash verification.
- SHA256 mismatch deletes **both** the `.part` and any stale `<dest>` and
  returns an error (no corrupt final artifact); `runtime install` repeats
  the deletion for `cache\runtime-download.zip`.
- Local `.basalt` register & remove: `model register <local.basalt> --id
  <id>` (`catalog::register_local_model`, registry at
  `<TEMPEST_HOME>\models.json`), `model remove <id>` (`remove_model`),
  `model install <id> [--url <override>] [--sha256 <hex>]`.
- Legacy migration: on `config get`, `load_config` calls
  `migrate_legacy_settings` for `%APPDATA%\tempest\settings.json` (v0.1.x,
  read via `settings::legacy_settings_file` → `config_base_dir()` which
  honours `$APPDATA`). `proxy_port` → `config.json` `port`; the
  `qwen4-35b-a3b` (else first) `model_defaults` entry maps `kv`/`ctx`/
  `spec`/`vision`/`budget` → `kv`/`context`/`spec`/`vision`/
  `resident_budget_gib`; UI prefs (`theme`, `close_action`,
  `idle_timeout_mins`, `start_with_windows`, `attach_model_to_app`,
  `topbar_collapsed`, **`model_dirs`**) go to `ui_state.json`. Guarded by
  `state\legacy-migrated.json` (idempotent, never clobbers an existing
  `config.json`/`ui_state.json`, never modifies the legacy file, missing or
  corrupt legacy file is a silent no-op).

## How to get to it (user POV)

The user browses the model catalog, sees which models fit their GPU/RAM,
downloads one (resuming if interrupted), or registers a `.basalt` they
already have. Upgrading from v0.1.2 should silently carry their port, model
defaults, theme, and model folders into the new `config.json` /
`ui_state.json` without touching the old `settings.json`.

## Driving it with tempest-ctl / HTTP / scripts

```powershell
<ctl> --json model list
<ctl> --json model recommend
<ctl> --json model register <local.basalt> --id <id>
<ctl> --json model list
<ctl> --json model remove <id>
```

`<ctl>` is `<REPO>\desktop\src-tauri\target\release\tempest-ctl.exe`.
`model remove` must fail (rc≠0) for an unregistered id. A real
`model install <id>` downloads tens of GiB — prefer the unit/Range tests
below for the download contract and use `model install` only with a
`--url` override to a local test server.

Download contract, without a multi-GiB file — run the in-tree Range-server
tests plus a local HTTP Range server against `runtime install` (same
`download_with_resume`):

```powershell
cargo test --lib core::catalog::tests
```

Covers: fresh download + SHA256, seeded `.part` resume, abort-then-resume,
`206` restarting at 0 truncating garbage, `416` oversized `.part` discard,
and SHA256 mismatch deleting stale dest + `.part`. With a local Range-capable
server, also drive `runtime install --source http://127.0.0.1:<port>/good.zip
--sha256 <hex>` with a pre-seeded `cache\runtime-download.zip.part` and
confirm rc=0, correct `runtime/manifest.json` SHA, and no leftover `.part`.

Legacy migration (fresh home, isolated `APPDATA`):

```powershell
# seed %APPDATA%\tempest\settings.json with proxy_port, model_dirs,
# theme "light", idle_timeout_mins 15, close_action "minimize", model_defaults
<ctl> --json config get
<ctl> --json config set port 12345
<ctl> --json config get port   # must stay 12345: migration must not re-run
```

Assert `config.json` (`port`, `kv`, `context`, `spec`, `vision`,
`resident_budget_gib`), `ui_state.json` (incl. `model_dirs`), the
`state\legacy-migrated.json` marker, and that the seeded `settings.json`
is byte-identical before and after. Seed `close_action` as the lowercase
serde value `"minimize"` — `"Minimize"` does not parse as `TempestSettings`
and the migration correctly no-ops on it.

## Gotchas

- `model list --refresh` / `model recommend --refresh` error out when
  `catalog_url` is unset — that is correct behaviour, not a catalog bug.
  Plain `model list` falls back to the bundled catalog.
- A `206` that starts **ahead** of the `.part` (gap) is treated as corrupt
  and discarded — a test server must return a `Content-Range` start ≤ the
  requested offset or the download fails by design.
- `download_with_resume` only deletes `<dest>` on SHA256 mismatch; other
  failures may leave a `.part` for the next resume — that is intended.
- Migration runs on **every** `load_config` but is one-shot via the marker;
  if `config.json` already exists, only `ui_state.json` is written. Testing
  "edit survives" requires the `config set` + re-`get` sequence above, not
  a single `get`.
- `close_action` in a real v0.1.2 file is lowercase (`"minimize"` /
  `"quit"` / `"ask"` — `ThemeMode`/`CloseAction` use
  `#[serde(rename_all = "lowercase")]`). The UI's `from_label` accepts the
  display labels, but the file format does not.
