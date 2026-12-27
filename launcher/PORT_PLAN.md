# Tempest Launcher — 1:1 Port Plan (PORT_PLAN.md)

Goal: rebuild `launcher/` (iced 0.13, Rust) into a true 1:1 port of
(a) the Tempest web console (`serve/web/`) and (b) the Paseo harness UI
(`paseo-ref/packages/app/src`), keeping `backends.rs`, `config_sync.rs`,
`hardware_presets.rs`, `models_catalog.rs`, `usage_log.rs`, `vram_apps.rs`,
`theme.rs` as-is.

## Verdict on `paseo-ref/packages/app/gpui`

**Not relevant as Rust source.** It is a React Native + GPUI hybrid:
`gpui/desktop/src/main.rs` registers a native module (`react-native-gpui`,
V8 + Zed GPUI) and `services.rs` is a SQLite replica bridge — no UI layout
code. The Paseo UI is TypeScript/TSX (`packages/app/src`). The only real Rust
engine is `packages/paseo-ghostty-terminal` (`paseo-ghostty-vt`: bindgen FFI
over libghostty-vt C) — too heavy to vendor for this launcher; use it as a
*reference* for terminal behavior only. The harness port below is therefore a
Rust re-implementation of the TSX surfaces against local process/git/PTY
backends.

---

## 1. `serve/web/` surfaces → Rust modules + endpoints

Server base URL: configurable, default `http://127.0.0.1:8080` (serve
`--port` default 8080, host 127.0.0.1). Bearer key optional (`--api-key`),
sent as `Authorization: Bearer …` (mirrors `lock.js`; 401 → lock panel).

| Web surface (file) | Rust module / widget | Endpoint |
|---|---|---|
| Shell + view switch (`shell.js`) | `main.rs` (Console ⇄ Requests view, key routing) | — |
| Topbar: brand, model picker, status, nav, Share, "…" (`topbar.js`) | `topbar.rs` | `GET /api/state/stream` (models, live, startup), `POST /v1/load`, `POST /v1/unload`, `/sleep`, `/wake` |
| Hero: decode/prefill figures + 60 s charts + heat scale (`app.js` L36–185) | `hero.rs` + `charts.rs` (iced `canvas`) | `GET /api/state/stream` (`live`, `history`, `best`, `requests`) |
| Hex expert map, 576 cells, tier colors, routing heat (`app.js` L185–450) | `hexmap.rs` (iced `canvas`: pointy-top hex layout per `mapLayout`, tiers t0–t3 = `#B8C9DC`/`#818CF8`/`#475569`/`#FACC15`, miss outline `#8FA0AE`, off `--raised`) | `GET /api/state/stream` (`experts_map`, `gaps`, `engine`) |
| Tabs req/stats/slots/hw/logs + badges, keys 1–5/L, `#tab=` persist (`app.js` L450–485) | `panels.rs` (tab bar; pane switch; localStorage → `dirs` json) | — |
| Requests pane (queue/history table, draft/expert cols) (`app.js` L635–733) | `panels.rs::req_pane` | `GET /api/state/stream` (`requests`) |
| Stats pane (ctx history chart + last/best/cache lists) (`app.js` L729) | `panels.rs::stats_pane` + `charts.rs` | state stream (`history`, `conversation`) |
| Slots pane (cards/grid, spark, ctx bar, accept %) (`app.js` L485–635) | `panels.rs::slots_pane` | state stream (`slots`, `history.slot_tok_s`) |
| Hardware pane (rich/compact/table by GPU count, System col) (`app.js` L733–835) | `panels.rs::hw_pane` | state stream (`hardware`, `hardware_static`) |
| Logs pane (level colors, warn count, filter, jump) + ticker (`app.js` L922–980, `logs.js`) | `panels.rs::logs_pane` + `tail.rs` | `GET /api/logs/stream` (SSE, resumable `?after=`), `GET /api/logs` |
| Footer: ticker, totals, heart (`index.html` footers) | `tail.rs` | `GET /api/state/stream` (`totals`) |
| Pricing dialog + totals reset (`app.js` L999–1105) | `dialogs.rs` | `POST /api/pricing`, `POST /api/totals-reset` |
| Lock screen (`lock.js`) | `lock.rs` | any endpoint 401 → show; key kept in app data dir |
| Chat drawer 420 px (`chat.js`, `#chat` css) | M2: `chat.rs` | `POST /v1/chat/completions` (SSE), `GET /api/salty/config`, `GET /api/docs/search?q=`, `GET /api/docs/read?path=&section=` |
| Bench panel, 4 fixtures fixed order (`bench.js`) | M2: `bench.rs` | `POST /v1/chat/completions` ×4 (conv/struct/prose/prefill) |
| Requests view `/api-monitor` (list + reader, tabs read/tools/input/response) (`monitor.js`) | M2: `requests_view.rs` | `GET /api/monitor`, `GET /api/monitor?id=`, `POST /api/monitor/clear` |
| Share card (`share.js`) | M2: `share.rs` (canvas → png copy) | — |
| i18n (5 langs) | **Skipped** (English only; note in README) | — |
| Fonts Geist / Geist Mono (`fonts/*.woff2`) | `theme.rs` + `main.rs` Settings.fonts — **woff2 not readable by fontdb 0.16/ttf-parser; convert to TTF once** (fonttools or upstream TTF), `include_bytes!` | — |

Layout tokens to hard-code in `theme.rs` (already ~90 % there): bg `#080B10`,
surface `#0C1017`, raised `#1B2433`, line `#18202B`, line-soft `#121821`, fg
`#E7EEF5`/`#9AA8B8`/`#6C7B8C`, accent `#38BDF8` (+ rgba .42 line), warn
`#FACC15`, err `#F43F5E`, ok `#4ADE80`; gut 40 px, head 64 px, foot 36 px;
fs 11/12/13/14/24/hero-clamp(56, min(7.5vh,5.2vw), 128); hero grid
`1.2fr / 1fr / minmax(380px,30%)`, col-gap clamp(48,4.5vw,96); panel height
clamp(360px,40vh,520px); chart min-h 140 px; map min-h 160 px; mon grid
`minmax(280px,360px) / 1fr` gap 40 px.

## 2. `paseo-ref` harness surfaces → Rust modules + local backends

| Paseo surface (TSX) | Rust module | Backend |
|---|---|---|
| Sidebar nav: new-workspace / search / schedules header, usage footer, plugin groups (`sidebar-nav/`) | `paseo/sidebar.rs` | local state json (`dirs`) |
| Workspace shell: tab strip, explorer file tree, split panes, header bar (`screens/workspace/`) | `paseo/workspace.rs` | `std::fs` walk for tree; tabs = open agent sessions |
| Live streaming timeline, bottom anchor, disclosure, chat-find (`agent-stream/`, `timeline/`) | `paseo/timeline.rs` | spawn agent CLI via `tokio::process` (pi/OpenCode), parse stdout JSONL events; render rows in `scrollable` |
| Tool-call cards: presentation, expansion, detail levels (`tool-calls/`) | `paseo/tool_calls.rs` | same event stream (tool_use/tool_result frames) |
| Composer: input, model picker, effort cycle, attachments, queue (`composer/`, `agent-controls/`) | `paseo/composer.rs` | model list from `models_catalog.rs`; effort `low/medium/high/xhigh` (reuse `EFFORT_OPTS`); send = spawn agent run |
| Git changes pane: uncommitted/base mode, unified/split, tree, collapse (`panels/changes/`) | `paseo/git.rs` | **shell out to `git`** (`status --porcelain`, `diff`, `log`) — same approach as Paseo's `git-metadata/run-git-command`; no libgit2 |
| Terminal panel (`terminal/`, ghostty-vt reference) | `paseo/terminal.rs` | `portable-pty` (ConPTY on Windows) + `vtparse` (pure Rust); ghostty-vt is reference-only |
| Multi-agent status / queue (`agent-queue/`, `workspace-status/`) | `paseo/agents.rs` | process table from spawned sessions |
| Paseo daemon WS bridge (agent.*, workspace.*, diff.subscribe, terminal.*) | **deferred** — optional `tokio-tungstenite` client only if a running daemon is configured; default is fully local | — |

## 3. Cargo crate additions (minimal, Windows-friendly)

```toml
iced = { version = "0.13", default-features = false, features = ["tiny-skia", "tokio", "advanced", "canvas", "svg"] }
portable-pty = "0.8"        # ConPTY (Windows) / forkpty (Unix)
vtparse = "0.5"             # pure-Rust VT parser for the terminal panel
pulldown-cmark = "0.12"     # markdown for chat + timeline rows
```

- `canvas` (iced_renderer/geometry) — hex map, charts, share card. Rasterized
  CPU-side by tiny-skia: **0 MiB GPU overhead claim holds**.
- `svg` (resvg) — `mark.svg` brand + icon set; optional, can draw with canvas.
- SSE: **no crate** — hand-rolled parser mirroring `logs.js` `createLogParser`
  (`\n\n` frames, `data: ` lines) over reqwest's existing `stream` feature.
- Git: **no crate** — shell out to `git.exe` (Paseo does the same).
- Fonts: convert `serve/web/fonts/*.woff2` → `.ttf`, embed via `include_bytes!`
  into `Settings.fonts` (fontdb 0.16 + ttf-parser cannot read woff2).
- Keep: serde, serde_json, tokio, reqwest (rustls), chrono, dirs. No rusqlite,
  no wgpu, no libgit2, no bindgen/C toolchain.

## 4. Milestones

**M1 — 1:1 Web Console shell + metrics + hex + charts + tabs**
`main.rs` (shell, fonts, Settings), `api.rs` (client + SSE state/logs streams,
StateSnapshot serde structs mirroring `service.py state()` keys: engine, live,
requests, best, experts_map, gaps, totals, conversation, hardware,
hardware_static, history, slots, models, startup), `topbar.rs`, `hero.rs`,
`charts.rs`, `hexmap.rs`, `panels.rs` (5 tabs), `tail.rs`, `theme.rs`
(extend tokens), `lock.rs` (key + 401). Existing modules untouched.
Acceptance: pixel-compare against `serve/web` at 1280×800 — palette hexes,
type scale, hero grid, hex tiers, tab badges, ticker colors.

**M2 — 1:1 Chat + Bench + Monitor + Logs + Share**
`chat.rs` (SSE stream, markdown via pulldown-cmark, thinking/tool blocks,
stat line, Salty tools → `/api/salty/config` + docs endpoints), `bench.rs`
(4 fixtures, fixed order, seeded filler port of `benchFiller`),
`requests_view.rs` (`/api/monitor` list + reader), `share.rs` (card → png),
pricing/totals dialogs, logs filter/jump parity.

**M3 — 1:1 Paseo sidebar + sessions + git diffs + terminal + composer**
`paseo/` modules per §2; terminal panel last (PTY + vtparse); optional
daemon WS bridge only if asked.

---

## Recommended M1 file split

```
src/main.rs        app shell, Message, update/view, Settings (fonts, window)
src/api.rs         HTTP/SSE client + StateSnapshot structs
src/topbar.rs      topbar (brand, model picker, nav, share/more menus)
src/hero.rs        decode/prefill figures + heat scale + chart hosts
src/charts.rs      canvas primitives: lines/area/baseline/tick/hover
src/hexmap.rs      576-cell hex layout, tier paint, routing heat overlay
src/panels.rs      tab bar + req/stats/slots/hw/logs panes
src/tail.rs        footer ticker/totals/heart
src/lock.rs        API-key lock panel
src/theme.rs       (extend) exact web tokens
src/{backends,config_sync,hardware_presets,models_catalog,usage_log,vram_apps}.rs  (keep)
```
