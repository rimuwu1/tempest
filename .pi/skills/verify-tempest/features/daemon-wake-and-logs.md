# Daemon wake & logs

## Sub-features

- No-model fail-fast: `daemon start` with no `config.model` and an empty
  registry returns "No model configured or registered; run `tempest-ctl
  model register` or `model install`." immediately, before spawning
  anything (`daemon_ctl::start_daemon`).
- Port-in-use TCP bind check: `check_port_available` does a real
  `TcpListener::bind(("127.0.0.1", port))` **before** spawning, so a foreign
  server (e.g. Ollama) on the port fails with "Port <port> is already in
  use by another process" in well under a second instead of being mistaken
  for a healthy Tempest via `/health`.
- Double-Wake / close-mid-Wake safety (UI daemon, `core/daemon.rs`): a
  second `wake_model` while `DaemonPhase::Starting` waits on the owner's
  phase transition instead of polling `/health` against a stale previous
  engine; `unload_now` mid-wake cancels before spawn, and a child spawned
  just as the phase leaves `Starting` is killed rather than left untracked
  (Job Object `attach_child_to_kill_job`).
- Live wake: `daemon start` writes `state\tempest-serve.json`, spawns the
  runtime `tempest.exe`, polls `GET http://127.0.0.1:<port>/health`
  (`probe_health`: 200 and not `loading`, or `loaded: true`) until the
  `timeout_secs` deadline, then reports `running: true, healthy: true`.
- Logs: `daemon logs` (`daemon_ctl::read_daemon_logs`) returns the last
  `DAEMON_LOG_TAIL_LINES = 60` lines of `<TEMPEST_HOME>\logs\daemon.out`
  and `daemon.err`; the UI equivalent is the `core_daemon_logs` Tauri
  command (`main.rs`). Missing files yield empty strings, not errors.
- Managed vs orphan PIDs: `status_daemon` partitions all `tempest.exe`
  PIDs into `managed_pids` (state PID + descendants) and
  `orphan_tempest_pids` (unmanaged only). `daemon stop` kills the state
  PID's whole tree (`taskkill /PID <pid> /T`, escalating to `/F`), then
  reports `running: false, managed_pids: [], orphan_tempest_pids: []`.

## How to get to it (user POV)

The user presses Wake (or the onboarding "continue"): Tempest loads the
selected model and serves on its port. If no model is chosen, or something
else already uses the port, Tempest says so immediately instead of hanging
or serving the wrong model. Pressing Wake twice, or closing mid-load, must
never leave a stray engine running. After waking, the user can read the
startup logs and stop the server cleanly.

## Driving it with tempest-ctl / HTTP / scripts

Negative checks first (fresh home, runtime installed, **no** model):

```powershell
<ctl> --json config set port <non-default-port>
<ctl> --json daemon start --timeout-secs 15   # expect rc!=0, fast, "No model"
# occupy the port with a listener, then:
<ctl> --json daemon start --timeout-secs 15   # expect rc!=0, <1s, "already in use"
```

Then register a real model, point `config` at it, and wake on a
non-default port (never the user's `:11434`):

```powershell
<ctl> --json model register <model.basalt> --id <id>
<ctl> --json config set model <id>
<ctl> --json daemon start --timeout-secs 180
<ctl> --json daemon status   # running: true, healthy: true, managed_pids >= 1, orphan_tempest_pids: []
Invoke-RestMethod http://127.0.0.1:<port>/health
```

Live chat proof — expect a content string containing `391`:

```powershell
$body = @{ model = '<id>'; messages = @(@{ role = 'user'; content = 'What is 17 * 23? Answer with just the number.' }); max_tokens = 32; temperature = 0.0; reasoning_effort = 'none' } | ConvertTo-Json -Depth 5
Invoke-RestMethod -Uri http://127.0.0.1:<port>/v1/chat/completions -Method Post -ContentType 'application/json' -Body $body
```

Then logs and stop:

```powershell
<ctl> --json daemon logs
<ctl> --json daemon stop
<ctl> --json daemon status   # running: false, managed_pids: [], orphan_tempest_pids: []
```

Double-Wake / close-mid-Wake are UI-level (`wake_model` / `unload_model` /
`quit_app` in `main.rs`): drive them only via the GUI, or rely on the
`core::daemon` phase guards and `core::daemon_ctl` tests
(`cargo test --lib core::daemon_ctl::tests` covers the port bind check and
the last-60-lines log tail). Copy `logs\daemon.{out,err}` into the evidence
directory before `daemon stop` cleanup.

## Gotchas

- The no-model and port-in-use checks must be **fast** (seconds, not the
  90s/180s health deadline). If `daemon start` hangs on a foreign port,
  `check_port_available` is not running — that is the bug this feature
  exists to catch.
- `daemon start` when a previous state file exists and its PID is alive
  errors with "Daemon already running (pid=…, port=…); run `daemon stop`
  first" — run `daemon stop` first; do not delete `state\daemon.json` by
  hand to "fix" it.
- `healthy: true` from `daemon status` only means `/health` answered
  loaded on the configured port — a foreign server on the same port would
  also answer, which is exactly why the pre-flight bind check exists.
  Always pair it with `managed_pids`/`orphan_tempest_pids`.
- Never use `Get-Process tempest | Stop-Process` for cleanup: that kills
  every `tempest.exe` on the machine, including a user's live model.
  `daemon stop` on the disposable home is the only sanctioned stop.
- `daemon logs` tails the **last 60 lines** only; if the startup error is
  earlier, read the raw `logs\daemon.err` from the evidence copy.
