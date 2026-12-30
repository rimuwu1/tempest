# Tempest

**Tempest is a consumer single-GPU Windows & RDNA 3/4 inference engine** tuned for **8–16 GB VRAM, 16–32 GB DDR5 RAM, and NVMe SSDs** (with dynamic auto-scaling up to 24 GB+ GPUs and Linux ROCm). Built on top of [Caldera](https://github.com/yassinsolim/caldera) and [Basalt](https://github.com/jesdga95/basalt), it delivers full **256K–512K** filled contexts, RDNA 4 pipelined attention and speculative decoding, live multi-slot CoW prefix sharing, and a Tauri v2 desktop app (`desktop/`).

<p align="center">
  <img src="docs/img/tempest-showcase.png" alt="Tempest Qwen4-35B-A3B RX 9070 XT performance showcase" width="840">
</p>

<p align="center">
  <img src="docs/img/tempest-glimmer-showcase.png" alt="Tempest Muse-Glimmer-1.5-30B RX 9070 XT performance showcase" width="840">
</p>

<p align="center">
  <img src="docs/img/tempest-qwen-demo.gif" alt="Tempest live Qwen4-35B-A3B 660.8 tok/s console recording" width="49%">
  <img src="docs/img/tempest-glimmer-demo.gif" alt="Tempest live Muse-Glimmer-1.5-30B 686.9 tok/s console recording" width="49%">
</p>

## Why Tempest? (Relationship to Caldera & Basalt)

Tempest keeps the upstream engine chassis intact and focuses specifically on consumer desktop AMD hardware:

1. **Opinionated Windows & RDNA 3/4 desktop stack** — Tauri v2 desktop app (`desktop/`), live ADLX GPU telemetry, Windows HIP non-cooperative spinlock and doorbell hardening (`6afbcf6`), and a strict `> 0.5%` `gfx1201` regression blocklist tracked in [`TEMPEST_FORK.md`](TEMPEST_FORK.md).
2. **Memory & concurrency features for 8–16 GB cards** — `q4_0` and `k8v5` `--kv-disk` with 2-blocks-per-4K split-scale packing and sequential `256 KiB` NVMe extent coalescing, pipelined `uint4` RDNA 4 `q4_0` union prompt attention, `StrideKV` (`--kv-disk-stride`), live HIP VMM Copy-on-Write shared-prefix KV, lazy `2 MiB` global KV VMM on `Muse-Glimmer`, async NVMe `ConversationStore::prefetch()`, and dynamic `--kv-disk auto` / `--kv-resident auto` + OS-aware WDDM headroom sizing.
3. **Upstream-friendly fork** — never runs wholesale merges; cherry-picks from Caldera and Basalt commit-by-commit through the 4-bucket triage gate in [`TEMPEST_FORK.md`](TEMPEST_FORK.md). Self-contained HIP fixes remain easy to send upstream.

## Verified Benchmarks

All live numbers below were measured on **1× AMD Radeon RX 9070 XT (`gfx1201`, 16 GB VRAM) · Ryzen 5 7500F · 32 GB DDR5 · Windows 11 · NVMe SSD** and recorded verbatim in `benchmarks.md`.

### 1. Peak Speed

| Model & Pack | Workload | Prefill | Decode | Draft Accept |
| --- | --- | :---: | :---: | :---: |
| **`Muse-Glimmer-1.5-30B`** (`STQ-3.00bpw`, `nvfp4`, `spec=16`, `256K`) | Verbatim JSON (`reasoning_effort=none`) / `STRUCT_200` / `45`-row JSON | `1,568.7 t/s` | **`686.9 t/s`** avg (**`772.7`** peak burst) · **`666.0`** `STRUCT_200` · **`514.6`** `45`-row | `95.9%` (`3,750/3,909`) · `95.4%` · `91.7%` |
| **`Muse-Glimmer-1.5-30B`** (`STQ-3.00bpw`, `nvfp4`, `spec=16`, `256K`) | Code (`LRU+TTL`, `320` tok) | `505.3 t/s` | **`274.7 t/s`** | `297/480` (`61.9%`) |
| **`Swift-Qwen4-35B-A3B-NVFP4`** (`nvfp4`, `budget=8–10 GiB`, `256K`) | Verbatim JSON (`spec=32`, `MOE=0`) / `json30` / Code / Prose | `3,120.8` (`4.6K`) · **`5,919.4`** (`49.4K`) · **`6,918.5`** (`35K`) | **`660.8`** avg (**`723.0`** peak burst, `0.0 GiB` SSD) · **`620.7`** (`r_2630`) · **`484.5`** `json30` · **`235.7`** code · **`163.0`** prose | `94.8–95.1%` (`99.7%` VRAM) |

### 2. Daily-Driver Filled Context (`17 * 23 -> 391` + 2/2 Exact Calibration Markers)

| Model & Config | Filled Tokens | Context | Prefill | Decode | Backing / VRAM | Checks |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen4` `nvfp4` pure VRAM** (`spec=8`, no `--kv-disk`) | **`251,561`** | `256K` | **`6,917 t/s`** (`36.4s` wall) | **`189.1 t/s`** (`92%`) | `1.8 GiB` VRAM (`0.0%` SSD) | `391` + 2/2 PASS |
| **`Qwen4` `q4_0 --kv-disk --kv-resident 20480`** (`spec=0`) | `36,721` | `256K` | **`4,433.4 t/s`** | `102.7 t/s` | `1,170.05 MiB` NVMe | `391` + 2/2 PASS |
| **`Qwen4` `q4_0 --kv-disk --kv-resident 20480`** (`spec=8`) | `36,721` | `256K` | **`4,719.6 t/s`** | `122.0 t/s` (`58.2%`) | `1,170.05 MiB` NVMe | `391` + 2/2 PASS |
| **`Qwen4` `q4_0 --kv-disk --kv-resident 20480`** (`spec=8`) | **`240,177`** | `256K` | **`6,130.7 t/s`** (`41.74s` wall) | **`103.5 t/s`** (`63.3%`) | `1,269.39 MiB` NVMe | `391` + 2/2 PASS |
| **`Qwen4` `q4_0 --kv-disk --kv-resident 20480`** (`spec=8`) | **`480,177`** | `512K` | **`5,322.8 t/s`** (`93.05s` wall) | **`92.9 t/s`** (`59.5%`) | `2,538.58 MiB` NVMe | `391` + 2/2 PASS |
| **`Muse-Glimmer` `nvfp4`** (`spec=16`, `--vision off`) | `122,936` | `256K` | **`1,416.3 t/s`** | **`110.8 t/s`** (`29.1%`) | `2,654 MiB` free | 2/2 PASS |
| **`Muse-Glimmer` `nvfp4`** (`spec=16`, `--vision off`) | **`233,600`** | `256K` | **`1,120.0 t/s`** | **`93.2 t/s`** (`29.4%`) | `2,654 MiB` free | `391` + 2/2 PASS |
| **`Muse-Glimmer` `nvfp4` lazy VMM** (`spec=16`, auto `384 MiB` reserve, `DXGI=0`) | `13,092` | **`512K`** | **`1,688.0 t/s`** (`4.89×` vs `345.3` cliff) | **`150.6 t/s`** (`32.6%`) | **`3,590 MiB` free** (`KV pool 3.12 GiB`) | `391` + 2/2 PASS |

*Note:* The `Muse-Glimmer` `512K` lazy VMM run (`1,688.0 t/s` pp, `1,492.1 t/s` pp / `510.3 t/s` tg on repeated JSON) eliminated the `345.3 t/s` Windows WDDM prefill cliff with **no** manual `--vram-reserve-mib` override. At `ctx=262144`, `Muse-Glimmer` also scales across `15.6K` (`1,684.2 pp / 118.5 tg`), `31.0K` (`1,650.6 pp / 107.1 tg`), and `61.6K` (`1,568.9 pp / 109.8 tg`) with 2/2 exact markers.

### 3. Multi-Agent Concurrency

| Feature / Benchmark | Config | Baseline | With Feature | Parity / Errors |
| --- | --- | :---: | :---: | :---: |
| **Live CoW Shared-Prefix VMM** (`Muse-Glimmer`) | `ctx=65536`, `--max-running 4`, `4 × 32,200` tok shared prefix (`--spec 0`) | `KV pool 3.56 GiB` · `91.33–91.45s` | **`KV pool 4.47 GiB` (`+931 MiB`)** · **`52` shared `2 MiB` extents (`312.0 MiB` freed, `3.0×` prefix reduction)** · `91.35–91.51s` (`0.0%` overhead) | `4/4` bit-exact · `8/8` markers |
| **Async NVMe `ConversationStore::prefetch()`** (`Muse-Glimmer`) | `ctx=40960`, `--max-running 2`, `6 × 24,064`-tok cycle | `disk_read 43.1 ms` · `swap_admit 308.8 ms` · `31.0 t/s` | **`disk_read 20.0 ms` (`-53.6%`, `0.0 ms` on prefetched swaps)** · **`swap_admit 279.2 ms` (`-9.6%`)** · `31.3 t/s` (`+1.0%`) | `6/6` hits · `0` errors |
| **Multi-Slot Aggregate** (`Qwen4` `Swift-NVFP4`) | `16K` ctx, `nvfp4`, `budget=8 GiB` | `1×`: `120.1 t/s` | `2×`: **`219.7 t/s`** (`1.83×`) · `4×`: **`471.7 t/s`** (`3.93×`) | Verified |

*Apples-to-apples BetterBench (`v0.1.2` vs stock Caldera `v0.7.3`, `Swift-Qwen4-35B-A3B-NVFP4.basalt`, `256K` `nvfp4` `spec=8`, `0.0 GiB` SSD spill, 10 passes):* weighted decode **`193.8`** vs `192.2 t/s` (`file_edit` **`+9.7%` SIG**), prefill `2K→64K` **`+24.5%` to `+88.9%`** (`64K`: **`7,132.0`** vs `3,775.2 t/s`), concurrency `1/2/4/8` **`166.6 / 161.1 / 141.5 / 137.8`** vs `165.5 / 160.4 / 138.1 / 135.4 t/s`, wall **`900.3s`** vs `1,047.3s`. See [docs/benchmarks/rx-9070-xt.md](docs/benchmarks/rx-9070-xt.md).

### 4. Dynamic VRAM Scaling (8 / 12 / 16 / 24 GB+ & Linux / Dual-GPU)

Tempest ships formula-driven `os_wddm_headroom_mib` (`768 MiB` Windows / `256 MiB` Linux), `auto_museglimmer_reserve_mib`, and `--kv-disk auto` / `--kv-resident auto` (verified by `vram_auto_plan_test.exe`). **Only the 1× RX 9070 XT 16 GB row is hardware-measured**; the other tiers show the formula-driven `auto` sizing decisions.

| VRAM Tier / Example GPUs | Status | Reserve / OS Headroom | `Qwen4` `int8 @ 512K` Auto Decision (`vram_auto_plan_test`) |
| --- | :---: | :---: | --- |
| **8 GB** (RX 7600 / 9060 XT) | Formula-verified | `768 MiB` Win / `256 MiB` Linux | Auto `--kv-disk`, `resident` clamped `[4096, 8192]` (`disk=1, res=8192, usable=3.57 GiB, spec_cap=4`) |
| **12 GB** (RX 7700 XT / 9070 GRE) | Formula-verified | `768 MiB` Win / `256 MiB` Linux | Auto `--kv-disk` under pressure (`6G free`: `disk=1, res=16384, spec_cap=4`); `100% VRAM` when full KV fits |
| **16 GB** (RX 7800 XT / **9070 XT**) | **Hardware-verified** | `768 MiB` Win · Glimmer `512/384 MiB` (`256K/512K`) | Full `256K`–`512K` filled (`6G free` sim: `disk=1, res=132724, spec_cap=8`); live `q4_0 --kv-disk` `512K` verified |
| **24 GB+** (RX 7900 XTX / dual GPU / Linux) | Formula-verified | `256 MiB` Linux · Glimmer `1024 MiB` | Stays **100% VRAM** with zero disk overhead (`24G Linux int8 256K`: `disk=0, usable=20.07 GiB`) |

## Tempest Desktop App

<p align="center">
  <img src="docs/img/desktop-console-light.png" alt="Tempest Desktop live Console (Light, pill mode)" width="49%">
  <img src="docs/img/desktop-agents-dark.png" alt="Tempest Desktop Agents tab with integrated Paseo UI (Dark, pill mode)" width="49%">
</p>
<p align="center">
  <img src="docs/img/desktop-models-dark.png" alt="Tempest Desktop Models and Hardware Presets (Dark, pill mode)" width="49%">
  <img src="docs/img/desktop-settings-dark.png" alt="Tempest Desktop Settings with expanded floating pill (Dark)" width="49%">
</p>

The Tauri v2 desktop app ([`desktop/`](desktop/), with WebView2 GPU acceleration disabled by default via `WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS=--disable-gpu` for **~0 MiB dedicated VRAM**) bundles all shared Rust core modules under `desktop/src-tauri/src/core/` and provides:

- **Lazy-start / auto-wind-down reverse proxy daemon** with configurable idle unload timeouts, JSON-driven model launch recipes, and clean engine unload on quit.
- **Real Tempest web UI (`Console` tab)** served directly from the active backend (`:11435` Qwen4 / `:11436` Glimmer) with live decode/prefill sparklines, request log, slots view, hardware stats, and interactive hex expert spill map.
- **Real Paseo UI (`Agents` tab)** that auto-starts `@getpaseo/cli` on `:6767` with Tempest theme tokens.
- **One-click model & hardware presets** (`desktop/src-tauri/src/core/hardware_presets.rs`) covering RDNA 4 (`16G/32G`, `16G/16G`, `12G/32G` RX 9070 GRE, `8G/32G`) and RDNA 3 (`24G/32G`, `16G/32G`, `12G/32G`, `8G/32G`) wired to `--kv-disk auto` / `--kv-resident auto`.
- **Live `/metrics` & ADLX GPU telemetry** using a single pooled `reqwest::Client`.
- **Windows VRAM/RAM cleaner** (`vram_apps.rs`, `CREATE_NO_WINDOW`) listing GPU-memory-holding apps with tiered protection.

## Quick Start

### Build (Windows, AMD HIP SDK)

```powershell
git clone https://github.com/rimuwu1/tempest.git
cd tempest
cmake -S . -B build-hip-win -G Ninja -DBASALT_BACKEND=HIP -DBASALT_MODELS="qwen4exp;museglimmer" -DBASALT_HIP_ARCHES="gfx1201"
cmake --build build-hip-win --target basalt -j 8
```

### Standalone Windows Release Zips

Prebuilt Windows archives bundle `bin/tempest.exe`, `tempest-desktop.exe`, `data/profiles/`, `serve/` (with `tools/tokenizer.py`, `tools/model_file.py`, `tools/migrations/config_v1_to_v2.py`, and `requirements.txt`), and the 9 required ROCm/HIP runtime DLLs.

- **RDNA 4 zip (`gfx1201`, `gfx1200`):** Also bundles `gfx1201` Tensile libraries (`bin/hipblaslt/library/gfx1201/` and `bin/rocblas/library/`), so RX 9070 XT runs out of the box without any ROCm SDK installation or environment variables.
- **RDNA 3 / 3.5 zip (`gfx1100`–`gfx1151`) and `gfx1200`:** Per-arch Tensile libraries are not bundled in these builds. Install the AMD HIP / ROCm runtime for your GPU, and if `hipBLASLt` / `rocBLAS` warmup reports missing `TensileLibrary_lazy_gfx*.dat`, set `HIPBLASLT_TENSILE_LIBPATH` and `ROCBLAS_TENSILE_LIBPATH` to your GPU's `library\<arch>` directory.
- **Python dependencies for `bin\tempest.exe serve`:** If your system Python does not already have `jinja2` / `numpy` etc., run `pip install -r requirements.txt` once (direct `bin\tempest.exe generate` / `--serve` needs no Python).

Package locally with:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\package_release.ps1 -Version v0.1.1 -Arch rdna4 -EngineExe build-rdna4\tempest.exe
```

### Build (Linux, ROCm 6.3+ / 7.x)

```sh
git clone https://github.com/rimuwu1/tempest.git
cd tempest
cmake -S . -B build -G Ninja -DBASALT_BACKEND=HIP -DBASALT_MODELS=all -DBASALT_HIP_ARCHES="gfx1201;gfx1200;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1030"
cmake --build build --target basalt basalt-bench basalt-device -j
```

### Recommended Daily-Driver Commands

```powershell
# Qwen4-35B-A3B: 256K pure-VRAM daily driver (faster prefill, higher KV precision, 0 NVMe wear)
.\bin\tempest.exe serve --model Swift-Qwen4-35B-A3B-NVFP4.basalt `
  --kv nvfp4 --max-context 262144 `
  --resident-budget-gib 8 --spec 8 --max-running 1

# Qwen4-35B-A3B: 512K extended context with automatic NVMe KV offload
.\bin\tempest.exe serve --model Swift-Qwen4-35B-A3B-NVFP4.basalt `
  --kv q4_0 --kv-disk auto --kv-resident auto --max-context 524288 `
  --resident-budget-gib 8 --spec 8 --max-running 1

# Muse-Glimmer-1.5-30B: 512K with lazy 2 MiB global KV VMM & auto reserve
.\bin\tempest.exe serve --model Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt `
  --kv nvfp4 --max-context 524288 --spec 16 --max-running 1

# Muse-Glimmer-1.5-30B: 4 concurrent sessions with live CoW shared-prefix VMM
.\bin\tempest.exe serve --model Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt `
  --kv nvfp4 --max-context 65536 --spec 16 --max-running 4
```

Launch the Tauri v2 desktop app from `desktop/src-tauri/` (`cargo run --release`). See [docs/building.md](docs/building.md), [docs/running.md](docs/running.md), and [TEMPEST_FORK.md](TEMPEST_FORK.md) for full CLI flags, tests, and fork policy.

## Recommended Models & Packs

> **Pack format note:** Tempest loads **`.basalt` and `.caldera` packs only** (`BASALTMF` v2 container format). It cannot load `.gguf` (llama.cpp / Strata) or `.rad` (Radiance) files.

- **Qwen4-35B-A3B** ([`Swift-Qwen4-35B-A3B-NVFP4.basalt`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-Basalt), 32.02 GiB, calibrated + DFlash-2) — recommended daily driver for 16 GB VRAM + 32 GB RAM.
- **Base Qwen4-35B-A3B** ([`Qwen4-35B-A3B-NVFP4.basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt)) — base NVFP4 checkpoint pack.
- **Muse-Glimmer-1.5-30B** ([`Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt`](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt), 14.9 GB) — dense reasoning + dynamic GPU vision.
- **More `.basalt` / `.caldera` packs** ([Caldera Models collection on Hugging Face](https://huggingface.co/collections/yassinsolim/caldera-models-6b207be73ce4a32cf3c4767b)) — includes 3-bit `STQ` packs for 16 GB VRAM / 16 GB RAM and tighter budgets.

| Hardware Tier | Recommended Pack | Notes |
| --- | --- | --- |
| **16 GB VRAM + 32 GB RAM** | [`Swift-Qwen4-35B-A3B-NVFP4.basalt`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-Basalt) | Fastest daily driver for coding, specs, and audits (`256K`–`512K` with `--kv-disk auto`). |
| **8–12 GB VRAM or 16 GB RAM** | [3-bit `STQ` / compact `.caldera` & `.basalt` packs](https://huggingface.co/collections/yassinsolim/caldera-models-6b207be73ce4a32cf3c4767b) | Compact packs (`STQ-3.000bpw` / `UD-IQ4_XS` / `UD-IQ3_XXS`) that fit tighter VRAM/RAM budgets without heavy spill. |
| **16 GB+ VRAM (dense / vision)** | [`Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt`](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt) | Strong reasoning + dynamic GPU vision (`256K`–`512K` lazy VMM, auto reserve). |

## Supported GPUs

| Family | Targets | Tested Hardware | Status |
| --- | --- | --- | --- |
| **RDNA 4** | `gfx1201`, `gfx1200` | RX 9070 XT (16 GB), Radeon AI PRO R9700 (32 GB), RX 9060 XT (16 GB) | Full support (Windows + Linux) |
| **RDNA 3.5** | `gfx1151`, `gfx1150` | Ryzen AI 9 HX 370 / Radeon 890M, Strix Halo | Supported (UMA iGPU) |
| **RDNA 3** | `gfx1100`, `gfx1101`, `gfx1102`, `gfx1103` | RX 7900 XTX (24 GB), RX 7900 XT (20 GB), RX 7800 XT (16 GB) | Full support |
| **RDNA 2** | `gfx1030` (`gfx1031`, `gfx1032`) | Radeon PRO V620 (32 GB), RX 6800 / 6800 XT / 6900 XT | Supported on `gfx1030` |

> **RDNA 2 (`gfx1030`) on Linux ROCm:** launch with `HSA_ENABLE_SDMA=0` (or `GPU_MAX_HW_QUEUES=2`) if transfers stall.

## Credits

Tempest builds on the work of these open-source projects:

- **[Caldera](https://github.com/yassinsolim/caldera)** (MIT) — AMD ROCm/HIP backend, multi-arch RDNA 2/3/3.5/4 WMMA kernels, and calibrated NVFP4/STQ packs.
- **[Basalt](https://github.com/jesdga95/basalt)** (MIT) — core single-binary engine, `.basalt` pack format, speculative decoding, prefix cache, and serving stack.
- **[Krater](https://github.com/syntstar/krater)** — host-alias / wait primitives and `krater_moe` ideas explored on `gfx1201`.
- **[Valinor](https://github.com/chaples55/valinor-llm)** — RDNA 4 / RX 9070 XT kernel reference and DXGI budget pattern.
- **[Strata](https://github.com/Niko1221/Strata)** (MIT) — the project Basalt forked.
- **[Infernix](https://github.com/Wallawalla47/Infernix)** (Apache-2.0) — adapted inference kernels.
- **[ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT) — quantization formats and foundational kernels.
- **[NInfer](https://github.com/Neroued/ninfer)** (Apache-2.0) — adapted FP8, int8, and expert kernels.

Model checkpoints and packs belong to their respective authors under the licenses on their model cards. See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) for full third-party notices.

## License

MIT License. See [LICENSE](LICENSE).
