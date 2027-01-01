# Tempest

**Tempest is a consumer single-GPU Windows & RDNA 3/4 inference engine** for **8–16 GB VRAM and 16–32 GB DDR5 RAM**. It runs full **256K** filled contexts on a 16 GB card, with a one-click desktop app, fast prefill, and speculative decoding tuned for daily-driver work — coding, file edits, JSON, reasoning, and long multi-turn sessions.

<p align="center">
  <img src="docs/img/tempest-v020-hero.jpg" alt="Tempest v0.2.0 RX 9070 XT performance showcase" width="840">
</p>

## Quickstart

### Desktop app (recommended)

1. Download the **Tempest v0.2.0 Windows installer** (thin NSIS, per-user install — no admin rights needed) from the [GitHub Releases](https://github.com/rimuwu1/tempest/releases) page and run it.
2. On first launch, the **onboarding wizard** checks your GPU and RAM, then lists models that fit your hardware with direct Hugging Face download links. Pick one and Tempest downloads it for you.
3. Tempest installs an **isolated runtime** under `%LOCALAPPDATA%\Tempest` — its own ROCm/HIP, Python, and Paseo (agent) stack, separate from anything else on your system. No system Python, no ROCm SDK, no environment variables to set.
4. Open the **Console** to chat with the model, or the **Agents** tab for the integrated Paseo agent UI. The app wakes the model on demand and can unload it after an idle timeout to free VRAM.

### CLI quickstart

```powershell
git clone https://github.com/rimuwu1/tempest.git
cd tempest
cmake -S . -B build-hip-win -G Ninja -DBASALT_BACKEND=HIP -DBASALT_MODELS="qwen4exp;museglimmer" -DBASALT_HIP_ARCHES="gfx1201"
cmake --build build-hip-win --target basalt -j 8
```

Then serve a model (prebuilt Windows release zips are also on the [Releases](https://github.com/rimuwu1/tempest/releases) page):

```powershell
# Qwen4-35B-A3B: 256K pure-VRAM daily driver
.\bin\tempest.exe serve --model Swift-Qwen4-35B-A3B-NVFP4.basalt `
  --kv nvfp4 --max-context 262144 `
  --resident-budget-gib 12 --spec 8 --max-running 1

# Qwen4-35B-A3B: 512K extended context with automatic NVMe KV offload
.\bin\tempest.exe serve --model Swift-Qwen4-35B-A3B-NVFP4.basalt `
  --kv q4_0 --kv-disk auto --kv-resident auto --max-context 524288 `
  --resident-budget-gib 12 --spec 8 --max-running 1

# Muse-Glimmer-1.5-30B: 256K daily driver
.\bin\tempest.exe serve --model Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt `
  --kv nvfp4 --max-context 262144 --spec 16 --max-running 1
```

Build on Linux (ROCm 6.3+ / 7.x):

```sh
cmake -S . -B build -G Ninja -DBASALT_BACKEND=HIP -DBASALT_MODELS=all -DBASALT_HIP_ARCHES="gfx1201;gfx1200;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1030"
cmake --build build --target basalt basalt-bench basalt-device -j
```

## Muse-Glimmer-1.5-30B (30B Dense) — same-machine RX 9070 XT comparison

Same machine (1× AMD Radeon RX 9070 XT, 16 GB VRAM · Ryzen 5 7500F · 32 GB DDR5 · Windows 11), same model family, decode `code / math / prose` in tok/s. Full details in [docs/benchmarks/rx-9070-xt.md](docs/benchmarks/rx-9070-xt.md).

| Engine | Decode `code` / `math` / `prose` (t/s) | VRAM / RAM | Load | Context & vision |
| --- | ---: | --- | ---: | --- |
| **Tempest v0.2.0** | **`218.6` / `132.0` / `108.5`** | **`11.5 GiB VRAM + 0.7 GiB RAM`** | **`3.2s`** | `256K` fit · dynamic GPU vision |
| Strata v0.2.41 HIP | `186.1` / `93.4` / `68.6` | `14.1 GiB VRAM` | `14.9s` cold load | `128K` · GPU vision |
| Stock Caldera v0.7.1 | `26.5` / `20.4` / `25.0` | `12.2 GiB VRAM` | `4s` | no vision |

## Benchmarks — Tempest v0.2.0 vs stock Caldera v0.7.3

Measured on **1× AMD Radeon RX 9070 XT (`gfx1201`, 16 GB VRAM) · Ryzen 5 7500F · 32 GB DDR5 · Windows 11 · NVMe SSD**, with **`Swift-Qwen4-35B-A3B-NVFP4`**, **256K** context, **`spec=8`**, **`temp=0.7`** — 10-pass BetterBench, same model file, same machine, `0.0 GiB` SSD spill for both engines. Full tables in [docs/benchmarks/rx-9070-xt.md](docs/benchmarks/rx-9070-xt.md).

| Metric | Tempest v0.2.0 | Tempest v0.1.2 | Caldera v0.7.3 |
| --- | ---: | ---: | ---: |
| **Weighted decode** | **`224.4 t/s`** | `193.8 t/s` | `192.2 t/s` |
| `code` / `math` / `json` | **`256.0`** / **`285.7`** / **`267.1`** | `217.5` / `232.2` / `217.5` | `210.4` / `232.5` / `225.7` |
| `file_edit` / `prose` / `reasoning` | **`242.6`** / **`167.8`** / **`181.4`** | — | `196.3` / `143.9` / `165.3` |
| `summarization` / `chat` | **`218.3`** / **`186.1`** | — | `209.0` / `169.4` |
| **Prefill 2K / 8K / 16K / 32K / 64K** | **`3,346` / `4,926` / `7,997` / `7,552` / `7,584 t/s`** | `2,883` / `4,358` / `6,889` / `7,106` / `7,132 t/s` | `1,549` / `3,500` / `4,225` / `4,300` / `3,775 t/s` |
| **Concurrency 1 / 2 / 4 / 8** (48/48 OK) | **`192.0` / `189.2` / `162.5` / `160.8 t/s`** | `166.6` / `161.1` / `141.5` / `137.8 t/s` | `165.5` / `160.4` / `138.1` / `135.4 t/s` |
| **Total wall time** | **`789.1s`** | `900.3s` | `1,047.3s` |

- **v0.2.0 decode is 16.8% faster than Caldera v0.7.3** on the weighted score, with every category up — `file_edit` +23.6%, `code` +21.7%, `math` +22.9%, `json` +18.3%.
- **Prefill at 64K is 2.01× Caldera's** (`7,584` vs `3,775 t/s`), and every prefill length is faster.
- **Wall time is 24.7% lower than Caldera** (`789.1s` vs `1,047.3s`) — the suite finishes in under 13 minutes.
- v0.2.0 is also +15.8% on weighted decode over v0.1.2, with 64K prefill up from `7,132` to `7,584 t/s`.

## Multi-Turn Long-Context Stability

Engine-reported, 5-turn (or 3-turn stress) sessions on the same RX 9070 XT. Every run used the **Dual-Needle check** — two calibration markers (`ORION-7392-LYRA`, `VEGA-5193-CYGNUS`) must be reproduced exactly, plus the `17 * 23 = 391` check — and all passed with **0.0 GiB SSD spill**.

| Model / config | Context | VRAM / RAM / SSD | Cold prefill | Warm TTFT p50 | Decode min / p50 / p90 | Result |
| --- | ---: | --- | ---: | ---: | ---: | :---: |
| **Swift-Qwen4-35B-A3B** (NVFP4, 256K cap) — 214K tok, 5 turns | 256K | `11.6 GiB` / `8.0 GiB` / `0.0 GiB` | `6,128 t/s` (`34.9s`) | `0.50s` | `133.8` / `155.1` / `182.3 t/s` | **PASS** |
| **Muse-Glimmer-1.5-30B** (STQ-3.00bpw, 224K cap, `vision=off`) — 192K tok, 5 turns | 224K | `11.5 GiB` / `0.7 GiB` / `0.0 GiB` | `1,285 t/s` (`149.0s`; warm `2,003–2,301 t/s`) | `1.90s` | `89.1` / `112.7` / `179.3 t/s` | **PASS** |
| **Swift-Qwen4-35B-A3B** (NVFP4, 512K stress, `--kv q4_0 --kv-disk`) — 490K tok, 3 turns | 512K | `9.9 GiB` / `9.7 GiB` / `0.0 GiB` | `3,617 t/s` (`135.4s`) | `1.35s` | `105.0` / `110.8` / `125.3 t/s` | **PASS** |

Half a million tokens of filled context, on a 16 GB card, with no SSD spill and sub-2-second warm time-to-first-token.

## Hardware & Quant Notes

**16 GB VRAM + 32 GB RAM is the Qwen4-35B-A3B daily-driver rig.** The NVFP4 pack needs 8–10 GiB of system RAM for expert residency (experts stream between VRAM and RAM, never to SSD in the 256K configuration). With only 16 GB of RAM, use the compact STQ packs below instead.

**Muse-Glimmer-1.5-30B needs only 16 GB VRAM + 0.7 GiB RAM.** Its token-embedding table is mapped into pinned host RAM instead of VRAM, so the whole model runs in 11.5 GiB VRAM and under 1 GiB of RAM — it fits a 16 GB RAM machine comfortably.

**NVFP4 vs heavier formats.** NVFP4 (~4.25 bpw) is the speed/fit sweet spot for 16 GB cards: calibrated to near-BF16 quality, it leaves room for a full 256K context and a resident expert budget. Heavier 4-bit formats such as Radiance's IQ4R-V4 (~40 GiB `.rad` container) can be faster on prefill in their own engine, but they need far more RAM and give up the full-context-on-16 GB property. On a 16 GB card, the format you can actually fit at 256K is the format that wins.

## Recommended Models

> **Pack format note:** Tempest loads **`.basalt` and `.caldera` packs only** (`BASALTMF` v2 container format). It cannot load `.gguf` or `.rad` files.

| Hardware | Model | Notes |
| --- | --- | --- |
| **16 GB VRAM + 32 GB RAM** | [`Swift-Qwen4-35B-A3B-NVFP4.basalt`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-Basalt) | Daily driver for coding, specs, and audits; 256K–512K with `--kv-disk auto` |
| **16 GB VRAM + 16 GB RAM** | [`Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt`](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt) | Dense reasoning + dynamic GPU vision; only 0.7 GiB RAM |
| **8–12 GB VRAM or 16 GB RAM** | [3-bit `STQ` / compact `.caldera` & `.basalt` packs](https://huggingface.co/collections/yassinsolim/caldera-models-6b207be73ce4a32cf3c4767b) | Compact packs (`STQ-3.000bpw`, `UD-IQ4_XS`, `UD-IQ3_XXS`) for tighter budgets |
| **Any 16 GB+ card** | [`Qwen4-35B-A3B-NVFP4.basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) | Base NVFP4 checkpoint pack |

## Supported GPUs

| Family | Targets | Tested Hardware | Status |
| --- | --- | --- | --- |
| **RDNA 4** | `gfx1201`, `gfx1200` | RX 9070 XT (16 GB), Radeon AI PRO R9700 (32 GB), RX 9060 XT (16 GB) | Full support (Windows + Linux) |
| **RDNA 3.5** | `gfx1151`, `gfx1150` | Ryzen AI 9 HX 370 / Radeon 890M, Strix Halo | Supported (UMA iGPU) |
| **RDNA 3** | `gfx1100`, `gfx1101`, `gfx1102`, `gfx1103` | RX 7900 XTX (24 GB), RX 7900 XT (20 GB), RX 7800 XT (16 GB) | Full support |
| **RDNA 2** | `gfx1030` (`gfx1031`, `gfx1032`) | Radeon PRO V620 (32 GB), RX 6800 / 6800 XT / 6900 XT | Supported on `gfx1030` |

> **RDNA 2 (`gfx1030`) on Linux ROCm:** launch with `HSA_ENABLE_SDMA=0` (or `GPU_MAX_HW_QUEUES=2`) if transfers stall.

## Desktop App

The Tauri v2 desktop app ([`desktop/`](desktop/)) bundles all shared Rust core modules under `desktop/src-tauri/src/core/` and provides:

- **Lazy-start daemon** with configurable idle unload, JSON-driven model launch recipes, and clean engine unload on quit (unless "Attach model to app" is off).
- **Console tab** served from the active backend (`:11435` Qwen4 / `:11436` Glimmer) with live decode/prefill sparklines, request log, slots view, hardware stats, and an interactive hex expert spill map — plus the built-in **Salty** docs assistant in the chat drawer, which answers questions about the server and loaded model using read-only doc search.
- **Agents tab** with the integrated Paseo UI on `:6767`.
- **One-click model & hardware presets** for RDNA 4 (`16G/32G`, `16G/16G`, `12G/32G`, `8G/32G`) and RDNA 3 (`24G/32G`, `16G/32G`, `12G/32G`, `8G/32G`), wired to `--kv-disk auto` / `--kv-resident auto`.
- **Live `/metrics` & ADLX GPU telemetry**, plus a **Windows VRAM/RAM cleaner** for apps holding GPU memory.

<p align="center">
  <img src="docs/img/desktop-models-dark.png" alt="Tempest Desktop Models tab (Dark)" width="49%">
  <img src="docs/img/desktop-agents-dark.png" alt="Tempest Desktop Agents tab with integrated Paseo UI (Dark)" width="49%">
</p>
<p align="center">
  <img src="docs/img/desktop-settings-dark.png" alt="Tempest Desktop Settings tab (Dark)" width="49%">
  <img src="docs/img/desktop-console-light.png" alt="Tempest Desktop live Console (Light)" width="49%">
</p>

Build the installer locally with `desktop\scripts\build_nsis.ps1` (requires `cargo`, `cargo-tauri`, and NSIS). See [docs/building.md](docs/building.md) and [docs/running.md](docs/running.md) for full build/test details.

<details>
<summary>Peak synthetic burst demos</summary>

Short verbatim-JSON burst runs — maximum draft acceptance on highly repetitive output, not daily-driver workloads. The numbers in the Benchmarks section above are the ones to use for real work.

| Model | Workload | Prefill | Decode | Draft accept |
| --- | --- | ---: | ---: | ---: |
| **Muse-Glimmer-1.5-30B** (`STQ-3.00bpw`, `spec=16`, 256K) | Verbatim JSON / `STRUCT_200` / 45-row JSON | `1,568.7 t/s` | **`686.9 t/s`** avg (**`772.7`** peak burst) · **`666.0`** `STRUCT_200` · **`514.6`** 45-row | `95.9%` · `95.4%` · `91.7%` |
| **Swift-Qwen4-35B-A3B-NVFP4** (`spec=32`, 256K) | Verbatim JSON / `json30` / code / prose | `3,120.8` (4.6K) · `5,919.4` (49.4K) · `6,918.5` (35K) | **`660.8`** avg (**`723.0`** peak burst) · **`620.7`** · **`484.5`** `json30` · **`235.7`** code · **`163.0`** prose | `94.8–95.1%` |

<p align="center">
  <img src="docs/img/tempest-qwen-demo.gif" alt="Tempest live Qwen4-35B-A3B 660.8 tok/s console recording" width="49%">
  <img src="docs/img/tempest-glimmer-demo.gif" alt="Tempest live Muse-Glimmer-1.5-30B 686.9 tok/s console recording" width="49%">
</p>

</details>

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
