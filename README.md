# Tempest

**Tempest is a Windows-first RDNA 4 port of Basalt** (`.basalt` pack format), tuned for the **AMD Radeon RX 9070 XT (`gfx1201`, 16 GB VRAM / 32 GB RAM)**: full **256K** context, headline decode and prefill speeds, RDNA 3 presets (RDNA 3 max, RDNA 4 first-class), and a **zero-VRAM native Rust launcher**. It remains a single-binary AMD ROCm/HIP inference engine and OpenAI-compatible server for RDNA 2/3/3.5/4 GPUs on Windows and Linux.

<p align="center">
  <img src="docs/img/tempest-showcase.png" alt="Tempest RX 9070 XT performance showcase" width="840">
</p>

<p align="center">
  <img src="docs/img/tempest-demo.gif" alt="Tempest launcher demo" width="840">
</p>

## Highlights

- **Muse-Glimmer `prep_stq_kernel` fusion**: fuses STQ `qgkv` output dequant directly into attention prep (`-52` launches/pass, `799 → 747`, `vgpr=21, spill=0, priv=0`) across `int8`, `fp8`, `nvfp4`, and `fp16` KV caches.
- **Glimmer `STQ SCALE=false` (`gfx12`)**: skips per-weight `0x6c00` FP16 multiply and folds exact `2^12` scaling in FP32 (`+6.3%` prose / `+7.7%` math).
- **Qwen4 streamed MoE prefill**: `per = ring/2` batching (`+3.6%` median `49.4K` prefill, deadlock-safe for `ring >= 32`).
- **Qwen4 `gfx12` decode & parity**: fused persistent `T=1` shared expert on `gfx12`, GDN register row norms (`#3718`), 5120-wide BF16 `norm_pack` in registers (`#3758`), and extended `hc_fp8_mix_parity` (`T=1..32` + bit-exact `a.xq`).
- **Multi-arch AMD ROCm/HIP backend**: inherits full RDNA 4 (`gfx1201`, `gfx1200`), RDNA 3.5 (`gfx1151`, `gfx1150`), RDNA 3 (`gfx1100`–`gfx1103`), and RDNA 2 (`gfx1030`–`gfx1032`) support from upstream.

## Benchmarks

Measured locally on the RX 9070 XT (`gfx1201`, 16 GB VRAM / 32 GB RAM, Windows 11, AMD HIP SDK):

- **Qwen4-35B-A3B** (`Swift-Qwen4-35B-A3B-NVFP4.basalt`, 256K, `--kv nvfp4`): struct decode **282.0 t/s** daily-driver, **484.5 t/s** peak (`--spec 32` + fused shared expert); code peak **235.7 t/s**; prefill **3,507 t/s** (`pp16K`, `--resident-budget-gib 8`), up to **6,918.5 t/s** at 35K; **5,355.8 t/s** prefill at **246K** context; 4-slot aggregate **471.7 t/s**.
- **Muse-Glimmer-1.5-30B** (`STQ-3.00bpw-Attn3.50.basalt`, 256K, dynamic GPU vision): **218.6 t/s** code / **132.0** math / **108.5** prose; **1,323 t/s** `pp4K`; **903 t/s** image prefill; `3.2s` load.

Full tables, flags, and pack/OS fairness notes: [docs/benchmarks/rx-9070-xt.md](docs/benchmarks/rx-9070-xt.md). Cross-engine comparisons on upstream Linux ROCm hardware: [vs-radiance](docs/benchmarks/vs-radiance.md) · [vs-strata](docs/benchmarks/vs-strata.md).

## Tempest Launcher (Zero-VRAM Native Client)

A native Rust launcher in [`launcher/`](launcher/) that never touches VRAM — the whole UI renders through `iced`'s `tiny-skia` software backend (**0 MiB VRAM**), leaving every byte of the card for the engine:

- **Model manager** — scans installed `.basalt` / `.caldera` packs with a curated recommended catalog per VRAM tier.
- **VRAM app closer** — lists GPU-memory-holding processes (tiered, critical apps protected), closes selected ones, and emits an exact Admin PowerShell command for elevated ones.
- **Built-in chat** — talk to the loaded model in-window.
- **API request log** — JSONL usage log with prompt/decode tok/s, draft acceptance, wall time, and status per request.
- **`pi` / OpenCode config sync** — atomic JSON sync (with `.bak` backup) to `~/.pi/agent/models.json` and `~/.config/opencode/opencode.json`.
- **GPU/RAM auto-detect + preset calibration** — detects your Radeon card, VRAM, and system RAM, matches a preset from [docs/presets.md](docs/presets.md), and writes calibrated serve flags.

## GPU Presets

Game-style preset recipes in [`launcher/src/hardware_presets.rs`](launcher/src/hardware_presets.rs), calibrated per card: **RDNA 4 first-class** (16 GB / 32 GB, 16 GB / 16 GB, 8 GB / 32 GB) and **RDNA 3 supported** (24 GB / 32 GB, 16 GB / 32 GB, 12 GB / 32 GB, 8 GB / 32 GB), each with a recommended model pack, `--kv`, `--resident-budget-gib`, `--spec`, `--vision`, and context. `BASALT_KRATER_MOE` is `gfx12`-only and gated to `--spec <= 8`. Full recipes and matching rules: [docs/presets.md](docs/presets.md).

## Supported GPUs

| Family | Targets | Tested Hardware | Status |
| --- | --- | --- | --- |
| **RDNA 4** | `gfx1201`, `gfx1200` | RX 9070 XT (16 GB), Radeon AI PRO R9700 (32 GB), RX 9060 XT (16 GB) | Full support (Windows + Linux) |
| **RDNA 3.5** | `gfx1151`, `gfx1150` | Ryzen AI 9 HX 370 / Radeon 890M, Strix Halo | Supported (UMA iGPU) |
| **RDNA 3** | `gfx1100`, `gfx1101`, `gfx1102`, `gfx1103` | RX 7900 XTX (24 GB), RX 7900 XT (20 GB), RX 7800 XT (16 GB) | Full support |
| **RDNA 2** | `gfx1030` (`gfx1031`, `gfx1032`) | Radeon PRO V620 (32 GB), RX 6800 / 6800 XT / 6900 XT | Supported on `gfx1030` |

## Quick Start

### Windows (AMD HIP SDK)

```powershell
git clone https://github.com/rimuwu1/tempest.git
cd tempest
cmake -S . -B build -G Ninja -DBASALT_BACKEND=HIP -DBASALT_MODELS="qwen4exp;museglimmer" -DBASALT_HIP_ARCHES="gfx1201"
cmake --build build --target basalt -j 8
.\bin\tempest.exe serve models\Qwen4-35B-A3B-NVFP4.basalt --port 8080
```

### Linux (ROCm 6.3+ / 7.x)

```sh
git clone https://github.com/rimuwu1/tempest.git
cd tempest
cmake -S . -B build -G Ninja -DBASALT_BACKEND=HIP -DBASALT_MODELS=all -DBASALT_HIP_ARCHES="gfx1201;gfx1200;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1030"
cmake --build build --target basalt basalt-bench basalt-device -j
./bin/tempest serve models/Qwen4-35B-A3B-STQ-3.000bpw-16GB.caldera --port 8080
```

> **RDNA 2 (`gfx1030`) on Linux ROCm:** launch with `HSA_ENABLE_SDMA=0` (or `GPU_MAX_HW_QUEUES=2`) if transfers stall.

See [docs/building.md](docs/building.md) and [docs/running.md](docs/running.md) for full build flags, CLI options, and API usage.

## Build & Calibrate with Your Coding Agent

Paste this into your coding agent (Claude Code, `pi`, OpenCode, …) to have it detect your hardware, build, and calibrate Tempest end to end:

```text
Build and calibrate Tempest for my machine.

1. Detect my hardware: GPU name, VRAM GiB, and system RAM GiB
   (Windows PowerShell: Win32_VideoController .Name / .AdapterRAM,
   Win32_OperatingSystem .TotalVisibleMemorySize).
2. Map my GPU to its arch: gfx1201 (RX 9070 XT / R9700), gfx1200 (RX 9060 XT),
   gfx1100 (RX 7900 XTX / XT), gfx1101 (RX 7800 XT / 7700 XT), gfx1102 (RX 7600).
3. Build for that arch only:
     cmake -S . -B build -G Ninja -DBASALT_BACKEND=HIP \
       -DBASALT_MODELS="qwen4exp;museglimmer" -DBASALT_HIP_ARCHES="<my arch>"
     cmake --build build --target basalt -j 8
4. Apply the matching preset's flags from docs/presets.md (--max-context, --kv,
   --resident-budget-gib, --spec, --vision) and save them into the launcher config
   under launcher/. On gfx12 only, set BASALT_KRATER_MOE=1 when spec <= 8.
5. Smoke check: serve the recommended pack, then verify 17*23 == 391, an exact
   verbatim JSON echo, and one short (~1-4K token) prefill for throughput.
6. Report the preset id, build result, smoke numbers, and the saved config.
```

## Credits

Tempest builds on the work of these open-source projects:

- **[Basalt](https://github.com/jesdga95/basalt)** (MIT) — core single-binary engine, `.basalt` pack format, speculative decoding, prefix cache, and serving stack.
- **[Caldera](https://github.com/yassinsolim/caldera)** (MIT) — AMD ROCm/HIP backend, multi-arch RDNA 2/3/3.5/4 WMMA kernels, and calibrated NVFP4/STQ packs.
- **[Krater](https://github.com/syntstar/krater)** — host-alias / wait primitives and `krater_moe` ideas explored on `gfx1201`.
- **[Valinor](https://github.com/chaples55/valinor-llm)** — RDNA 4 / RX 9070 XT kernel reference and benchmarks.
- **[Strata](https://github.com/Niko1221/Strata)** (MIT) — the project Basalt forked.
- **[Infernix](https://github.com/Wallawalla47/Infernix)** (Apache-2.0) — adapted inference kernels.
- **[ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT) — quantization formats and foundational kernels.
- **[NInfer](https://github.com/Neroued/ninfer)** (Apache-2.0) — adapted FP8, int8, and expert kernels.

Model checkpoints and packs belong to their respective authors under the licenses on their model cards. See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) for full third-party notices.

## License

MIT License. See [LICENSE](LICENSE).
