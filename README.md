# Tempest

A single-binary AMD ROCm/HIP inference engine and OpenAI-compatible server tuned for **AMD Radeon RX 9070 XT (`gfx1201`, 16 GB VRAM / 32 GB RAM)** and RDNA 2/3/3.5/4 GPUs on Windows and Linux.

<p align="center">
  <img src="docs/img/tempest-showcase.png" alt="Tempest RX 9070 XT performance showcase" width="840">
</p>

## Highlights

- **Muse-Glimmer `prep_stq_kernel` fusion**: fuses STQ `qgkv` output dequant directly into attention prep (`-52` launches/pass, `799 → 747`, `vgpr=21, spill=0, priv=0`) across `int8`, `fp8`, `nvfp4`, and `fp16` KV caches.
- **Glimmer `STQ SCALE=false` (`gfx12`)**: skips per-weight `0x6c00` FP16 multiply and folds exact `2^12` scaling in FP32 (`+6.3%` prose / `+7.7%` math).
- **Qwen4 streamed MoE prefill**: `per = ring/2` batching (`+3.6%` median `49.4K` prefill, deadlock-safe for `ring >= 32`).
- **Qwen4 `gfx12` decode & parity**: fused persistent `T=1` shared expert on `gfx12`, GDN register row norms (`#3718`), 5120-wide BF16 `norm_pack` in registers (`#3758`), and extended `hc_fp8_mix_parity` (`T=1..32` + bit-exact `a.xq`).
- **Multi-arch AMD ROCm/HIP backend**: inherits full RDNA 4 (`gfx1201`, `gfx1200`), RDNA 3.5 (`gfx1151`, `gfx1150`), RDNA 3 (`gfx1100`–`gfx1103`), and RDNA 2 (`gfx1030`–`gfx1032`) support from upstream.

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
