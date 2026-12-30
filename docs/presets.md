# GPU Presets

Tempest ships game-style GPU/RAM preset recipes in [`launcher/src/hardware_presets.rs`](../launcher/src/hardware_presets.rs). The launcher auto-detects your Radeon card, VRAM, and system RAM (Windows: `Win32_VideoController` + `Win32_OperatingSystem` via PowerShell), matches a preset, and calibrates the serve flags below for you. **RDNA 4 is the first-class target; RDNA 3 is the supported secondary tier.**

## RDNA 4 — first-class (`gfx1201` / `gfx1200`)

### `rdna4-16g-32g` — RX 9070 XT / 9060 XT class (16 GB VRAM / 32 GB RAM)

| Setting | Value |
| --- | --- |
| Arch | `gfx1201`, `gfx1200` |
| Recommended pack | `Swift-Qwen4-35B-A3B-NVFP4.basalt` |
| Context | `--max-context 262144` (full 256K) |
| KV | `--kv nvfp4` |
| Expert budget | `--resident-budget-gib 12` |
| Speculative decode | `--spec 8` (Qwen4) · `--spec 16` (Glimmer) |
| Vision | `--vision dynamic` |

First-class Tempest target. Full 256K ctx + dynamic GPU vision with the DXGI budget clamp on.

### `rdna4-16g-16g` — 16 GB VRAM / 16 GB RAM

| Setting | Value |
| --- | --- |
| Arch | `gfx1201`, `gfx1200` |
| Recommended pack | `Qwen4-35B-A3B-STQ-3.000bpw-16GB.caldera` |
| Context | `--max-context 131072` (128K) |
| KV | `--kv nvfp4` |
| Expert budget | `--resident-budget-gib 6` |
| Speculative decode | `--spec 8` (Qwen4) · `--spec 16` (Glimmer) |
| Vision | `--vision dynamic` |

All-in-VRAM STQ pack avoids host RAM pressure on 16 GB systems.

### `rdna4-8g-32g` — 8 GB VRAM / 32 GB RAM (`gfx1200`)

| Setting | Value |
| --- | --- |
| Arch | `gfx1200` |
| Recommended pack | `Qwen4-35B-A3B-STQ-3.000bpw-16GB.caldera` |
| Context | `--max-context 65536` (64K) |
| KV | `--kv nvfp4` |
| Expert budget | `--resident-budget-gib 4` |
| Speculative decode | `--spec 4` (Qwen4) · `--spec 8` (Glimmer) |
| Vision | `--vision cpu` |

Streams cold experts from 32 GB DDR5; CPU vision preserves VRAM headroom.

## RDNA 3 — supported secondary tier (`gfx1100` / `gfx1101` / `gfx1102`)

### `rdna3-24g-32g` — RX 7900 XTX (24 GB VRAM / 32 GB RAM)

| Setting | Value |
| --- | --- |
| Arch | `gfx1100` |
| Recommended pack | `Swift-Qwen4-35B-A3B-NVFP4.basalt` |
| Context | `--max-context 262144` (full 256K) |
| KV | `--kv int8` |
| Expert budget | `--resident-budget-gib 14` |
| Speculative decode | `--spec 8` (Qwen4) · `--spec 16` (Glimmer) |
| Vision | `--vision dynamic` |

Extra VRAM allows INT8 KV at full 256K ctx for maximum draft acceptance.

### `rdna3-16g-32g` — RX 7800 XT / 7900 GRE (16 GB VRAM / 32 GB RAM)

| Setting | Value |
| --- | --- |
| Arch | `gfx1101`, `gfx1102` |
| Recommended pack | `Swift-Qwen4-35B-A3B-NVFP4.basalt` |
| Context | `--max-context 262144` (full 256K) |
| KV | `--kv nvfp4` |
| Expert budget | `--resident-budget-gib 12` |
| Speculative decode | `--spec 8` (Qwen4) · `--spec 16` (Glimmer) |
| Vision | `--vision dynamic` |

Disable `BASALT_KRATER_MOE` (`gfx12` only); uses standard HIP WMMA paths.

### `rdna3-12g-32g` — RX 7700 XT (12 GB VRAM / 32 GB RAM)

| Setting | Value |
| --- | --- |
| Arch | `gfx1101` |
| Recommended pack | `Qwen4-35B-A3B-STQ-3.000bpw-16GB.caldera` |
| Context | `--max-context 131072` (128K) |
| KV | `--kv nvfp4` |
| Expert budget | `--resident-budget-gib 6` |
| Speculative decode | `--spec 6` (Qwen4) · `--spec 8` (Glimmer) |
| Vision | `--vision cpu` |

128K ctx keeps the expert cache healthy with zero WDDM spill.

### `rdna3-8g-32g` — RX 7600 (8 GB VRAM / 32 GB RAM)

| Setting | Value |
| --- | --- |
| Arch | `gfx1102` |
| Recommended pack | `Qwen4-35B-A3B-STQ-3.000bpw-16GB.caldera` |
| Context | `--max-context 65536` (64K) |
| KV | `--kv nvfp4` |
| Expert budget | `--resident-budget-gib 4` |
| Speculative decode | `--spec 4` (Qwen4) · `--spec 8` (Glimmer) |
| Vision | `--vision cpu` |

64K ctx + CPU vision recommended; offload cold experts to system RAM.

## Preset matching

`match_preset()` picks by GPU name and capacity: a name containing `9070`, `9060`, or `r9700` is RDNA 4 (`>= 14 GB` VRAM + `>= 24 GB` RAM → `rdna4-16g-32g`, `>= 14 GB` VRAM → `rdna4-16g-16g`, else `rdna4-8g-32g`); everything else falls to the RDNA 3 tier (`>= 20 GB` → `rdna3-24g-32g`, `>= 14 GB` → `rdna3-16g-32g`, `>= 10 GB` → `rdna3-12g-32g`, else `rdna3-8g-32g`). Detection failure falls back to `rdna4-16g-32g`.

## `BASALT_KRATER_MOE`

The fused `krater_moe` MoE path is **`gfx12` only** (`gfx1201` / `gfx1200`, RDNA 4). On RDNA 3 (`gfx11xx`) leave it off — the standard HIP WMMA paths are used. On RDNA 4, enable it only when `--spec 8` or lower (`$Spec -le 8`): at `--spec 32` it corrupted output to `!` tokens, so the launcher gates the default to `$Spec -le 8`.

## Windows VRAM hygiene

- **DXGI budget clamp:** WDDM over-reports free VRAM (`hip_free` read ~898 MiB more than WDDM's actual `dxgi_budget`). Tempest's DXGI `Local.Budget` clamp (default on, `BASALT_DXGI_BUDGET=0` to disable) sizes the model to the budget the OS will actually give, avoiding silent shared-memory spill.
- **Close heavy GPU apps** before a long-context run: games, browsers with hardware acceleration, and Wallpaper Engine (`wallpaper32.exe`) all hold VRAM. The launcher's VRAM app closer lists GPU-memory-holding processes and closes them for you.
- **Check WDDM shared memory:** if desktop apps are holding VRAM, the engine refuses full 256K and prefills drop (a live run with ~5.6 GiB of desktop apps holding VRAM spilled a 91.7K prefill to 168.8 t/s). Free VRAM first, then load.

See [docs/benchmarks/rx-9070-xt.md](benchmarks/rx-9070-xt.md) for the measured numbers behind the `rdna4-16g-32g` preset.
