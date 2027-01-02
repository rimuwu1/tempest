# Long-Context M4 Audit (`v0.3.0`) — Prefill Chunk Cap, RAM Residency & GPU Workspace

**Scope:** Read-only code audit of Tempest's current prefill chunk cap, RAM residency budget, and GPU workspace allocation for `qwen4exp` (Qwen4-35B-A3B) and `museglimmer` (Muse-Glimmer-1.5-30B) on 16 GB VRAM + 32 GB RAM Windows 11 HIP (`gfx1201` / `gfx1100`). No HIP kernels or engine runtime behavior were modified in this `v0.2.1` pass.

---

## 1. Current Code Paths (Exact Files & Lines)

### A. Qwen4 (`src/models/qwen4exp/`)
- **CLI flag parsing & `auto` chunk cap (`src/models/qwen4exp/flags.cpp:47-59`):**
  - `--prefill auto` sets `o.prefill_auto = true`, `o.prefill_auto_fit = true`, `o.prefill_auto_max = 65536`.
  - `--prefill auto:N` snaps `o.prefill_auto_max` to `8192`, `16384`, `32768`, or `65536` (defaulting to `8192` if no `:N` is given).
  - Explicit `--prefill N` sets `o.prefill_chunk = N` directly.
- **Auto chunk-cap helper (`src/models/qwen4exp/load/pin_plan.hpp:132-136`):**
  - `max_auto_prefill_chunk(card_count, experts_in_vram, stq_dequant, max_blob)`:
    - Single-card with all experts in VRAM: `32768` (STQ dequant) else `16384`.
    - Offloaded / multi-card: `65536` if `max_blob > 1.5 MiB`, else `32768` (STQ) / `16384`.
- **Cache sizing & resident planning (`src/models/qwen4exp/load/cache_size.cpp:130,243-252`, `src/models/qwen4exp/load/resident_plan.cpp:37,100-120,170,197-199`, `src/models/qwen4exp/load/resident_load.cpp:136-139`):**
  - `auto_ceiling` starts at `max(8192, min(o.prefill_auto_max, o.max_context))`.
  - When `o.prefill_auto_fit && !o.resident_cpu_experts`, `auto_ceiling` is clamped down to **`8192`** (`resident_plan.cpp:120`).
  - When RAM-resident experts are enabled (`--resident-budget-gib`), `resident_load.cpp:136-139` computes `chunk_cap = engine_local::biggest_chunk(cap, funded)` and sets `auto_ceiling = max(8192, chunk_cap)`.
  - Non-borrowed prefill VRAM estimate: `160 + (o.prefill_chunk * 680) / 1024` MiB (`cache_size.cpp:130,383`, `layer_plan.cpp:36`).
  - **RAM residency budget (`flags.cpp:179-182`, `load/cache_fill.cpp:101-104`, `load/resident_plan.cpp:282-284`):**
    - `--resident-budget-gib` forces `o.mmap_experts = o.resident_cpu_experts = o.resident_pin = true` and `o.resident_headroom = 0`, capping pinned RAM expert cache to `min(ram, o.resident_budget)`.
    - Tempest's `rdna4-16g-32g` / `rdna3-16g-32g` desktop/CLI presets currently default `resident_budget_gib = 12` (GUI `ModelDefaults` Qwen4 default `10`).
- **GPU workspace allocation (`src/models/qwen4exp/prefill/lifecycle.cpp:209`, `src/models/qwen4exp/prefill/gemm.cu:1685-1756`):**
  - `Prefill::init` carves every per-chunk device buffer (`Rb`, `GU`, `H`, `Xq`, QSA scratch, etc.) from one contiguous `Alloc` after GEMM scratch and workspace (`lifecycle.cpp:209`).
  - `Gemm` supports external workspace binding via `Gemm::init_external(..., workspace, ws_bytes)` / `Gemm::rebind(...)` (`gemm.cu:1689-1729`), and otherwise allocates a dedicated **32 MiB** `cudaMalloc(&workspace_, ws)` (`gemm.cu:1738-1756`).
  - `adapter.cpp:52-53` (`blas_own_workspaces() == true`) means the prompt path's `Gemm` and vision encoder manage their own workspaces independently rather than sharing a single pooled scratch slab.

### B. Muse-Glimmer (`src/models/museglimmer/`)
- **Fixed prompt chunk & workspace (`src/models/museglimmer/prompt.hpp:30-118`, `src/models/museglimmer/prompt.cpp:42-108,244-322`):**
  - `PromptPath` uses a compile-time `kChunk` row count (buffers `x_`, `tmp_`, `mlp_`, `qg_`, `qp_`, `att_`, `a4_`, `a4d_`, `stq_`, plus `kBlasWorkspace = 32 MiB`) carved from a single `base_` allocation (or 64 MiB VMM `pieces_` via `map_pieces()` on OOM).
  - `PromptPath::vision_scratch()` (`prompt.hpp:49`) already allows overwriting the idle prompt prefix for small vision encodings; larger pictures `park()` / `unpark()` `base_`.
  - No RAM-resident MoE tier (dense 30B STQ model); long-context pressure is dominated by KV pool (`nvfp4` lazy 2 MiB VMM) + `PromptPath` `base_`.

---

## 2. Safe Flag-Gated Patch Plan (for `v0.3.0` M4)

1. **Chunk-cap lift (Qwen4, opt-in first):**
   - Keep `--prefill auto` / `8192` floor unchanged by default on 16 GB Windows until verified.
   - Add an explicit opt-in preset/flag path (`--prefill auto:16384` or `--prefill-max-chunk <N>` wired through `resident_plan.cpp` and `resident_load.cpp`), letting `biggest_chunk()` select `10,240–16,384` when WDDM headroom + borrowed slot budget support it.
   - Measure `131K` and `256K`–`512K` prefill wall time and peak VRAM on `Swift-Qwen4-35B-A3B-NVFP4` and STQ 3-bit packs against the `8,192` baseline.
2. **GPU workspace reuse:**
   - Audit lifetime overlap between `Prefill::Gemm` 32 MiB `workspace_`, `vision` encoder workspace, and QSA/MoE chunk buffers (`prefill/lifecycle.cpp` + `prefill/gemm.cu::init_external`).
   - Route `Gemm` through `init_external` / `rebind` onto an existing non-overlapping transient region in `Prefill`'s `Alloc` (or a shared device scratch handle) behind a feature flag (`--share-prefill-workspace` / `BASALT_SHARE_WS=1`) to reclaim `32–64 MiB` of fragmented VRAM without altering kernel math.
3. **RAM residency tuning (32 GB hosts):**
   - Evaluate raising `resident_budget_gib` from `10–12 GiB` up to `14–16 GiB` (only when `FreePhysicalMemory` has `>= 4 GiB` OS margin after allocation) under a gated `--resident-budget-gib auto` probe, paired with `--kv-disk` for `512K–1M` contexts.
4. **KVBits / cross-layer KV codec (separate M4 prototype branch):**
   - Keep strictly out of `src/models/qwen4exp/kernels/` hot paths until an offline KLD + Dual-Needle (`ORION-7392-LYRA`, `VEGA-5193-CYGNUS`, `391`) harness validates per-quant codec quality at `256K`/`512K` with Q8 prefill -> compressed decode handoff.

---

## 3. VRAM / RAM Risk Analysis on 16 GB Windows (WDDM)

- **WDDM shared-memory spill cliff:** On Windows 11 WDDM (`RX 9070 XT` 16 GB), exceeding dedicated VRAM budget silently migrates allocations to system RAM over PCIe (~20–30 GB/s vs ~640 GB/s VRAM), causing a 3–5× throughput cliff rather than a clean OOM. Raising `prefill_chunk` from `8,192 -> 16,384` adds roughly `+(8192 * 680) / 1024 ≈ +5,440 MiB` in the worst-case non-borrowed formula (`cache_size.cpp:130`), so **only borrowed-slot / fused-layout chunks** (`10,240`–`12,288` intermediate steps) are safe on 16 GB unless KV is on `--kv-disk`.
- **Fragmentation & HIP graph capture:** Larger contiguous `Prefill` buffers increase the chance of post-load `BudgetFree == 0` transiently disabling solo HIP graphs (`gpu_mem_info_runtime()`). Any M4 chunk-cap increase must keep `graph_warn=False` and `0.0 GiB` SSD/WDDM spill in Tempest's live gate.
- **32 GB host RAM ceiling:** Pinning `> 16 GiB` for resident MoE experts alongside Windows desktop + browser + WebView2 + KV/checkpoint buffers risks OS commit exhaustion and pagefile thrashing; `resident_budget_gib` must stay bounded by live `FreePhysicalMemory - 4 GiB` margin.
