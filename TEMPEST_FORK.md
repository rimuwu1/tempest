# TEMPEST_FORK.md

Tempest (`rimuwu1/tempest`, branch `tempest/main`) fork policy, protected hot-path registry, ported-commit ledger, and do-not-port blocklist.

## Policy
- **Keep the chassis, gate the hot paths:** Do not strip non-RDNA3/4 archs or unused model directories — keep the upstream tree intact for clean future cherry-picks and rely on CMake flags for fast builds.
- **No wholesale merges:** Never `git merge origin/main` or `basalt/main`. Surgical commit-scoped ports only.
- **Per-batch gates:** Record baseline before each batch; preserve all RX 7600 spinlock/doorbell fixes and `BASALT_BACKEND_HIP` / Wave32 guards; build clean, pass unit/parity tests, and revert + blocklist any individual commit that regresses `gfx1201` by `> 0.5%`.

## Upstream & Basalt Sync Triage Gate (4-Bucket Policy)
Before cherry-picking or porting ANY commit from `upstream/main` or `basalt/main`, inspect `git show --stat --oneline <sha>` and classify it into exactly one tier:

1. **Tier 0 — Auto-Skip (Do Not Port):**
   - Any commit on the `TEMPEST_FORK.md` blocklist.
   - Upstream metadata/noise: `docs/community/runs/*`, `release:` version bumps.
   - Unreviewed UI/branding clashes in `launcher/` or `serve/web/` (Tempest owns the cyan UI reskin and launcher).

2. **Tier 1 — Free Merge (Low-Drift Maintenance):**
   - **Strict criteria (ALL must hold):**
     1. **100% path-disjoint** from Tempest hot paths and shared core: touches **0 files** in `src/core/`, `include/basalt/core/`, `src/kernels/`, `src/dense/`, `src/models/qwen4exp/`, `src/models/museglimmer/`, `serve/service.py`, `serve/web/`, or `launcher/`.
     2. Applies cleanly with 0 merge conflicts (`git cherry-pick`).
   - **Required gate:** Clean `tempest.exe` build + `iq_multi_parity.exe` (0 failures). No full A/B benchmark required.

3. **Tier 2A — Shared Core & Active-Model Hot-Path Audit:**
   - Any commit touching `src/core/`, `include/basalt/core/`, `src/kernels/`, `src/dense/`, `src/models/qwen4exp/`, `src/models/museglimmer/`, or `serve/service.py`.
   - **Required gate:**
     1. Manual diff audit against protected hot paths (`6afbcf6` Windows HIP guards, `ea88fb3` `museglimmer` `prep_stq_kernel`, `2ce91d5` ADLX, `--kv-disk` / `StrideKV` / `q4_0` BF16 prefill).
     2. Clean build + `iq_multi_parity.exe` + `gfx1201` before/after A/B benchmark (`17 * 23` -> `391`, both calibration markers `ORION-7392-LYRA` and `VEGA-5193-CYGNUS`).
     3. Immediately revert and add to `TEMPEST_FORK.md` blocklist if `gfx1201` throughput regresses > 0.5% or parity/markers fail.

4. **Tier 2B — CUDA Kernel -> RDNA4/HIP Translation:**
   - Any commit touching CUDA-specific kernel files (`include/basalt/kernels/ptx_*.cuh`, `src/kernels/cuda/*`, or `#ifdef __CUDA_ARCH__` fast paths).
   - **Required workflow:**
     1. First verify the CUDA diff is cleanly `#ifdef __CUDA_ARCH__`-guarded and cherry-pick it if zero-conflict (maintains Basalt parity for CUDA builds and reduces future merge drift).
     2. Next, evaluate whether an equivalent RDNA4 (`gfx1201`) HIP/intrinsic optimization exists (e.g., `gfx12` prefetch/temporal cache hints, LDS-spread stores, WMMA/perm intrinsics, BF16 vector ops).
     3. If a `gfx1201` equivalent is viable, implement it as a separate Tempest commit and run the full Tier 2A A/B benchmark gate (`> 0.5%` regression = revert).

### Reporting Rule
For every sync run, output a compact 4-column triage table (`SHA | Tier | Files / Reason | Disposition`) before applying commits so no commit is ever merged blindly.
## Last Audited Hashes
- **Date:** 2026-12-30
- **`upstream/main` (`yassinsolim/caldera`):** `99675e0dd`
- **`basalt/main` (`jesdga95/basalt`):** `cd68cb7ee`
- **`basalt/museglimmer-decode`:** `1fdd40b7ca6d1da0649002f146d527ed7f81284f`
- **`tempest/main`:** 2026-12-30 Sync Batches 1–2 (`b9b2dc560`, `3e10cd082`, `696e6e0f5` + Batch 2 `b1a3c4d03`/`2123969dd`/`34eba97b7`/`8311505f7`; `1e3582fce` audited CUDA/PTX-only, not applied)

## Protected Hot-Path Files (Intentional Divergences)
- RX 7600 (`gfx1102`) Windows HIP non-cooperative spinlock & doorbell hardening (`6afbcf6`):
  - `src/models/qwen4exp/kernels/hc_fp8_mix.cu` (fused `T==1` persistent launch disabled on `_WIN32`)
  - `src/models/qwen4exp/kernels/shared_expert.cu` (`try_launch_hip_i8row_shexp_t1` returns `false` on `_WIN32`)
  - `src/models/qwen4exp/kernels/dec_moe_vram.cu` & `src/models/qwen4exp/kernels/dec_moe.cuh` (refuse `coop == 0` launches)
  - `src/models/qwen4exp/kernels/dec_moe_kernels.cuh` (`doorbell_store_release`, bounded `dm_wait_done`, `kWaitDmDoorbell`)
  - `src/kernels/cuda/elementwise.cu` (`signal_flag_kernel` uses `doorbell_store_release`)
  - `src/models/qwen4exp/decode/verify/execution.cpp` & `diagnostics.cpp` (atomic release + `store_fence()`, `h_flag_ + 15` sub-stage diagnostics before release)
  - `src/models/qwen4exp/decode/mtp/load.cpp` & `draft.cpp` (`hipHostMallocCoherent` for `h_out_`/`h_prob_`, `progress_at` markers)
  - `src/models/qwen4exp/kernels/native_router.cu` (`__ATOMIC_ACQ_REL` / `__ATOMIC_RELEASE` barrier reset + `gfx12` fused multi-token router `ef2fec7`)
- `museglimmer`: `prep_stq_kernel` fusion (`ea88fb3`) and `gfx12` BF16/STQ paths
- Tempest UI / rebrand / Windows ADLX telemetry (`2ce91d5`)

## Ported Commit Ledger
| Batch | Source | Commit(s) | Summary | Verification / Delta |
| --- | --- | --- | --- | --- |
| Base | Tempest | `ef2fec7` | `gfx12` fused multi-token router (caldera `caf1eec+cbef9fb`) | Baseline |
| RX 7600 | Tempest | `6afbcf6` | Prevent Windows HIP non-coop spinlock hangs, harden doorbells/MTP/diagnostics, add 3 regression tests | `#190/#191/#192/#150` PASS; 8 GB offload `spec0`/`mtp` `int8`+`nvfp4` PASS (0 stalls); 16 GB `spec8` `391`=`'391'`, `104 t/s` |
| 1A | Caldera | `aafdaad1d` (`9d315b7`) | Avoid high-priority HSA queues that peg RDNA3 GFX at 100% when idle | Clean cherry-pick |
| 1A | Caldera | `e7a13c943` (`325ae69`) | Grouped expert staging order, non-gfx12 `q8_mma` T>8, serve batch segment cap | Resolved `expert_stream.cpp` (kept sort) & `session.cpp` (kept HEAD) |
| 1A | Caldera | `786cc91c3` (`3965547`) | Multi-GPU HIP visibility, RDNA4 peer guard, AMD VRAM reporting | Clean cherry-pick |
| 1A | Caldera | `06032d924` (`5d4bee4`) | Double occupancy in `gfx11` prefill WMMA GEMM and fix WGP-to-CU count | Clean cherry-pick |
| 1A | Caldera | `7738ddad7` (`b4cdcf7`) | Fix `Q5_1` and `NVFP4/NVFP4` `iq_multi_parity` bitwise mismatches on HIP | `Q5_1` & `NVFP4` PASS |
| 1A | Caldera | `e8cb0b306` (`f39827a`) | Reserve RAM complement and harden `vis_attach`/`vis_detach` (#39) | Clean cherry-pick |
| 1A | Tempest | `eb733d3aa` | Rename `near` identifier colliding with Windows `minwindef.h` in `iq_multi_parity` | `tempest.exe` builds clean |
| 1B | Basalt | `1b756af` | `release_gpu_waits()` returns `cudaError_t`; stream-query errors reported in timeout notes | Kept `6afbcf699` `v->diag(f)` + `h_flag_+15` stamps, atomic release stores, post-store fences; HIP `hip_launch_done_` guards intact; `host_wait_test.cpp` not in Tempest |
| 1B | Basalt | `d0be558` | `Guard::window_drafts`: first grammar-refused sampled neural draft stays in the verify window | Applied to `decode_loop.hpp` + `batch_round.cpp` (Tempest's slot-window home); fixture-based test file N/A |
| 1B | Basalt | `2b26b8e` | Engine exit status reported when it stops silently before READY | Adapted to Tempest's inline start cleanup (no `_abort_start`); `test_server.py` test ported; restart/load-progress test files N/A |
| 1B | Basalt | `5ab14e41` | `prefill_yields_media` advertises chunk-boundary media yield in INFO | Partial: helper + INFO line + `batch_plan_test.cpp` checks; `read_to` guards skipped (Tempest's older read path has no `mid_image`/lagged-ck exposure); `partial_owner_test.cpp`/`test_parallel.py` harness N/A |
| 1B | Basalt | `4d39efbc` | `is_error` on `/v1/messages` `tool_result` keeps `[tool error]` distinct | `frontend.py` + 2 test files; `openapi.py`/`docs/api.md` not in Tempest |
| 1B | Basalt | `621ed09c` | RAM-tier park drops logged with tokens, size and cause | New `conversation_drop.hpp`; adapted to Tempest cache (no `dropped_`/`drop_image`); `on_drop` in `session_engine.cpp`; `running.md`; slots test N/A |
| 1B | Basalt | `e781f5df` + `413be71d` | StagedCopy device validation, `ready_` tracking, `cuda_error_text` (null-safe on Windows) | Pre-state byte-identical to basalt's; kept `basalt/gpu/runtime.hpp` include; test registered in root `CMakeLists.txt` (no `tests_host.cmake` in Tempest) |
| 2E | Basalt | `fc847028` + `fbd81cd5` | Prompt-path buffers mapped in pieces when no single free block is large enough (VMM fallback; OOM-only; handles reserved first) | Resolved in `prompt.cpp`: kept Tempest `park`/destructor stage-plane frees, now via new `free_base()`; upstream `kv_k_`/`free_kv_prefetch`/`kv_host_vmm` layout hunks N/A; `core::vmm` HIP path pre-existing; no test file in commit |
| 2E | Basalt | `17d20195` | Lone single-card uncounted slack in `shared_bytes` trimmed 256 -> 96 MiB | Adapted: `shared_bytes` gained `split` (default false), `split.cpp`'s three main-card call sites pass `true`; test hunk N/A (Tempest `split_test.cpp` has no `shared_bytes` fixtures) |
| 2E | Basalt | `8dc76444` | Trailing barrier removed from `block_sum` (row sum) | Clean cherry-pick (`glue.cu`, `glue_parity.cu` rows 15/17); `__syncthreads`-only change, Wave32-safe; no `6afbcf699`/`ea88fb3` region touched |
| 2D | Caldera | `233fe43` | BF16 MMVF scatter: explicit unrolled copy replaces `&acc[0][0]` reinterpret (80 B -> 0 B scratch, SROA promotion) | Clean cherry-pick (`native_bf16.cu` only); no wave semantics touched |
| 2D | Caldera | `ceffc3a` | IQ3_S/grouped-down codebooks staged in LDS; SuffixDrafter line-number/JSON-escaped prompt views | `iq_kernels.cu`/`suffix_drafter.*`/test clean; `session_engine.cpp` resolved (kept Tempest's `std::max(max_window(), max_lookup_window())` sbuf line, took `index_prompt_views` wiring) |
| 2D | Caldera | `8892c40` | ExpertTier persistent hot-expert usage prior (`load/save_usage_prior`, BSP1) + `score_with_hint` router hint | Clean cherry-pick; opt-in, zero overhead unused; test pre-registered |
| 2D | Caldera | `a6fb235` | RDNA3 `moe_fp4_run_wmma_128_kernel` `amdgpu_waves_per_eu(8, 8)` (196 -> 192 VGPR, 2 WG/CU) | Clean cherry-pick; `BASALT_HIP_GFX11`-only attribute, gfx12 `__launch_bounds__(256, 2)` path preserved |
| 2D | Basalt | `5f77050` | Expert-refill direct reads batched via `DirectFile::submit_batch` (256 KiB pieces, 96 deep) | Clean cherry-pick; `submit_batch`/`ReadRequest` API coherent with HEAD (`771385884`); test pre-registered |
| 2D | Basalt | `3adae2d` | Lone slot 0 retains startup elastic floor on idle trim (no unmap/remap churn) | Adapted: `trim_keep_cells` helper file-local in `slots.cpp` (upstream `pool_floor_room.hpp` absent); error-wrapper context hunk not taken; test N/A |
| 2D | Basalt | `c217f6f` | Empty private expert tier (`homes.ram == 0`) charges 0 planned RAM | Adapted: basalt-only one-liner mapped onto Tempest's caldera-lineage `est_ram_bytes` expression |
| 2D | Basalt | `f3891690` | `CUDA_BINARY_LOADER_THREAD_COUNT` set to min(physical cores, 8) for eager batched starts | `startup.cpp` include + `diagnostics.md` row resolved (kept Tempest's older doc rows); no-op on the HIP backend |
| 3 | Basalt | `cc71e2c19` `4559fbb18` `f78caf811` `46a174a9c` `717ff1e55` `64de67005` @ `413be71d` | LoRA & control-vector subsystem (adapter core/loaders/kernels) | **STANDALONE_ONLY** per scope rule: wiring rides `session_runtime.hpp`/`slot_window.cpp`/`flags.toml`/qwen4exp-cvec-removal/museglimmer-`places.hpp` lineages absent in Tempest; core+loaders+kernels+2 tests ported with HIP guards; no engine call site → zero overhead |
| Phase 1 | Basalt | `f198b0f73` (#3936) + `dab75a331` | Beside-decode concurrency + cost-aware pacing (`b5e34b884`) | **REVERTED (`95fa2b0dc`)** on live `max-running: 8` A/B: `mixed4 -9.7%` (`TTFT +26.6%`), `mixed8 -6.8%` (`TTFT +15.4%`), `prefix4 -3.1%`. **Safety fix KEPT** as `2bde70931` (`kv_arena::zero_stream()` per-card non-blocking stream, no `cudaDeviceSynchronize()`). |
| Phase 2 | Tempest | `edac3dbe2` | Dynamic `batch_plan.hpp` spec/MTP throttling by `running` count | **REVERTED (`05e4b3139`)** on live `max-running: 8` A/B (`P2SAFE` vs `dc3606ca3`): `pure1 -1.2%`, `pure4 -5.3%`, `pure8 -0.9%`, `mixed4 -6.9%`, `mixed8 -1.3%`. |
| Phase 3 | Audit | Glimmer (`sess_edd684579799`) | Audited `batch.cpp`/`batch_round.cpp`, `dec_moe.cuh`/`native_router.cu`, shared-prefix KV | **3.1 & 3.2 ALREADY_DONE** (drafting, sampling, and MoE expert coalescing already batched/grouped across slots). **3.3 DEFERRED** (shared-block KV absent, high-risk; prefix cache already hits `4194c/4220` in `0.1s`, `prefix8 150.2 t/s`). |
| Phase 4 | Audit | Glimmer (`sess_edd684579799`) | Audited `--kv k8v4` / hybrid KV tiering | **ALREADY SHIPPED** (`--kv k8v4` INT8 K + Q4_0 V; `--kv k8v5` batch-capable in `cli/kv_batch.hpp:12`). Not KV-bound at `8× / 16K` on 16 GB (expert-BW bound). |
| Phase 5 | Tempest | `e238029f3` + `b028e42a6` | `--kv-disk` `k8v5` (padded-4K, 0 B RAM scale table) & `q4_0` (2-blocks/4K split-scale, coalesced read batching, mid-page rewind) + `uint4` PCIe split/combine vectorization | `kv_disk_formats_test` PASS; `--spec 0` greedy bit-exact ON vs OFF (`k8v5` 1,378 ch, `q4_0` 1,411 ch); `q4_0` 36K pp `1,491.4 → 2,109.5 t/s` (`+41.4%`, `-4.7%` vs RAM); `-50.0%` backing file (`1,169.9 MiB` @ 256K, `4.52 GiB` @ 1M); filled `240,915`-tok `256K` recall 2/2 PASS (`2,488.9 t/s` pp, `100.1 t/s` tg, 0 errors); Glimmer review `VERDICT: PASS` |
| 1B-1 | Caldera | `d46a4443e` (`21f1bc5c`) | `museglimmer`: discard stale draft offers when a session changes context | Clean cherry-pick; 6 others (`15c76d0a`, `8d0f5a86`, `a19a65b0`, `9c60aefb`, `431c6b41`, `365986c4`) skipped (UU conflicts with diverged `museglimmer` STQ/attn/drafter lineage) |
| 1B-2 | Caldera | `6e8d4cb18` (`44bfac0e`), `20fa41eba` (`213ee809`), `26de2e516` (`1a05bd49`), `099c0635e` (`a053d3fa`), `e021f1e28` (`afaecc1f`), `a0d015192` (`fb4e230b`), `fecfe5f1e` (`0f7c8712`), `d14329a7b` (`e2e357a7`), `2a708a9bd` (`5d231a90`) | HIP wide/IQ/GU MMA guards, `gfx12` fp4 `dst_ids` (#56), `FP4_MIN_TOKENS` NaN fix, RDNA4 NVFP4 byte-shuffle + chunk overlap, VMM 1D memset, remaining `q8_0`-layout MMQ WMMA, pinned `sample_rows_sorted` params | All 9 clean cherry-picks; `tempest.exe` + `kv_disk_formats_test` + `iq_multi_parity` (`0 failures`, bitwise equal) PASS; `q4_0 --kv-disk` 36K pp `2,117.1 t/s` (`+0.36%` vs `2,109.5`), `135/215` accept, `129.0 t/s` tg, 2/2 PASS. Skipped: `233fe437` (already in 2D), `6a4b4529`/`d86a5ef5`/`6651e246` (blocklist), `e835bc85`/`bda40a4b`/`42f3d586`/`31160878`/`a97c14f8`/`114303af` (conflicts) |
| 2 | Basalt | `2c9214a7c` (`7824d29b`) | `qwen4exp`: with one slot a prompt read keeps its own buffers | Clean cherry-pick; `c217f6fe`/`1b756af7`/`4d39efbc` already in (1B/2D); remaining 18 commits (`2e3f0841`, `eaa4a0a7`, `90ef86c5`, `0a021edb`, `aa1869e2`, `30e6604c`, `8f809276`, `253b1cb6`, `26b3e1d9`, `17b1cd3c`, `06952c99`, `1d5e9d0e`, `79afb4ee`, `79c2faa6`, `1f83d83f`, `ab7517c2`, `531d792c`, `fb4aadd0`) skipped (conflicts/lineage gaps per `git merge-tree`) |
| 3 | Basalt | `0a7208ec` (#4057) | Fused decode/drafter kernels & verify graphs | **BLOCKED** (re-confirmed via Qwen4 triage `sess_09218fbbd90b`): 59/79 files conflict incl. every `6afbcf6` protected file |
| A | Basalt/Tempest | `cdcd324d1` (`aa1869e2` + StrideKV + vision) | `kv_stream_warm_seed.cu` (`#4992`), `--kv-disk-stride <N>` (default `1`), `CudaEncoder::unstage()` + on-demand disk-backed vision (`0 B` idle pinned RAM) | `kv_disk_formats_test` PASS; `--kv-disk-stride 0` exit `2`; `q4_0 --kv-disk` 36K dec `129.0 → 136.8 t/s` (`+6.0%`, `stride=1`), `136.9 t/s` (`stride=2`), **`158.4 t/s` (`+22.8%`, `stride=4`)**, 2/2 PASS. Deferred: `30e6604c` (HIP `elastic_kv_floor` returns 0 unconditionally + Tempest `layer.cpp` lacks split fixed-pool/elastic-`idx_pooled` arena layout), `26b3e1d9` (split `expert_tier_*`/`ram_classes` lineage absent) |
| Sync-1 | Caldera | `b9b2dc560` (`e7fdb8805`), `3e10cd082` (`b34cfa987`) | Back-to-back image / contiguous pad run fix (`session_engine.cpp`) | Clean cherry-picks (`rc=0`); `ci_guards.py` PASS; `tempest.exe` built clean |
| Sync-1 | Basalt/Caldera | `696e6e0f5` (`858f029b1` adapted; `f1e2308c6`/`d9d9740e0`/`4bef190b5` `startup.cpp` only) | Keep idle solo conversation in RAM (`park_slots()`); Linux-only `gfx103*` runtime defaults (`README.md` skipped; zero Win/`gfx1201` impact). Skipped: `3e3bafc2d` (`hold_calls_` absent, held-call grammar lineage gap), `216dfbb4d` (`slot_window.cpp`/`window_with_tail` absent and `has_stq` excluded) | `ci_guards.py` PASS; `tempest.exe` built clean |
| Sync-2 | Basalt | `b1a3c4d03`, `2123969dd`, `34eba97b7`, `8311505f7` (adapted) | Overlap DFlash2 solo commit with LM head on single-GPU `dm` (deferred `fl_.on_taps` to `run_end` pre-sync; all `6afbcf6` guards intact) + keep RAM-backed single-card prompt loan across between-round decode turns (`keep_between_loan`, `resident_lent_slots()`, `read_pause` in `slots.cpp`, `d_res` upload on shrink) | `ci_guards.py` PASS; `slot_read_test.exe` PASS; RX 9070 XT 3-run median A/B (Qwen4-35B-A3B `256K` `nvfp4` `spec=8`): `prose` `128.20 → 129.97` (**`+1.38%`**), `code` `190.19 → 212.30` (**`+11.63%`**), `29K t1 pp` `4,730.2 → 4,831.7` (**`+2.15%`**), `29K t1 dec` `144.95 → 164.47` (**`+13.47%`**), `29K t2 dec` `222.87 → 244.89` (**`+9.88%`**), `29K t2 ttft` `0.311 → 0.286s` (`-8.04%`), `391` + `ORION` + `VEGA` PASS |
| Sync-3 | Basalt | `1e3582fce` (audit only) | `src/prefill/i8_gemm.cu` producer warp spill / L2 odd raster / streaming stores | **NOT APPLIED (CUDA/PTX-only):** only touches `#else` branch (lines 1129–1973: `createpolicy.fractional.L2::evict_first`, `st.global.L1::no_allocate`, `ldmatrix`, `cp.async.mbarrier`) + `tools/spill_baseline.txt`. HIP RDNA3/4 WMMA path (lines 20–1128) untouched. |
| WDDM-VRAM | Tempest | `1c9873b96` + `serve` DXGI/graph fix | `gpu_mem_info_for_reserve()` + `gpu_mem_info_runtime()` (avoid WDDM DXGI double-count and transient post-load `BudgetFree=0` disabling `slot 0` HIP graphs), bump `rdna4-16g-32g` / `rdna3-16g-32g` `resident_budget_gib` to `12` | `ci_guards.py` PASS; `0.0 GiB` SSD spill, `cuda0=11.6GiB`, `ram=8.0GiB`, `886 MiB` free (DXGI headroom `0 MiB`), all solo HIP graphs captured; 10-pass BetterBench vs Caldera `v0.7.3` (`Swift-Qwen4-35B-A3B-NVFP4`, 256K `nvfp4` `spec=8`): weighted decode `176.4 → 195.2` vs `192.2 t/s` (**`+1.56%`**), update p99 `31.0` vs `33.5 ms`, `file_edit` **`+6.39%` (SIG)**, prefill `2K→64K` **`+17.1%` to `+80.5%`** (`64K`: `6,353` vs `3,775 t/s`), wall `966.6s` vs `1,047.3s` |

## Batch 2 Audit (2A/2B/2C) — 2026-12-28, upstream `bde86b04`
Inspected all 11 candidate commits (`git show --stat`, `merge-base --is-ancestor` vs HEAD, `git apply --check`, 3-way `git cherry-pick -n` then abort). **No 2B/2C source files were modified; tree left clean except this doc.** Nothing was ALREADY_IN HEAD (every candidate applies-fresh or conflicts, none is a prior cherry-pick).

### Batch 2A — Wave32 INT8 WMMA MMQ + Q8_0 decode: SKIPPED (blocklist)
- `d86a5ef` (prefill `mmq.cuh`/`mmq_vec_dot.cuh`): applies clean, but known `-32.3%` prefill regression on `gfx1201`. No safe sub-hunk (whole new WMMA MMQ path). **Blocklisted.**
- `6651e24` (decode `dense_sk_q8.cu`/`dense_tc.cu`): applies clean, but known `code -5.8%` / `json30 -3.0%` regression on `gfx1201`. **Blocklisted.**

### Batch 2B — RDNA4 decode chain: BLOCKED_CONFLICT (not regression; needs manual port / design decision)
All four hard-conflict with HEAD; `git cherry-pick -n` leaves `UU` files. Root causes: (a) Tempest-local `7b530e6d1` ships its **own** `dense_sk_wmma_gfx12_kernel` (same kernel name as upstream `884e7a6`'s `<T,CH>` kernel, different `<CH,BM,BN,WM,WN,ST>` design) → same-name collision, not auto-resolvable; (b) HEAD lacks the intermediate upstream lineage the hunks key on (`gdn_dec_hip.cu`/`verify_kernels.cu` have **0** `__gfx1151__` guards; `shared_expert.cu` has **0** `BASALT_HIP_GFX11` guards); (c) Tempest-local `5d15d3cf8` (exl3 fused swiglu/final-out epilogues) collides with `42f3d58`/`3116087` exl3 hunks.
- `884e7a6`: `dense_sk.cu` UU (collision). `verify_kernels.cu` streaming `commit_drain` HIP path applies clean but cannot be ported standalone.
- `e835bc8`: UU on `dense_sk.cu`, `gdn_dec_hip.cu`, `shared_expert.cu`, `verify_kernels.cu`. Clean fragments only: `native_bf16.cu`, `native_mmvq.cu`, `hc_fp8_mix.cu` (gfx12 `launch_bounds(256,4)` — **not** spinlock-tied), `i8p_head.cu`, `native_router.cu` (nontemporal + bounds, **not** the `6afbcf699` barrier region).
- `42f3d58`: `exl3_kernels.cu` UU. Clean fragments: `q8_mma.cu`, `dense_sk.cu` (offset).
- `3116087`: UU on `exl3_kernels.cu`, `dense_sk.cu`, `i8p_head.cu`. Clean fragment: `q8_mma.cu` only.
- `6a4b452`: known-regression family **and** UU on `dense_sk.cu`/`fused_gr_body.inc`. **Blocklisted.**

No `6afbcf699` spinlock/doorbell region is touched by any clean fragment above; the `hc_fp8_mix.cu` fragment is a pure gfx12 occupancy bound, unrelated to `5a39e09`/`4966052`. Recommendation: do **not** force-apply; if desired, hand-port the isolated clean fragments after a design decision on the Tempest-vs-upstream dense_sk WMMA kernel.

### Batch 2C — RDNA4 prefill chain: gate separately (not applied per instruction)
- `bda40a4` (`prefill/gemm.cu`), `a9b7be2` (`prefill/expert_fp16.cpp`), `8425276` (`gdn_prompt.cu`): all conflict with HEAD → BLOCKED_CONFLICT, need manual port.
- `5aac4aa` (PLE/ngram I/O batching: `ngram.cpp`, `ple.cpp`, `run.cpp`, `ple_reader.cpp`): applies clean 3-way, **none of its files are protected** → **READY** for the 2C gate. Not applied (2C gated separately).

## Batch 2E — Muse Glimmer 1.5 speedups, VRAM fit & vision — 2026-12-28, `basalt/main` 413be71d
Baseline (RX 9070 XT 16 GB, `gfx1201`, pre-2E `STQ-3.00bpw-Attn3.50` `spec=16`): `--kv int8` @32K code `210.2` / math `156.4` / prose `132.1` t/s; VRAM fit 256K int8 FAIL (`3687 > 2225` MiB), 128K int8 FAIL (`2803 > 2221` MiB), 256K nvfp4 FAIL (`2910 > 2217` MiB). All 16 candidates verified not in HEAD (`merge-base --is-ancestor`). Changes left uncommitted for the 256K VRAM-fit + parity benchmark.

**Group 1 — VRAM fit & scratch sharing**
- **PORTED** `fc847028` + `fbd81cd5` — the 256K unlock: `PromptPath::unpark`'s single `cudaMalloc` fails when free VRAM is split into holes smaller than the block (`3687 > 2225` style); now reserves one VA range backed by 64 MiB pieces via the pre-existing HIP-capable `core::vmm`, fallback restricted to `cudaErrorMemoryAllocation`, handles reserved first. Two `prompt.cpp` conflicts resolved (kept Tempest's stage-plane frees in `park`/destructor; upstream's `kv_host_vmm` layout hunk N/A).
- **PORTED (adapted)** `17d20195` — lone single-card slack 256 -> 96 MiB (`sessions > 1 || split ? 256 : 96`); `shared_bytes` gained the `split` param the commit's logic needs, `split.cpp` main-card call sites pass `true`.
- **SKIPPED** `84082369` (share attention/drafter/head scratch) — 7-file conflict: built on upstream's `lay_shared` lineage (`Shared::Role`, `sessions`, `mx8`, `kv_host_vmm`, `kv_stage_slots`, `text_split`, `split`) absent from Tempest's museglimmer (5-param `attach_bytes`, `head`/`blog` flags); the sharing's write-after-attention/read-before-next-pass ordering would need re-derivation for Tempest's flow — not surgical. Estimated Tempest saving only tens of MiB (`kRows = 64`: `attn_scr`/`battn` small, `hraw` <= ~38 MiB) — not the 256K lever (that is the piecewise mapping above).
- **SKIPPED** `d504f463` (overlay vision buffers) — Tempest `vision/encoder.cpp` is the older single-image architecture (592 lines, `run`/`encode_frames`) vs upstream's batched `run_batch` + `ResourceResult` + `stage_shared` (871 lines); the `g_tail`/rgb-on-fc1w/tail-overlay lifetimes and "adapter upload once per batch" do not map. Same family as 1B's `8891576` skip.
- **SKIPPED** `f612ebb1`, `666a4c05` — hunks live in `placement.cpp` and the `kAutoUncounted` `--kv-resident auto` spill lineage; neither exists in Tempest's museglimmer (placement logic is inline in `model.cpp`).

**Group 2 — decode / drafter / sampling**
- **SKIPPED** `bcc4ba3e` (DFlash 2 graph capture) — built on upstream's refactored draft path (`draft_layers`/`draft_head`/`draft_tree` helpers, `SoloGraph`, `DraftState::blk`, `graphs_drafts()`); Tempest HEAD has none of them — its `batch_draft.cpp` is the Tempest-local inline variant from `af297e32e`; `draft_ring_test.cpp` deleted in HEAD.
- **SKIPPED** `76a4ed01` (sorted 64-candidate split sampler) — Tempest `sampler.cu` is the pre-split monolith (2223 lines, sorted split inline, `top_k <= 32`); upstream split it by role (`946604749`) into `sampler_sort.cuh`, which Tempest lacks; the 64-candidate extension + batched draws would need re-implementation in Tempest's diverged file. HIP note: the new kernel's shuffles are Wave32-safe (full-mask `__shfl_*`, `31 - lane`, `kSortWarps * 32`) — same convention as Tempest's existing sorted split; portable once the split-sampler lineage lands.
- **PORTED** `8dc76444` (clean) — see ledger.
- **SKIPPED** `e324fdc3` (tags repeating after a drafted call) — Tempest `guard.cpp`/`guard.hpp`/`tool_form.hpp` are the caldera lineage: no `hold_call`/`is_framing`/`framing`/`ToolForm.call_start`/`call_note`/`think_to`; needs basalt's whole held-call grammar series (same block as 1B's `2e3f084`/`eaa4a0a`).

**Group 3 — prefill & vision speedups**
- **ALREADY_IN** `e45e9456` (#3687) — core already in HEAD via `7a49607bd` ("skip dead prompt work (#3687)"): `draft_reaches`/`note_skip`/`tap_after`, `chunk`/`forward` `taps`/`kv_only`/`cut_last`, `split_prompt` taps/kv_only, prefill_chunk drafted/kv_only/draft_commit/note_skip. Remaining upstream hunks (`next`/`pipeline`/`next_taps`, `adapter` param, `skip_resume_test.cpp`) target Tempest's simpler prefill_chunk (no pics/grid/pipeline) — N/A.
- **SKIPPED** `5ee7393c` (48-key self-staged FP16/FP8 prompt attention) — Tempest `attn_prompt.cu` is the diverged gfx12 variant (`a980ee451`, 1135 lines) without upstream's staged/pipelined architecture (`kPipe`/`kSelf`/`kSelfWarps`/`try_launch_staged`, 4-stage pipeline) the commit tunes; hunks do not map.
- **SKIPPED** `98427716` (single-pass FP4 quantize) — new `fp4_dense_quant.cu` uses CUDA-only PTX (`cvt.rn.satfinite.e2m1x2.f32`) + `__nv_cvt_*_fp8`; Tempest's HIP FP4 path needs the software e2m1 rewrite (the `f32_to_e2m1` LUT pattern exists in `fp4_dense.cu`) — invasive; the `prompt.cpp` hunks depend on the new fused API and an adapter-aware forward Tempest lacks.
- **SKIPPED** `9066408f` (several pictures/frame pairs per vision pass) — introduces `run_batch` + frame-pair batching on the batched vision tower (Tempest: older single-image encoder); `src/program/serve/session_swap.cpp` absent in Tempest; `adapter.hpp` batching hunks orphaned.
- **SKIPPED** `d22f53a8` (overlap vision attention tile loads) — new shared `src/vision/attention.cuh` uses CUDA-only PTX (`mma.sync`, `ldmatrix`, `cp.async` — no HIP equivalent; the overlap win is `cp.async`-specific); Tempest's vision attention is already the HIP-guarded Wave32 path (`mma16816` -> `basalt::gpu::mma_m16n8k16_f32_f16` via `hip_mma.cuh`) in `kernels.cu`; `src/vision_kernels.cu` absent in Tempest.

No commit touched the `6afbcf699` spinlock/doorbell regions or `ea88fb3`'s `prep_stq_kernel` fusion. The three kernel-bearing candidates (`76a4ed01`, `5ee7393c`, `98427716`, `d22f53a8`) were audited for Wave32: none was ported; `76a4ed01`'s sampler convention is Wave32-safe for a future port.

## Batch 2D — 2026-12-28, upstream `bde86b04` / basalt `413be71d`
26 candidates audited (`git show --stat`, `merge-base --is-ancestor` vs HEAD — all not-in-HEAD, 3-way `git cherry-pick -n`). **8 PORTED (left uncommitted for the build + benchmark gate), 18 skipped.** No ported file is in the protected set; no `BASALT_BACKEND_HIP`/Wave32/`__gfx*` guard was removed; no conflict markers remain.

### Group D1 — Caldera (`upstream/main`)
| Commit | Subject | Disposition | Reason |
| --- | --- | --- | --- |
| `233fe43` | BF16 MMVF scatter scratch spills | **PORTED** | Clean (`native_bf16.cu`); SROA copy, no wave semantics |
| `a143c9e` | host-side gfx11/gfx12 dispatch in moe_combine/i8p_head | SKIPPED | BLOCKED_CONFLICT: Tempest `i8p_head.cu` already has its own runtime `is_gfx12` dispatch (`grids<NC>(screen, grid, is_gfx12)`) vs upstream `arch_flag` rework; `kernels_body.inc` hunk collides with Tempest-local layout at `moe_combine`. Tempest still carries the dead `#if defined(BASALT_HIP_GFX11) \|\| defined(BASALT_HIP_GFX12)` host guards (lines ~1346/1399/1874/1888) — candidate for a future hand-port of the moe_combine half only |
| `ceffc3a` | IQ3_S/down LDS codebook staging + suffix-drafter views | **PORTED** | `session_engine.cpp` conflict resolved (kept Tempest wide-lookup `sbuf_` line; `Runtime::token_bytes`/`text_tokenizer`/`encode_proposal` verified present); LDS staging is `__syncthreads`-only, Wave32-safe |
| `8892c40` | expert-tier usage prior + `score_with_hint` | **PORTED** | Clean; host-only, opt-in |
| `36540b4` | low-CU RDNA3 dense_sk -> 16-row WMMA kernel | SKIPPED | BLOCKED_CONFLICT (2B lineage): upstream assumes `dense_sk_wmma_gfx11_kernel<T, CH>`; Tempest's local `7b530e6d1` ships the same-named `<CH, BM, BN, WM, WN, ST>` kernel, and the `arch_major[64]` dispatch anchor is absent from HEAD. Note: RX 7600 (`gfx1102`, 32 CU) would fall in the `sm_count <= 32` route if the lineage ever lands — re-audit then |
| `c3ae12d` | RDNA3 low-CU `min_ctas_128` threshold | SKIPPED | BLOCKED_CONFLICT (2C lineage): Tempest `launch_wmma_gfx11` has no `cu_count`/`min_ctas_128` parameter at all — the intermediate upstream lineage `bda40a4`-family is absent |
| `a6fb235` | RDNA3 NVFP4 MoE WMMA occupancy attribute | **PORTED** | Clean; `BASALT_HIP_GFX11`-only `amdgpu_waves_per_eu`, gfx12 path untouched |

### Group D2 — Basalt (`basalt/main`)
| Commit | Subject | Disposition | Reason |
| --- | --- | --- | --- |
| `3585a37` | fold partial prompt read into first reply window | SKIPPED | Lineage gap: core `session_request_read.cpp` deleted in Tempest (older read path — same family as 1B `5ab14e41`); `adapter.hpp`/`session.hpp`/`prompt_window.hpp`/test hunks collide with Tempest's diverged versions; wiring without the core file is dead code |
| `5f77050` | batch direct reads for expert refills | **PORTED** | Clean; `submit_batch`/`ReadRequest{offset, buffer, length, tag}` field order verified against HEAD's `direct_file.hpp` |
| `bf8fd00` | O(S^2) `unique_bytes` rehashing in `slot_kv_by_card` | SKIPPED | Lineage gap: Tempest's `ElasticArray` has no `unique_bytes`/`shared_bytes`/COW-page lineage and no `slot_kv_by_card` stats path at all |
| `3adae2d` | retain startup elastic floor on lone slot 0 trim | **PORTED (adapted)** | `slots.cpp` anchor matched exactly; `pool_floor_room.hpp` absent -> helper added file-local above `Engine::slot_kv_trim`; upstream's unrelated error-wrapper context hunk not taken; test file N/A |
| `c217f6f` | empty private expert tiers out of planned RAM | **PORTED (adapted)** | basalt-only one-liner (`homes.ram == 0 ? 0`) mapped onto Tempest's caldera-lineage `est_ram_bytes` expression; basalt's `shared_held_`/`ram_extra`/`finish_open` context not taken. Dormant on RX 7600 MoE configs (`homes_.ram > 0`); correctness fix for GPU-only/dense layouts |
| `b2ef83a` | expert cache slots count as free under pinned RAM complement | SKIPPED | Lineage gap: `expert_source_complement.cpp` absent (Tempest keeps it in `expert_source.cpp`); commit needs the 6-arg `allocation.allocate(..., complement_all_devices_, card_slots)` API — Tempest's is 3-arg (pre-`8ec2213e8`/`bf5c7b816` allocator lineage) |
| `8f80927` | pack spilling variable-size RAM tiers into size classes | SKIPPED | Lineage gap: 7/12 files absent (`ram_classes.hpp`, `expert_tier_{fetch,lookup,peer,places,ram,split}.cpp`, both tests, `tests_host.cmake`); Tempest's expert_tier is the pre-split monolith with no `ram_classes` lineage |
| `f3891690` | parallelize CUDA binary loading for eager batched starts | **PORTED** | Main hunk clean; include + docs-row conflicts resolved (kept Tempest's older doc rows, no `flag_table.hpp`); `detect_cpu_topology`/`worker_cores` verified in HEAD's `cpu.hpp`; env var is a CUDA-runtime knob — no-op on HIP |

### Group D3 — Basalt `--kv-disk` & streamed-KV chain
| Commit | Subject | Disposition | Reason |
| --- | --- | --- | --- |
| `a9e0474` | layer-grouped prefill + async disk stage flush (chain head) | SKIPPED | BLOCKED_CONFLICT on 10 files (`kv_disk.hpp/cpp`, `run.cpp/hpp`, `qsa.cpp`, `lifecycle.cpp`, `inputs.cpp`, `handoff.cpp`, `layer.cpp`, `ahead.cpp`, `routing.cpp`, `stream.cpp`) + creates `grouped.cpp`/`grouped_plan.hpp` on basalt's prefill lineage. Tempest's disk-KV is a different design (circular host ring, direct `h_io_buf_` memcpy stage path); the chain is a redesign over lineage Tempest does not carry |
| `01acfd8` | expect history_copy stream for kv_mode=1 | SKIPPED | Only touches `prefill_cancel_stream_sync_test.cpp` — absent in Tempest; no source change |
| `ec42a1b` | overlap host Rb pre-faulting, ping-pong D2H/H2D | SKIPPED | Depends on `grouped.cpp` (absent; chain head blocked) |
| `26bb439` | overlap drafter taps, PLE Rb handoff, host chunk release | SKIPPED | Depends on `grouped.cpp`/`grouped_plan.hpp` (absent) |
| `f28af81` | dynamic multi-QSA-stage grouping | SKIPPED | Depends on `grouped.cpp`/`grouped_plan.hpp` (absent) |
| `e1b64f1` | disk stage order before rollback rewind | SKIPPED | Fix for the async-flush lineage (`kv_disk.cpp` + `grouped.cpp`) — both absent/blocked |
| `d39441c` | staging headroom + automatic grouped planner | SKIPPED | Depends on `grouped.cpp`/`grouped_plan.hpp` (absent) |
| `5897373` | stream QSA block selection during long reads | SKIPPED | New `qsa_stream.cuh` + `qsa.cpp`/`qsa_topk_part.cu` hunks target the basalt QSA lineage already conflicting at the chain head |
| `d36dad1` | lossless R[L-1.5] async NVMe prefetch (#4981) | SKIPPED | Built on the async-flush `kv_disk.cpp` + `grouped.cpp` lineage (absent/blocked); new `kv_disk_prefetch.{hpp,cpp,cu}` |
| `aa1869e` | warm-seed streamed KV resident pool (#4992) | SKIPPED | New `kv_stream_warm_seed.cu` + `qsa.cpp` hunks on the blocked lineage |
| `30e6604` | elastic idx_pooled + RoPE VMM arenas under `--kv-disk` | SKIPPED | `load/elastic_plan.hpp` + both tests absent; enables arenas "under `--kv-disk`" — a feature Tempest does not carry in this form |

Chain verdict: the whole D3 series is one feature lineage (grouped prefill + async flush + NVMe prefetch + warm seed + elastic arenas) over basalt's prefill/kv_disk code; with the head blocked, every member is blocked. Re-audit only if Tempest adopts the basalt disk-KV redesign.

## Batch 2E-WIP — `basalt/museglimmer-decode` `1fdd40b7` — 2026-12-28, 8 candidates audited, 0 ported
The 8 WIP commits interleave with Blackwell NVFP4 TC kernel commits (`1fdd40b7c`, `ab47cbe2e`, `48123d962`, `9978ffc04`, `da85dbb70`, `05feff820`, `2fb7fb39a`, `b4fef1e03`, `335bee251`, `1ef1f0f06`, `c176bfcbb`, `300fb8e50`), which are excluded by instruction and were not touched.
| Commit | Subject | Disposition | Reason |
| --- | --- | --- | --- |
| `be245d1e` | skip next draft pass after verified full series | SKIPPED | Lineage conflict: Tempest carries its own wide-lookup impl (`max_lookup_window` -> `kLookupRows`, `#3855`) vs upstream's `verify_rows` variant; `draft_next` signature diverged (upstream `sfx_match`/`gguard` held-call grammar lineage absent — same block as 2E `e324fdc3`); `session_runtime.hpp`/`slot_window.cpp` absent (Tempest's slot-window home is `batch_round.cpp`) |
| `45a766d3` | seed solo slot with drafts after first token | SKIPPED | Same lineage: `seed_slot` plumbing needs Tempest's `batch_round.cpp` re-derivation; `session_request.cpp`/`session_runtime.hpp` absent; `gguard`/`sfx_match` anchors absent |
| `cfb4db9d` | compare wide lookup growth with next neural block | SKIPPED | Modifies `window_limit`/`skip_draft_for_series` — APIs introduced by blocked `be245d1e`; pre-image absent in Tempest |
| `38114b8b` | check full greedy series in one target tile | SKIPPED | Built on `be245d1e`/`cfb4db9d` APIs (`skip_draft_for_series`, `series_window`, `series_continues`, `2 * kRows` window_limit) — all blocked |
| `ce625a5a` | size penalty histories for full input window | SKIPPED | Only touches `SessionRequest::history_stage()` in `session_request.cpp` — absent in Tempest; fix targets upstream's prompt-fold/lookup-row lineage |
| `b2b6b117` | share decode cache lookup between keys/values | SKIPPED | CUDA-only `cp.async` optimization of `attn_mma_kernel`; Tempest's HIP build compiles the separate local `attn_mma_hip_kernel` (Wave32, `attn_mma.cu:83` `#if defined(__HIPCC__)`; CUDA section is `#else`-guarded at :515) — zero runtime/compile effect on gfx1201. Auto-merges clean if a future CUDA build wants it |
| `769c0dea` | overlap query packing with first cache tile | SKIPPED | Same: CUDA `cp.async` path only; auto-merges clean, inert on HIP |
| `999948d9` | overlap decode attention tile copies/conversion | SKIPPED | Same CUDA-only family; additionally hard-conflicts (needs `b2b6b117` post-image + NVFP4 parent `ab47cbe2e`) |

No WIP commit touched `ea88fb3`'s `prep_stq_kernel` (`attn.cu`) or any Wave32 guard. The attn_mma trio's changes are Wave32-neutral by construction (CUDA branch excluded from HIP builds).

## Batch 2F — `basalt/main` `0a7208ec` (#4057) — HIGH-CARE GATE: NOT APPLIED (blocked)
Audit-only dry run (`git cherry-pick -n`, then reverted; nothing left in the tree). 79 files, +3504/-1053. Parent is `f3891690` (ported in 2D).
- **Feasibility: BLOCKED.** 59 of 79 files conflict (UU/DU), including **every** `6afbcf699`-protected implementation file: `src/kernels/cuda/elementwise.cu` (doorbell `signal_flag_kernel`), `src/models/qwen4exp/decode/verify/execution.cpp` (atomic release + `store_fence`), `hc_fp8_mix.cu` (T==1 persistent launch), `native_router.cu` (barrier reset + `ef2fec7` gfx12 router), `shared_expert.cu` (T1 shexp launch). Plus 12+ DU files absent in Tempest (`verify_inline.hpp`, `dflash2_tap.*`, `dmtp_load.cpp`, `dense_ops_*{attn_prep,candidates}*.cuh`, `hc_fp8_mix_{encoded,io,up}.cuh`, `hc_fused_prims.cuh`, `qsa_prompt_union_tile.cuh`, `cmake/tests_{prefill_cpu,runs_kernels}.cmake`, ...) — Tempest's qwen4exp decode/verify/dflash2 lineage diverged deeply from the fused-kernel base.
- **Clean sub-hunks: none independently portable.** The 20 files that 3-way-apply clean are (a) headers/parity tests bound to conflicted implementations (`hc_fp8_mix.hpp`, `shared_expert.hpp`, `hc_fp8_mix_ref_parity.cu`, `shared_expert_parity.cpp`, `native_moe.hpp`, `dense_ops.hpp`, `verify_kernels.hpp`, `dflash2_solo.cpp`, `dmtp.*`, `verify/common.hpp`, `attn_chain_kernel.cuh`, 4 test files), (b) glue calling conflicted-file APIs (`qsa_mid.cu`'s new `dense_sk_half` fast path needs the conflicted `dense_sk.cu`), or (c) themselves inside the protected release/doorbell region (`verify_kernels.cu`'s new `release_sys` uses CUDA-only PTX `fence.acq_rel.sys` / `st.release.sys.global.u32` — the exact region `6afbcf699` hardened with `doorbell_store_release`).
- **Recommendation:** do not force-apply. If any piece is ever wanted (e.g. the QSA `dense_sk_half` qproj fast path), hand-port it after the underlying fused-kernel lineage decision, with a fresh gfx1201 benchmark gate.

## Phase 3 — Basalt LoRA & Control-Vector Subsystem (HIP port) — 2026-12-28, `basalt/main` `413be71d`

**Decision: STANDALONE_ONLY** (scope rule). The subsystem's standalone core/loaders/kernels port cleanly; its wiring does not.

### Ported (tip-state files at `413be71d`, byte-faithful except the adaptations below)
- Core & loaders: `include/basalt/adapter/{adapter,apply,bank}.hpp`, `src/adapter/{adapter,apply,bank,read_gguf,read_peft}.cpp`, `src/adapter/steps.hpp`
- Kernels: `include/basalt/kernels/adapter.hpp`, `src/kernels/cuda/{adapter.cuh,adapter.cu,adapter_experts.cu}`
- Support: `include/basalt/throw.hpp` + `src/platform/throw.cpp` (adapted: Tempest has no `basalt/log_text.hpp`/`log::format_v`; message formatted with `vsnprintf`), registered in `cmake/platform.cmake`'s `platform`
- Tests: `tests/adapter/adapter_read_test.cpp` (`adapter_read_test`, cpu), `tests/kernels/adapter_parity.cpp` (`adapter_parity`, gpu). `tests/kernels/adapter_bench.cpp` **not ported** (benchmark, not unit test; needs absent `basalt/platform/clock.hpp`)
- CMake: `adapter_files` (adapter/read_gguf/read_peft; links `artifact platform warnings` — no `json` target, `json_value.hpp` is header-only) + `adapter_bank` (bank/apply; links `adapter_files kernels core ${_gpu_runtime_target}`) after the `kernels` lib; `adapter.cu`/`adapter_experts.cu` appended to `_basalt_kernel_cu_srcs` (so `basalt_mark_hip_sources` covers them)

### HIP adaptations applied
- `src/adapter/bank.cpp` + `src/kernels/cuda/adapter.cuh`: `<cuda_runtime.h>` → `"basalt/gpu/runtime.hpp"` (CUDA pass-through / HIP HAL; `cuda_bf16.h`/`cuda_fp16.h` kept — resolve via `include/basalt/gpu/hip_shim/` under HIP)
- `__grid_constant__` guarded at all 8 sites (`adapter.cu` ×7, `adapter_experts.cu` ×1) with `#if !defined(BASALT_BACKEND_HIP)` per instruction; `runtime.hpp`'s HIP no-op of the macro is the belt-and-braces second layer (same mechanism `dec_moe_host.cuh:345` relies on)
- **Wave32 verified clean:** all reductions use explicit `tid & 31`/`tid >> 5` lane/warp math, full-mask `__shfl_xor_sync`/`__shfl_sync` 32-lane butterflies (`subwarp_reduce_256`, `shrink_pair_*`, `shrink_256`), block-uniform `__syncthreads()` only; `kWarps = kThreads/32`, `kFullMask` 32-bit. No `__reduce_*`/`__ballot`/`__activemask`/wave64 assumptions
- **Zero `cublas`/PTX/`asm`/TMA/`cp.async`/cooperative-groups deps** in `adapter.cu`/`adapter_experts.cu` (grep-verified); launches go through Tempest's `pdl.hpp` `launch_pdl` (plain `<<<>>>` under HIP, `pdl_wait()` a no-op)
- Host-side syntax-checked with `g++ -std=c++20 -fsyntax-only`: `adapter.cpp`, `apply.cpp`, `read_gguf.cpp`, `read_peft.cpp`, `throw.cpp`, `adapter_read_test.cpp` clean; `bank.cpp` clean up to stub gaps only (`cudaSetDevice`/template `cudaMalloc` — both present in the real `runtime.hpp`). No `cmake --build` run (instruction); `adapter_parity`/`adapter_read_test` unrun — build + test gate pending

### Why the wiring was NOT ported (lineage gaps)
- **Engine/serve:** upstream request wiring rides `src/program/serve/{session_runtime.hpp,slot_window.cpp,session_write.cpp}` + `state.hpp`/`request_*` refactors — all absent in Tempest; CLI flags ride `data/flags.toml` + `src/program/cli/flag_help.inc` — absent (Tempest's flag system differs; `arguments.cpp`'s `model::ModelAdapter` is the model-registry seam, unrelated)
- **qwen4exp:** `cc71e2c19` deletes `kernels/cvec.hpp`/`cvec.cu` (Tempest still on the standalone-control-vector lineage) and adds `adapters.hpp` + verify/expert_dispatch/layout/prefill integration on Tempest's diverged, `6afbcf699`-protected decode stack
- **museglimmer:** session wiring needs new `places.hpp` (`At`/`place_of`), `Geometry::adapter_rank`, 4-param `PromptPath::bytes`, `Shared::{gu,ad_z}` — Tempest's museglimmer is the pre-split lineage (5-param `attach_bytes`, diverged `prompt.cpp`); `9801fcc` is docs-only
- **serve (Python):** no `serve/adapters.py`; `18ad0bb`/`7a55997`/`5f3dd69`/`06a23a6`/`e1489f9` ride upstream's router/startup/openapi refactors Tempest's diverged serve lacks
- **model seam:** `model/adapter.hpp`'s `adapter_id`/`set_adapter` virtuals + `LoadRequest::adapters` + `set_control_vector` removal ripple through every model's session

### Zero-overhead fast path
Nothing links `adapter_files`/`adapter_bank`, and no kernel call site exists, so a running engine allocates, launches and logs nothing for adapters (the `kernels` objects are pulled only on demand and nothing references the adapter symbols). The invariant upstream states — "an engine without adapters has no bank" — holds trivially until the wiring lands. Re-audit the full wiring only after the `session_runtime`/`slot_window`/`flags.toml` lineages and the qwen4exp cvec→adapters migration land in Tempest.

## Do-Not-Port Blocklist
- **Tempest `d7ee9cb14` / rejected fused `native_quantize_q8_1` epilogue in `src/models/qwen4exp/kernels/hc_fp8_mix.cu` (`gfx1201`):** Kept `kHipTileTGfx12 = 16` (`T=9..16` in 1 tile, `file_edit` `hc -1.77%`, `code` `hc -0.64%`), **but rejected** fusing `native_quantize_q8_1` into `hip_hc_up_mix_wmma_gfx12_kernel` when `h.xq != nullptr`. Although it passed `0` spills, `391`, `114K` needles, and `EXACT`, it regressed `hc ms/tok` everywhere (`file_edit +1.49%`, `code +3.39%`, `2k +5.59%`, `112k +5.17%`; wall `srv t/s` `-0.76%` to `-1.42%`) due to the agent-scope atomic stall (`__threadfence()` + `__hip_atomic_fetch_add(__ATOMIC_ACQ_REL, AGENT)` + `__hip_atomic_store(__ATOMIC_RELEASE, AGENT)` + `volatile` reload) across 128 CTAs and `s_q8_last` (`+4 B`) pushing `up_mix<0>` LDS from `16384 B` (`16 W/SIMD`) to `16388 B` (`14 W/SIMD`). Standalone `native_quantize_q8_1` is strictly faster on `gfx1201`.
- **Basalt `dab75a331` (Phase 1 pacing / `kSlice 4->2`):** Regressed `max-running: 8` `mixed4` (`-9.7%`, TTFT `+26.6%`) and `mixed8` (`-6.8%`, TTFT `+15.4%`) on `gfx1201`. Reverted (`95fa2b0dc`); kept only `kv_arena::zero_stream()` safety fix (`2bde70931`).
- **Tempest `edac3dbe2` (Phase 2 dynamic `batch_plan.hpp` throttling):** Regressed `max-running: 8` `pure4` (`-5.3%`), `mixed4` (`-6.9%`), `mixed8` (`-1.3%`) on `gfx1201`. Reverted (`05e4b3139`).
- **Caldera `5a39e09`, `4966052`:** `-6.5%` Spec=32 regression.
- **Caldera `d86a5ef`:** Wave32 INT8 WMMA MMQ prefill — `-32.3%` prefill regression on `gfx1201` (Batch 2A). Applies clean but blocklisted; no safe sub-hunk.
- **Caldera `6651e24`:** Wave32 INT8 WMMA Q8_0 dense_sk/dense_tc decode — `code -5.8%` / `json30 -3.0%` regression on `gfx1201` (Batch 2A). Applies clean but blocklisted.
- **Tempest Batch H (`q4_0` scalar `decode8_q4` in `qsa_prompt_attn_union_bf16`):** Regressed prefill `-3.0%` at `36,721` tok (`2,148.4 → 2,083.3 t/s`) and `-4.5%` at `240,177` tok (`2,488.9 → 2,376.7 t/s`), missed `ORION-7392-LYRA` on `36K spec=0`, and collapsed `240K` output to `'!!!!'`. Reverted cleanly; any retry must use pipelined `uint4` raw Q4_0 staging + fused `fwht256`/gate/`RowQ` epilogue.
- **Basalt `305cce563` `gfx1201` equivalent (`__builtin_nontemporal_load` in `src/kernels/cuda/expert_tile.cuh::cp_async8`):** Regressed Qwen4 prefill `-5.2%` (`817` tok: `782.4 → 742.0`), `-5.9%` (`4,721` tok: `1,763.1 → 1,658.3`), and `-4.3%` (`36,721` tok: `2,148.4 → 2,055.7`) because RDNA4 L2/MALL reuses hot expert weight tiles across adjacent token tiles. Reverted cleanly.
- **Muse-Glimmer `stq_prompt_mxfp8.cu` `ld_k`/`ld_ks` anti-aliasing pad (`gfx1201`):** Tested padding temporary MXFP8 scratch row strides (`a_codes`/`w_codes`/`a_scales`/`w_scales`) to break power-of-two L0/L2 cache set aliasing (`Muse-Glimmer` `ctx=262144`, `nvfp4`, `spec=16`, `--vision off`, `391` + 2/2 PASS on all runs). Both variants regressed prefill monotonically (`baseline` `16K 1,710.5` / `128K 1,455.5 t/s`): **`pad256`** (`+256 B` on `K%512==0`, `+16 B` `ks%64==0`) `16K 1,695.2` (`-0.89%`) / `128K 1,446.4` (`-0.63%`); **`pad128`** (`+128 B` on `K%256==0`, unpadded `ks`) `16K 1,685.9` (`-1.44%`) / `128K 1,442.5` (`-0.90%`). `gfx1201` already swizzles LDS (`G12Lds`) and streams 16 B `uint4` loads along K; padding only added wasted bytes, broke `256 B`/`512 B` alignment, and reduced `strip_max`. Reverted cleanly.
- **Caldera `6a4b452`:** RDNA4 decode VGPR-split/gr_stream16/q8_gemv pipelining — known-regression family and conflicts with HEAD `dense_sk.cu`/`fused_gr_body.inc` (Batch 2B tail).
- **Caldera diffusion/TTS/ASR (`f199846`, `4078452`, `32d6ccb`, `30f3ed3`):** early CPU-matmul scaffolding, unwired `/v1/images/generations`.
- **Non-target archs/models:** `gfx1030`, `gfx1151`, `mistral5`, `deepseek41`, `hy4flash`, `nemotron_h`, `gemma4`, `llama_qwen3`, 2-card peer split.
- **Batch 1B skipped (basalt lineage gaps, re-audit only after the underlying series lands):**
  - `2e3f084`, `eaa4a0a` (JSON tool-call grammar): Tempest's `guard.cpp` is the caldera-lineage version without `hold_calls_`/`is_framing`/`forbid_held`/`pv_.framing`/`json_args` guard paths; porting needs basalt's whole held-call grammar series.
  - `10f5bbd` (sampled draft-policy bias fixes): no `slot_window.cpp`/`session_request.cpp`/`session_runtime.hpp` and no `n_draft_neural_`/`lookup_adopt_allowed`/`window_with_tail` infrastructure in Tempest's serve layer.
  - `8891576` (vision retry/dedup): no `media_file.py`/`MediaFile`/`Media`/`Vision.cache` — Tempest's vision pipeline is the older caldera architecture.
  - `253b1cb6` (`small`→`pilot`): `qsa_stream.cuh` does not exist in Tempest.
  - `cf721b6d` (tensor-mode VRAM reserve): Tempest has no tensor-mode/TP=2 architecture (`tensor_budget.hpp`/`tensor_cards.inc` absent).
  - `e4e55962` (<2-min clean build): 705-file repo-wide CMake/header refactor on basalt's layout; disruptive on the diverged tree and the Windows HIP 7.2 build.

## Master Optimization Plan — Batches B–F (2026-12-29)
| Batch | Commit(s) | Status | Result / Reason |
| --- | --- | --- | --- |
| B (`head_screen`) | — | ALREADY SURPASSED | Built-in exact two-stage top-6-bit interval verify heads (`i8p_vhead`, `q80p_vhead`, `q6k_vhead`) already wired in `record_head.cpp` / `sampling.cpp` |
| B (`PRO-KV` `--kv-center`) | — | DEFERRED | Cross-cutting across all QSA decode/prompt/verify kernels; defer until `qsa_prompt_attn_union_bf16` supports `q4_0` + KLD harness |
| C (`qsa_q4_bf16`) | `65895578a` | **PORTED / PUSHED** | `q4_0 --kv-disk` 36K: `2,047.9 → 2,092.1 t/s` pp (`+2.2%`), `134.8` dec (`134/216`), `391` + 2/2 PASS; remaining ~2× gap vs `int8` is inside `prompt_attn_kernel<4>` vs `qsa_prompt_union.cu:2251` |
| D (`AcceptMoE`) | — | DEFERRED | Lossy verify pruning touches protected `6afbcf6` paths; requires offloaded `UD-IQ4_XS` pack + HumanEval/LiveCodeBench suite (absent locally) |
| E (RDNA4 attn + rewind) | `0f2e620ce` | **PORTED / PUSHED** | Ports `15c76d0a8` (DFlash-2 rewind ring), `9c60aefbf` + `365986c45` (RDNA4 LDS-spread V stores + branchless `kv4_decode8`), `431c6b41e` (decode V stores + `exp2f`). Glimmer `ctx=65536`: `185.2` dec coding, `1,455.9` pp / `135.1` dec on 16K, `391` + 2/2 PASS |
| E (`--draft-conf-cut`) | `969053ddb` | **PORTED / PUSHED** | Opt-in `AdaFlash` linear draft tail cutoff (`0.0` default, exit `2` on invalid); tree mode (`conf=2.0`) unaffected (`185.0–185.2` dec) |
| E (`8d0f5a86a`, `a19a65b07`) | — | DEFERRED | Conflicted in `stq_prompt_mxfp8.cu` / `stq_dense_ws.cu`; separate STQ microbenchmark PR |
| F (`k8v5` / `KVQSA`) | — | DEFERRED | `Muse-Glimmer` already ships `nvfp4` (`0.56 B/elem` < `k8v5` `0.91 B/elem`); separate branch with KLD harness if pursued |

## Batches G–J & Follow-Up Delta Sync (2026-12-29)
Baseline: `fb77de616` (`upstream/main` `918086b3e`, `basalt/main` `18fa5d9d3`). Audited remotes: `upstream/main` `1a12bded6`, `basalt/main` `f3f0a0d9d`.

| Batch | Commit(s) | Status | Result / Reason |
| --- | --- | --- | --- |
| G (ports + `#5204`) | `4252d6e52` | **PORTED / PUSHED** | Clean cherry-picks `189eb02f7`, `56db62367`, `9b80228bd`, `730821a34`, `504ecbf25` + adapted `c73c7bd7a` (`#5204`: `u_gu`→`mlp_`, `dact_`→`qp_at`). `iq_multi_parity.exe`: `0 failures`. Glimmer `ctx=65536`: `510.3 / 185.9` coding (`228/585`), `1,457.6 / 135.4` 16K (`206/730`), `391` + 2/2 PASS. Glimmer `ctx=131072`: requirement `2,282 → 2,252 MiB` (`-30 MiB`; still refused — only `2,104 MiB` free under desktop VRAM). Skipped conflicted `basalt/main` commits: `08a31a032`, `b5d84a548`, `ccda73a01`, `9d37de7a9` |
| G (`4761e13f3`) | `1b70ea33f` | **PORTED / PUSHED** | CPU `0.6` prefill share on HIP (`q4_0 --kv-disk`, Ryzen 5 7500F): `817` tok `697.6 → 782.4` pp (`+12.2%`), `4,721` tok `1,746.7 → 1,763.1` pp (`+0.9%`) / `170.2 → 176.5` dec (`+3.7%`), `36,721` tok `2,147.4 → 2,148.4` pp (`+0.05%`), `391` + 2/2 PASS |
| H (`q4_0` union) | — | **REVERTED / BLOCKLISTED** | Scalar `decode8_q4` ungated union + `split_d_kernel` `kSharedKV`: `36K` pp `2,148.4 → 2,083.3` (`-3.0%`), `240K` pp `2,488.9 → 2,376.7` (`-4.5%`), `36K spec=0` `ORION`→`EUREKA`, `240K` collapsed to `'!!!!'` |
| I-1 (`8d0f5a86a`) | `1659bf1a9` | **PORTED / PUSHED** | RDNA4 `128×128×64` 18 KiB bank-swizzled STQ prompt GEMM (`stq_prompt_mxfp8.cu`, gated `M > 64`): Glimmer 16K pp `1,457.6 → 1,681.4 t/s` (`+15.4%`), `391` + 2/2 PASS |
| I-2 (`a19a65b07`) | `0f39aff9b` | **PORTED / PUSHED** | Branchless `RawWord` prefetch + merged `sm.apack` preserving `AHEAD` loop: Glimmer coding `499.9 / 185.0` (`228/585`), 16K `1,686.1 / 134.7` (`206/729`, `+15.7%` pp vs G), `391` + 2/2 PASS |
| I-3 (`--draft-conf-cut`) | `2d3ab19e9` | **PORTED / PUSHED** | Wired opt-in cutoff into `DraftTree::edge_p[32]` (`drafter.cpp`, default `0.0`): `0.0` `184.2/134.9`, `0.15` `177.0/124.9` (`-3.9%/-7.4%`), `0.25` `176.6/128.8` (`-4.1%/-4.5%`), `0.40` `171.0/117.1` (`-7.2%/-13.2%`). Keep `0.0` default |
| J (`StrideKV` sweep) | (verify only) | **VERIFIED** | `q4_0 --kv-disk --kv-resident 20480` @ `256K` (`spec=8`): `36K` (`1,170.05 MiB`) `s=1` `2,079.9 / 136.0` (2/2), `s=2` `2,091.1 / 140.8` (`ORION`→`EUREKA`), `s=4` `2,066.4 / 147.7` (2/2). Filled `240,177` tok (`1,269.39 MiB`): `s=1` `2,457.3 / 102.2` (`60.3%`, 2/2), `s=2` `2,456.1 / 123.1` (`+20.5%`, `64.2%`, 2/2), `s=4` `2,387.6 / 121.6` (`+19.0%`, `60.0%`, 2/2) |
| Delta Sync (Tier 1) | `b72bd3a24` | **PORTED / PUSHED** | Clean cherry-picks `40214788d` (`src/models/mistral5/session_internal.hpp`) and `48820aea0` (`docs/changelog/0.3.3.md`) only (`+4/-1`). *Note: `b72bd3a24`'s commit message erroneously mentions `334d275f0`/`de798d814`, which failed `git apply --3way` (`exit=1`) and are **not** present in the commit.* Skipped conflicted Tier 1/2A: `5f76331ab`, `c5f370314`, `5af0a2f77`, `3213d0a60`, `1d2ec6b4b`, `334d275f0`, `de798d814`, `18c4c5c94` |
| Delta Sync (Tier 2B) | `305cce563` | **REVERTED / BLOCKLISTED** | Upstream CUDA `ptx_async.cuh`/`expert_tile.cuh` conflicted; `gfx1201` `__builtin_nontemporal_load` translation in `expert_tile.cuh::cp_async8` regressed prefill `-5.2%` (`817`), `-5.9%` (`4,721`), `-4.3%` (`36,721`). Reverted and rebuilt `bin/tempest.exe` cleanly |

## Context & Parallelism Plan — Batches K–N (2026-12-29)
| Batch | Status | Scope / Verification |
| --- | --- | --- |
| K (CoW Shared-Prefix VMM) | **LIVE WIRED / VERIFIED** | Verified Windows HIP `gfx1201` multi-mapping (`hipMemCreate` + 2× `hipMemMap` + `hipMemUnmap`: **`second alias map = 0.0 MiB`**). Core APIs + `kv_cow_test.exe` PASS (`16 MiB` 1×, split `18 MiB`, cleanup `0/0`). **Live wired in `Muse-Glimmer`** (`sessions > 1`, fail-closed to private on error/`has_images_`, `BASALT_KV_COW=0` opt-out; `sessions == 1` untouched; `Qwen4-35B-A3B` uses a separate non-`PooledKv` QSA allocator). Live `ctx=65536` `4 × 32,200` tok (`nvfp4`, `--spec 0`): `KV pool` headroom **`3.56 → 4.47 GiB` (`+931 MiB`)**, **`52` shared `2 MiB` extents (`312.0 MiB` dedup freed, `3.0×` prefix reduction)**, steady `pool_taken=504.0 MiB` (peak `556.0 MiB`), wall `91.35–91.51s` vs `91.33–91.45s` (`0.0%` overhead), **`4/4` bit-exact `--spec 0` parity** (`440/475/557/343`), **`8/8` markers PASS**, trim decrements cleanly (`504 → 404 → 304 → 204 MiB` with slot 0 warm). |
| L (`ConversationStore` Prefetch) | **LIVE WIRED / VERIFIED** | Added `in_files` support to `ConversationStore::prefetch(Match, bool)` / `take_prefetched()` (fail-closed revision/hash checks), wired `take_prefetched()` into `src/program/serve/request_restore.cpp`, and added `PREFETCH [in_files=1] <id,...>` in `src/program/serve/commands.cpp` (usable during active `batch_on()` decode). Live `6 × 24,064`-tok interleaved NVMe cycle (`--max-running 2`, `--conversation-cache-mib 0`): **`6/6` prefetch hits**, foreground `disk_read` **`43.1 → 20.0 ms` (`-53.6%`; `0.0 ms` on every prefetched swap)**, `mean_swap_admit` **`308.8 → 279.2 ms` (`-29.6 ms`, `-9.6%`)**, active Slot 0 decode **`2,066.8 → 2,045.1 ms` (`+1.0%`, 0 regression)**, `0` errors. Note: `conversation_store_test` is not enabled in the Windows HIP CMake preset. |
| M (`--kv-disk` Sequential Extents + `512K`) | **PORTED / VERIFIED** | Updated `KvDiskBacking::handle_read_batch` to sort/dedup and coalesce contiguous 4 KiB misses into sequential `DirectFile` extent reads (up to `64` pages / `256 KiB`) across `Int8`, `K8v5`, `Q4_0`; added `KvDiskCounters::disk_iops`. `kv_disk_formats_test.exe` PASS (`Int8`/`K8v5`/`Q4_0`). Live `Qwen4-35B-A3B` `q4_0 --kv-disk --kv-resident 20480` (`spec=8`): `240,177` tok `s=1` **`2,472.1 pp / 104.2 tg`** (`+2.0%` vs `102.2`, `62.3%`, `1,269.39 MiB`, 2/2), `s=2` `2,393.9 pp / 122.3 tg` (`61.7%`, 2/2); **`480,177` tok (`512K`)** `s=1` **`2,343.4 pp / 95.3 tg`** (`62.1%`, **`2,538.58 MiB`**, 2/2), `s=2` `2,337.8 pp / 98.7 tg` (`66.0%`, 2/2). *Deferred:* `--kv-head-budget` (avoids touching protected `qsa` attention kernels). |
| N (`xKV` / `--chunk-cache`) | **DEFERRED** | Kept out of main hot paths pending dedicated KLD/recall harness & multi-file CacheBlend prototype branch. |
| Regression Gate | **PASS** | `kv_cow_test.exe` PASS · `kv_disk_formats_test.exe` PASS · `iq_multi_parity.exe`: `0 failures` (bitwise equal). **`Muse-Glimmer` `ctx=262144` filled `233,600` tok** (`nvfp4`, `spec=16`, `--vision off`, `BASALT_DXGI_BUDGET=0`, `2,654 MiB` VRAM free, `19.51 → 18.83 GiB` RAM free): **`1,120.0 t/s` pp / `93.2 t/s` tg** (`212/720`, `29.4%` acc), `391` (`196.6 t/s`) + **`2/2` exact markers PASS**. |

## Final Engineering & Docs Milestone — Batches O–Q (2026-12-29)
| Batch | Status | Scope / Verification |
| --- | --- | --- |
| O (Pipelined `uint4` `q4_0` `qsa_prompt_attn_union_bf16`) | **PORTED / VERIFIED** | Dedicated RDNA4 (`gfx1200`/`gfx1201`) `union_attn_gfx12_q4_kernel` (`UnionSmemGfx12Q4` 21,152 B) + wide-union `split_d_q4_kernel` (`SplitSmemQ4` 41,984 B) in `src/models/qwen4exp/kernels/qsa_prompt_union.cu`: coalesced 16 B `uint4` raw `block_q4_0` staging, branchless FP16 magic `0x6400`/`0x6408` decode (`inf`/`nan` scale clamp to `0`), fused 4-pass in-warp `fwht256_regs` + BF16 sigmoid gate + `RowQ`. Compatible with `--kv-disk` 2-blocks-per-4K split-scale staging. **`qsa_union_q4_parity_test.exe`: 5/5 PASS** (`rel_l2 = 1.180e-04 .. 2.991e-04` vs `float64` CPU ref), `kv_disk_formats_test.exe` PASS, `iq_multi_parity.exe` `0 failures`. Live `Swift-Qwen4-35B-A3B-NVFP4.basalt` `q4_0 --kv-disk --kv-resident 20480`: `36,721` tok `spec=0` **`4,433.4 pp / 102.7 tg`** (`1,170.05 MiB`, `391`, 2/2), `36,721` tok `spec=8` **`4,719.6 pp / 122.0 tg`** (`124/213`, `58.2%`, `1,170.05 MiB`, `391`, 2/2 — **beats `int8`'s `4,651.7 t/s`**), filled `240,177` tok @ `256K` **`6,130.7 pp / 103.5 tg`** (**`2.48×`** vs `2,472.1`, `133/210`, `63.3%`, `1,269.39 MiB`, `wall=41.74s`, `391`, 2/2), filled `480,177` tok @ `512K` **`5,322.8 pp / 92.9 tg`** (**`2.27×`** vs `2,343.4`, `131/220`, `59.5%`, `2,538.58 MiB`, `wall=93.05s`, `391`, 2/2). |
| P (Dynamic VRAM/WDDM/Auto `--kv-disk` + `Muse-Glimmer` `512K`) | **PORTED / VERIFIED** | Added `os_wddm_headroom_mib` (`768` MiB Win / `256` MiB Linux), `auto_museglimmer_reserve_mib` (`1024` MiB `>= 20 GiB` or `< 128K`; `512/384` `16 GiB` `256K/512K`; `384/256` `<= 12 GiB`; explicit `--vram-reserve-mib` always overrides), and `compute_auto_kv_plan` (`--kv-disk auto` / `--kv-resident auto` in `qwen4exp`). Lifted `prompt.cpp` global FP16 staging cap `262144 → 1048576` gated by live WDDM headroom. Enabled lazy `2 MiB` global KV VMM (`cow_supported()`) on single-slot `Muse-Glimmer` (`BASALT_KV_LAZY_VMM=0` opt-out), eliminating eager `1,872 MiB` flat `hipMalloc` on Windows HIP. **`vram_auto_plan_test.exe`: ALL PASS** (`8/12/16/24 GiB`), `iq_multi_parity.exe` `0 failures`. Live `Muse-Glimmer` `ctx=524288` (`nvfp4`, `spec=16`, `DXGI=0`, **no `--vram-reserve-mib` override**): `KV pool` **`0.92 → 3.12 GiB`** (`2,128 → 308 MiB`/slot min, `263K → 895K` pos), VRAM free **`1,718 → 3,590 MiB` (`+1,872 MiB`)**, `pp=1,919` **`281.4 → 1,492.1 t/s` (`5.30×`)** / **`510.3 t/s`** JSON (`90.5%`), **`pp=13,092` `345.3 → 1,688.0 t/s` (`4.89×`, zero WDDM cliff)** / **`150.6 t/s`** tg (`32.6%`), `391` + `2/2` exact markers PASS. |
| Q (`README.md` restructure) | **UPDATED / PUSHED** | Positioned Tempest as consumer single-GPU Windows & RDNA 3/4 tune with concise Caldera/Basalt relationship block, both showcase PNGs (`tempest-showcase.png`, `tempest-glimmer-showcase.png`), verified 4-part benchmark showcase (Peak Speed, Daily-Driver Filled Context, Multi-Agent Concurrency, Dynamic VRAM Scaling), real `launcher/` & `desktop/` feature summary, quickstart/daily-driver CLI, and single `## Credits` block. |

## Roadmap — `v0.2.0` Desktop UX
- **Zero-prerequisite fresh Windows 11 onboarding:** Ship a per-user NSIS `.exe` installer (primary, with a real Windows Add/Remove Programs uninstaller that cleans `./runtime/` and asks whether to keep or delete `.basalt` models) alongside an optional portable `.zip`. First-run onboarding auto-detects GPU, RAM, and Adrenalin driver version; lets the user pick a model storage drive; bootstraps the matching RDNA 3/4 Tempest runtime, isolated user-space ROCm dependencies, and optional isolated portable Node/Paseo (auto-wired to Tempest's local endpoint) from upstream sources; and offers a curated `.basalt` catalog with 1-click resumable Hugging Face download and **Launch Paseo**.
