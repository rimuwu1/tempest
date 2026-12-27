# TEMPEST_FORK.md

Tempest (`rimuwu1/tempest`, branch `tempest/main`) fork policy, protected hot-path registry, ported-commit ledger, and do-not-port blocklist.

## Policy
- **Keep the chassis, gate the hot paths:** Do not strip non-RDNA3/4 archs or unused model directories — keep the upstream tree intact for clean future cherry-picks and rely on CMake flags for fast builds.
- **No wholesale merges:** Never `git merge origin/main` or `basalt/main`. Surgical commit-scoped ports only.
- **Per-batch gates:** Record baseline before each batch; preserve all RX 7600 spinlock/doorbell fixes and `BASALT_BACKEND_HIP` / Wave32 guards; build clean, pass unit/parity tests, and revert + blocklist any individual commit that regresses `gfx1201` by `> 0.5%`.

## Last Audited Hashes
- **Date:** 2026-12-28
- **`upstream/main` (`yassinsolim/caldera`):** `bde86b041fc8f2fafcd383c5c481438c35274101`
- **`basalt/main` (`jesdga95/basalt`):** `413be71dd3a0b839f510836e5caa1222aa3782d6`
- **`basalt/museglimmer-decode`:** `1fdd40b7ca6d1da0649002f146d527ed7f81284f`
- **`tempest/main`:** `014b6c4c4` + Batch 1B (working tree, uncommitted)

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

## Do-Not-Port Blocklist
- **Caldera `5a39e09`, `4966052`:** `-6.5%` Spec=32 regression.
- **Caldera `d86a5ef`:** Wave32 INT8 WMMA MMQ prefill — `-32.3%` prefill regression on `gfx1201` (Batch 2A). Applies clean but blocklisted; no safe sub-hunk.
- **Caldera `6651e24`:** Wave32 INT8 WMMA Q8_0 dense_sk/dense_tc decode — `code -5.8%` / `json30 -3.0%` regression on `gfx1201` (Batch 2A). Applies clean but blocklisted.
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
