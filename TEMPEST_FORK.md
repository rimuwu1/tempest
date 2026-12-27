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

## Do-Not-Port Blocklist
- **Caldera `5a39e09`, `4966052`:** `-6.5%` Spec=32 regression.
- **Caldera diffusion/TTS/ASR (`f199846`, `4078452`, `32d6ccb`, `30f3ed3`):** early CPU-matmul scaffolding, unwired `/v1/images/generations`.
- **Non-target archs/models:** `gfx1030`, `gfx1151`, `mistral5`, `deepseek41`, `hy4flash`, `nemotron_h`, `gemma4`, `llama_qwen3`, 2-card peer split.
- **Batch 1B skipped (basalt lineage gaps, re-audit only after the underlying series lands):**
  - `2e3f084`, `eaa4a0a` (JSON tool-call grammar): Tempest's `guard.cpp` is the caldera-lineage version without `hold_calls_`/`is_framing`/`forbid_held`/`pv_.framing`/`json_args` guard paths; porting needs basalt's whole held-call grammar series.
  - `10f5bbd` (sampled draft-policy bias fixes): no `slot_window.cpp`/`session_request.cpp`/`session_runtime.hpp` and no `n_draft_neural_`/`lookup_adopt_allowed`/`window_with_tail` infrastructure in Tempest's serve layer.
  - `8891576` (vision retry/dedup): no `media_file.py`/`MediaFile`/`Media`/`Vision.cache` — Tempest's vision pipeline is the older caldera architecture.
  - `253b1cb6` (`small`→`pilot`): `qsa_stream.cuh` does not exist in Tempest.
  - `cf721b6d` (tensor-mode VRAM reserve): Tempest has no tensor-mode/TP=2 architecture (`tensor_budget.hpp`/`tensor_cards.inc` absent).
  - `e4e55962` (<2-min clean build): 705-file repo-wide CMake/header refactor on basalt's layout; disruptive on the diverged tree and the Windows HIP 7.2 build.
