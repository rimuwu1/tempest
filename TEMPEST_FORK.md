# TEMPEST_FORK.md

Tempest (`rimuwu1/tempest`, branch `tempest/main`) fork policy, protected hot-path registry, ported-commit ledger, and do-not-port blocklist.

## Policy
- **Keep the chassis, gate the hot paths:** Do not strip non-RDNA3/4 archs or unused model directories — keep the upstream tree intact for clean future cherry-picks and rely on CMake flags for fast builds.
- **No wholesale merges:** Never `git merge origin/main` or `basalt/main`. Surgical commit-scoped ports only.
- **Per-batch gates:** Record baseline before each batch; preserve all RX 7600 spinlock/doorbell fixes and `BASALT_BACKEND_HIP` / Wave32 guards; build clean, pass unit/parity tests, and revert + blocklist any individual commit that regresses `gfx1201` by `> 0.5%`.

## Last Audited Hashes
- **Date:** 2026-12-27
- **`origin/main` (`yassinsolim/caldera`):** *(updating after fetch)*
- **`basalt/main` (`jesdga95/basalt`):** *(updating after fetch)*
- **`tempest/main`:** `eb733d3aa`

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

## Do-Not-Port Blocklist
- **Caldera `5a39e09`, `4966052`:** `-6.5%` Spec=32 regression.
- **Caldera diffusion/TTS/ASR (`f199846`, `4078452`, `32d6ccb`, `30f3ed3`):** early CPU-matmul scaffolding, unwired `/v1/images/generations`.
- **Non-target archs/models:** `gfx1030`, `gfx1151`, `mistral5`, `deepseek41`, `hy4flash`, `nemotron_h`, `gemma4`, `llama_qwen3`, 2-card peer split.
