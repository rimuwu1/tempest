#!/usr/bin/env python3
"""Single-GPU Recursive Self-Improvement (RSI) harness for HIP kernels on RDNA4.

CPU-only orchestrator (0 VRAM overhead) implementing the safe cycle:
  1. Propose  : ensure tempest.exe is serving on localhost, send target .cu +
                AMDGPU ISA report + recent results TSV to /v1/chat/completions,
                parse & strictly validate a single-file candidate edit.
  2. CPU Gate : (while server stays warm) apply edit, compile standalone
                bench_gdn_hip.exe, run kernel_isa_report.py --arch gfx1201,
                reject & revert on compile error or ANY new scratch spill.
  3. GPU Gate : cleanly stop tempest.exe, poll free VRAM, run interleaved
                best vs cand (B, C, C, B, ...) with hard WDDM TDR subprocess
                timeout (--timeout-sec, default 25s).
  4. Decide   : KEEP & git commit ONLY if oracle PASS on all shapes AND
                geometric-mean speedup > --min-speedup-pct (1.5%) AND no shape
                regresses > --max-regress-pct (0.5%). Otherwise revert.
  5. Log      : append structured row to --results TSV. Reload server on next
                iteration; always shut down cleanly on exit/KeyboardInterrupt.

Usage:
    python tools/rsi_loop.py --max-iters 3
"""
from __future__ import annotations

import argparse
import datetime as dt
import difflib
import json
import math
import os
import pathlib
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = pathlib.Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import kernel_isa_report as kir  # noqa: E402

# Protected hot paths from TEMPEST_FORK.md / scripts/ci_guards.py (never editable by RSI).
PROTECTED_PATHS = {
    "src/models/qwen4exp/kernels/hc_fp8_mix.cu",
    "src/models/qwen4exp/kernels/shared_expert.cu",
    "src/models/qwen4exp/kernels/dec_moe_vram.cu",
    "src/models/qwen4exp/kernels/dec_moe.cuh",
    "src/models/qwen4exp/kernels/dec_moe_kernels.cuh",
    "src/kernels/cuda/elementwise.cu",
    "src/models/qwen4exp/decode/verify/execution.cpp",
    "src/models/qwen4exp/decode/verify/diagnostics.cpp",
    "src/models/qwen4exp/decode/mtp/load.cpp",
    "src/models/qwen4exp/decode/mtp/draft.cpp",
    "src/models/qwen4exp/kernels/native_router.cu",
    "src/models/museglimmer/kernels/attn.cu",
}

FORBIDDEN_CODE_PATTERNS = [
    r"__builtin_nontemporal_load",
    r"\bdecode8_q4\b",
    r"\bld_k\b",
    r"\bld_ks\b",
]

TSV_HEADER = [
    "timestamp",
    "iter",
    "status",
    "baseline_us",
    "cand_us",
    "speedup_pct",
    "gbps",
    "vgprs",
    "spills",
    "summary",
]

# Swift-Qwen4 has no "medium" template (server returns HTTP 400); reject it via argparse choices.
VALID_REASONING_EFFORTS = ("high", "low", "xhigh", "none")
MAX_CONSECUTIVE_PARSE_FAILS = 5
DEFAULT_PLATEAU_LIMIT = 8


@dataclass(frozen=True)
class CampaignTarget:
    name: str
    target_rel: str
    bench_src: str
    shapes: str
    context: str
    required_tokens: tuple[str, ...]
    rules_note: str
    ideas_note: str
    commit_scope: str


CAMPAIGN_TARGETS: dict[str, CampaignTarget] = {
    "gdn_dec_hip": CampaignTarget(
        name="gdn_dec_hip",
        target_rel="src/models/qwen4exp/kernels/gdn_dec_hip.cu",
        bench_src="tools/bench_gdn_hip.cpp",
        shapes="1,4,8",
        context=(
            "- Benchmark shapes: Qwen4-35B-A3B `kA3b`: `n_embd=2048` (`NJ=8`), `h_k=16`, `h_v=32`, "
            "`C=8192`, `state_dim=128`, `d_conv=4`, `eps=1e-6f`, `gate_act=GdnGate::Sigmoid`.\n"
            "- Evaluated at `T=1` (`single_in_place=true`), `T=4` (`single_in_place=false`), "
            "`T=8` (`single_in_place=false`), across 30 GDN layers (~63 MiB state pool).\n"
            "- Oracle contract: strict CPU FP32 oracle PASS on all shapes (including `g_gdn_key_done` "
            "reset check across two `T=1` calls)."
        ),
        required_tokens=(
            "namespace basalt::kernels",
            "dec_gdn_rec_hip_supported",
            "dec_gdn_rec_hip",
            "g_gdn_key_done",
            "basalt/models/qwen4exp/kernels/gdn_dec_hip.hpp",
        ),
        rules_note=(
            "Keep EXACT function signatures (`dec_gdn_rec_hip_supported`, `dec_gdn_rec_hip`), "
            "namespace `basalt::kernels`, exact `#include` headers, and do NOT break "
            "`single_in_place` semantics or the `g_gdn_key_done` atomic counter reset when `vr = h_v / h_k > 1`."
        ),
        ideas_note=(
            "lowering VGPRs below a 24-VGPR occupancy step (146 -> 120 or 144), eliminating redundant "
            "`__syncthreads()`, caching `sm.kn[t]` / `sm.qn[t]` in registers across loops, avoiding unnecessary "
            "`red_kv`/`red_o` LDS traffic using Wave32 `__shfl_xor_sync` or vectorized `float4` state load/store, "
            "hoisting loop-invariant math, reducing divergence in conv1d/L2 norm, or tuning `__launch_bounds__` / unroll pragmas."
        ),
        commit_scope="qwen4exp",
    ),
    "stq_dense_ws": CampaignTarget(
        name="stq_dense_ws",
        target_rel="src/models/museglimmer/kernels/stq_dense_ws.cu",
        bench_src="tools/bench_stq_ws_hip.cpp",
        shapes="16,32,64",
        context=(
            "- Benchmark shapes: Muse-Glimmer-1.5-30B weight-stationary dense STQ-Trellis (PAIR1) decode "
            "(`stq_detail::launch_dense_ws`): `8704x6656 n=56` (`attn_qgkv`) and `6656x4096 n=48` (`attn_o`).\n"
            "- Evaluated at `T=16` (`ws16`) and `T=32, 64` (`ws32`, `grid.y=1` and `grid.y=2`) using gfx1201 WMMA.\n"
            "- Oracle contract: strict CPU FP64/FP32 STQ-Trellis reference PASS on all geometries and `T`."
        ),
        required_tokens=(
            "namespace basalt::models::museglimmer::stq_detail",
            "launch_dense_ws",
            "stq_dense_internal.cuh",
        ),
        rules_note=(
            "Keep EXACT function signature (`launch_dense_ws(const DenseRowsArgs& a, cudaStream_t st)`), "
            "namespace `basalt::models::museglimmer::stq_detail`, exact `#include` headers, and preserve "
            "32-bit row identity across `T=16..64` and `StaticWsPolicy` / `DynWsPolicy` dispatch."
        ),
        ideas_note=(
            "reducing VGPR pressure across 24-VGPR occupancy steps in `ws4_stage`, eliminating `apack` LDS round-trips "
            "or bank conflicts, tuning `AHEAD` / `__ldg` / `RawWord` prefetch scheduling, optimizing `fold_wmma_gfx12` "
            "or `sm.part` output reduction, or tuning `__launch_bounds__` / unroll pragmas."
        ),
        commit_scope="museglimmer",
    ),
    "hc_fp8_mix": CampaignTarget(
        name="hc_fp8_mix",
        target_rel="src/models/qwen4exp/kernels/hc_fp8_mix.cu",
        bench_src="tools/bench_hc_hip.cpp",
        shapes="1,4,8,16",
        context=(
            "- Benchmark shapes: Qwen4-35B-A3B hyper-connection FP8 gated-residual mix read (`hc_fp8_mix_read`): "
            "`n_embd=2048`, `hc=4`, `hc_lr=256`, `eps=1e-6f`.\n"
            "- Evaluated at `T=1, 4, 8, 16` across `hip_hc_combine_norm_kernel`, "
            "`hip_hc_down_inject_wmma_gfx12_kernel`, and `hip_hc_up_mix_wmma_gfx12_kernel`.\n"
            "- Oracle contract: strict CPU FP64/FP32 oracle PASS on `R_out`, `inject_out`, and `mixed`."
        ),
        required_tokens=(
            "namespace basalt::kernels",
            "hc_fp8_mix_register",
            "hc_fp8_mix_has",
            "hc_fp8_mix_read",
            "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp",
        ),
        rules_note=(
            "Keep EXACT public signatures (`hc_fp8_mix_register`, `hc_fp8_mix_has`, `hc_fp8_mix_read`), "
            "namespace `basalt::kernels`, exact `#include` headers, and preserve `#if !defined(_WIN32)` Windows HIP guards."
        ),
        ideas_note=(
            "reducing VGPRs/spills in the gfx12 WMMA down/up kernels, tuning `kHipDownKSplit` or loop unrolling, "
            "reducing LDS barrier/bank-conflict overhead, or vectorizing `s_lo_f16` / output stores."
        ),
        commit_scope="qwen4exp",
    ),
    "moe_fp4": CampaignTarget(
        name="moe_fp4",
        target_rel="src/prefill/moe_fp4.cu",
        bench_src="tools/bench_moe_fp4_hip.cpp",
        shapes="16,64,128",
        context=(
            "- Benchmark shapes: Qwen4-35B-A3B `kA3b` NVFP4 MoE GEMM (`basalt::prefill::fp4::run` -> "
            "`moe_fp4_run_wmma_128_gfx12_kernel`): `n_embd=2048`, `ff=512`, `n_experts=8`, "
            "gate/up (`Swiglu=true`, `1024x2048`) + down (`Swiglu=false`, `2048x512`).\n"
            "- Evaluated at `T=16, 64, 128` rows/expert (`blk_off != nullptr`, `Two=false`).\n"
            "- Oracle contract: strict CPU FP64/FP32 NVFP4 oracle PASS on gate/up and down outputs."
        ),
        required_tokens=(
            "namespace basalt::prefill::fp4",
            "basalt/prefill/moe_fp4.hpp",
            "plan_blocks",
            "quantize_tokens",
            "void run(",
        ),
        rules_note=(
            "Keep EXACT public API (`run`, `plan_blocks`, `quantize_tokens`, `quantize`, `Product`), "
            "namespace `basalt::prefill::fp4`, and exact `#include` headers."
        ),
        ideas_note=(
            "lowering VGPRs or improving occupancy in `moe_fp4_run_wmma_128_gfx12_kernel`, optimizing "
            "`dequant_e2m1_16` / `ue4m3_to_f16` / XOR-swizzled LDS stores (`sa`/`sw`), tuning `lds_sync` / prefetch "
            "overlap, or vectorizing SwiGLU epilogue stores."
        ),
        commit_scope="prefill",
    ),
}

PRESETS: dict[str, dict[str, Any]] = {
    "qwen": {
        "model": "qwen4-35b-a3b",
        "config": REPO_ROOT.parent / "scratch-bench" / "bb-swift-nvfp4.json",
        "profile": REPO_ROOT / "data" / "profiles" / "qwen4exp-40x256.prof",
        "kv": "nvfp4",
        "resident_budget_gib": 12,
        "spec": 8,
        "vision": "dynamic",
        "media_cache": True,
        "reasoning_effort": "high",
        "no_medium": True,
    },
    "muse": {
        "model": "muse-glimmer-1.5-30b",
        "model_path": REPO_ROOT.parent / "caldera-models" / "Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt",
        "config": None,
        "profile": None,
        "kv": "nvfp4",
        "resident_budget_gib": None,
        "spec": 16,
        "vision": None,
        "media_cache": False,
        "reasoning_effort": "high",
        "no_medium": False,
    },
}

SYSTEM_PROMPT = (
    "You are an expert AMD RDNA4 (gfx1201, Wave32) HIP kernel optimization engineer. "
    "You optimize a single self-contained HIP `.cu` file while preserving exact numerical "
    "semantics, API signatures, and thread-safety invariants. "
    "Do NOT rewrite the entire file. Always respond with:\n"
    "1. One line: `SUMMARY: <concise description of the single optimization>`\n"
    "2. Either one or more compact SEARCH/REPLACE blocks:\n"
    "<<<SEARCH\n<exact existing lines>\n===\n<replacement lines>\n>>>REPLACE\n"
    "OR one standard unified diff fenced block (` ```diff ` ... ` ``` `) targeting only that file."
)


def log(msg: str) -> None:
    ts = dt.datetime.now().strftime("%H:%M:%S")
    print(f"[rsi {ts}] {msg}", flush=True)


def rel_posix(p: pathlib.Path) -> str:
    return p.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def find_default_exe() -> pathlib.Path:
    for rel in ("bin/tempest.exe", "build-rdna4/tempest.exe", "build/tempest.exe"):
        cand = REPO_ROOT / rel
        if cand.is_file():
            return cand
    return REPO_ROOT / "bin" / "tempest.exe"


def find_default_model() -> pathlib.Path:
    env = os.environ.get("TEMPEST_RSI_MODEL")
    if env:
        return pathlib.Path(env)
    return REPO_ROOT.parent / "caldera-models" / "Swift-Qwen4-35B-A3B-NVFP4.basalt"


def find_default_config() -> pathlib.Path:
    env = os.environ.get("TEMPEST_RSI_CONFIG")
    if env:
        return pathlib.Path(env)
    return REPO_ROOT.parent / "scratch-bench" / "bb-swift-nvfp4.json"


def build_rocm_env(rocm: pathlib.Path | None) -> dict[str, str]:
    env = kir.ensure_msvc_env()
    extra_bins: list[str] = []
    py_scripts = pathlib.Path(sys.executable).resolve().parent
    if py_scripts.is_dir():
        extra_bins.append(str(py_scripts))
    if rocm is not None:
        sp = rocm.parent
        for sub in (
            sp / "_rocm_sdk_core" / "bin",
            sp / "_rocm_sdk_libraries" / "bin",
            sp / "_rocm_sdk_libraries_custom" / "bin",
            rocm / "bin",
        ):
            if sub.is_dir():
                extra_bins.append(str(sub))
    if extra_bins:
        # Collapse any case-variant PATH/Path keys (vcvars64.bat emits 'Path' in Win32_Process.Create),
        # otherwise CreateProcessW can pick the stale 'Path' without ROCm DLL dirs (0xC0000135).
        existing_path = ""
        for k in list(env.keys()):
            if k.lower() == "path":
                if not existing_path:
                    existing_path = env[k]
                del env[k]
        env["PATH"] = os.pathsep.join(extra_bins) + (os.pathsep + existing_path if existing_path else "")
    return env


def compile_bench(
    compiler: str,
    rocm: pathlib.Path | None,
    arch: str,
    bench_src: pathlib.Path,
    target_cu: pathlib.Path,
    out_exe: pathlib.Path,
    env: dict[str, str],
    timeout_sec: int = 120,
) -> tuple[bool, str, float]:
    cmd = [
        compiler,
        "-x", "hip",
        "-O3",
        "-DNDEBUG",
        "-std=c++20",
        f"--offload-arch={arch}",
        "-DBASALT_BACKEND_HIP=1",
        "-D__HIP_PLATFORM_AMD__=1",
        "-D__HIP_ROCclr__=1",
        f"-I{REPO_ROOT / 'include'}",
        f"-I{REPO_ROOT / 'include' / 'basalt' / 'gpu' / 'hip_shim'}",
        f"-I{REPO_ROOT / 'src'}",
    ]
    if rocm is not None:
        cmd.extend([
            f"--rocm-path={rocm}",
            f"--rocm-device-lib-path={rocm / 'lib' / 'llvm' / 'amdgcn' / 'bitcode'}",
            "-isystem", str(rocm / "include"),
        ])
    if os.name == "nt":
        for inc in env.get("INCLUDE", "").split(";"):
            inc = inc.strip()
            if inc and pathlib.Path(inc).is_dir():
                cmd.extend(["-isystem", inc])
    cmd.extend([str(bench_src), str(target_cu), "-o", str(out_exe)])
    t0 = time.perf_counter()
    try:
        r = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        return False, f"compile timed out after {timeout_sec}s", time.perf_counter() - t0
    elapsed = time.perf_counter() - t0
    if r.returncode != 0 or not out_exe.is_file():
        tail = (r.stderr or r.stdout or "")[-2000:]
        return False, f"compile failed (rc={r.returncode}):\n{tail}", elapsed
    return True, "", elapsed


def isa_metrics(
    compiler: str,
    rocm: pathlib.Path | None,
    arch: str,
    target_cu: pathlib.Path,
    env: dict[str, str],
) -> tuple[bool, int, int, int, str]:
    """Return (ok, max_vgpr, max_spill, total_spill, table_text_or_err)."""
    rows, err = kir.compile_and_parse(compiler, rocm, arch, target_cu, None, env)
    if err or not rows:
        return False, 0, 0, 0, err or "no kernels found in ISA report"
    max_vgpr = max(r.vgprs for r in rows)
    max_spill = max(r.scratch_bytes for r in rows)
    total_spill = sum(r.scratch_bytes for r in rows)
    lines = [f"{'Kernel':<48} {'VGPR':>5} {'SGPR':>5} {'LDS':>7} {'Spill':>7} {'W/SIMD':>6}"]
    for r in sorted(rows, key=lambda x: (-x.scratch_bytes, -x.vgprs, x.name)):
        lines.append(
            f"{kir.short_name(r.name, 48):<48} {r.vgprs:>5} {r.sgprs:>5} "
            f"{r.lds_bytes:>7} {r.scratch_bytes:>7} {r.waves_per_simd:>6}"
        )
    return True, max_vgpr, max_spill, total_spill, "\n".join(lines)


def port_is_open(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def parse_endpoint_host_port(endpoint: str) -> tuple[str, int]:
    m = re.match(r"^(https?)://([^/:]+):(\d+)", endpoint)
    if not m:
        raise ValueError(f"Cannot parse host:port from endpoint: {endpoint}")
    return m.group(2), int(m.group(3))


def parse_endpoint_base_url(endpoint: str) -> str:
    m = re.match(r"^(https?://[^/:]+:\d+)", endpoint)
    if not m:
        raise ValueError(f"Cannot parse base URL from endpoint: {endpoint}")
    return m.group(1)


def http_get_status_json(url: str, timeout: float = 5.0) -> tuple[int, Any]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            try:
                return int(resp.status), json.loads(raw)
            except json.JSONDecodeError:
                return int(resp.status), None
    except urllib.error.HTTPError as exc:
        raw = ""
        try:
            raw = exc.read().decode("utf-8", "replace")
        except Exception:
            pass
        try:
            body = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            body = None
        return int(exc.code), body


def probe_server_ready(
    endpoint: str,
    use_health: bool = True,
    timeout: float = 3.0,
    get_fn: Any = http_get_status_json,
) -> tuple[bool, bool, str]:
    """Check whether Tempest HTTP server is ready.

    Returns (ready, next_use_health, detail). Falls back to `<endpoint>/models`
    if `/health` returns HTTP 404 so readiness polling never hangs.
    """
    if use_health:
        base_url = parse_endpoint_base_url(endpoint)
        health_url = f"{base_url}/health"
        try:
            status, body = get_fn(health_url, timeout=timeout)
        except Exception as exc:
            return False, True, f"/health error: {exc}"
        if status == 404:
            return False, False, "/health returned 404; falling back to /models"
        if status == 200:
            if isinstance(body, dict):
                if body.get("loading") is True:
                    return False, True, "/health 200 but loading=true"
                if "loaded" in body and body.get("loaded") is not True:
                    return False, True, "/health 200 but loaded!=true"
            return True, True, "/health 200 ready"
        return False, True, f"/health returned HTTP {status}"

    models_url = f"{endpoint.rstrip('/')}/models"
    try:
        status, _ = get_fn(models_url, timeout=timeout)
    except Exception as exc:
        return False, False, f"/models error: {exc}"
    if status == 200:
        return True, False, "/models 200 ready"
    return False, False, f"/models returned HTTP {status}"


class ParseFailBreaker:
    """Circuit breaker that trips after `limit` consecutive PARSE_FAIL/SCOPE_FAIL outcomes."""

    def __init__(self, limit: int = MAX_CONSECUTIVE_PARSE_FAILS):
        self.limit = max(1, int(limit))
        self.consecutive = 0

    def record(self, status: str) -> bool:
        if status in ("PARSE_FAIL", "SCOPE_FAIL"):
            self.consecutive += 1
        else:
            self.consecutive = 0
        return self.consecutive >= self.limit


class PlateauTracker:
    """Stop optimizing a target after `limit` consecutive non-KEEP iterations (0 disables)."""

    def __init__(self, limit: int = DEFAULT_PLATEAU_LIMIT):
        self.limit = max(0, int(limit))
        self.consecutive_non_keep = 0

    def record(self, status: str) -> bool:
        if status == "KEEP":
            self.consecutive_non_keep = 0
            return False
        self.consecutive_non_keep += 1
        return self.limit > 0 and self.consecutive_non_keep >= self.limit


def find_campaign_target_by_path(target_rel: str) -> CampaignTarget | None:
    target_norm = _normalize_patch_path(target_rel)
    for spec in CAMPAIGN_TARGETS.values():
        if _normalize_patch_path(spec.target_rel) == target_norm:
            return spec
    return None


def _split_target_bench_pair(token: str) -> tuple[str, str] | None:
    """Split `<target_cu>:<bench_src>` without breaking Windows drive letters like `C:/...`."""
    idx = token.rfind(":")
    if idx <= 1:
        return None
    left, right = token[:idx].strip(), token[idx + 1 :].strip()
    if not left or not right:
        return None
    return left, right


def resolve_campaign_targets(
    campaign_arg: str | None,
    default_target: str,
    default_bench: str,
    shapes_override: str | None,
) -> list[CampaignTarget]:
    """Resolve `--campaign` (short keys or `<target_cu>:<bench_src>`) or single-target CLI flags."""
    def make_custom(target_str: str, bench_str: str) -> CampaignTarget:
        target_norm = _normalize_patch_path(target_str)
        bench_norm = _normalize_patch_path(bench_str)
        known = find_campaign_target_by_path(target_norm)
        if known is not None:
            return CampaignTarget(
                name=known.name,
                target_rel=target_norm,
                bench_src=bench_norm,
                shapes=shapes_override or known.shapes,
                context=known.context,
                required_tokens=known.required_tokens,
                rules_note=known.rules_note,
                ideas_note=known.ideas_note,
                commit_scope=known.commit_scope,
            )
        stem = pathlib.Path(target_norm).stem or "kernel"
        return CampaignTarget(
            name=stem,
            target_rel=target_norm,
            bench_src=bench_norm,
            shapes=shapes_override or "1,4,8",
            context=f"- Target file: `{target_norm}` benchmarked by `{bench_norm}`.",
            required_tokens=(),
            rules_note="Keep EXACT public API signatures, namespaces, and `#include` headers.",
            ideas_note="reducing VGPRs across 24-VGPR occupancy steps, eliminating redundant barriers/LDS traffic, vectorizing loads/stores, or tuning unroll/__launch_bounds__.",
            commit_scope=stem,
        )

    if not campaign_arg or not campaign_arg.strip():
        return [make_custom(default_target, default_bench)]

    out: list[CampaignTarget] = []
    for raw in campaign_arg.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if tok in CAMPAIGN_TARGETS:
            spec = CAMPAIGN_TARGETS[tok]
            out.append(
                CampaignTarget(
                    name=spec.name,
                    target_rel=spec.target_rel,
                    bench_src=spec.bench_src,
                    shapes=shapes_override or spec.shapes,
                    context=spec.context,
                    required_tokens=spec.required_tokens,
                    rules_note=spec.rules_note,
                    ideas_note=spec.ideas_note,
                    commit_scope=spec.commit_scope,
                )
            )
            continue
        pair = _split_target_bench_pair(tok)
        if pair is not None:
            out.append(make_custom(pair[0], pair[1]))
            continue
        raise ValueError(
            f"Unknown campaign target '{tok}'. Expected one of [{', '.join(CAMPAIGN_TARGETS)}] "
            "or '<target_cu>:<bench_src>'."
        )
    if not out:
        raise ValueError("--campaign produced an empty target list")
    return out


def apply_preset_defaults(args: argparse.Namespace) -> argparse.Namespace:
    """Resolve None CLI flags from PRESETS[args.preset] without mutating explicit overrides."""
    preset_name = getattr(args, "preset", None) or "qwen"
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset: {preset_name}")
    preset_cfg = PRESETS[preset_name]
    resolved = argparse.Namespace(**vars(args))
    resolved.preset = preset_name

    if getattr(resolved, "model", None) is None:
        if preset_name == "qwen":
            resolved.model = os.environ.get("TEMPEST_RSI_MODEL") or preset_cfg["model"]
        else:
            resolved.model = preset_cfg["model"]

    if getattr(resolved, "config", None) is None:
        if preset_name == "qwen":
            env_cfg = os.environ.get("TEMPEST_RSI_CONFIG")
            resolved.config = env_cfg if env_cfg else str(preset_cfg["config"])
        else:
            cfg_val = preset_cfg["config"]
            resolved.config = str(cfg_val) if cfg_val is not None else None

    if getattr(resolved, "profile", None) is None:
        prof_val = preset_cfg["profile"]
        resolved.profile = str(prof_val) if prof_val is not None else None

    if getattr(resolved, "kv", None) is None:
        resolved.kv = preset_cfg["kv"]

    if getattr(resolved, "resident_budget_gib", None) is None:
        resolved.resident_budget_gib = preset_cfg["resident_budget_gib"]

    if getattr(resolved, "spec", None) is None:
        resolved.spec = preset_cfg["spec"]

    if getattr(resolved, "reasoning_effort", None) is None:
        resolved.reasoning_effort = preset_cfg["reasoning_effort"]

    return resolved


def build_muse_config(
    endpoint: str,
    model_path: pathlib.Path | str,
    model_alias: str,
    reasoning_effort: str,
) -> dict[str, Any]:
    """Build a v2 tempest serve config matching `endpoint` host/port."""
    host, port = parse_endpoint_host_port(endpoint)
    return {
        "version": 2,
        "server": {
            "host": host,
            "port": port,
        },
        "models": [
            {
                "model": str(model_path),
                "alias": model_alias,
                "max-context": 131072,
                "max-running": 1,
                "reasoning-effort": reasoning_effort,
            }
        ],
    }


def build_server_cmd(
    exe: pathlib.Path | str,
    cfg_path: pathlib.Path | str,
    profile_path: pathlib.Path | str | None,
    preset_cfg: dict[str, Any],
    args: argparse.Namespace,
) -> list[str]:
    """Build the `tempest.exe serve` argv list from resolved args and preset config."""
    cmd = [
        str(exe), "serve",
        "--config", str(cfg_path),
    ]
    vision = preset_cfg.get("vision")
    if vision:
        cmd.extend(["--vision", str(vision)])
    if preset_cfg.get("media_cache"):
        cmd.append("--media-cache")
    cmd.extend([
        "--fit-max-tokens",
        "--kv", str(args.kv),
    ])
    if getattr(args, "resident_budget_gib", None) is not None:
        cmd.extend(["--resident-budget-gib", str(args.resident_budget_gib)])
    cmd.extend(["--spec", str(args.spec)])
    if profile_path is not None:
        prof = pathlib.Path(profile_path)
        if prof.is_file():
            cmd.extend(["--expert-profile", str(prof)])
    return cmd


class ServerManager:
    def __init__(self, args: argparse.Namespace, env: dict[str, str], log_dir: pathlib.Path):
        self.args = args
        self.env = env
        self.log_dir = log_dir
        self.host, self.port = parse_endpoint_host_port(args.endpoint)
        self.proc: subprocess.Popen[str] | None = None
        self.out_f: Any = None
        self.err_f: Any = None
        self.out_path: pathlib.Path | None = None

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, tag: str) -> None:
        if self.is_alive() and port_is_open(self.host, self.port):
            log(f"server already running (pid={self.proc.pid}, port={self.port})")
            return
        if port_is_open(self.host, self.port):
            raise RuntimeError(
                f"Port {self.host}:{self.port} is already in use by an external process; "
                "stop it first so the RSI harness can safely unload/reload VRAM."
            )
        preset_cfg = PRESETS[self.args.preset]
        exe = pathlib.Path(self.args.exe)
        if not exe.is_file():
            raise FileNotFoundError(f"tempest.exe not found: {exe}")

        if self.args.config is not None:
            cfg = pathlib.Path(self.args.config)
            if not cfg.is_file():
                raise FileNotFoundError(f"config JSON not found: {cfg}")
        else:
            model_path_raw = preset_cfg.get("model_path")
            if model_path_raw is None:
                raise FileNotFoundError(f"Preset '{self.args.preset}' has no config and no model_path")
            model_path = pathlib.Path(model_path_raw)
            if not model_path.is_file():
                raise FileNotFoundError(f"model pack not found: {model_path}")
            cfg_obj = build_muse_config(
                self.args.endpoint, model_path, self.args.model, self.args.reasoning_effort
            )
            cfg = self.log_dir / f"srv_{tag}_config.json"
            cfg.write_text(json.dumps(cfg_obj, indent=2), encoding="utf-8")

        prof = pathlib.Path(self.args.profile) if self.args.profile else None
        cmd = build_server_cmd(exe, cfg, prof, preset_cfg, self.args)

        self.out_path = self.log_dir / f"srv_{tag}.out"
        err_path = self.log_dir / f"srv_{tag}.err"
        self.out_f = open(self.out_path, "w", encoding="utf-8")
        self.err_f = open(err_path, "w", encoding="utf-8")
        log(f"starting server [{tag}]: {' '.join(cmd)}")
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=self.env,
            stdout=self.out_f,
            stderr=self.err_f,
            text=True,
        )
        deadline = time.monotonic() + self.args.server_start_timeout
        loaded = False
        use_health = True
        logged_404 = False
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                rc = self.proc.returncode
                self._close_files()
                tail = self.out_path.read_text(encoding="utf-8", errors="replace")[-1500:]
                err_tail = err_path.read_text(encoding="utf-8", errors="replace")[-1500:]
                raise RuntimeError(f"tempest.exe exited early (rc={rc})\nstdout:\n{tail}\nstderr:\n{err_tail}")
            txt = self.out_path.read_text(encoding="utf-8", errors="replace")
            if "weights  loaded" in txt:
                loaded = True
                if port_is_open(self.host, self.port):
                    ready, use_health, detail = probe_server_ready(
                        self.args.endpoint, use_health=use_health, timeout=3.0
                    )
                    if not use_health and not logged_404:
                        log(f"readiness probe: {detail}")
                        logged_404 = True
                    if ready:
                        log(f"readiness probe: {detail}")
                        break
            time.sleep(1.5)
        else:
            self.stop()
            raise RuntimeError(f"tempest.exe failed to become ready within {self.args.server_start_timeout}s")

        elapsed = time.perf_counter() - t0
        txt = self.out_path.read_text(encoding="utf-8", errors="replace")
        ssd_lines = [l.strip() for l in txt.splitlines() if "ssd" in l.lower() or "placed" in l.lower() or "loaded" in l.lower()]
        ssd_spill = any(re.search(r"ssd\s*=\s*(?:[1-9]|0\.\d*[1-9])|spill\s*[:=]?\s*(?:[1-9]|0\.\d*[1-9])", l, re.IGNORECASE) for l in ssd_lines)
        if not loaded:
            raise RuntimeError("Server did not emit 'weights  loaded'")
        log(f"server ready in {elapsed:.1f}s (pid={self.proc.pid}, ssd_spill_detected={ssd_spill})")
        for l in ssd_lines[:6]:
            log(f"  startup: {l}")
        if ssd_spill:
            self.stop()
            raise RuntimeError("Detected non-zero SSD spill on startup; aborting RSI loop.")

    def _close_files(self) -> None:
        for f in (self.out_f, self.err_f):
            if f is not None:
                try:
                    f.close()
                except Exception:
                    pass
        self.out_f = None
        self.err_f = None

    def stop(self) -> None:
        if self.proc is not None:
            pid = self.proc.pid
            if self.proc.poll() is None:
                log(f"stopping server (pid={pid})")
                try:
                    self.proc.terminate()
                    self.proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    log(f"server pid={pid} did not terminate in 12s; killing")
                    self.proc.kill()
                    self.proc.wait(timeout=5)
            self.proc = None
        self._close_files()
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and port_is_open(self.host, self.port):
            time.sleep(0.25)
        if port_is_open(self.host, self.port):
            log(f"WARNING: port {self.port} still open after stop")
        else:
            log(f"server stopped cleanly (port {self.port} closed)")


def poll_free_vram(bench_exe: pathlib.Path, env: dict[str, str], min_mib: float = 10000.0, timeout_sec: float = 15.0) -> float:
    deadline = time.monotonic() + timeout_sec
    last_free = 0.0
    while time.monotonic() < deadline:
        try:
            r = subprocess.run(
                [str(bench_exe), "--free-vram", "--json"],
                env=env, text=True, capture_output=True, timeout=10,
            )
            if r.returncode == 0 and r.stdout.strip():
                obj = json.loads(r.stdout.strip().splitlines()[-1])
                last_free = float(obj.get("free_vram_mib", 0.0))
                if last_free >= min_mib:
                    return last_free
        except Exception:
            pass
        time.sleep(0.5)
    return last_free


def read_last_tsv_rows(tsv_path: pathlib.Path, limit: int = 10) -> str:
    if not tsv_path.is_file():
        return "(none yet)"
    lines = [l for l in tsv_path.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
    if len(lines) <= 1:
        return "(none yet)"
    hdr = lines[0]
    tail = lines[1:][-limit:]
    return "\n".join([hdr, *tail])


def append_tsv_row(tsv_path: pathlib.Path, row: list[Any]) -> None:
    tsv_path.parent.mkdir(parents=True, exist_ok=True)
    write_hdr = not tsv_path.is_file() or tsv_path.stat().st_size == 0
    with open(tsv_path, "a", encoding="utf-8", newline="\n") as f:
        if write_hdr:
            f.write("\t".join(TSV_HEADER) + "\n")
        clean = [str(x).replace("\t", " ").replace("\r", " ").replace("\n", " ") for x in row]
        f.write("\t".join(clean) + "\n")
        f.flush()


def _resolve_target_spec(target_rel: str, target_spec: CampaignTarget | None) -> CampaignTarget:
    if target_spec is not None:
        return target_spec
    known = find_campaign_target_by_path(target_rel)
    if known is not None:
        return known
    stem = pathlib.Path(_normalize_patch_path(target_rel)).stem or "kernel"
    return CampaignTarget(
        name=stem,
        target_rel=_normalize_patch_path(target_rel),
        bench_src="",
        shapes="1,4,8",
        context=f"- Target file: `{_normalize_patch_path(target_rel)}`.",
        required_tokens=(),
        rules_note="Keep EXACT public API signatures, namespaces, and `#include` headers.",
        ideas_note="reducing VGPRs across 24-VGPR occupancy steps, eliminating redundant barriers/LDS traffic, vectorizing loads/stores, or tuning unroll/__launch_bounds__.",
        commit_scope=stem,
    )


def build_user_prompt(
    target_rel: str,
    src_text: str,
    isa_table: str,
    recent_tsv: str,
    iter_idx: int,
    min_speedup_pct: float,
    target_spec: CampaignTarget | None = None,
) -> str:
    spec = _resolve_target_spec(target_rel, target_spec)
    return f"""Iteration {iter_idx}: Optimize `{target_rel}` for AMD RX 9070 XT (`gfx1201`, Wave32).

Hardware & Kernel Context ({spec.name}):
- Target GPU: gfx1201 (Wave32, 1536 VGPRs/SIMD, 24 VGPR alloc granularity, 64 KiB LDS/CU, 128 KiB LDS/WGP, ~644 GB/s HBM, 64 MiB Infinity Cache).
{spec.context}
- Keep gate: 0 new scratch spills, strict CPU oracle PASS on all shapes, geometric-mean speedup > {min_speedup_pct:.1f}%, and NO single shape regressing > 0.5%.

Current AMDGPU ISA Report (`gfx1201`):
```
{isa_table}
```

Recent RSI Results (last 10 rows):
```tsv
{recent_tsv}
```

Optimization Rules:
- Try ONE focused, high-leverage hypothesis that has not already failed in the table above.
- {spec.rules_note}
- Do NOT introduce any forbidden intrinsics (`__builtin_nontemporal_load`, etc.) or touch any other file.
- Promising ideas to consider: {spec.ideas_note}

Output format (strict — do NOT rewrite the entire file):
1. First line: `SUMMARY: <short 1-line description of your change>`
2. Then emit ONE of:
   - Compact SEARCH/REPLACE block(s) (preferred):
     <<<SEARCH
     <exact existing lines from {target_rel}>
     ===
     <replacement lines>
     >>>REPLACE
   - OR one standard unified diff fenced block (` ```diff ` ... ` ``` `) targeting only `{target_rel}` with `--- a/{target_rel}` and `+++ b/{target_rel}`.
No full-file rewrite, no other files, no extra commentary.

Current `{target_rel}`:
```cpp
{src_text}
```
"""


def build_pi_user_prompt(
    target_rel: str,
    isa_table: str,
    recent_tsv: str,
    iter_idx: int,
    min_speedup_pct: float,
    target_spec: CampaignTarget | None = None,
) -> str:
    spec = _resolve_target_spec(target_rel, target_spec)
    return f"""Iteration {iter_idx}: Optimize `{target_rel}` for AMD RX 9070 XT (`gfx1201`, Wave32).

Hardware & Kernel Context ({spec.name}):
- Target GPU: gfx1201 (Wave32, 1536 VGPRs/SIMD, 24 VGPR alloc granularity, 64 KiB LDS/CU, 128 KiB LDS/WGP, ~644 GB/s HBM, 64 MiB Infinity Cache).
{spec.context}
- Keep gate: 0 new scratch spills, strict CPU oracle PASS on all shapes, geometric-mean speedup > {min_speedup_pct:.1f}%, and NO single shape regressing > 0.5%.

Current AMDGPU ISA Report (`gfx1201`):
```
{isa_table}
```

Recent RSI Results (last 10 rows):
```tsv
{recent_tsv}
```

Instructions:
- Use `read` to inspect `{target_rel}` and `edit` to apply ONE focused, high-leverage optimization directly to `{target_rel}`.
- Edit ONLY `{target_rel}`. Do NOT touch, create, or modify any other file, and do NOT run any shell commands.
- {spec.rules_note}
- Do NOT introduce any forbidden intrinsics (`__builtin_nontemporal_load`, `decode8_q4`, `ld_k`, `ld_ks`).
- Promising ideas to consider: {spec.ideas_note}
- End your final response with: `SUMMARY: <1-line description of your change>`
"""


def build_api_payload(
    model: str,
    user_prompt: str,
    max_tokens: int,
    reasoning_effort: str,
) -> dict[str, Any]:
    """Build `/v1/chat/completions` JSON request payload."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.4,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if reasoning_effort and reasoning_effort != "default":
        payload["reasoning_effort"] = reasoning_effort
    return payload


def build_pi_agent_models_config(
    endpoint: str,
    model: str,
    no_medium: bool,
) -> dict[str, Any]:
    """Build an isolated `models.json` dict for `pi --agent-dir`."""
    thinking_map: dict[str, Any] = {"xhigh": "xhigh"}
    if no_medium:
        thinking_map["medium"] = None
    return {
        "$schema": "https://pi.dev/schemas/models.schema.json",
        "providers": {
            "rsi-local": {
                "baseUrl": endpoint.rstrip("/"),
                "api": "openai-completions",
                "apiKey": "local",
                "compat": {
                    "supportsStore": False,
                    "supportsDeveloperRole": False,
                    "supportsReasoningEffort": False,
                    "supportsUsageInStreaming": False,
                    "supportsFinishReason": True,
                    "maxTokensField": "max_tokens",
                    "requiresAssistantAfterToolResult": False,
                    "requiresNonNullAssistantContent": False,
                    "requiresToolsWithToolHistory": False,
                    "thinkingFormat": "string-thinking",
                },
                "models": [
                    {
                        "id": model,
                        "name": f"{model} (rsi-local)",
                        "reasoning": True,
                        "thinkingLevelMap": thinking_map,
                        "contextWindow": 131072,
                        "maxTokens": 16384,
                        "input": ["text"],
                    }
                ],
            }
        },
    }


def build_pi_cmd(
    pi_bin: str,
    agent_dir: pathlib.Path | str,
    model: str,
    reasoning_effort: str,
    prompt_text: str,
) -> list[str]:
    """Build the non-interactive `pi` command line."""
    resolved_pi_bin = shutil.which(pi_bin) or pi_bin
    effort = (reasoning_effort or "").strip().lower()
    use_effort = bool(effort) and effort not in ("none", "default")
    model_arg = f"rsi-local/{model}:{effort}" if use_effort else f"rsi-local/{model}"
    cmd = [
        resolved_pi_bin,
        "--print",
        "--mode", "text",
        "--no-session",
        "--no-skills",
        "--no-mcp",
        "--no-context-files",
        "--no-prompt-templates",
        "--no-themes",
        "--no-extensions",
        "--agent-dir", str(agent_dir),
        "--tools", "read,edit",
        "--model", model_arg,
    ]
    if effort == "none":
        cmd.extend(["--thinking", "off"])
    cmd.extend(["--", prompt_text])
    return cmd


def _unwrap_windows_npm_cmd(cmd: list[str]) -> list[str]:
    """Run pi's JS entry point via node on Windows so multiline prompts are not mangled by cmd.exe."""
    if os.name == "nt" and cmd and cmd[0].lower().endswith(".cmd"):
        cmd_dir = pathlib.Path(cmd[0]).resolve().parent
        cli_js = cmd_dir / "node_modules" / "@earendil-works" / "pi-coding-agent" / "dist" / "bundle" / "cli.js"
        if cli_js.is_file():
            node_local = cmd_dir / "node.exe"
            node_exe = str(node_local) if node_local.is_file() else (shutil.which("node") or "node")
            return [node_exe, str(cli_js), *cmd[1:]]
    return cmd


def call_pi(
    pi_bin: str,
    endpoint: str,
    model: str,
    no_medium: bool,
    reasoning_effort: str,
    prompt_text: str,
    timeout_sec: int,
    cwd: pathlib.Path = REPO_ROOT,
) -> tuple[str, str, dict[str, Any]]:
    """Run a fresh non-interactive `pi` subprocess in an isolated temporary agent dir."""
    with tempfile.TemporaryDirectory(prefix="tempest_pi_agent_") as agent_dir_s:
        agent_dir = pathlib.Path(agent_dir_s)
        models_cfg = build_pi_agent_models_config(endpoint, model, no_medium)
        (agent_dir / "models.json").write_text(json.dumps(models_cfg, indent=2), encoding="utf-8")

        cmd = build_pi_cmd(pi_bin, agent_dir, model, reasoning_effort, prompt_text)
        exec_cmd = _unwrap_windows_npm_cmd(cmd)
        t0 = time.perf_counter()
        try:
            r = subprocess.run(
                exec_cmd,
                cwd=str(cwd),
                stdin=subprocess.DEVNULL,
                text=True,
                capture_output=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            elapsed = round(time.perf_counter() - t0, 2)
            return "TIMEOUT", f"pi timed out after {timeout_sec}s", {"elapsed_s": elapsed}
        except OSError as exc:
            elapsed = round(time.perf_counter() - t0, 2)
            return "ERROR", f"failed to launch pi ({pi_bin}): {exc}", {"elapsed_s": elapsed}

        elapsed = round(time.perf_counter() - t0, 2)
        meta = {
            "elapsed_s": elapsed,
            "returncode": r.returncode,
            "stdout_chars": len(r.stdout or ""),
            "stderr_chars": len(r.stderr or ""),
        }
        if r.returncode != 0:
            tail = (r.stderr or r.stdout or "").strip()[-600:]
            return "ERROR", f"pi exited rc={r.returncode}: {tail}", meta
        return "OK", r.stdout or "", meta


def call_llm(
    endpoint: str,
    model: str,
    user_prompt: str,
    max_tokens: int,
    reasoning_effort: str,
    timeout_sec: int,
    max_503_retries: int = 2,
    backoff_base_sec: float = 5.0,
    backoff_mult: float = 3.0,
    sleep_fn: Any = time.sleep,
) -> tuple[bool, str, str, dict[str, Any]]:
    payload = build_api_payload(model, user_prompt, max_tokens, reasoning_effort)
    url = f"{endpoint.rstrip('/')}/chat/completions"
    body_bytes = json.dumps(payload).encode("utf-8")
    total_attempts = 1 + max(0, int(max_503_retries))
    t0 = time.perf_counter()
    obj: Any = None
    attempt = 0

    for attempt in range(1, total_attempts + 1):
        req = urllib.request.Request(
            url,
            data=body_bytes,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                obj = json.loads(resp.read().decode("utf-8", "replace"))
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 503 and attempt < total_attempts:
                delay = backoff_base_sec * (backoff_mult ** (attempt - 1))
                log(
                    f"LLM returned HTTP 503 (attempt {attempt}/{total_attempts}); "
                    f"retrying in {delay:.1f}s"
                )
                try:
                    exc.close()
                except Exception:
                    pass
                sleep_fn(delay)
                continue
            return (
                False,
                "",
                f"LLM request failed after {time.perf_counter()-t0:.1f}s "
                f"(attempt {attempt}/{total_attempts}): {exc}",
                {},
            )
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return (
                False,
                "",
                f"LLM request failed after {time.perf_counter()-t0:.1f}s: {exc}",
                {},
            )

    elapsed = time.perf_counter() - t0
    choices = obj.get("choices") or []
    if not choices:
        return False, "", f"LLM returned empty choices ({elapsed:.1f}s)", obj.get("usage") or {}
    msg = choices[0].get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    finish = choices[0].get("finish_reason") or ""
    usage = obj.get("usage") or {}
    meta = {
        "elapsed_s": round(elapsed, 2),
        "attempts": attempt,
        "finish_reason": finish,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "reasoning_chars": len(reasoning),
        "content_chars": len(content),
    }
    return True, content, "", meta


def _normalize_patch_path(raw: str) -> str:
    path = raw.split("\t", 1)[0].strip().strip('"')
    path = path.replace("\\", "/")
    if path.startswith("./"):
        path = path[2:]
    if path.startswith("a/") or path.startswith("b/"):
        path = path[2:]
    return path


def _strip_outer_fence(text: str) -> list[str]:
    lines = text.replace("\r\n", "\n").splitlines()
    return [ln for ln in lines if not re.match(r"^\s*```", ln)]


def _apply_search_replace(content: str, current_src: str, target_rel: str) -> tuple[bool, str]:
    target_norm = _normalize_patch_path(target_rel)
    lines = _strip_outer_fence(content)
    blocks: list[tuple[list[str], list[str]]] = []
    state = "outside"
    cur_search: list[str] = []
    cur_replace: list[str] = []

    for ln in lines:
        stripped = ln.strip()
        if state == "outside":
            if stripped == "<<<SEARCH":
                state = "search"
                cur_search = []
                cur_replace = []
            elif stripped == ">>>REPLACE":
                return False, "stray >>>REPLACE without matching <<<SEARCH"
            else:
                # Reject any file header outside blocks that points at a non-target file.
                m_file = re.match(r"^(?:FILE|PATH):\s*(\S+)", stripped, re.IGNORECASE)
                if m_file:
                    p = _normalize_patch_path(m_file.group(1))
                    if p != target_norm:
                        return False, f"SEARCH/REPLACE targets disallowed file: {p}"
                m_hdr = re.match(r"^(?:---|\+\+\+)\s+(\S+)", stripped)
                if m_hdr:
                    p = _normalize_patch_path(m_hdr.group(1))
                    if p != target_norm:
                        return False, f"patch header targets disallowed file: {p}"
                m_git = re.match(r"^diff --git\s+(\S+)\s+(\S+)", stripped)
                if m_git:
                    for raw_p in (m_git.group(1), m_git.group(2)):
                        p = _normalize_patch_path(raw_p)
                        if p != target_norm:
                            return False, f"diff header targets disallowed file: {p}"
        elif state == "search":
            if stripped == "===":
                state = "replace"
            elif stripped in ("<<<SEARCH", ">>>REPLACE"):
                return False, f"malformed SEARCH/REPLACE block: unexpected {stripped}"
            else:
                cur_search.append(ln)
        elif state == "replace":
            if stripped == ">>>REPLACE":
                if not cur_search:
                    return False, "empty SEARCH block is not allowed"
                blocks.append((cur_search, cur_replace))
                state = "outside"
            elif stripped in ("<<<SEARCH", "==="):
                return False, f"malformed SEARCH/REPLACE block: unexpected {stripped}"
            else:
                cur_replace.append(ln)

    if state != "outside":
        return False, "unclosed <<<SEARCH block (missing === or >>>REPLACE)"
    if not blocks:
        return False, "no SEARCH/REPLACE blocks found"

    src_lf = current_src.replace("\r\n", "\n")
    had_trailing_nl = src_lf.endswith("\n")
    working = src_lf.splitlines()

    for idx, (search_lines, replace_lines) in enumerate(blocks, 1):
        n = len(search_lines)
        matches = [
            i for i in range(len(working) - n + 1)
            if working[i : i + n] == search_lines
        ]
        if len(matches) == 0:
            return False, f"SEARCH block #{idx} did not match target file"
        if len(matches) > 1:
            return False, f"SEARCH block #{idx} is ambiguous ({len(matches)} matches)"
        pos = matches[0]
        working[pos : pos + n] = replace_lines

    result = "\n".join(working) + ("\n" if had_trailing_nl and working else "")
    return True, result


def _apply_unified_diff(diff_txt: str, current_src: str, target_rel: str) -> tuple[bool, str]:
    target_norm = _normalize_patch_path(target_rel)
    lines = diff_txt.replace("\r\n", "\n").splitlines()
    hunk_re = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

    saw_header = False
    hunks: list[tuple[int, int, int, int, list[str]]] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        m_git = re.match(r"^diff --git\s+(\S+)\s+(\S+)", ln)
        if m_git:
            for raw_p in (m_git.group(1), m_git.group(2)):
                p = _normalize_patch_path(raw_p)
                if p != target_norm:
                    return False, f"diff touches disallowed file: {p}"
            saw_header = True
            i += 1
            continue
        if ln.startswith("--- ") or ln.startswith("+++ "):
            raw_p = ln[4:]
            p = _normalize_patch_path(raw_p)
            if p != target_norm:
                return False, f"diff touches disallowed file: {p}"
            saw_header = True
            i += 1
            continue
        m_h = hunk_re.match(ln)
        if m_h:
            old_start = int(m_h.group(1))
            old_count = int(m_h.group(2)) if m_h.group(2) is not None else 1
            new_start = int(m_h.group(3))
            new_count = int(m_h.group(4)) if m_h.group(4) is not None else 1
            i += 1
            hunk_body: list[str] = []
            seen_old = 0
            seen_new = 0
            while i < len(lines) and (seen_old < old_count or seen_new < new_count):
                hl = lines[i]
                if hl.startswith("\\"):
                    i += 1
                    continue
                if hl.startswith(" "):
                    seen_old += 1
                    seen_new += 1
                    hunk_body.append(hl)
                elif hl.startswith("-"):
                    seen_old += 1
                    hunk_body.append(hl)
                elif hl.startswith("+"):
                    seen_new += 1
                    hunk_body.append(hl)
                else:
                    return False, f"malformed unified diff hunk line: {hl[:60]}"
                i += 1
            if seen_old != old_count or seen_new != new_count:
                return (
                    False,
                    f"unified diff hunk count mismatch: expected -{old_count}/+{new_count}, "
                    f"got -{seen_old}/+{seen_new}",
                )
            # Skip trailing "\ No newline at end of file" immediately after hunk.
            while i < len(lines) and lines[i].startswith("\\"):
                i += 1
            hunks.append((old_start, old_count, new_start, new_count, hunk_body))
            continue
        i += 1

    if not saw_header:
        return False, "unified diff missing ---/+++ target file headers"
    if not hunks:
        return False, "unified diff contains no @@ hunks"

    src_lf = current_src.replace("\r\n", "\n")
    had_trailing_nl = src_lf.endswith("\n")
    working = src_lf.splitlines()
    offset = 0

    for idx, (old_start, old_count, _new_start, _new_count, body) in enumerate(hunks, 1):
        old_lines = [hl[1:] for hl in body if hl[0] in (" ", "-")]
        new_lines = [hl[1:] for hl in body if hl[0] in (" ", "+")]
        n_old = len(old_lines)
        if n_old == 0:
            pos = max(0, min(len(working), old_start + offset))
            working[pos:pos] = new_lines
            offset += len(new_lines)
            continue

        expected = (old_start - 1) + offset
        if 0 <= expected <= len(working) - n_old and working[expected : expected + n_old] == old_lines:
            pos = expected
        else:
            matches = [
                k for k in range(len(working) - n_old + 1)
                if working[k : k + n_old] == old_lines
            ]
            if len(matches) == 0:
                return False, f"unified diff hunk #{idx} context did not match target file"
            if len(matches) > 1:
                return False, f"unified diff hunk #{idx} context is ambiguous ({len(matches)} matches)"
            pos = matches[0]
        working[pos : pos + n_old] = new_lines
        offset += len(new_lines) - n_old

    result = "\n".join(working) + ("\n" if had_trailing_nl and working else "")
    return True, result


def extract_candidate(content: str, current_src: str, target_rel: str) -> tuple[bool, str, str]:
    """Parse a compact SEARCH/REPLACE block or unified diff and apply it to `current_src`.

    Returns (ok, summary, candidate_code_or_error).
    """
    summary = ""
    sm = re.search(r"^\s*SUMMARY:\s*(.+)$", content, re.MULTILINE)
    if sm:
        summary = sm.group(1).strip()[:120]

    # 1. Prefer compact SEARCH/REPLACE blocks if any marker appears.
    if re.search(r"^\s*(?:<<<SEARCH|>>>REPLACE)\s*$", content, re.MULTILINE):
        ok, res = _apply_search_replace(content, current_src, target_rel)
        if not ok:
            return False, summary, res
        return True, summary or "candidate edit", res

    # 2. Otherwise accept a unified diff (fenced ```diff/```patch or raw ---/+++/@@).
    diff_blocks = re.findall(r"```(?:diff|patch)\s*\n(.*?)```", content, re.DOTALL | re.IGNORECASE)
    if diff_blocks:
        diff_txt = "\n".join(diff_blocks)
        ok, res = _apply_unified_diff(diff_txt, current_src, target_rel)
        if not ok:
            return False, summary, res
        return True, summary or "candidate edit", res

    if re.search(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@", content, re.MULTILINE):
        # Also unwrap any generic code fence around a raw unified diff.
        unwrapped = "\n".join(_strip_outer_fence(content))
        ok, res = _apply_unified_diff(unwrapped, current_src, target_rel)
        if not ok:
            return False, summary, res
        return True, summary or "candidate edit", res

    return False, summary, "no SEARCH/REPLACE block or unified diff found in response"


def validate_candidate(cand: str, current_src: str, target_rel: str) -> tuple[bool, str]:
    target_norm = _normalize_patch_path(target_rel)
    if target_norm in PROTECTED_PATHS:
        return False, f"refusing to edit protected hot path: {target_norm}"
    spec = find_campaign_target_by_path(target_norm)
    if spec is not None:
        for tok in spec.required_tokens:
            if tok not in cand:
                return False, f"missing required symbol/header: {tok}"
    if cand.strip() == current_src.strip():
        return False, "candidate is identical to current file"
    added_lines = [
        ln[1:]
        for ln in difflib.unified_diff(
            current_src.splitlines(), cand.splitlines(), n=0, lineterm=""
        )
        if ln.startswith("+") and not ln.startswith("+++")
    ]
    added_text = "\n".join(added_lines)
    for pat in FORBIDDEN_CODE_PATTERNS:
        if re.search(pat, added_text):
            return False, f"contains forbidden pattern: {pat}"
    for prot in PROTECTED_PATHS:
        if prot != target_norm and prot in cand:
            return False, f"references protected file: {prot}"
    # Reject adding unexpected #include lines pointing at arbitrary external paths.
    cur_incs = set(re.findall(r'^\s*#include\s+[<"][^>"]+[>"]', current_src, re.MULTILINE))
    cand_incs = set(re.findall(r'^\s*#include\s+[<"][^>"]+[>"]', cand, re.MULTILINE))
    extra_incs = cand_incs - cur_incs
    allowed_extra = {"<algorithm>", "<hip/hip_fp16.h>", "<hip/hip_runtime.h>", "<type_traits>"}
    for inc in extra_incs:
        inc_hdr = inc.split(None, 1)[1].strip()
        if inc_hdr not in allowed_extra:
            return False, f"disallowed new #include: {inc_hdr}"
    return True, ""


def git_revert(target_rel: str) -> None:
    subprocess.run(["git", "checkout", "--", target_rel], cwd=REPO_ROOT, check=False)


def git_checkout_all(repo_root: pathlib.Path = REPO_ROOT) -> None:
    subprocess.run(["git", "checkout", "--", "."], cwd=repo_root, check=False)


def git_changed_files(repo_root: pathlib.Path = REPO_ROOT) -> list[str]:
    seen: set[str] = set()
    for cmd in (["git", "diff", "--name-only"], ["git", "diff", "--cached", "--name-only"]):
        r = subprocess.run(cmd, cwd=repo_root, text=True, capture_output=True, check=False)
        if r.returncode == 0:
            for ln in r.stdout.splitlines():
                norm = _normalize_patch_path(ln)
                if norm:
                    seen.add(norm)
    return sorted(seen)


def check_git_whitelist(
    target_rel: str,
    changed_files: list[str] | tuple[str, ...] | set[str],
) -> tuple[str, str]:
    """Validate that only `target_rel` was modified. Returns ('OK'|'NO_DIFF'|'SCOPE_FAIL', detail)."""
    target_norm = _normalize_patch_path(target_rel)
    normed = sorted({_normalize_patch_path(p) for p in changed_files if p and p.strip()})
    if not normed:
        return "NO_DIFF", "no files modified"
    offending = [p for p in normed if p != target_norm]
    if offending:
        return "SCOPE_FAIL", f"disallowed file(s) modified: {', '.join(offending)}"
    return "OK", ""


def git_commit_keep(
    target_rel: str,
    iter_idx: int,
    gmean_pct: float,
    summary: str,
    target_spec: CampaignTarget | None = None,
) -> tuple[bool, str]:
    r1 = subprocess.run(["git", "add", "--", target_rel], cwd=REPO_ROOT, text=True, capture_output=True)
    if r1.returncode != 0:
        return False, r1.stderr.strip()
    spec = _resolve_target_spec(target_rel, target_spec)
    msg = f"perf({spec.commit_scope}): rsi iter {iter_idx} {spec.name} (+{gmean_pct:.2f}%): {summary[:72]}"
    r2 = subprocess.run(["git", "commit", "-m", msg], cwd=REPO_ROOT, text=True, capture_output=True)
    if r2.returncode != 0:
        return False, (r2.stderr or r2.stdout).strip()
    return True, msg


def run_bench_once(exe: pathlib.Path, env: dict[str, str], iters: int, warmup: int, shapes: str, timeout_sec: int) -> tuple[str, dict[str, Any] | None, str]:
    """Return (status, parsed_json, err) where status in {'OK','ORACLE_FAIL','TIMEOUT','ERROR'}."""
    cmd = [
        str(exe),
        "--shapes", shapes,
        "--iters", str(iters),
        "--warmup", str(warmup),
        "--json",
    ]
    try:
        r = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        return "TIMEOUT", None, f"timed out after {timeout_sec}s (WDDM TDR guard)"
    stdout = r.stdout.strip()
    parsed = None
    if stdout:
        try:
            parsed = json.loads(stdout)
        except json.JSONDecodeError:
            parsed = None
    if r.returncode == 2 or (parsed is not None and not parsed.get("oracle_pass", False)):
        reason = "oracle failed"
        if parsed:
            for item in parsed.get("results", []):
                if not item.get("oracle_pass", True):
                    reason = f"T={item.get('T')} oracle FAIL: {item.get('fail_reason', 'unknown')}"
                    break
        return "ORACLE_FAIL", parsed, reason
    if r.returncode != 0 or parsed is None:
        return "ERROR", parsed, f"rc={r.returncode} stderr={r.stderr[-400:]}"
    return "OK", parsed, ""


def run_interleaved_ab(
    best_exe: pathlib.Path,
    cand_exe: pathlib.Path,
    env: dict[str, str],
    pairs: int,
    iters: int,
    warmup: int,
    shapes: str,
    timeout_sec: int,
) -> tuple[str, dict[int, float], dict[int, float], dict[int, float], str]:
    """Run interleaved B, C, C, B pattern for `pairs` rounds (each round runs 1 B + 1 C or 2 B + 2 C)."""
    # Use classic ABBA counterbalanced sequence: pairs=3 -> B, C, C, B, B, C (3 samples each per exe).
    seq: list[tuple[str, pathlib.Path]] = []
    for p in range(pairs):
        if p % 2 == 0:
            seq.extend([("B", best_exe), ("C", cand_exe)])
        else:
            seq.extend([("C", cand_exe), ("B", best_exe)])

    b_times: dict[int, list[float]] = {}
    c_times: dict[int, list[float]] = {}
    c_gbps: dict[int, list[float]] = {}

    for idx, (label, exe) in enumerate(seq, 1):
        st, obj, err = run_bench_once(exe, env, iters, warmup, shapes, timeout_sec)
        if st != "OK" or obj is None:
            return st, {}, {}, {}, f"{label} run {idx}/{len(seq)} {st}: {err}"
        parts = []
        for item in obj["results"]:
            T = int(item["T"])
            us = float(item["median_us"])
            gbps = float(item["gbps"])
            if label == "B":
                b_times.setdefault(T, []).append(us)
            else:
                c_times.setdefault(T, []).append(us)
                c_gbps.setdefault(T, []).append(gbps)
            parts.append(f"T={T}:{us:.3f}us({gbps:.1f}GB/s)")
        log(f"  bench [{idx}/{len(seq)} {label}] " + "  ".join(parts))

    b_med = {T: statistics.median(vs) for T, vs in sorted(b_times.items())}
    c_med = {T: statistics.median(vs) for T, vs in sorted(c_times.items())}
    c_bw = {T: statistics.median(vs) for T, vs in sorted(c_gbps.items())}
    return "OK", b_med, c_med, c_bw, ""


def fmt_shape_us(d: dict[int, float]) -> str:
    if not d:
        return "-"
    return "/".join(f"{T}:{d[T]:.3f}" for T in sorted(d))


def gmean_speedup_pct(b_med: dict[int, float], c_med: dict[int, float]) -> tuple[float, dict[int, float]]:
    per_t: dict[int, float] = {}
    ratios: list[float] = []
    for T in sorted(b_med):
        if T not in c_med or c_med[T] <= 0 or b_med[T] <= 0:
            continue
        r = b_med[T] / c_med[T]
        ratios.append(r)
        per_t[T] = (b_med[T] - c_med[T]) / b_med[T] * 100.0
    if not ratios:
        return 0.0, per_t
    gm = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
    return (gm - 1.0) * 100.0, per_t


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Single-GPU RSI optimization loop for HIP kernels")
    ap.add_argument(
        "--max-iters",
        type=int,
        default=3,
        help="Maximum iterations per target (in --campaign mode, each target gets up to --max-iters iterations)",
    )
    ap.add_argument(
        "--plateau-limit",
        type=int,
        default=DEFAULT_PLATEAU_LIMIT,
        help="Stop optimizing the current target after N consecutive non-KEEP iterations and advance in --campaign (0 disables)",
    )
    ap.add_argument(
        "--campaign",
        default=None,
        help=(
            "Comma-separated list of target keys "
            f"({','.join(CAMPAIGN_TARGETS)}) or <target_cu>:<bench_src> pairs"
        ),
    )
    ap.add_argument("--proposer", choices=("api", "pi"), default="api")
    ap.add_argument("--preset", choices=("qwen", "muse"), default="qwen")
    ap.add_argument("--pi-bin", default="pi")
    ap.add_argument("--pi-timeout-sec", type=int, default=420)
    ap.add_argument("--target", default="src/models/qwen4exp/kernels/gdn_dec_hip.cu")
    ap.add_argument("--bench-src", default="tools/bench_gdn_hip.cpp")
    ap.add_argument("--endpoint", default="http://127.0.0.1:11439/v1")
    ap.add_argument("--model", default=None)
    ap.add_argument("--min-speedup-pct", type=float, default=1.5)
    ap.add_argument("--max-regress-pct", type=float, default=0.5)
    ap.add_argument("--timeout-sec", type=int, default=25)
    ap.add_argument("--pairs", type=int, default=3, help="Interleaved B/C pairs (3 => 3 best + 3 cand runs)")
    ap.add_argument("--bench-iters", type=int, default=100)
    ap.add_argument("--bench-warmup", type=int, default=60)
    ap.add_argument("--shapes", default=None, help="Override benchmark --shapes CSV (defaults per target)")
    ap.add_argument("--results", default="tools/rsi_results.tsv")
    ap.add_argument("--arch", default="gfx1201")
    ap.add_argument("--exe", default=str(find_default_exe()))
    ap.add_argument("--config", default=None)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--kv", default=None)
    ap.add_argument("--resident-budget-gib", type=int, default=None)
    ap.add_argument("--spec", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument(
        "--reasoning-effort",
        default="high",
        choices=VALID_REASONING_EFFORTS,
        help="Reasoning effort (Swift-Qwen4 has no 'medium' template; use high/low/xhigh/none)",
    )
    ap.add_argument("--llm-timeout-sec", type=int, default=420)
    ap.add_argument("--server-start-timeout", type=int, default=180)
    ap.add_argument("--no-commit", action="store_true")
    return ap.parse_args(argv)


def main() -> int:
    args = apply_preset_defaults(parse_args())
    results_path = (REPO_ROOT / args.results).resolve() if not pathlib.Path(args.results).is_absolute() else pathlib.Path(args.results).resolve()
    try:
        campaign = resolve_campaign_targets(args.campaign, args.target, args.bench_src, args.shapes)
    except ValueError as exc:
        log(f"ERROR: {exc}")
        return 1

    is_campaign = bool(args.campaign and args.campaign.strip())
    compiler, rocm, _ = kir.find_toolchain()
    env = build_rocm_env(rocm)
    log(
        f"toolchain: {compiler} | arch={args.arch} | targets={[t.name for t in campaign]} "
        f"| max_iters_per_target={args.max_iters} | plateau_limit={args.plateau_limit}"
    )

    with tempfile.TemporaryDirectory(prefix="tempest_rsi_") as tmp_s:
        tmp = pathlib.Path(tmp_s)
        srv = ServerManager(args, env, tmp)
        any_ran = False
        try:
            for t_idx, cur_target in enumerate(campaign):
                target_path = (REPO_ROOT / cur_target.target_rel).resolve() if not pathlib.Path(cur_target.target_rel).is_absolute() else pathlib.Path(cur_target.target_rel).resolve()
                bench_src = (REPO_ROOT / cur_target.bench_src).resolve() if not pathlib.Path(cur_target.bench_src).is_absolute() else pathlib.Path(cur_target.bench_src).resolve()
                target_rel = rel_posix(target_path)
                tag_prefix = f"[{cur_target.name}] "

                if target_rel in PROTECTED_PATHS:
                    msg = f"refusing to edit protected hot path: {target_rel}"
                    if is_campaign:
                        log(f"[campaign] SKIP {cur_target.name}: {msg}")
                        if t_idx + 1 < len(campaign):
                            log(f"[campaign] advancing target {cur_target.name} -> {campaign[t_idx + 1].name} (protected path)")
                        continue
                    log(f"ERROR: {msg}")
                    return 1
                if not target_path.is_file():
                    log(f"ERROR: target file not found: {target_path}")
                    return 1
                if not bench_src.is_file():
                    log(f"ERROR: bench source not found: {bench_src}")
                    return 1

                diff_chk = subprocess.run(["git", "diff", "--quiet", "--", target_rel], cwd=REPO_ROOT)
                if diff_chk.returncode != 0:
                    log(f"ERROR: target file has uncommitted edits: {target_rel}; commit or revert first.")
                    return 1

                any_ran = True
                best_exe = tmp / f"bench_best_{t_idx}_{cur_target.name}.exe"
                cand_exe = tmp / f"bench_cand_{t_idx}_{cur_target.name}.exe"

                log(
                    f"[campaign] starting target {t_idx + 1}/{len(campaign)}: {cur_target.name} "
                    f"({target_rel}, bench={cur_target.bench_src}, shapes={cur_target.shapes})"
                )

                ok, base_vgpr, base_max_spill, base_total_spill, base_isa_tbl = isa_metrics(
                    compiler, rocm, args.arch, target_path, env
                )
                if not ok:
                    log(f"ERROR: baseline ISA report failed for {cur_target.name}:\n{base_isa_tbl}")
                    return 1
                log(f"[{cur_target.name}] baseline ISA: max_vgpr={base_vgpr} max_spill={base_max_spill} total_spill={base_total_spill}")

                ok, err, comp_s = compile_bench(compiler, rocm, args.arch, bench_src, target_path, best_exe, env)
                if not ok:
                    log(f"ERROR: baseline bench compile failed for {cur_target.name}:\n{err}")
                    return 1
                log(f"[{cur_target.name}] baseline bench compiled in {comp_s:.2f}s -> {best_exe.name}")

                breaker = ParseFailBreaker(MAX_CONSECUTIVE_PARSE_FAILS)
                plateau = PlateauTracker(args.plateau_limit)

                def check_plateau(status: str) -> bool:
                    if plateau.record(status):
                        if t_idx + 1 < len(campaign):
                            log(
                                f"[campaign] advancing target {cur_target.name} -> {campaign[t_idx + 1].name} "
                                f"after {plateau.consecutive_non_keep} consecutive non-KEEP iters"
                            )
                        else:
                            log(
                                f"[campaign] stopping target {cur_target.name} "
                                f"after {plateau.consecutive_non_keep} consecutive non-KEEP iters"
                            )
                        return True
                    return False

                for iter_idx in range(1, args.max_iters + 1):
                    ts = dt.datetime.now().isoformat(timespec="seconds")
                    log(f"================ [{cur_target.name}] ITER {iter_idx}/{args.max_iters} ================")

                    # 1. PROPOSE (ensure tempest.exe is loaded and ready)
                    srv.start(f"{cur_target.name}_iter{iter_idx}")
                    current_src = target_path.read_text(encoding="utf-8")
                    recent_tsv = read_last_tsv_rows(results_path, limit=10)

                    if args.proposer == "pi":
                        preset_cfg = PRESETS[args.preset]
                        pi_prompt = build_pi_user_prompt(
                            target_rel, base_isa_tbl, recent_tsv, iter_idx, args.min_speedup_pct, cur_target
                        )
                        log(
                            f"proposing edit via pi ({args.pi_bin}, endpoint={args.endpoint}, "
                            f"model={args.model}, effort={args.reasoning_effort}, timeout={args.pi_timeout_sec}s)"
                        )
                        pi_st, pi_out, meta = call_pi(
                            args.pi_bin,
                            args.endpoint,
                            args.model,
                            bool(preset_cfg["no_medium"]),
                            args.reasoning_effort,
                            pi_prompt,
                            args.pi_timeout_sec,
                        )
                        if pi_st == "TIMEOUT":
                            log(f"PARSE_FAIL (TIMEOUT): {pi_out}")
                            git_checkout_all()
                            append_tsv_row(results_path, [ts, iter_idx, "PARSE_FAIL", "-", "-", "-", "-", base_vgpr, base_total_spill, tag_prefix + pi_out])
                            if breaker.record("PARSE_FAIL"):
                                if is_campaign and t_idx + 1 < len(campaign):
                                    log(f"[campaign] breaker tripped on {cur_target.name}; advancing to {campaign[t_idx + 1].name}")
                                    break
                                log(f"ABORT: {breaker.limit} consecutive PARSE_FAIL/SCOPE_FAIL outcomes; stopping RSI loop cleanly.")
                                return 2
                            if check_plateau("PARSE_FAIL"):
                                break
                            continue

                        changed_files = git_changed_files()
                        scope_st, scope_detail = check_git_whitelist(target_rel, changed_files)
                        if scope_st == "SCOPE_FAIL":
                            log(f"SCOPE_FAIL: {scope_detail}; reverting all tracked changes")
                            git_checkout_all()
                            append_tsv_row(results_path, [ts, iter_idx, "SCOPE_FAIL", "-", "-", "-", "-", base_vgpr, base_total_spill, tag_prefix + scope_detail])
                            if breaker.record("SCOPE_FAIL"):
                                if is_campaign and t_idx + 1 < len(campaign):
                                    log(f"[campaign] breaker tripped on {cur_target.name}; advancing to {campaign[t_idx + 1].name}")
                                    break
                                log(f"ABORT: {breaker.limit} consecutive PARSE_FAIL/SCOPE_FAIL outcomes; stopping RSI loop cleanly.")
                                return 2
                            if check_plateau("SCOPE_FAIL"):
                                break
                            continue
                        if scope_st == "NO_DIFF":
                            git_checkout_all()
                            if pi_st != "OK":
                                log(f"PARSE_FAIL: {pi_out}")
                                append_tsv_row(results_path, [ts, iter_idx, "PARSE_FAIL", "-", "-", "-", "-", base_vgpr, base_total_spill, tag_prefix + pi_out])
                                if breaker.record("PARSE_FAIL"):
                                    if is_campaign and t_idx + 1 < len(campaign):
                                        log(f"[campaign] breaker tripped on {cur_target.name}; advancing to {campaign[t_idx + 1].name}")
                                        break
                                    log(f"ABORT: {breaker.limit} consecutive PARSE_FAIL/SCOPE_FAIL outcomes; stopping RSI loop cleanly.")
                                    return 2
                                if check_plateau("PARSE_FAIL"):
                                    break
                                continue
                            log("NO_DIFF: pi produced no changes")
                            breaker.record("NO_DIFF")
                            append_tsv_row(results_path, [ts, iter_idx, "NO_DIFF", "-", "-", "-", "-", base_vgpr, base_total_spill, tag_prefix + "pi made no edits"])
                            if check_plateau("NO_DIFF"):
                                break
                            continue

                        if pi_st != "OK":
                            log(f"PARSE_FAIL (pi error after modifying target): {pi_out}")
                            git_checkout_all()
                            append_tsv_row(results_path, [ts, iter_idx, "PARSE_FAIL", "-", "-", "-", "-", base_vgpr, base_total_spill, tag_prefix + pi_out])
                            if breaker.record("PARSE_FAIL"):
                                if is_campaign and t_idx + 1 < len(campaign):
                                    log(f"[campaign] breaker tripped on {cur_target.name}; advancing to {campaign[t_idx + 1].name}")
                                    break
                                log(f"ABORT: {breaker.limit} consecutive PARSE_FAIL/SCOPE_FAIL outcomes; stopping RSI loop cleanly.")
                                return 2
                            if check_plateau("PARSE_FAIL"):
                                break
                            continue

                        log(f"pi responded: {meta}")
                        cand_src = target_path.read_text(encoding="utf-8")
                        if cand_src.strip() == current_src.strip():
                            log("NO_DIFF: candidate is identical to current file")
                            git_checkout_all()
                            breaker.record("NO_DIFF")
                            append_tsv_row(results_path, [ts, iter_idx, "NO_DIFF", "-", "-", "-", "-", base_vgpr, base_total_spill, tag_prefix + "whitespace-only or empty diff"])
                            if check_plateau("NO_DIFF"):
                                break
                            continue

                        sm = re.search(r"^\s*SUMMARY:\s*(.+)$", pi_out, re.MULTILINE)
                        summary = sm.group(1).strip()[:120] if sm else "pi candidate edit"
                        ok, val_err = validate_candidate(cand_src, current_src, target_rel)
                        if not ok:
                            log(f"PARSE_FAIL ({summary}): {val_err}")
                            git_checkout_all()
                            append_tsv_row(results_path, [ts, iter_idx, "PARSE_FAIL", "-", "-", "-", "-", base_vgpr, base_total_spill, f"{tag_prefix}{summary}: {val_err}"])
                            if breaker.record("PARSE_FAIL"):
                                if is_campaign and t_idx + 1 < len(campaign):
                                    log(f"[campaign] breaker tripped on {cur_target.name}; advancing to {campaign[t_idx + 1].name}")
                                    break
                                log(f"ABORT: {breaker.limit} consecutive PARSE_FAIL/SCOPE_FAIL outcomes; stopping RSI loop cleanly.")
                                return 2
                            if check_plateau("PARSE_FAIL"):
                                break
                            continue
                        cand_or_err = cand_src
                        breaker.record("ACCEPTED")
                        log(f"proposal accepted for CPU gate: SUMMARY={summary}")
                    else:
                        user_prompt = build_user_prompt(
                            target_rel, current_src, base_isa_tbl, recent_tsv, iter_idx, args.min_speedup_pct, cur_target
                        )
                        log(f"proposing edit via {args.endpoint} (model={args.model}, effort={args.reasoning_effort}, max_tokens={args.max_tokens})")
                        ok, content, err, meta = call_llm(
                            args.endpoint, args.model, user_prompt,
                            args.max_tokens, args.reasoning_effort, args.llm_timeout_sec,
                        )
                        if not ok:
                            log(f"PARSE_FAIL: {err}")
                            append_tsv_row(results_path, [ts, iter_idx, "PARSE_FAIL", "-", "-", "-", "-", base_vgpr, base_total_spill, tag_prefix + err])
                            if breaker.record("PARSE_FAIL"):
                                if is_campaign and t_idx + 1 < len(campaign):
                                    log(f"[campaign] breaker tripped on {cur_target.name}; advancing to {campaign[t_idx + 1].name}")
                                    break
                                log(f"ABORT: {breaker.limit} consecutive PARSE_FAILs; stopping RSI loop cleanly.")
                                return 2
                            if check_plateau("PARSE_FAIL"):
                                break
                            continue
                        log(f"LLM responded: {meta}")

                        ok, summary, cand_or_err = extract_candidate(content, current_src, target_rel)
                        if not ok:
                            log(f"PARSE_FAIL ({summary}): {cand_or_err}")
                            append_tsv_row(results_path, [ts, iter_idx, "PARSE_FAIL", "-", "-", "-", "-", base_vgpr, base_total_spill, f"{tag_prefix}{summary}: {cand_or_err}"])
                            if breaker.record("PARSE_FAIL"):
                                if is_campaign and t_idx + 1 < len(campaign):
                                    log(f"[campaign] breaker tripped on {cur_target.name}; advancing to {campaign[t_idx + 1].name}")
                                    break
                                log(f"ABORT: {breaker.limit} consecutive PARSE_FAILs; stopping RSI loop cleanly.")
                                return 2
                            if check_plateau("PARSE_FAIL"):
                                break
                            continue
                        ok, val_err = validate_candidate(cand_or_err, current_src, target_rel)
                        if not ok:
                            log(f"PARSE_FAIL ({summary}): {val_err}")
                            append_tsv_row(results_path, [ts, iter_idx, "PARSE_FAIL", "-", "-", "-", "-", base_vgpr, base_total_spill, f"{tag_prefix}{summary}: {val_err}"])
                            if breaker.record("PARSE_FAIL"):
                                if is_campaign and t_idx + 1 < len(campaign):
                                    log(f"[campaign] breaker tripped on {cur_target.name}; advancing to {campaign[t_idx + 1].name}")
                                    break
                                log(f"ABORT: {breaker.limit} consecutive PARSE_FAILs; stopping RSI loop cleanly.")
                                return 2
                            if check_plateau("PARSE_FAIL"):
                                break
                            continue
                        breaker.record("ACCEPTED")
                        log(f"proposal accepted for CPU gate: SUMMARY={summary}")

                    # 2. CPU GATE (server stays warm on GPU!)
                    if cand_exe.exists():
                        cand_exe.unlink()
                    target_path.write_text(cand_or_err, encoding="utf-8", newline="\n")
                    ok, comp_err, comp_s = compile_bench(compiler, rocm, args.arch, bench_src, target_path, cand_exe, env)
                    if not ok:
                        first_err = comp_err.splitlines()[-1] if comp_err.splitlines() else comp_err
                        log(f"REVERT_COMPILE ({comp_s:.2f}s): {first_err}")
                        git_revert(target_rel)
                        append_tsv_row(results_path, [ts, iter_idx, "REVERT_COMPILE", "-", "-", "-", "-", base_vgpr, base_total_spill, f"{tag_prefix}{summary} | {first_err[:120]}"])
                        if check_plateau("REVERT_COMPILE"):
                            break
                        continue
                    log(f"CPU gate compile PASS in {comp_s:.2f}s")

                    ok, cand_vgpr, cand_max_spill, cand_total_spill, cand_isa_tbl = isa_metrics(
                        compiler, rocm, args.arch, target_path, env
                    )
                    if not ok:
                        log(f"REVERT_COMPILE (ISA): {cand_isa_tbl}")
                        git_revert(target_rel)
                        append_tsv_row(results_path, [ts, iter_idx, "REVERT_COMPILE", "-", "-", "-", "-", base_vgpr, base_total_spill, f"{tag_prefix}{summary} | ISA failed"])
                        if check_plateau("REVERT_COMPILE"):
                            break
                        continue
                    if cand_max_spill > base_max_spill or cand_total_spill > base_total_spill:
                        log(f"REVERT_SPILL: vgpr={cand_vgpr} max_spill={cand_max_spill}>{base_max_spill} total_spill={cand_total_spill}>{base_total_spill}")
                        git_revert(target_rel)
                        append_tsv_row(results_path, [ts, iter_idx, "REVERT_SPILL", "-", "-", "-", "-", cand_vgpr, cand_total_spill, f"{tag_prefix}{summary} | spill increased"])
                        if check_plateau("REVERT_SPILL"):
                            break
                        continue
                    log(f"CPU gate ISA PASS: vgpr={cand_vgpr} (base {base_vgpr}) spill={cand_total_spill} (base {base_total_spill})")

                    # 3. GPU GATE (unload tempest.exe, poll VRAM, interleaved B vs C)
                    srv.stop()
                    free_mib = poll_free_vram(best_exe, env, min_mib=10000.0, timeout_sec=15.0)
                    log(f"GPU idle VRAM free={free_mib:.1f} MiB; running interleaved {args.pairs} pairs (shapes={cur_target.shapes}, timeout={args.timeout_sec}s/run)")

                    st, b_med, c_med, c_bw, b_err = run_interleaved_ab(
                        best_exe, cand_exe, env, args.pairs, args.bench_iters, args.bench_warmup, cur_target.shapes, args.timeout_sec
                    )
                    if st == "TIMEOUT":
                        log(f"REVERT_TIMEOUT: {b_err}")
                        git_revert(target_rel)
                        append_tsv_row(results_path, [ts, iter_idx, "REVERT_TIMEOUT", "-", "-", "-", "-", cand_vgpr, cand_total_spill, f"{tag_prefix}{summary} | {b_err}"])
                        if check_plateau("REVERT_TIMEOUT"):
                            break
                        continue
                    if st == "ORACLE_FAIL":
                        log(f"REVERT_ORACLE: {b_err}")
                        git_revert(target_rel)
                        append_tsv_row(results_path, [ts, iter_idx, "REVERT_ORACLE", "-", "-", "-", "-", cand_vgpr, cand_total_spill, f"{tag_prefix}{summary} | {b_err}"])
                        if check_plateau("REVERT_ORACLE"):
                            break
                        continue
                    if st != "OK":
                        log(f"REVERT_ORACLE (runtime error): {b_err}")
                        git_revert(target_rel)
                        append_tsv_row(results_path, [ts, iter_idx, "REVERT_ORACLE", "-", "-", "-", "-", cand_vgpr, cand_total_spill, f"{tag_prefix}{summary} | {b_err[:120]}"])
                        if check_plateau("REVERT_ORACLE"):
                            break
                        continue

                    # 4. KEEP / REVERT
                    gm_pct, per_t_pct = gmean_speedup_pct(b_med, c_med)
                    min_t_pct = min(per_t_pct.values()) if per_t_pct else -999.0
                    per_t_str = " ".join(f"T={T}:{per_t_pct[T]:+.2f}%" for T in sorted(per_t_pct))
                    gbps_str = "/".join(f"{T}:{c_bw[T]:.1f}" for T in sorted(c_bw))

                    if gm_pct > args.min_speedup_pct and min_t_pct >= -args.max_regress_pct:
                        log(f"KEEP! gmean={gm_pct:+.2f}% ({per_t_str}) [min>{args.min_speedup_pct}%, worst>=-{args.max_regress_pct}%]")
                        shutil.copy2(cand_exe, best_exe)
                        base_vgpr = cand_vgpr
                        base_max_spill = cand_max_spill
                        base_total_spill = cand_total_spill
                        base_isa_tbl = cand_isa_tbl
                        check_plateau("KEEP")
                        if not args.no_commit:
                            ck_ok, ck_msg = git_commit_keep(target_rel, iter_idx, gm_pct, summary, cur_target)
                            log(f"git commit: {'OK' if ck_ok else 'FAIL'} ({ck_msg})")
                        append_tsv_row(
                            results_path,
                            [ts, iter_idx, "KEEP", fmt_shape_us(b_med), fmt_shape_us(c_med), f"{gm_pct:+.2f}", gbps_str, cand_vgpr, cand_total_spill, f"{tag_prefix}{summary} | {per_t_str}"],
                        )
                    else:
                        log(f"REVERT_SLOW: gmean={gm_pct:+.2f}% ({per_t_str})")
                        git_revert(target_rel)
                        append_tsv_row(
                            results_path,
                            [ts, iter_idx, "REVERT_SLOW", fmt_shape_us(b_med), fmt_shape_us(c_med), f"{gm_pct:+.2f}", gbps_str, cand_vgpr, cand_total_spill, f"{tag_prefix}{summary} | {per_t_str}"],
                        )
                        if check_plateau("REVERT_SLOW"):
                            break

            if not any_ran:
                log("ERROR: no runnable targets in campaign (all skipped as protected).")
                return 1
        except KeyboardInterrupt:
            log("Interrupted by user; reverting any uncommitted target edits and shutting down server.")
            git_checkout_all()
            return 130
        finally:
            srv.stop()

    log(f"RSI loop finished. Results written to {results_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
