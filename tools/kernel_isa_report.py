#!/usr/bin/env python3
"""Compile hot HIP .cu files for RDNA3/RDNA4 (gfx1100 / gfx1201) and report
kernel resource usage: VGPRs, SGPRs, LDS bytes, scratch spill bytes, and est. waves/SIMD.

Usage:
    python tools/kernel_isa_report.py --arch gfx1201
    python tools/kernel_isa_report.py --arch gfx1100 src/prefill/i8_gemm.cu
"""
from __future__ import annotations

import argparse
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

DEFAULT_FILES = [
    "src/prefill/i8_gemm.cu",
    "src/prefill/moe_fp4.cu",
    "src/models/qwen4exp/kernels/dec_moe_vram.cu",
    "src/models/qwen4exp/kernels/qsa_prompt_union.cu",
    "src/models/qwen4exp/kernels/hc_fp8_mix.cu",
]

# RDNA3 (gfx1100) and RDNA4 (gfx1201) Wave32 hardware limits (per SIMD32, 4 SIMD/WGP):
# - 1536 VGPRs per SIMD (physical file), max 16 waves/SIMD
# - RDNA3 VGPR alloc granularity: 24 (wave32); RDNA4: 24 (wave32)
# - Wait: max 256 VGPRs/thread; LDS max 64 KiB per CU / 128 KiB per WGP.
ARCH_SPECS = {
    "gfx1100": {"vgprs_per_simd": 1536, "vgpr_gran": 24, "max_waves_per_simd": 16, "lds_per_wgp": 131072},
    "gfx1101": {"vgprs_per_simd": 1536, "vgpr_gran": 24, "max_waves_per_simd": 16, "lds_per_wgp": 131072},
    "gfx1102": {"vgprs_per_simd": 1536, "vgpr_gran": 24, "max_waves_per_simd": 16, "lds_per_wgp": 131072},
    "gfx1200": {"vgprs_per_simd": 1536, "vgpr_gran": 24, "max_waves_per_simd": 16, "lds_per_wgp": 131072},
    "gfx1201": {"vgprs_per_simd": 1536, "vgpr_gran": 24, "max_waves_per_simd": 16, "lds_per_wgp": 131072},
}


@dataclass
class KernelInfo:
    file: str
    symbol: str
    name: str
    vgprs: int
    sgprs: int
    lds_bytes: int
    scratch_bytes: int
    wavefront: int
    wg_size: int
    waves_per_simd: int
    source: str


def demangle_name(sym: str) -> str:
    # Strip .kd suffix if present
    s = sym[:-3] if sym.endswith(".kd") else sym
    # Quick readable shortening via llvm-cxxfilt if available, else regex cleanup
    return s


def find_toolchain() -> tuple[str, pathlib.Path | None, str | None]:
    # Prefer repo's .rocm-win devel SDK (matches build-rdna4 exactly: Clang 24)
    rocm_candidates = [
        REPO_ROOT.parent / ".rocm-win" / "Lib" / "site-packages" / "_rocm_sdk_devel",
    ]
    env_rocm = os.environ.get("ROCM_PATH") or os.environ.get("HIP_PATH")
    if env_rocm:
        rocm_candidates.insert(0, pathlib.Path(env_rocm))
    for rocm in rocm_candidates:
        if not rocm.exists():
            continue
        clangpp = rocm / "lib" / "llvm" / "bin" / ("clang++.exe" if os.name == "nt" else "clang++")
        hipcc = rocm / "bin" / ("hipcc.exe" if os.name == "nt" else "hipcc")
        cxxfilt = rocm / "lib" / "llvm" / "bin" / ("llvm-cxxfilt.exe" if os.name == "nt" else "llvm-cxxfilt")
        if hipcc.exists():
            return str(hipcc), rocm, str(cxxfilt) if cxxfilt.exists() else shutil.which("llvm-cxxfilt")
        if clangpp.exists():
            return str(clangpp), rocm, str(cxxfilt) if cxxfilt.exists() else shutil.which("llvm-cxxfilt")
    for name in ("hipcc", "clang++"):
        w = shutil.which(name)
        if w:
            return w, None, shutil.which("llvm-cxxfilt")
    raise FileNotFoundError("Could not find hipcc or clang++ in .rocm-win, ROCM_PATH, or PATH")


def est_waves_per_simd(arch: str, vgprs: int, lds_bytes: int, wg_size: int, wavefront: int) -> int:
    spec = ARCH_SPECS.get(arch, ARCH_SPECS["gfx1201"])
    vgpr_gran = spec["vgpr_gran"]
    if wavefront == 64:
        vgprs_per_simd = spec["vgprs_per_simd"] // 2
        vgpr_gran = max(12, vgpr_gran // 2)
    else:
        vgprs_per_simd = spec["vgprs_per_simd"]
    alloc_vgpr = max(vgpr_gran, math.ceil(max(vgprs, 1) / vgpr_gran) * vgpr_gran)
    w_vgpr = min(spec["max_waves_per_simd"], vgprs_per_simd // alloc_vgpr)
    # LDS cap per WGP (4 SIMD32 per WGP) if both lds and wg_size are known
    if lds_bytes > 0 and wg_size > 0:
        lds_alloc = math.ceil(lds_bytes / 512) * 512
        max_wgs_wgp = max(1, spec["lds_per_wgp"] // lds_alloc)
        waves_per_wg = max(1, math.ceil(wg_size / wavefront))
        # Divide across 4 SIMDs (for WGP mode, RDNA3/4 share 128 KiB across 4 SIMD32s)
        w_lds = max(1, (max_wgs_wgp * waves_per_wg) // 4)
        return min(w_vgpr, w_lds)
    return w_vgpr


def parse_amdhsa_yaml(asm_text: str, rel_file: str, arch: str) -> list[KernelInfo]:
    kernels: list[KernelInfo] = []
    # Match .amdgpu_metadata ... .end_amdgpu_metadata
    m = re.search(r"\.amdgpu_metadata\s*(.*?)\.end_amdgpu_metadata", asm_text, re.DOTALL)
    if not m:
        return kernels
    meta = m.group(1)
    # Split each kernel block starting at "  - .args:" or "  - .group_segment_fixed_size:"
    idx = meta.find("amdhsa.kernels:")
    if idx < 0:
        return kernels
    ksec = meta[idx:]
    blocks = re.split(r"\n  - ", ksec)
    for blk in blocks[1:]:
        # Extract fields with regex (no PyYAML dependency required)
        def get_int(key: str, default: int = 0) -> int:
            mm = re.search(rf"^\s*{re.escape(key)}:\s*(\d+)\s*$", blk, re.MULTILINE)
            return int(mm.group(1)) if mm else default

        def get_str(key: str, default: str = "") -> str:
            mm = re.search(rf"^\s*{re.escape(key)}:\s*['\"]?([^\s'\"]+)['\"]?\s*$", blk, re.MULTILINE)
            return mm.group(1) if mm else default

        sym = get_str(".symbol") or get_str(".name")
        if not sym:
            continue
        vgprs = get_int(".vgpr_count")
        sgprs = get_int(".sgpr_count")
        lds = get_int(".group_segment_fixed_size")
        scratch = get_int(".private_segment_fixed_size")
        wf = get_int(".wavefront_size", 32)
        wg = get_int(".max_flat_workgroup_size", 0)
        wps = est_waves_per_simd(arch, vgprs, lds, wg, wf)
        kernels.append(
            KernelInfo(
                file=rel_file,
                symbol=sym,
                name=sym,
                vgprs=vgprs,
                sgprs=sgprs,
                lds_bytes=lds,
                scratch_bytes=scratch,
                wavefront=wf,
                wg_size=wg,
                waves_per_simd=wps,
                source="yaml",
            )
        )
    return kernels


def parse_rpass(stderr_text: str, rel_file: str, arch: str) -> list[KernelInfo]:
    """Fallback parser for clang -Rpass-analysis=kernel-resource-usage remarks."""
    out: list[KernelInfo] = []
    cur: dict[str, int | str] = {}
    for line in stderr_text.splitlines():
        if "remark:" in line and "kernel-resource-usage" in line:
            mm = re.search(r"function name:\s*(\S+)", line)
            if mm:
                if cur.get("sym"):
                    v = int(cur.get("vgprs", 0))
                    s = int(cur.get("sgprs", 0))
                    l = int(cur.get("lds", 0))
                    sc = int(cur.get("scratch", 0))
                    out.append(KernelInfo(rel_file, str(cur["sym"]), str(cur["sym"]), v, s, l, sc, 32, 0,
                                          est_waves_per_simd(arch, v, l, 0, 32), "rpass"))
                cur = {"sym": mm.group(1)}
        if not cur:
            continue
        for pat, key in [
            (r"TotalNumVgprs:\s*(\d+)", "vgprs"),
            (r"TotalNumSgprs:\s*(\d+)", "sgprs"),
            (r"LDSByteSize:\s*(\d+)", "lds"),
            (r"ScratchSize.*:\s*(\d+)", "scratch"),
        ]:
            mm = re.search(pat, line)
            if mm:
                cur[key] = int(mm.group(1))
    if cur.get("sym"):
        v = int(cur.get("vgprs", 0))
        s = int(cur.get("sgprs", 0))
        l = int(cur.get("lds", 0))
        sc = int(cur.get("scratch", 0))
        out.append(KernelInfo(rel_file, str(cur["sym"]), str(cur["sym"]), v, s, l, sc, 32, 0,
                              est_waves_per_simd(arch, v, l, 0, 32), "rpass"))
    return out


def demangle_batch(cxxfilt: str | None, items: list[KernelInfo]) -> None:
    if not cxxfilt or not items:
        return
    syms = [k.symbol[:-3] if k.symbol.endswith(".kd") else k.symbol for k in items]
    try:
        r = subprocess.run([cxxfilt], input="\n".join(syms) + "\n", text=True, capture_output=True, timeout=10)
        if r.returncode == 0:
            lines = r.stdout.splitlines()
            if len(lines) == len(items):
                for k, d in zip(items, lines):
                    # Strip leading namespaces for readability while keeping template args
                    d = d.replace("basalt::kernels::", "").replace("basalt::prefill::", "").replace("(anonymous namespace)::", "")
                    k.name = d
    except Exception:
        pass


def ensure_msvc_env() -> dict[str, str]:
    env = os.environ.copy()
    if os.name != "nt" or env.get("INCLUDE"):
        return env
    for vs in [
        r"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    ]:
        if pathlib.Path(vs).exists():
            r = subprocess.run(
                f'call "{vs}" >nul && set',
                shell=True, text=True, capture_output=True, timeout=30,
            )
            if r.returncode == 0:
                for line in r.stdout.splitlines():
                    if "=" in line:
                        k, v = line.split("=", 1)
                        if k:
                            env[k] = v
                return env
    return env


def compile_and_parse(compiler: str, rocm: pathlib.Path | None, arch: str, cu_path: pathlib.Path, keep_s: pathlib.Path | None, env: dict[str, str]) -> tuple[list[KernelInfo], str]:
    rel = str(cu_path.relative_to(REPO_ROOT)).replace("\\", "/") if cu_path.is_relative_to(REPO_ROOT) else str(cu_path)
    with tempfile.TemporaryDirectory(prefix="tempest_isa_") as tmp:
        out_s = (keep_s / f"{cu_path.stem}.{arch}.s") if keep_s else (pathlib.Path(tmp) / f"{cu_path.stem}.{arch}.s")
        cmd = [
            compiler,
            "-x", "hip",
            "-O3",
            "-DNDEBUG",
            "-std=c++20",
            "--cuda-device-only",
            "-S",
            "-Rpass-analysis=kernel-resource-usage",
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
        # hipcc invokes clang with --driver-mode=g++, which ignores MSVC's INCLUDE env var
        # unless the MSVC/Windows SDK dirs are passed explicitly as -isystem.
        if os.name == "nt":
            for inc in env.get("INCLUDE", "").split(";"):
                inc = inc.strip()
                if inc and pathlib.Path(inc).exists():
                    cmd.extend(["-isystem", inc])
        cmd.extend(["-o", str(out_s), str(cu_path)])
        r = subprocess.run(cmd, text=True, capture_output=True, env=env)
        if r.returncode != 0 or not out_s.exists():
            # Fallback for hipcc wrapper emitting a bundle or rejecting --cuda-device-only
            return [], f"FAILED ({r.returncode}) for {rel}:\n{r.stderr[-1500:]}"
        asm_text = out_s.read_text(encoding="utf-8", errors="replace")
        kernels = parse_amdhsa_yaml(asm_text, rel, arch)
        if not kernels:
            kernels = parse_rpass(r.stderr, rel, arch)
        return kernels, ""


def short_name(s: str, max_len: int = 62) -> str:
    # Remove parameter list after first '(' to keep table compact & readable
    paren = s.find("(")
    head = s[:paren] if paren > 0 else s
    if len(head) <= max_len:
        return head
    return head[: max_len - 3] + "..."


def print_table(arch: str, rows: list[KernelInfo], spills_only: bool) -> None:
    shown = [r for r in rows if r.scratch_bytes > 0] if spills_only else rows
    shown.sort(key=lambda r: (-(r.scratch_bytes > 0), -r.scratch_bytes, -r.vgprs, r.file, r.name))
    print(f"\n=== AMDGPU Kernel Resource Report: {arch} ({len(shown)} kernels shown / {len(rows)} total) ===")
    hdr = f"{'File':<28} {'Kernel':<62} {'VGPR':>5} {'SGPR':>5} {'LDS':>7} {'Spill':>7} {'W/SIMD':>6} {'Flag'}"
    print(hdr)
    print("-" * len(hdr))
    spill_count = 0
    for r in shown:
        flag = "SPILL!" if r.scratch_bytes > 0 else ""
        if r.scratch_bytes > 0:
            spill_count += 1
        fname = pathlib.Path(r.file).name
        print(
            f"{fname:<28} {short_name(r.name):<62} {r.vgprs:>5} {r.sgprs:>5} "
            f"{r.lds_bytes:>7} {r.scratch_bytes:>7} {r.waves_per_simd:>6} {flag}"
        )
    print(f"Summary ({arch}): {len(rows)} kernels, {spill_count} spilling (>0 scratch bytes)")


def main() -> int:
    ap = argparse.ArgumentParser(description="RDNA3/RDNA4 HIP kernel resource & scratch-spill reporter")
    ap.add_argument("--arch", default="gfx1201", help="Target AMDGPU arch (e.g. gfx1201, gfx1100)")
    ap.add_argument("--spills-only", action="store_true", help="Only print kernels with scratch spill > 0")
    ap.add_argument("--keep-asm", type=pathlib.Path, default=None, help="Optional directory to save generated .s files")
    ap.add_argument("files", nargs="*", help="HIP .cu files (defaults to top 5 hot kernels)")
    args = ap.parse_args()

    compiler, rocm, cxxfilt = find_toolchain()
    env = ensure_msvc_env()
    if args.keep_asm:
        args.keep_asm.mkdir(parents=True, exist_ok=True)
    targets = [pathlib.Path(f) if pathlib.Path(f).is_absolute() else (REPO_ROOT / f) for f in (args.files or DEFAULT_FILES)]
    all_rows: list[KernelInfo] = []
    errors: list[str] = []
    for p in targets:
        if not p.exists():
            errors.append(f"MISSING: {p}")
            continue
        rows, err = compile_and_parse(compiler, rocm, args.arch, p, args.keep_asm, env)
        if err:
            errors.append(err)
        else:
            demangle_batch(cxxfilt, rows)
            all_rows.extend(rows)

    print_table(args.arch, all_rows, args.spills_only)
    if errors:
        print("\nErrors:", file=sys.stderr)
        for e in errors:
            print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
