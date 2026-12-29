#!/usr/bin/env python3
"""Automated repository lint guards for rimuwu1/tempest.

Checks:
1. No hardcoded personal paths (e.g. C:\\Users\\...) in tracked source under src/, include/, desktop/.
2. No per-poll reqwest::Client::builder() / ::new() outside a OnceLock singleton.
3. No dynamic innerHTML assignments in desktop/ui/app.js.
4. TEMPEST_FORK.md preserves protected hot-path markers (6afbcf6, ea88fb3) and blocklist.
5. No stale launcher/ references in desktop/ or README.md.
6. No blocklisted SHAs merged as ancestors or referenced in new non-doc, non-revert commits.
7. No forbidden regression patterns reintroduced (ld_k/ld_ks, __builtin_nontemporal_load, decode8_q4).
8. Protected 6afbcf6 Windows HIP spinlock/doorbell guards remain present.
"""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

TEXT_EXTS = {
    ".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp",
    ".rs", ".toml", ".json", ".js", ".mjs", ".ts", ".css", ".html", ".md", ".py", ".ps1",
}

PERSONAL_PATH_RE = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+", re.IGNORECASE)
REQWEST_CTOR_RE = re.compile(r"reqwest::Client::(new|builder)\s*\(")
INNER_HTML_RE = re.compile(r"\.innerHTML\s*=")
LAUNCHER_REF_RE = re.compile(r"(?<![A-Za-z0-9_-])launcher/")

# Commit on fork/main where SHA message scanning begins (avoids matching historical reverted commits).
BLOCKLIST_EPOCH = "990b75a2f"

# Blocklisted SHAs that historically landed on main before being reverted (sha -> revert sha).
HISTORICAL_REVERTED_SHAS: dict[str, str] = {
    "edac3dbe2": "05e4b3139",
}

# Synced with TEMPEST_FORK.md "## Do-Not-Port Blocklist".
BLOCKLISTED_SHAS: dict[str, str] = {
    "dab75a331": "Basalt Phase 1 pacing / kSlice 4->2 regression",
    "edac3dbe2": "Tempest Phase 2 dynamic batch_plan.hpp throttling regression",
    "5a39e09": "Caldera Spec=32 -6.5% regression",
    "4966052": "Caldera Spec=32 -6.5% regression",
    "d86a5ef": "Caldera Wave32 INT8 WMMA MMQ prefill -32.3% regression",
    "6651e24": "Caldera Wave32 INT8 WMMA Q8_0 decode regression",
    "6a4b452": "Caldera RDNA4 decode VGPR-split/gr_stream16/q8_gemv regression family",
    "305cce563": "Basalt gfx1201 __builtin_nontemporal_load in expert_tile.cuh regression",
    "f199846": "Caldera diffusion/TTS/ASR early CPU-matmul scaffolding",
    "4078452": "Caldera diffusion/TTS/ASR early CPU-matmul scaffolding",
    "32d6ccb": "Caldera diffusion/TTS/ASR early CPU-matmul scaffolding",
    "30f3ed3": "Caldera diffusion/TTS/ASR early CPU-matmul scaffolding",
}

FORBIDDEN_PATTERNS: list[tuple[str, str, str]] = [
    (
        "src/models/museglimmer/kernels/stq_prompt_mxfp8.cu",
        r"\b(?:ld_k|ld_ks)\b",
        "anti-aliasing row-stride pad regressed gfx1201 prefill (-0.63% to -1.44%)",
    ),
    (
        "src/kernels/cuda/expert_tile.cuh",
        r"__builtin_nontemporal_load",
        "305cce563 gfx1201 equivalent regressed Qwen4 prefill (-4.3% to -5.9%)",
    ),
    (
        "src/models/qwen4exp/kernels/qsa_prompt_union.cu",
        r"\bdecode8_q4\b",
        "Batch H scalar decode8_q4 regressed prefill (-3.0% to -4.5%) and corrupted 240K output",
    ),
]

PROTECTED_6AFBCF6_GUARDS: list[tuple[str, list[str]]] = [
    ("src/models/qwen4exp/kernels/hc_fp8_mix.cu", [r"#if\s+!defined\(_WIN32\)"]),
    ("src/models/qwen4exp/kernels/shared_expert.cu", [r"#if\s+defined\(_WIN32\)"]),
    ("src/models/qwen4exp/kernels/dec_moe_vram.cu", [r"if\s*\(!coop\)"]),
    ("src/models/qwen4exp/kernels/dec_moe.cuh", [r"if\s*\(!coop\)\s*return\s+0;"]),
    ("src/models/qwen4exp/kernels/dec_moe_kernels.cuh", [r"\bdoorbell_store_release\b"]),
    ("src/kernels/cuda/elementwise.cu", [r"\bdoorbell_store_release\b"]),
    ("src/models/qwen4exp/decode/mtp/load.cpp", [r"\bhipHostMallocCoherent\b"]),
    ("src/models/qwen4exp/decode/verify/execution.cpp", [r"\bstore_fence\s*\("]),
    ("src/models/qwen4exp/kernels/native_router.cu", [r"\b__ATOMIC_ACQ_REL\b", r"\b__ATOMIC_RELEASE\b"]),
]


def tracked_files(*paths: str) -> list[pathlib.Path]:
    cmd = ["git", "ls-files", "--", *paths]
    out = subprocess.check_output(cmd, cwd=ROOT, text=True)
    files: list[pathlib.Path] = []
    for line in out.splitlines():
        p = ROOT / line.strip()
        if p.is_file() and p.suffix.lower() in TEXT_EXTS:
            files.append(p)
    return files


def check_personal_paths() -> list[str]:
    errs: list[str] = []
    for p in tracked_files("src/", "include/", "desktop/"):
        rel = p.relative_to(ROOT).as_posix()
        text = p.read_text(encoding="utf-8", errors="replace")
        for idx, line in enumerate(text.splitlines(), 1):
            if PERSONAL_PATH_RE.search(line):
                errs.append(f"[personal-path] {rel}:{idx}: {line.strip()}")
    return errs


def check_reqwest_singletons() -> list[str]:
    errs: list[str] = []
    for p in tracked_files("desktop/src-tauri/src/"):
        rel = p.relative_to(ROOT).as_posix()
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        for idx, line in enumerate(lines, 1):
            if REQWEST_CTOR_RE.search(line):
                # Require a OnceLock singleton within a small enclosing window.
                win_start = max(0, idx - 12)
                win_end = min(len(lines), idx + 4)
                window = "\n".join(lines[win_start:win_end])
                if "OnceLock" not in window:
                    errs.append(
                        f"[reqwest-leak] {rel}:{idx}: reqwest::Client constructor without OnceLock singleton"
                    )
    return errs


def check_no_inner_html() -> list[str]:
    errs: list[str] = []
    app_js = ROOT / "desktop" / "ui" / "app.js"
    if not app_js.is_file():
        return ["[missing-file] desktop/ui/app.js not found"]
    rel = app_js.relative_to(ROOT).as_posix()
    for idx, line in enumerate(app_js.read_text(encoding="utf-8").splitlines(), 1):
        if INNER_HTML_RE.search(line):
            errs.append(f"[xss-innerHTML] {rel}:{idx}: {line.strip()}")
    return errs


def check_tempest_fork_ledger() -> list[str]:
    errs: list[str] = []
    fork_md = ROOT / "TEMPEST_FORK.md"
    if not fork_md.is_file():
        return ["[fork-ledger] TEMPEST_FORK.md is missing"]
    text = fork_md.read_text(encoding="utf-8", errors="replace")
    for marker in ("6afbcf6", "ea88fb3"):
        if marker not in text:
            errs.append(f"[fork-ledger] TEMPEST_FORK.md missing protected marker '{marker}'")
    if not re.search(r"blocklist", text, re.IGNORECASE):
        errs.append("[fork-ledger] TEMPEST_FORK.md missing blocklist section")
    return errs


def check_no_stale_launcher_refs() -> list[str]:
    errs: list[str] = []
    targets = tracked_files("desktop/") + [ROOT / "README.md"]
    for p in targets:
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        for idx, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if LAUNCHER_REF_RE.search(line):
                errs.append(f"[stale-launcher] {rel}:{idx}: {line.strip()}")
    return errs


def _git_ok(*args: str) -> bool:
    return subprocess.run(
        ["git", *args], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    ).returncode == 0


def check_blocklisted_shas() -> list[str]:
    errs: list[str] = []
    # 1. Verify each blocklisted SHA stays documented in TEMPEST_FORK.md.
    fork_md = ROOT / "TEMPEST_FORK.md"
    fork_text = fork_md.read_text(encoding="utf-8", errors="replace") if fork_md.is_file() else ""
    for sha, reason in BLOCKLISTED_SHAS.items():
        if sha.lower() not in fork_text.lower():
            errs.append(f"[blocklist-drift] {sha} missing from TEMPEST_FORK.md ({reason})")
        # 2. Fail if a blocklisted commit is directly merged into HEAD history
        #    (for historically reverted commits, require the revert commit to remain an ancestor).
        if _git_ok("cat-file", "-e", f"{sha}^{{commit}}") and _git_ok("merge-base", "--is-ancestor", sha, "HEAD"):
            revert_sha = HISTORICAL_REVERTED_SHAS.get(sha)
            if revert_sha:
                if _git_ok("cat-file", "-e", f"{revert_sha}^{{commit}}") and not _git_ok(
                    "merge-base", "--is-ancestor", revert_sha, "HEAD"
                ):
                    errs.append(
                        f"[blocklist-revert-missing] {sha} is in history without revert {revert_sha} ({reason})"
                    )
            else:
                errs.append(f"[blocklist-ancestor] {sha} is an ancestor of HEAD ({reason})")

    # 3. Scan new non-doc, non-revert commits for cherry-pick / port references to blocklisted SHAs.
    base = os.environ.get("CI_GUARD_BASE", "").strip()
    rev_range = ""
    if base and _git_ok("cat-file", "-e", f"{base}^{{commit}}"):
        rev_range = f"{base}..HEAD"
    elif _git_ok("cat-file", "-e", f"{BLOCKLIST_EPOCH}^{{commit}}"):
        rev_range = f"{BLOCKLIST_EPOCH}..HEAD"

    if rev_range:
        commits = subprocess.check_output(
            ["git", "rev-list", "--no-merges", rev_range], cwd=ROOT, text=True
        ).splitlines()
        for commit in commits:
            subject = subprocess.check_output(
                ["git", "log", "-1", "--pretty=format:%s", commit], cwd=ROOT, text=True
            ).strip()
            if subject.startswith("Revert "):
                continue
            touched = [
                f.strip()
                for f in subprocess.check_output(
                    ["git", "show", "--name-only", "--pretty=format:", commit], cwd=ROOT, text=True
                ).splitlines()
                if f.strip()
            ]
            if touched and all(f.lower().endswith(".md") for f in touched):
                continue
            msg = subprocess.check_output(
                ["git", "log", "-1", "--pretty=format:%B", commit], cwd=ROOT, text=True
            )
            for sha, reason in BLOCKLISTED_SHAS.items():
                if re.search(rf"(?<![0-9a-f]){re.escape(sha)}[0-9a-f]*(?![0-9a-f])", msg, re.IGNORECASE):
                    errs.append(
                        f"[blocklist-commit] {commit[:9]} references blocklisted {sha} ({reason})"
                    )
    return errs


def check_forbidden_patterns() -> list[str]:
    errs: list[str] = []
    for rel, pattern, reason in FORBIDDEN_PATTERNS:
        p = ROOT / rel
        if not p.is_file():
            continue
        rx = re.compile(pattern)
        for idx, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if rx.search(line):
                errs.append(f"[forbidden-pattern] {rel}:{idx}: '{line.strip()}' ({reason})")
    return errs


def check_protected_6afbcf6_guards() -> list[str]:
    errs: list[str] = []
    for rel, patterns in PROTECTED_6AFBCF6_GUARDS:
        p = ROOT / rel
        if not p.is_file():
            errs.append(f"[6afbcf6-missing] {rel} is missing")
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        for pat in patterns:
            if not re.search(pat, text):
                errs.append(f"[6afbcf6-guard] {rel} missing required guard pattern: {pat}")
    return errs


def main() -> int:
    checks = [
        ("personal paths", check_personal_paths),
        ("reqwest singletons", check_reqwest_singletons),
        ("no innerHTML in app.js", check_no_inner_html),
        ("TEMPEST_FORK.md markers", check_tempest_fork_ledger),
        ("no stale launcher/ refs", check_no_stale_launcher_refs),
        ("blocklisted SHAs", check_blocklisted_shas),
        ("forbidden regression patterns", check_forbidden_patterns),
        ("protected 6afbcf6 guards", check_protected_6afbcf6_guards),
    ]
    all_errs: list[str] = []
    for name, fn in checks:
        errs = fn()
        if errs:
            print(f"FAIL: {name} ({len(errs)})")
            for e in errs:
                print(f"  {e}")
            all_errs.extend(errs)
        else:
            print(f"PASS: {name}")
    if all_errs:
        print(f"\nci_guards: {len(all_errs)} failure(s).")
        return 1
    print("\nci_guards: all checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
