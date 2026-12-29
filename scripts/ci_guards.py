#!/usr/bin/env python3
"""Automated repository lint guards for rimuwu1/tempest.

Checks:
1. No hardcoded personal paths (e.g. C:\\Users\\...) in tracked source under src/, include/, desktop/.
2. No per-poll reqwest::Client::builder() / ::new() outside a OnceLock singleton.
3. No dynamic innerHTML assignments in desktop/ui/app.js.
4. TEMPEST_FORK.md preserves protected hot-path markers (6afbcf6, ea88fb3) and blocklist.
5. No stale launcher/ references in desktop/ or README.md.
"""

from __future__ import annotations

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
LAUNCHER_REF_RE = re.compile(r"\blauncher/")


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


def main() -> int:
    checks = [
        ("personal paths", check_personal_paths),
        ("reqwest singletons", check_reqwest_singletons),
        ("no innerHTML in app.js", check_no_inner_html),
        ("TEMPEST_FORK.md markers", check_tempest_fork_ledger),
        ("no stale launcher/ refs", check_no_stale_launcher_refs),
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
