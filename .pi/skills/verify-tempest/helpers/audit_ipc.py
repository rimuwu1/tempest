"""IPC contract audit: desktop/ui/app.js <-> desktop/src-tauri/src/main.rs.

Checks:
 1. Every invoke("...") + top-level arg keys (multiline, shorthand, nested-aware).
 2. Every #[tauri::command] fn name + params (excluding State/AppHandle/Window),
    plus tauri::generate_handler![] registrations.
 3. Tauri v2 casing: default converts Rust snake_case -> camelCase unless
    #[tauri::command(rename_all = "snake_case")] (or other rename_all) present.
 4. listen("...") in app.js vs .emit("...") in main.rs + core/.
 5. $("...") IDs in app.js vs id="..." in index.html (minus .id = "..." dynamic).

Repo root is discovered by walking up from this file looking for
desktop/ui/app.js and desktop/src-tauri/src/main.rs (no personal paths).
Usage: python .pi/skills/verify-tempest/helpers/audit_ipc.py [--root <repo>]
Exit 0 if no REAL mismatches, 1 otherwise. Prints full inventory.
"""
import argparse
import pathlib
import re
import sys


def find_repo_root(explicit=None):
    if explicit:
        root = pathlib.Path(explicit).resolve()
        if (root / "desktop/ui/app.js").is_file():
            return root
        raise SystemExit(f"--root {root} does not contain desktop/ui/app.js")
    here = pathlib.Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "desktop/ui/app.js").is_file() and (
            parent / "desktop/src-tauri/src/main.rs"
        ).is_file():
            return parent
    raise SystemExit(
        "repo root not found: walk up from this file looking for "
        "desktop/ui/app.js + desktop/src-tauri/src/main.rs"
    )


def snake_to_camel(s):
    parts = s.split("_")
    return parts[0] + "".join(p[:1].upper() + p[1:] for p in parts[1:] if p)


def find_matching(text, start, open_c, close_c):
    depth = 0
    for i in range(start, len(text)):
        if text[i] == open_c:
            depth += 1
        elif text[i] == close_c:
            depth -= 1
            if depth == 0:
                return i
    raise ValueError(f"unmatched {open_c} at {start}")


def split_top_level(s, sep=","):
    # Track (), [], {}, <> so State<'_, AppState>, Vec<(u32, String)> and
    # Option<String> commas do not split. Only '"' and '`' open a string:
    # a lone `'` is a Rust lifetime (e.g. `'_`), not a string delimiter.
    parts, depth, adepth, cur, in_str = [], 0, 0, "", None
    for ch in s:
        if in_str:
            cur += ch
            if ch == in_str:
                in_str = None
            continue
        if ch in '"`':
            in_str = ch
            cur += ch
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "<":
            adepth += 1
        elif ch == ">":
            adepth = max(0, adepth - 1)
        if ch == sep and depth == 0 and adepth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur)
    return parts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=None, help="repo root (auto-discovered if omitted)")
    args = ap.parse_args()
    root = find_repo_root(args.root)
    js_path = root / "desktop/ui/app.js"
    html_path = root / "desktop/ui/index.html"
    rs_path = root / "desktop/src-tauri/src/main.rs"
    core_dir = root / "desktop/src-tauri/src/core"

    # ---------- 1. JS invoke() ----------
    js = js_path.read_text(encoding="utf-8")
    invokes = []  # (line, cmd, [keys])
    for m in re.finditer(r'\binvoke\s*\(\s*(["\'])([^"\']+)\1', js):
        line = js.count("\n", 0, m.start()) + 1
        pos = m.end()
        while pos < len(js) and js[pos] in " \t\r\n":
            pos += 1
        keys = []
        if pos < len(js) and js[pos] == ",":
            pos += 1
            while pos < len(js) and js[pos] in " \t\r\n":
                pos += 1
            if pos < len(js) and js[pos] == "{":
                end = find_matching(js, pos, "{", "}")
                for part in split_top_level(js[pos + 1 : end]):
                    km = re.match(
                        r'\s*(?:"([^"]+)"|\'([^\']+)\'|([A-Za-z_$][\w$]*))', part
                    )
                    if km:
                        keys.append(next(g for g in km.groups() if g is not None))
        invokes.append((line, m.group(2), keys))

    # ---------- 2. Rust commands ----------
    rs = rs_path.read_text(encoding="utf-8")
    commands = {}
    for m in re.finditer(
        r'#\[tauri::command(?:\(([^)]*)\))?\]\s*(?:#\[[^\]]+\]\s*)*'
        r"(?:pub\s+)?(?:async\s+)?fn\s+(\w+)\s*\(",
        rs,
    ):
        rename_all = None
        if m.group(1):
            rm = re.search(r'rename_all\s*=\s*"([^"]+)"', m.group(1))
            if rm:
                rename_all = rm.group(1)
        close_paren = find_matching(rs, m.end() - 1, "(", ")")
        sig = rs[m.end() : close_paren]
        params = []
        for part in split_top_level(sig):
            part = part.strip()
            if not part:
                continue
            pm = re.match(r"(?:mut\s+)?([A-Za-z_]\w*)\s*:\s*(.+)$", part, re.S)
            if not pm:
                continue
            pname, ptype = pm.group(1), pm.group(2).strip()
            if (
                pname in ("app", "state", "window")
                or "State" in ptype
                or "AppHandle" in ptype
                or re.search(r"\bWindow\b", ptype)
            ):
                continue
            params.append((pname, ptype))
        commands[m.group(2)] = {
            "params": params,
            "rename_all": rename_all,
            "line": rs.count("\n", 0, m.start()) + 1,
        }

    handler = set()
    hm = re.search(r"generate_handler!\s*\[([^\]]+)\]", rs, re.S)
    if hm:
        handler = {name.strip() for name in hm.group(1).split(",") if name.strip()}

    # ---------- 3. casing ----------
    def expected_js_name(rust_name, rename_all):
        if rename_all == "snake_case":
            return rust_name
        if rename_all == "camelCase":
            return snake_to_camel(rust_name)
        if rename_all == "PascalCase":
            return (
                rust_name[:1].upper() + rust_name[1:]
                if "_" not in rust_name
                else "".join(p[:1].upper() + p[1:] for p in rust_name.split("_"))
            )
        if rename_all == "SCREAMING_SNAKE_CASE":
            return rust_name.upper()
        if rename_all == "kebab-case":
            return rust_name.replace("_", "-")
        # Tauri v2 default: snake_case -> camelCase
        return snake_to_camel(rust_name)

    problems = []
    print("=== COMMANDS (Rust) ===")
    for name in sorted(commands):
        c = commands[name]
        print(
            f"  {name} (main.rs:{c['line']}) rename_all={c['rename_all']!r} "
            f"params={[(p, expected_js_name(p, c['rename_all'])) for p, _ in c['params']]} "
            f"registered={name in handler}"
        )
    print("=== INVOKES (JS) ===")
    for line, cmd, keys in invokes:
        print(f"  app.js:{line} invoke({cmd!r}, keys={keys})")
        if cmd not in commands:
            problems.append(
                f"INVOKE-UNDEFINED app.js:{line} '{cmd}' has no #[tauri::command] fn"
            )
            continue
        if cmd not in handler:
            problems.append(
                f"INVOKE-UNREGISTERED app.js:{line} '{cmd}' not in generate_handler!"
            )
        c = commands[cmd]
        exp = {expected_js_name(p, c["rename_all"]): (p, t) for p, t in c["params"]}
        for k in keys:
            if k not in exp:
                problems.append(
                    f"CASING/ARG app.js:{line} {cmd}: JS key {k!r} not expected; "
                    f"expected {sorted(exp)} (Rust params {c['params']}, "
                    f"rename_all={c['rename_all']!r})"
                )
        if keys:  # only arg-bearing calls audited for missing non-Option params
            for exp_name, (rust_name, ptype) in exp.items():
                if exp_name not in keys and not ptype.startswith("Option"):
                    problems.append(
                        f"MISSING-ARG app.js:{line} {cmd}: non-Option Rust param "
                        f"{rust_name!r} (expected JS {exp_name!r}) not passed"
                    )
    for name in sorted(set(commands) - handler):
        problems.append(
            f"UNREGISTERED command fn {name} (main.rs:{commands[name]['line']}) "
            "not in generate_handler!"
        )
    for name in sorted(handler - set(commands)):
        problems.append(
            f"generate_handler! lists {name} but no #[tauri::command] fn found"
        )

    # ---------- 4. events ----------
    listens = [
        (js.count("\n", 0, m.start()) + 1, m.group(2))
        for m in re.finditer(r'\blisten\s*\(\s*(["\'])([^"\']+)\1', js)
    ]
    emits = []
    for path in [rs_path, *sorted(core_dir.glob("*.rs"))]:
        txt = path.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r'\.emit\s*\(\s*(["\'])([^"\']+)\1', txt):
            emits.append(
                (str(path.relative_to(root)), txt.count("\n", 0, m.start()) + 1, m.group(2))
            )
    print("=== EVENTS ===")
    print("  listen:", listens)
    print("  emit:  ", emits)
    listen_names = {n for _, n in listens}
    emit_names = {n for _, _, n in emits}
    for _, n in listens:
        if n not in emit_names:
            problems.append(
                f"EVENT-LISTEN-NO-EMIT {n!r} listened in app.js but never .emit() "
                "in main.rs/core/"
            )
    for _, _, n in emits:
        if n not in listen_names:
            print(f"  NOTE emit {n!r} has no JS listen() (may be intentional)")

    # ---------- 5. DOM IDs ----------
    html = html_path.read_text(encoding="utf-8")
    html_ids = set(re.findall(r'id="([^"]+)"', html))
    dynamic = {v for _, v in re.findall(r'\.id\s*=\s*(["\'])([^"\']+)\1', js)}
    print("=== DOM IDs ===")
    print(f"  html ids ({len(html_ids)}): {sorted(html_ids)}")
    print(f"  dynamic .id assignments: {sorted(dynamic)}")
    seen = {}
    for m in re.finditer(r'\$\(\s*(["\'])([^"\']+)\1\s*\)', js):
        seen.setdefault(m.group(2), []).append(js.count("\n", 0, m.start()) + 1)
    for id_, lines in sorted(seen.items()):
        if id_ not in html_ids and id_ not in dynamic:
            problems.append(
                f"DOM-ID-MISSING app.js:{lines[0]} $({id_!r}) not in index.html "
                "nor dynamically assigned"
            )
        else:
            print(
                f"  $({id_!r}) lines={lines} "
                f"{'(dynamic)' if id_ in dynamic and id_ not in html_ids else ''}"
            )

    print()
    if problems:
        print(f"=== {len(problems)} PROBLEM(S) ===")
        for p in problems:
            print("  FAIL:", p)
        return 1
    print("=== NO IPC/EVENT/DOM MISMATCHES ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
