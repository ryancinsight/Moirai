#!/usr/bin/env python3
"""Ratchet: every production `unsafe {` / `unsafe extern` block has a non-empty `// SAFETY: <reason>` comment.

Lexically strips comments, strings, raw strings, and char literals so matches
inside literals never satisfy or trigger the check. Tracks `#[cfg(test)]` /
`#[cfg(all(test, ...))]` per annotated item (brace-matched or `;`-terminated)
so production code following a mid-file test item is still scanned. Clears
pending `// SAFETY:` on each consumed `unsafe` block and across non-comment
statement boundaries (`;`, `{`, `}`) so one comment cannot excuse multiple
blocks.

Note: `unsafe fn` bodies are enforced via `unsafe_op_in_unsafe_fn = "deny"`
in `[workspace.lints.rust]`. `unsafe impl` and `unsafe` block safety comments
are enforced on Linux `--all-features` production targets via CI
`clippy::undocumented_unsafe_blocks`; `unsafe trait` safety docs require
`clippy::missing_safety_doc` and code review.

    python3 scripts/safety_ratchet.py          # list undocumented sites
    python3 scripts/safety_ratchet.py check    # exit 1 above BASELINE
"""
from __future__ import annotations

import os
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE = 0  # all production unsafe blocks documented; never raise above 0
EXCLUDED_TOP_DIRS = {".git", "benchmarks", "tests", "fuzz", "target", "docs", "scripts"}
EXCLUDED_SUBDIRS = {"tests", "benches", "examples"}
SAFETY_COMMENT = re.compile(r"//\s*SAFETY:\s*\S")
BLOCK_SAFETY = re.compile(r"\bSAFETY:\s*\S")
CFG_TEST_ATTR = re.compile(r"^#\s*\[\s*cfg\s*\(\s*(?:all\s*\(\s*)?test\b")


def is_excluded_dir(name: str, is_top: bool) -> bool:
    if is_top:
        return name in EXCLUDED_TOP_DIRS or name.endswith("_tests")
    return name in EXCLUDED_SUBDIRS or name.endswith("_tests")


def is_production_file(path: Path) -> bool:
    name = path.name
    return name.endswith(".rs") and name != "tests.rs" and not name.endswith("_tests.rs")


def scan_source(text: str) -> list[int]:
    """Return 1-based line numbers of undocumented `unsafe {` or `unsafe extern`."""
    n = len(text)
    i = 0
    line = 1
    brace_depth = 0
    pending_safety = False
    pending_cfg_test = False
    cfg_test_depths: list[int] = []  # brace depths entered by #[cfg(test)] items
    saw_unsafe = False
    saw_unsafe_extern = False
    sites: list[int] = []

    def skip_raw_string(pos: int, hashes: int) -> tuple[int, int]:
        added_lines = 0
        pos += hashes + 2  # skip r#*\"
        closer = '"' + "#" * hashes
        end = text.find(closer, pos)
        if end == -1:
            added_lines += text.count("\n", pos)
            return n, added_lines
        added_lines += text.count("\n", pos, end)
        return end + len(closer), added_lines

    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""

        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch in " \t\r":
            i += 1
            continue

        # Line comment
        if ch == "/" and nxt == "/":
            end = text.find("\n", i + 2)
            seg = text[i:] if end == -1 else text[i:end]
            if not cfg_test_depths and SAFETY_COMMENT.search(seg):
                pending_safety = True
            i = n if end == -1 else end
            continue

        # Block comment (nested in Rust)
        if ch == "/" and nxt == "*":
            start = i
            depth = 1
            i += 2
            while i < n and depth > 0:
                if text[i] == "\n":
                    line += 1
                if text[i] == "/" and i + 1 < n and text[i + 1] == "*":
                    depth += 1
                    i += 2
                elif text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            body = text[start + 2 : max(start + 2, i - 2)]
            if not cfg_test_depths and BLOCK_SAFETY.search(body):
                pending_safety = True
            continue

        # Raw / byte-raw string literal
        if (ch == "r" and (nxt == '"' or nxt == "#")) or (
            ch == "b" and nxt == "r" and i + 2 < n and text[i + 2] in '"#'
        ):
            j = i + (2 if ch == "b" else 1)
            hashes = 0
            while j + hashes < n and text[j + hashes] == "#":
                hashes += 1
            if j + hashes < n and text[j + hashes] == '"':
                new_i, dl = skip_raw_string(j, hashes)
                line += dl
                i = new_i
                continue

        # Normal / byte string literal
        if ch == '"' or (ch == "b" and nxt == '"'):
            i += 2 if ch == "b" else 1
            while i < n:
                c = text[i]
                if c == "\\":
                    if i + 1 < n and text[i + 1] == "\n":
                        line += 1
                    i += 2
                    continue
                if c == "\n":
                    line += 1
                if c == '"':
                    i += 1
                    break
                i += 1
            continue

        # Char literal (distinguished from lifetime by closing quote)
        if ch == "'" and i + 2 < n and (
            (nxt == "\\" and text[i + 2 : i + 12].find("'") != -1)
            or (nxt != "\\" and text[i + 2] == "'")
        ):
            i += 1
            while i < n:
                c = text[i]
                if c == "\\":
                    i += 2
                    continue
                if c == "\n":
                    line += 1
                if c == "'":
                    i += 1
                    break
                i += 1
            continue

        # Outer attribute check for #[cfg(test)] (skip quoted strings inside)
        if ch == "#" and nxt == "[":
            scan_pos = i + 2
            bdepth = 1
            while scan_pos < n and bdepth > 0:
                c = text[scan_pos]
                if c == '"':
                    scan_pos += 1
                    while scan_pos < n:
                        if text[scan_pos] == "\\":
                            scan_pos += 2
                            continue
                        if text[scan_pos] == '"':
                            scan_pos += 1
                            break
                        scan_pos += 1
                    continue
                if c == "[":
                    bdepth += 1
                elif c == "]":
                    bdepth -= 1
                scan_pos += 1
            if bdepth == 0:
                attr_text = text[i:scan_pos]
                if CFG_TEST_ATTR.search(attr_text):
                    pending_cfg_test = True
                line += attr_text.count("\n")
                i = scan_pos
                continue
            i += 2
            continue

        if ch == "{":
            if not cfg_test_depths and (saw_unsafe or saw_unsafe_extern):
                if not pending_safety:
                    sites.append(line)
                pending_safety = False
            saw_unsafe = False
            saw_unsafe_extern = False
            brace_depth += 1
            if pending_cfg_test:
                cfg_test_depths.append(brace_depth)
                pending_cfg_test = False
            pending_safety = False
            i += 1
            continue

        if ch == "}":
            if cfg_test_depths and brace_depth == cfg_test_depths[-1]:
                cfg_test_depths.pop()
            brace_depth = max(0, brace_depth - 1)
            pending_cfg_test = False
            saw_unsafe = False
            saw_unsafe_extern = False
            pending_safety = False
            i += 1
            continue

        if ch in ";,":
            pending_cfg_test = False
            saw_unsafe = False
            saw_unsafe_extern = False
            if ch == ";":
                pending_safety = False
            i += 1
            continue

        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (text[i].isalnum() or text[i] == "_"):
                i += 1
            word = text[start:i]
            if not cfg_test_depths:
                if word == "unsafe":
                    saw_unsafe = True
                    saw_unsafe_extern = False
                elif saw_unsafe and word == "extern":
                    saw_unsafe_extern = True
                    saw_unsafe = False
                elif (saw_unsafe or saw_unsafe_extern) and word in ("fn", "trait", "impl"):
                    saw_unsafe = False
                    saw_unsafe_extern = False
                    pending_safety = False
                elif saw_unsafe_extern:
                    pass  # allow ABI identifier before string/brace
                elif word not in ("async", "move", "const"):
                    saw_unsafe = False
            continue

        i += 1

    return sites


def scan() -> list[tuple[str, int]]:
    found: list[tuple[str, int]] = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        is_top = Path(dirpath) == ROOT
        dirnames[:] = sorted(d for d in dirnames if not is_excluded_dir(d, is_top))
        for fname in sorted(filenames):
            path = Path(dirpath) / fname
            if not is_production_file(path):
                continue
            rel = path.relative_to(ROOT).as_posix()
            text = path.read_text(encoding="utf-8")
            for ln in scan_source(text):
                found.append((rel, ln))
    return found


def main(argv: list[str]) -> int:
    if argv[1:] not in ([], ["check"]):
        print("usage: python3 scripts/safety_ratchet.py [check]", file=sys.stderr)
        return 2
    sites = scan()
    by_file: dict[str, list[int]] = defaultdict(list)
    for rel, ln in sites:
        by_file[rel].append(ln)
    for rel, lines in sorted(by_file.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        joined = ", ".join(str(ln) for ln in lines)
        print(f"{len(lines):3d} {rel}: {joined}")
    print(f"undocumented unsafe blocks: {len(sites)} (baseline {BASELINE})")
    if argv[1:] == ["check"] and len(sites) > BASELINE:
        print("error: the count rose above the committed baseline", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
