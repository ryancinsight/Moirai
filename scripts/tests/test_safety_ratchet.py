"""Unit tests for scripts/safety_ratchet.py."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "safety_ratchet", Path(__file__).resolve().parent.parent / "safety_ratchet.py"
)
assert SPEC is not None and SPEC.loader is not None
MOD = importlib.util.module_from_spec(SPEC)
sys.modules["safety_ratchet"] = MOD
SPEC.loader.exec_module(MOD)


def test_scanner_edge_cases() -> None:
    assert MOD.scan_source("#[cfg(test)]\nmod t { fn f() { unsafe {} } }\nfn p() { unsafe {} }\n") == [3]
    assert MOD.scan_source("fn f() {\n// SAFETY: one\nunsafe { a(); }\nunsafe { b(); }\n}\n") == [4]
    assert MOD.scan_source('fn f() { let _ = "// SAFETY: no"; unsafe { a(); }\n// SAFETY:\nunsafe { b(); }\n/* SAFETY: */\nunsafe { c(); } }\n') == [1, 3, 5]
    assert MOD.scan_source("fn f() { let _a = '\\\\'; let _b = '\\''; unsafe { boom(); } }\n") == [1]
    assert MOD.scan_source("enum M { P, #[cfg(test)] T }\nfn p() { unsafe { boom(); } }\n") == [2]
    assert MOD.scan_source('unsafe extern "C" { fn a(); }\n// SAFETY: abi\nunsafe extern "C" { fn b(); }\nunsafe extern "C" fn c() { let _ = 1; }\n') == [1]
    assert MOD.scan_source('#[doc = "#[cfg(test)]"]\nfn p() { unsafe { boom(); } }\n') == [2]
    assert MOD.main(["safety_ratchet.py", "--check"]) == 2
