"""Unit tests for tools/rsi_loop.py candidate validation."""
from __future__ import annotations

import pathlib
import sys
import unittest

TOOLS = pathlib.Path(__file__).resolve().parent
ROOT = TOOLS.parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import rsi_loop  # noqa: E402


class TestValidateCandidate(unittest.TestCase):
    def test_moe_fp4_baseline_nt_loads_allowed_when_unchanged(self):
        rel = "src/prefill/moe_fp4.cu"
        src = (ROOT / rel).read_text(encoding="utf-8")
        # Sanity: baseline moe_fp4.cu really does contain __builtin_nontemporal_load.
        self.assertIn("__builtin_nontemporal_load", src)

        # Identical text fails only for being identical, never for forbidden patterns.
        ok_same, err_same = rsi_loop.validate_candidate(src, src, rel)
        self.assertFalse(ok_same)
        self.assertEqual(err_same, "candidate is identical to current file")

        # Harmless edit leaving existing __builtin_nontemporal_load lines untouched must PASS.
        cand_ok = src + "\n// harmless rsi validation marker\n"
        ok, err = rsi_loop.validate_candidate(cand_ok, src, rel)
        self.assertTrue(ok, f"expected moe_fp4.cu harmless edit to pass, got: {err}")

    def test_newly_added_forbidden_pattern_rejected(self):
        rel = "src/prefill/moe_fp4.cu"
        src = (ROOT / rel).read_text(encoding="utf-8")
        cand_bad = src + "\n// bad = __builtin_nontemporal_load(ptr);\n"
        ok, err = rsi_loop.validate_candidate(cand_bad, src, rel)
        self.assertFalse(ok)
        self.assertIn("__builtin_nontemporal_load", err)


if __name__ == "__main__":
    unittest.main()
