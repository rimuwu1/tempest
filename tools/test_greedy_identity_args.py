"""The greedy identity tool's argument builder: a flag after `--` replaces the same flag (and its value) in the
base args or is added, the qwen4exp pinning lands only on qwen4exp packs, and the first difference names the token.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tools.greedy_identity import BASE, PINNED, build_args, first_diff, set_args


class SetArgs(unittest.TestCase):
    def test_a_new_flag_is_added(self):
        self.assertEqual(set_args(["--a", "1"], ["--b", "2"]), ["--a", "1", "--b", "2"])
        self.assertEqual(set_args(["--a", "1"], ["--switch"]), ["--a", "1", "--switch"])

    def test_a_flag_replaces_the_same_one_and_its_value(self):
        self.assertEqual(set_args(["--a", "1", "--b", "2"], ["--a", "9"]), ["--a", "9", "--b", "2"])
        self.assertEqual(set_args(["--a", "1"], ["--a", "9"]), ["--a", "9"])

    def test_a_switch_replaces_only_the_flag(self):
        self.assertEqual(set_args(["--a", "1"], ["--b"]), ["--a", "1", "--b"])

    def test_a_replacement_does_not_swallow_a_following_switch(self):
        self.assertEqual(set_args(["--a", "--b", "2"], ["--a"]), ["--a", "--b", "2"])


class BuildArgs(unittest.TestCase):
    def test_the_qwen4exp_pinning_lands_only_on_qwen4exp(self):
        with tempfile.TemporaryDirectory() as d:
            other = Path(d) / "other.basalt"
            other.write_bytes(b"not a pack")               # unreadable: model_arch is None, nothing pinned
            args = build_args(str(other), ["--go"])
            self.assertNotIn("--adapt-swaps", args)
            self.assertIn("--go", args)

    def test_the_base_flags_survive(self):
        with tempfile.TemporaryDirectory() as d:
            other = Path(d) / "other.basalt"
            other.write_bytes(b"not a pack")
            args = build_args(str(other), [])
            self.assertEqual(args[:2], ["--model", str(other)])
            for flag in BASE:
                self.assertIn(flag, args)


class FirstDiff(unittest.TestCase):
    def test_the_first_unequal_token(self):
        self.assertIsNone(first_diff([1, 2, 3], [1, 2, 3]))
        self.assertEqual(first_diff([1, 2, 3], [1, 9, 3]), 1)
        self.assertEqual(first_diff([1, 2], [1, 2, 3]), 2)      # a reply cut short: at the missing one
        self.assertEqual(first_diff([], [1]), 0)
        self.assertEqual(first_diff([], []), None)


if __name__ == "__main__":
    unittest.main()
