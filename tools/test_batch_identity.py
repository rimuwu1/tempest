"""The batch identity tool's pure pieces: the ids a fixture file names, the experts-in-RAM count from a start's log,
and the run_slots protocol walk (BADM/BT/BDONE/BWAIT, a re-ask after BWAIT) against a fake engine.

    python3 -m unittest tools.test_batch_identity -v
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tools.batch_identity import Engine, fixture_ids, ram_experts, run_slots


class FakeEngine:
    """A scriptless engine: each read line is the reply the test queues, with a message on a dry pipe."""

    def __init__(self, lines: list[str]):
        self.lines = lines
        self.sent: list[str] = []
        self.at = 0

    def send(self, line: str) -> None:
        self.sent.append(line)

    def read(self) -> str:
        if self.at >= len(self.lines):
            raise RuntimeError("the engine exited")
        line = self.lines[self.at]
        self.at += 1
        return line


def with_fake(lines):
    """run_slots against the fake engine, via the one hook it takes: the Engine instance."""
    fake = FakeEngine(lines)

    class Since(Engine):
        def __init__(self, *a, **k):
            self.p = None
            self.lines = fake.lines
            self.at = 0

        def send(self, line):
            self.sent = fake.sent + [line]
            fake.sent = self.sent

        def read(self):
            return fake.read()

        def stop(self):
            pass

    eng = Since()
    return fake, run_slots(eng, [(0, "1,2,3"), (1, "9,8")], 4)


class FixtureIds(unittest.TestCase):
    def test_the_first_line_commas_and_blanks_go(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "conv.ids"
            p.write_text("1, 2, ,3\nnot this line\n")
            self.assertEqual(fixture_ids(Path(d), "conv"), "1,2,3")


class RamExperts(unittest.TestCase):
    def test_the_experts_line_wins(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.log"
            p.write_text("INFO engine=basalt\nexperts: 3 of 20 in RAM\nexpert homes of 20 per layer: RAM 4\n")
            self.assertEqual(ram_experts(p), 3)

    def test_the_expert_tier_line_says_how_many_live_in_ram(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.log"
            p.write_text("expert homes of 20 per layer: cuda0:16, RAM 4\n")
            self.assertEqual(ram_experts(p), 4)

    def test_no_line_means_none_stayed_in_ram(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.log"
            p.write_text("INFO engine=basalt\nREADY 4096 stop\n")
            self.assertEqual(ram_experts(p), 0)


class RunSlots(unittest.TestCase):
    def test_each_slots_tokens_and_the_re_ask_after_a_bwait(self):
        # slot 0 continues (BADM 0 1); slot 1 has no room (BWAIT) and asks again after slot 0's BDONE
        fake, (toks, _) = with_fake([
            "BADM 0 1", "BWAIT 1",
            "BDONE 0",                      # slot 0 done; slot 1 may go
            "BADM 1 1", "BT 1 7 8", "BDONE 1",
        ])
        self.assertEqual(toks, {0: [], 1: [7, 8]})
        self.assertEqual(fake.sent, ["BGEN 0 4 1,2,3", "BGEN 1 4 9,8", "BGEN 1 4 9,8"])

    def test_the_solo_replys_lines_count_for_the_admitting_slot(self):
        # a T line read while an admission is being answered rides that slot, even when it names another slot's token
        fake, (toks, _) = with_fake(["BADM 0 1", "T 0 5", "BADM 1 1", "BT 1 7", "BDONE 0", "BDONE 1"])
        self.assertEqual(toks, {0: [], 1: [0, 7]})
        self.assertEqual(fake.sent, ["BGEN 0 4 1,2,3", "BGEN 1 4 9,8"])

    def test_an_err_line_stops_the_run(self):
        with self.assertRaises(RuntimeError):
            with_fake(["BADM 0 0", "ERR prompt (bad)"])

    def test_a_wait_with_nothing_running_is_an_error(self):
        with self.assertRaises(RuntimeError):
            with_fake(["BWAIT 1"])


if __name__ == "__main__":
    unittest.main()
