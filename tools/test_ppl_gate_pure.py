"""The pure pieces of the ppl gate: the safe exp and max-or-NaN helpers, a KL base file's header and its
perplexity arithmetic, the rows summary and the carryover verdict, and the diff of two rows files.
"""
from __future__ import annotations

import math
import struct
import tempfile
import unittest
from pathlib import Path

from tools.ppl_gate import (_max_or_nan, _safe_exp, base_stats, carryover, diff, gpu_ids, read_base, summary)

MAGIC = b"_logits_"


def write_base(path: Path, n_ctx: int, n_vocab: int, n_chunk: int, toks: list[int]) -> None:
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<Iii", n_ctx, n_vocab, n_chunk) + struct.pack(f"<{len(toks)}i", *toks))


def rows(lines: list[str]) -> str:
    f = tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False)
    f.write("".join(line + "\n" for line in lines))
    f.close()
    return f.name


class Helpers(unittest.TestCase):
    def test_max_is_nan_when_any_is(self):
        self.assertTrue(math.isnan(_max_or_nan([1.0, math.nan, 2.0])))
        self.assertEqual(_max_or_nan([1.0, 2.0, -3.0]), 2.0)

    def test_the_exp_overflow_is_infinity(self):
        self.assertEqual(_safe_exp(100000.0), math.inf)
        self.assertEqual(_safe_exp(0.0), 1.0)


class ReadBase(unittest.TestCase):
    def test_the_magic_and_the_chunks(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "base.kld"
            write_base(p, n_ctx=4, n_vocab=16, n_chunk=2, toks=[1, 2, 3, 4] * 2)
            n_ctx, n_vocab, n_chunk, chunks = read_base(str(p))
            self.assertEqual((n_ctx, n_vocab, n_chunk), (4, 16, 2))
            self.assertEqual(chunks, [(1, 2, 3, 4), (1, 2, 3, 4)])

    def test_a_wrong_magic_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "no.kld"
            p.write_bytes(b"12345678" + b"\0" * 12)
            with self.assertRaises(SystemExit):
                read_base(str(p))


class Summary(unittest.TestCase):
    def test_the_headline_numbers_of_two_rows(self):
        # columns: chunk, pos, ?, nll, nllb, kld, same, ?, ?, dlp
        p = rows(["0\t0\t0\t1.0\t1.1\t0.01\t1\t0\t0\t0.02",
                  "0\t1\t0\t2.0\t1.8\t0.02\t0\t0\t0\t0.10"])
        out = summary(p)
        self.assertIn("chunks 1  rows 2", out)
        self.assertIn("same top-1 50.00%", out)

    def test_a_row_with_a_nan_is_counted_as_a_warning(self):
        p = rows(["0\t0\t0\tnan\t1.1\t0.01\t1\t0\t0\t0.02"])
        self.assertIn("WARNING: 1 row(s) contain non-finite values", summary(p))

    def test_no_rows(self):
        p = rows([])
        self.assertEqual(summary(p), "no rows")

    def test_carryover_names_the_worst_gap(self):
        # the same (chunk, pos) twice: pass 1 nll 1.0, pass 2 nll 2.0 -> a 1-nat gap
        p = rows(["0\t0\t0\t1.0\t1.0\t0\t1\t0\t0\t0",
                  "0\t0\t0\t2.0\t1.0\t0\t1\t0\t0\t0",
                  "0\t1\t0\t1.0\t1.0\t0\t1\t0\t0\t0"])
        out = carryover(p, repeat=2)
        self.assertIn("max |d nll| 1.00000 nats over 1 positions", out)
        self.assertIn("chunk 0 pos 0", out)


class Diff(unittest.TestCase):
    def test_identical_rows_and_the_first_difference(self):
        a = rows(["0\t0\t0\t1.0\t1.0\t0.0\t1\t0\t0\t0.0"])
        b_same = rows(["0\t0\t0\t1.0\t1.0\t0.0\t1\t0\t0\t0.0"])
        b_diff = rows(["0\t0\t0\t1.5\t1.0\t0.0\t1\t0\t0\t0.0"])
        self.assertIn("identical 1 (100.00%)", diff(a, b_same))
        out = diff(a, b_diff)
        self.assertIn("max |dNLL| 0.500000", out)
        self.assertIn("first difference chunk 0 pos 0", out)

    def test_no_common_rows(self):
        a = rows(["0\t0\t0\t1.0\t1.0\t0.0\t1\t0\t0\t0.0"])
        b = rows(["1\t0\t0\t1.0\t1.0\t0.0\t1\t0\t0\t0.0"])
        self.assertEqual(diff(a, b), "no common rows")


class Misc(unittest.TestCase):
    def test_the_gpu_ids_of_the_args(self):
        self.assertEqual(gpu_ids(["--gpu", "0,1"]), 2)
        self.assertEqual(gpu_ids([]), 1)


if __name__ == "__main__":
    unittest.main()
