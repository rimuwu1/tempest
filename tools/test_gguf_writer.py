"""The GGUF writer against the reader: what `add` infers for each Python type, the metadata bytes the writer
makes, a Q2_0 block's codes and their dequantization, and a round trip of a small file (metadata keys, tensor
shape and type, the alignment padding)."""
from __future__ import annotations

import struct
import tempfile
import unittest

from tools.gguf_reader import GGUFFile
from tools.gguf_writer import GGUFWriter, dequantize_q2_0, quantize_q2_0

import numpy as np


class Infer(unittest.TestCase):
    def test_the_python_type_names_the_metadata_type(self):
        w = GGUFWriter()
        w.add("a.str", "s")
        w.add("a.int", 3)
        w.add("a.float", 0.5)
        w.add("a.bool", True)
        w.add("a.i32s", [1, 2, 3])
        w.add("a.strs", ["x"])
        self.assertEqual([t for t, _ in w.metadata.values()],
                         ["string", "i64", "f64", "bool", "array:i32", "array:string"])
        with self.assertRaises(TypeError):
            w.add("a.bad", [None])
        with self.assertRaises(TypeError):
            w.add("a.none", None)

    def test_the_kv_bytes_of_a_string_and_an_array(self):
        w = GGUFWriter()
        self.assertEqual(w._kv_bytes("k", "string", "ab"),
                         struct.pack("<Q", 1) + b"k" + struct.pack("<I", 8) + struct.pack("<Q", 2) + b"ab")
        self.assertEqual(w._kv_bytes("k", "array:u32", [1, 2]),
                         struct.pack("<Q", 1) + b"k" + struct.pack("<I", 9) + struct.pack("<I", 4)
                         + struct.pack("<Q", 2) + struct.pack("<II", 1, 2))


class Quantize(unittest.TestCase):
    def test_a_block_of_64_and_its_codes(self):
        row = np.zeros(64, dtype=np.float32)
        row[1] = 2.0
        raw = quantize_q2_0(row)
        self.assertEqual(len(raw), 18)                          # one Q2_0 block: 64 values in 18 bytes
        w = dequantize_q2_0(raw)
        self.assertAlmostEqual(float(w[0]), 0.0, places=4)      # code 1: the zero point
        self.assertAlmostEqual(float(w[1]), 2.0, places=4)      # code 2: +d, d = amax
        self.assertAlmostEqual(float(w[2]), 0.0, places=4)      # code 1: the zero point again

    def test_a_multiple_of_64_is_enforced(self):
        with self.assertRaises(ValueError):
            quantize_q2_0(np.zeros(3, dtype=np.float32))


class RoundTrip(unittest.TestCase):
    def test_the_written_file_reads_back(self):
        with tempfile.TemporaryDirectory() as d:
            w = GGUFWriter(alignment=32)
            w.add("general.architecture", "tiny")
            w.add("general.context_length", 512, "u32")
            arr = np.zeros((16, 64), dtype=np.float32)          # rows 16 of 64 in_features: the selfcheck's shape
            arr[0, 0] = 2.0
            w.add_q2_0("blk.0.experts", arr, [64, 16])          # GGUF shape: [in_features, rows]
            p = w.write(f"{d}/t.gguf")
            f = GGUFFile(p)
            self.assertEqual(f.version, 3)
            self.assertEqual(f.metadata["general.architecture"], "tiny")
            self.assertEqual(f.metadata["general.context_length"], 512)
            self.assertEqual([(t.name, t.shape, t.type_name) for t in f.tensors],
                             [("blk.0.experts", [64, 16], "Q2_0")])
            self.assertEqual(f.tensors[0].expected_bytes(), 288)   # 64*16/64 * 18
            self.assertEqual(f._size % 32, 0)                       # the whole file sits on the alignment

    def test_a_wrong_q2_0_shape_is_refused(self):
        w = GGUFWriter()
        with self.assertRaises(ValueError):
            w.add_q2_0("x", np.zeros((3, 4), dtype=np.float32), [8, 4])


if __name__ == "__main__":
    unittest.main()
