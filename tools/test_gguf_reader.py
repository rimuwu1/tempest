"""The GGUF v3 header reader against a file built by hand with struct: the magic and version, the metadata values
(a u32 and a string), one tensor's shape and its byte count from the block geometry, and the refusals (a truncated
header, another magic). No tensor data is written; the header runs to `data_start`.
"""
from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

from tools.gguf_reader import GGML_TYPES, GGUF_MAGIC, GGUFFile, TensorInfo

KEY_ARCH, KEY_VOCAB = b"general.architecture", b"tokenizer/chat.template"


def build(path: Path) -> Path:
    """A v3 file: two metadata keys (a u32 and a string), one Q4_0 tensor of shape [32, 8] at offset 0, the data
    padded to the 32-byte alignment."""
    kv  = struct.pack("<Q", 20) + KEY_ARCH + struct.pack("<I", 4) + struct.pack("<I", 40)   # u32
    kv += struct.pack("<Q", 23) + KEY_VOCAB + struct.pack("<I", 8)                          # string
    kv += struct.pack("<Q", 5) + b"<s>ok"
    tensors  = struct.pack("<Q", 1) + b"w" + struct.pack("<I", 2) + struct.pack("<QQ", 32, 8)
    tensors += struct.pack("<IQ", 2, 0)                       # type_id 2 = Q4_0, offset 0
    with open(path, "wb") as fh:
        fh.write(struct.pack("<I", GGUF_MAGIC))
        fh.write(struct.pack("<IQQ", 3, 1, 2))                # version, n_tensors, n_kv
        fh.write(kv)
        fh.write(tensors)
        fh.write(b"\0" * 32)                                  # the alignment padding the header needs
    return path


class Reader(unittest.TestCase):
    def test_the_header_and_its_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            f = GGUFFile(build(Path(d) / "tiny.gguf"))
            self.assertEqual(f.version, 3)
            self.assertEqual(f.metadata[KEY_ARCH.decode()], 40)
            self.assertEqual(f.meta_types[KEY_ARCH.decode()], "u32")
            self.assertEqual(f.metadata[KEY_VOCAB.decode()], "<s>ok")
            self.assertEqual(f.meta_types[KEY_VOCAB.decode()], "string")
            self.assertEqual(f.alignment, 32)

    def test_the_tensor_shape_and_its_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            f = GGUFFile(build(Path(d) / "tiny.gguf"))
            self.assertEqual([t.name for t in f.tensors], ["w"])
            t = f.tensors[0]
            self.assertEqual((t.shape, t.type_name, t.offset), ([32, 8], "Q4_0", 0))
            self.assertEqual(t.elements, 256)
            self.assertEqual(t.expected_bytes(), 8 * 18)       # 18 bytes per 32-element Q4_0 block
            self.assertEqual(f.by_type(), {"Q4_0": 1})
            self.assertEqual(f.find("w"), [t])

    def test_a_truncated_header_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = build(Path(d) / "tiny.gguf")
            q = Path(d) / "cut.gguf"
            q.write_bytes(p.read_bytes()[:10])
            with self.assertRaises(ValueError):
                GGUFFile(q)

    def test_not_a_gguf_file(self):
        with tempfile.TemporaryDirectory() as d:
            q = Path(d) / "no.gguf"
            q.write_bytes(struct.pack("<I", 0x12345678) + b"\0" * 20)
            with self.assertRaises(ValueError):
                GGUFFile(q)


class Geometry(unittest.TestCase):
    def test_the_named_types_and_their_blocks(self):
        self.assertEqual(GGML_TYPES[2], "Q4_0")
        self.assertEqual(GGML_TYPES[42], "Q2_0")                # the type gguf-py cannot open
        self.assertEqual(TensorInfo("w", [64, 32], 2, "Q4_0", 0).expected_bytes(), 64 // 32 * 32 * 18 // 32 * 32)
        self.assertIsNone(TensorInfo("w", [33, 32], 2, "Q4_0", 0).expected_bytes())  # a row not whole blocks
        self.assertIsNone(TensorInfo("w", [8], 99, "type99", 0).expected_bytes())    # unknown type: no answer
        self.assertEqual(TensorInfo("w", [8, 32], 0, "F32", 0).expected_bytes(), 8 * 32 * 4)


if __name__ == "__main__":
    unittest.main()
