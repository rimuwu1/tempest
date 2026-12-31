import json
import math
import tempfile
import unittest
from pathlib import Path

from serve.totals import totals_add_saved, totals_path_for_model, totals_path_of, totals_load_file, totals_write_file


class TotalsPaths(unittest.TestCase):
    def test_each_model_gets_a_lowercase_file_without_spaces(self):
        base = totals_path_of("", "/m/basalt_config.json")
        for model, name in (("Qwen 3.8 FN", "qwen3.8fn"), ("DeepSeek V4.1 Flash", "deepseekv4.1flash"),
                            ("Inkling 2 Mini", "inkling2mini")):
            self.assertEqual(Path(totals_path_for_model(base, model)), Path(f"/m/basalt_config.totals.{name}.json"))

    def test_a_name_with_nothing_to_keep_fails(self):
        with self.assertRaises(ValueError):
            totals_path_for_model("/m/c.totals.json", " / ")

    def test_totals_add_saved_ignores_oversized_saved_integers(self):
        live = {"since": 1000, "requests": 5, "written": 30}
        saved = {"since": -(10**400), "requests": 10**400, "written": 2}
        self.assertEqual(
            totals_add_saved(live, saved),
            {"since": 1000, "requests": 5, "written": 32},
        )

    def test_totals_add_saved_ignores_bool_and_non_finite_values(self):
        base = {"since": 1000, "requests": 5, "prompt": 100, "reused": 20, "written": 30,
                "prompt_ms": 10.0, "decode_ms": 20.0}
        saved = {
            "since": float("-inf"),
            "requests": True,
            "prompt": float("nan"),
            "reused": float("inf"),
            "written": False,
            "prompt_ms": 2.5,
            "decode_ms": float("-inf"),
        }
        out = totals_add_saved(dict(base), saved)
        self.assertEqual(out["since"], 1000)
        self.assertEqual(out["requests"], 5)
        self.assertEqual(out["prompt"], 100)
        self.assertEqual(out["reused"], 20)
        self.assertEqual(out["written"], 30)
        self.assertEqual(out["prompt_ms"], 12.5)
        self.assertEqual(out["decode_ms"], 20.0)
        # bool since is ignored; finite earlier since is applied
        self.assertEqual(totals_add_saved({"since": 1000}, {"since": False})["since"], 1000)
        self.assertEqual(totals_add_saved({"since": 1000}, {"since": float("nan")})["since"], 1000)
        self.assertEqual(totals_add_saved({"since": 1000}, {"since": 500})["since"], 500)
        self.assertTrue(all(math.isfinite(v) for v in out.values()))

    def test_totals_write_file_stores_a_non_finite_count_as_zero(self):
        """A nan the engine reported for a timing (or one a save from a later version carries) is written as 0,
        so the file stays valid JSON for every reader, not just Python's json (which alone tolerates a bare NaN)."""
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "t.totals.json"
            totals_write_file(path, {"since": 1000, "requests": 3, "prompt": 40, "written": 7,
                                     "prompt_ms": float("nan"), "decode_ms": float("inf")})
            written = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(written["prompt_ms"], 0)
            self.assertEqual(written["decode_ms"], 0)
            self.assertEqual(written["prompt"], 40)
            self.assertEqual(written["written"], 7)
            self.assertEqual(totals_load_file(path)["prompt_ms"], 0)

    def test_totals_write_file_ignores_a_non_finite_since(self):
        """A nan 'since' would stamp every save with it; the fallback is now, as for a missing one."""
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "t.totals.json"
            totals_write_file(path, {"since": float("nan"), "requests": 0})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["since"], totals_load_file(path)["since"])
            self.assertGreater(totals_load_file(path)["since"], 946684800)   # not 0, not nan: a real time


if __name__ == "__main__":
    unittest.main()
