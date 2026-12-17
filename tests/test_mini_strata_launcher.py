"""CPU-only tests for the Mini-Strata launcher (no model, GPU or server)."""
import argparse
import os
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

M = runpy.run_path(str(Path(__file__).resolve().parents[1] / "mini-strata"))


class LauncherTest(unittest.TestCase):
    def test_context(self):
        for size in (8192, 65536, 262144):
            self.assertEqual(M["context_value"](str(size)), size)
        for size in (0, 8193, 262400):
            with self.assertRaises(argparse.ArgumentTypeError):
                M["context_value"](str(size))

    def test_profile(self):
        with patch.dict(os.environ, {"STRATA_Q36_KV_MODE": "wrong", "STRATA_Q36_STREAM_ALL": "1"}):
            env = M["profile_env"]()
        self.assertEqual(env["STRATA_Q36_KV_MODE"], "turbo3")
        self.assertEqual(env["STRATA_Q36_AUTO_EXPERT_SLOTS"], "1")
        self.assertNotIn("STRATA_Q36_STREAM_ALL", env)
        a = argparse.Namespace(context=8192, margin=128, fixed_slots=True)
        env = M["runtime_env"](a)
        self.assertEqual(env["STRATA_Q36_KV_MAX_RESIDENT_PAGES"], "32")
        self.assertEqual(env["STRATA_Q36_EXPERT_MARGIN_MIB"], "128")
        self.assertNotIn("STRATA_Q36_AUTO_EXPERT_SLOTS", env)

    def test_model_and_config(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model with spaces.gguf"
            path.write_bytes(b"GGUF")
            model = M["model_path"](str(path))
            a = argparse.Namespace(context=65536, expert_slots=17, workers=5)
            cfg = M["config_for"](a, model, Path(d), Path(d) / "log")
            self.assertEqual(cfg["args"][1], str(model))
            self.assertEqual(cfg["parallel"], 1)
            self.assertEqual(cfg["drafting"], "off")
            self.assertIn("--no-graph", cfg["args"])
            path.write_bytes(b"BAD!")
            with self.assertRaises(SystemExit):
                M["model_path"](str(path))

    def test_opencode(self):
        for legacy in (False, True):
            cfg = M["opencode_config"](65536, 8080, legacy)
            provider = cfg["provider" if legacy else "providers"]["mini-strata"]
            opts = provider["options" if legacy else "settings"]
            self.assertEqual(opts["baseURL"], "http://127.0.0.1:8080/v1")
            limit = provider["models"][M["MODEL_ID"]]["limit"]
            self.assertLessEqual(limit["input"] + limit["output"], limit["context"])
            self.assertEqual(cfg["model"], "mini-strata/" + M["MODEL_ID"])


if __name__ == "__main__":
    unittest.main()
