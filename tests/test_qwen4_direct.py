import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from qwen4_summarize_residual import direct_profile


class DirectProfileTest(unittest.TestCase):
    def profile(self, active=True, counts="1 gdn=3840 qsa=1280 moe=5120", moe="5"):
        log = f"HC_DIRECT enabled={counts}\n"
        for name, value in zip(("hc_attention", "gdn", "qsa", "hc_ffn", "moe"), (1, 2, 3, 4, moe)):
            log += f"PROFILE stage={name} seconds=1 ms_per_token={value} percent=1\n"

        def field(pattern):
            match, = re.findall("^" + pattern, log, re.M)
            return match
        return direct_profile(field, active)

    def test_pairs(self):
        self.assertEqual(self.profile(), (6, 9))
        self.assertEqual(self.profile(False, "0 gdn=0 qsa=0 moe=0"), (6, 9))

    def test_reject_invalid(self):
        for args in (dict(active=False), dict(counts="1 gdn=3839 qsa=1281 moe=5120"),
                     dict(moe="nan"), dict(moe="0")):
            with self.subTest(**args), self.assertRaises(ValueError):
                self.profile(**args)
