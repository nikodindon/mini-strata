import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from qwen4_summarize_residual import overlap_profile

CONTROL = "OVERLAP_ENABLED=0\n"
ACTIVE = ("OVERLAP_ENABLED=1\nOVERLAP_STATS independent=5118 fallback=2 "
          "async_experts=15247 serial_experts=4\n")


def parse(log, enabled=True):
    def field(pattern):
        value, = re.findall("^" + pattern, log, re.M)
        return value
    return overlap_profile(field, log, enabled, 15251)


class OverlapTest(unittest.TestCase):
    def test_stats(self):
        self.assertIsNone(parse(CONTROL, False))
        self.assertEqual(parse(ACTIVE), (5118, 2, 15247, 4))
        for old, new in (("ENABLED=1", "ENABLED=0"), ("5118", "5117"),
                         ("15247", "15248"), ("fallback=2", "fallback=0")):
            with self.assertRaises(ValueError):
                parse(ACTIVE.replace(old, new))
        with self.assertRaises(ValueError):
            parse(ACTIVE.replace("ENABLED=1", "ENABLED=0"), False)
        with self.assertRaises(ValueError):
            parse(ACTIVE.replace("15247", "0").replace("serial_experts=4", "serial_experts=15251"))


if __name__ == "__main__":
    unittest.main()
