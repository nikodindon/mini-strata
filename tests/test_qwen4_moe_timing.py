"""Small synthetic log checks, independent of CUDA and model files."""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from qwen4_summarize_residual import moe_profile

BASE = """MOE_ORDERED_IDS=40960
CUDA_EXPERT_TOTAL budget_mib=1024 layers=5120 hits=25709 misses=15251 evictions=14344 hit_bytes=27370315776 upload_bytes=16468549632 used_bytes=984326144
"""
TIMED = BASE + """MOE_EVENTS=1
MOE_STREAM phase=pack calls=5120 ms=128
MOE_STREAM phase=upload calls=15251 ms=640
MOE_STREAM phase=hit calls=25709 ms=128
MOE_STREAM phase=miss calls=15251 ms=256
MOE_STREAM phase=shared calls=5120 ms=128
MOE_STREAM phase=merge calls=5120 ms=128
MOE_HOST_MS upload_api=64 route_read=32 result_read=128 collect=16
"""


def parse(log, timed=True):
    def field(pattern):
        result, = re.findall("^" + pattern, log, re.M)
        return result
    return moe_profile(field, log, timed)


class ProfileTest(unittest.TestCase):
    def test_control_and_events(self):
        cache, values = parse(TIMED)
        self.assertEqual(parse(BASE + "MOE_EVENTS=0\n", False), (cache, {}))
        self.assertEqual(values["upload"], 5)
        self.assertEqual(values["upload_api"], 0.5)

    def test_reject_bad_counters_and_times(self):
        for old, new in (("calls=15251", "calls=1"), ("hits=25709", "hits=0"),
                         ("upload_api=64", "upload_api=nan"), ("ms=640", "ms=-2"),
                         ("IDS=40960", "IDS=8"), ("phase=hit", "phase=miss")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                parse(TIMED.replace(old, new, 1))
        with self.assertRaises(ValueError):
            parse(TIMED.replace("EVENTS=1", "EVENTS=0"), False)


if __name__ == "__main__":
    unittest.main()
