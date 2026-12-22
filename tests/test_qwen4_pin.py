import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from qwen4_summarize_residual import pin_profile


def parse(active, count, size, ms="30.1"):
    log = (f"PINNED_EXPERTS tensors={count} bytes={size}\n"
           f"PROFILE stage=moe seconds=4 ms_per_token={ms} percent=45\n")

    def field(pattern):
        value, = re.findall("^" + pattern, log, re.M)
        return value
    return pin_profile(field, active)


class PinTest(unittest.TestCase):
    def test_registration(self):
        size = 10452 << 20
        self.assertEqual(parse(False, 0, 0), 30.1)
        self.assertEqual(parse(True, 120, size), 30.1)
        for args in [(False, 120, size), (True, 0, 0), (True, 119, size),
                     (True, 120, size-1), (False, 0, 0, "nan")]:
            with self.assertRaises(ValueError):
                parse(*args)


if __name__ == "__main__":
    unittest.main()
