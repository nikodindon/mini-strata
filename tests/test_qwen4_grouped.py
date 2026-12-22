import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from qwen4_summarize_residual import grouped_profile


def parse(log, active=True):
    def field(pattern):
        value, = re.findall("^" + pattern, log, re.M)
        return value
    return grouped_profile(field, log, active, (5119, 1, 15000, 4))


class GroupedTest(unittest.TestCase):
    def test_schedule(self):
        control = "GROUPED_ENABLED=0\n"
        active = "GROUPED_ENABLED=1\nGROUPED_STATS waves=14000 experts=40952 routed_launches=42040\n"
        self.assertIsNone(parse(control, False))
        self.assertEqual(parse(active), (14000, 40952, 42040))
        for old, new in (("42040", "42000"), ("40952", "40960"),
                         ("14000", "0"), ("ENABLED=1", "ENABLED=0")):
            with self.assertRaises(ValueError):
                parse(active.replace(old, new))
        with self.assertRaises(ValueError):
            parse(active.replace("ENABLED=1", "ENABLED=0"), False)


if __name__ == "__main__":
    unittest.main()
