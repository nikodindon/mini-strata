import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from qwen4_summarize_residual import hcplanes_profile, planes_profile


class PlanesTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("g++"), "g++ required")
    def test_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/"mapping"
            subprocess.run(["g++", "-std=c++17", "-I", ROOT/"include",
                            ROOT/"tests/test_qwen4_head_planes.cpp", "-o", exe], check=True)
            subprocess.run([exe], check=True)

    def test_hc_setup(self):
        self.assertEqual(hcplanes_profile(lambda _: ("160","8.5"), True),8.5)
        self.assertEqual(hcplanes_profile(lambda _: ("0","0"), False),0)
        for args in [("159","7"), ("160","nan"), ("160","0"), ("0","0")]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                hcplanes_profile(lambda _: args, True)

    def test_shared_setup(self):
        def read(count, ms, active=True):
            def field(pattern):
                self.assertTrue(pattern.startswith("SHARED_PLANES "))
                return count, ms
            return hcplanes_profile(field, active, shared=True)
        self.assertEqual(read("120","2.5"),2.5)
        self.assertEqual(read("0","0",False),0)
        for args in [("160","2"),("120","nan"),("119","4"),("120","2",False)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                read(*args)

    def test_setup(self):
        def read(active, flag, setup, ms="5"):
            values = iter([(flag, setup), ms])
            return planes_profile(lambda pattern: next(values), active)
        self.assertEqual(read(False, "0", "0"), (5, 0))
        self.assertEqual(read(True, "1", "12"), (5, 12))
        for args in [(False,"1","12"), (True,"1","nan"), (True,"1","0"),
                     (False,"0","1"), (True,"1","12","inf")]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                read(*args)
