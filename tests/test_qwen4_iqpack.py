import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from qwen4_summarize_residual import iqpack_profile


class IqPackTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("g++"),"g++ required")
    def test_codebooks(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/"signs"
            subprocess.run(["g++","-std=c++17","-O2","-I",ROOT/"include",
                            ROOT/"tests/test_qwen4_iqpack.cpp","-o",exe],check=True)
            subprocess.run([exe],check=True)

    def test_counters(self):
        iqpack_profile(lambda _: ("0","0"),False)
        iqpack_profile(lambda _: ("1","40960"),True)
        for enabled, count, active in [(1,40959,True),(1,40960,False),(0,40960,True),(0,1,False)]:
            with self.assertRaises(ValueError):
                iqpack_profile(lambda _: (enabled,count),active)
