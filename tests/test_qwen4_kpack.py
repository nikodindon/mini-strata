import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from qwen4_summarize_residual import kpack_profile


class PackedTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("g++"),"g++ required")
    def test_packed_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/"codes"
            subprocess.run(["g++","-std=c++17","-O2","-I",ROOT/"include",
                            ROOT/"tests/test_qwen4_kpack.cpp","-o",exe],check=True)
            subprocess.run([exe],check=True)

    def test_counts(self):
        log = "".join(f"CUDA_GDN_MATRIX blk.{i}.{n}.weight type={t}\n"
                      for i in range(40) if i%4 != 3
                      for n,t in [("attn_qkv_gate",12),("ssm_out",13)])
        def field(_):
            return ("1","3840","3840","0")
        self.assertEqual(kpack_profile(field,log,True)[1],(30,30,0))
        for bad in (log+log,log.replace("type=12","type=14",1),log[1:]):
            with self.assertRaises(ValueError):
                kpack_profile(field,bad,True)
        with self.assertRaises(ValueError):
            kpack_profile(field,log,False)
