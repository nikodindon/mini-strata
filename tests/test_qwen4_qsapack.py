import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from qwen4_summarize_residual import qsapack_profile


class QsaPackTest(unittest.TestCase):
    def inventory(self, types):
        return "".join(f"CUDA_QSA_MATRIX blk.{i}.attn_{role}.weight type={t}\n"
                       for i in range(3,40,4)
                       for role,t in zip(("q","k","v","output"),types))

    def test_scratch(self):
        for types, counts, reuse in [
            ((12,13,14,12),(20,10,10),20),
            ((12,8,13,14),(10,10,10),0),
            ((13,0,14,8),(0,10,10),10),
            ((8,8,8,8),(0,0,0),20),
        ]:
            with self.subTest(types=types):
                log=self.inventory(types)
                def field(_):
                    return (1,*(128*n for n in (*counts,reuse)))
                self.assertEqual(qsapack_profile(field,log,True)[1:],(counts,reuse))
                qsapack_profile(lambda _: (0,0,0,0,0),log,False)

    def test_invalid(self):
        log=self.inventory((12,13,14,12))
        for bad in [log[1:],log+log,log.replace("type=12","type=9",1)]:
            with self.assertRaises(ValueError):
                qsapack_profile(lambda _: (0,0,0,0,0),bad,False)
        for calls in [(1,2560,1280,1280,2559),(1,2560,1280,1279,2560),(0,0,0,0,0)]:
            with self.assertRaises(ValueError):
                qsapack_profile(lambda _: calls,log,True)
