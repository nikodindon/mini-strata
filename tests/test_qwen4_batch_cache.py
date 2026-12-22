"""Cross-check the C++ placement, Python model and paired benchmark guards."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from test_qwen4_cache_replay import ROOT, fixture
from qwen4_cache_replay import MIB, batch_replay, expected_counts, load, replay
from qwen4_summarize_residual import check_batch


class BatchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        self.path = self.run/"native.f32.routes"
        fixture(self.path, 128)
        self.sizes, self.rows, _ = load(self.path,128,None)

    def test_paired_counts(self):
        a = replay(self.rows, self.sizes, "global_lru", 1024*MIB, 32)
        b = batch_replay(self.rows, self.sizes, 1024*MIB, 32)
        arms = [a,a,b,b,a]
        counts = list(map(expected_counts, arms))
        transfers = [(5120,0,r["full"]["misses"],0) for r in arms]
        groups = [(r.get("waves",15000),40960,3*r.get("waves",15000)) for r in arms]
        self.assertEqual(check_batch(self.run,counts,transfers,groups),(a,b))
        for items, index, bad in [(counts,3,counts[0]),(transfers,2,(5119,1,1,1)),
                                  (groups,2,(0,40960,0)),(groups,4,(1,40960,3))]:
            original = items[index]
            items[index] = bad
            with self.assertRaises(ValueError):
                check_batch(self.run,counts,transfers,groups)
            items[index] = original

    def test_decay_schedules(self):
        a,b = [batch_replay(self.rows,self.sizes,1024*MIB,32,d) for d in (False,True)]
        arms = [a,a,b,b,a]
        counts = list(map(expected_counts,arms))
        transfers = [(5120,0,r["full"]["misses"],0) for r in arms]
        groups = [(r["waves"],40960,3*r["waves"]) for r in arms]
        moves = [r["miss_groups"] for r in arms]
        def validate():
            return check_batch(self.run,counts,transfers,groups,moves,direct=True,decay=True)
        self.assertEqual(validate(),(a,b))
        moves[2] += 1
        with self.assertRaises(ValueError):
            validate()

    @unittest.skipUnless(shutil.which("g++"),"g++ required")
    def test_cpp_matches_replay(self):
        exe = self.run/"batch"
        subprocess.run(["g++","-std=c++17","-O2","-I",str(ROOT/"include"),
                        str(ROOT/"tests/test_qwen4_batch_cache.cpp"),"-o",str(exe)],check=True)
        for decay in (False, True):
            args = [str(exe),str(self.path)] + (["decay"] if decay else [])
            lines = subprocess.check_output(args,text=True).splitlines()
            self.assertEqual(len(lines),3)
            for line in lines:
                mib,*values = map(int,line.split())
                b = batch_replay(self.rows,self.sizes,mib*MIB,32,decay)
                self.assertEqual(values,list(expected_counts(b)[2:-1])+[b["waves"]])
                self.assertLessEqual(b["global_peak_bytes"],mib*MIB)


if __name__ == "__main__":
    unittest.main()
