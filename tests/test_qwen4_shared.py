"""Offline prefetch accounting and V7.4c paired validation without CUDA."""
from pathlib import Path
import tempfile
import unittest
from test_qwen4_cache_replay import fixture
from qwen4_cache_replay import PrefetchAudit, MIB, batch_replay, expected_counts, load, predict
from qwen4_summarize_residual import check_batch


class SharedTest(unittest.TestCase):
    def test_predictions(self):
        audit = PrefetchAudit()
        audit.observe(True, 1, 0, [1,2], [], 100)
        # One resident correct prediction, one resident incorrect, one
        # useful miss and one speculative miss. No learning after the split.
        for selected, old in [([1], [1]), ([2], [1]), ([1], []), ([2], [])]:
            audit.observe(False, 1, 0, selected, old, 100)
        self.assertEqual(audit.stats["top1"], dict(useful=1,wasted=1,resident_selected=1,
                         resident_other=1,skipped=0,useful_bytes=100,wasted_bytes=100))
        self.assertEqual(audit.stats["first_absent"]["useful"], 2)

    def test_counts(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            path = run/"native.f32.routes"
            fixture(path,128)
            sizes, rows, _ = load(path,128,None)
            b = batch_replay(rows,sizes,1024*MIB,32)
            p = predict(rows,32)
            c = b["prefetch"]["top1"]
            self.assertEqual(c["useful"]+c["resident_selected"],p["selected"])
            self.assertEqual(c["useful"]+c["wasted"]+c["resident_selected"]+c["resident_other"],3744)
            self.assertEqual(batch_replay([rows[0]]*3,sizes,1024*MIB,1)["miss_groups"],40)
            counts = [expected_counts(b)]*5
            transfers = [(5120,0,b["full"]["misses"],0)]*5
            groups = [(b["waves"],40960,3*b["waves"])]*5
            n = b["miss_groups"]
            good = [0,0,n,n,0]
            self.assertEqual(check_batch(run,counts,transfers,groups,good),(b,b))
            for bad in ([0,0,n,n-1,0],[1,0,n,n,0],[0]*5):
                with self.assertRaises(ValueError):
                    check_batch(run,counts,transfers,groups,bad)
            with self.assertRaises(ValueError):
                check_batch(run,counts,transfers,[(1,40960,3)]+groups[1:],good)


if __name__ == "__main__":
    unittest.main()
