"""Small deterministic tests without model weights, a GPU or a full GGUF."""
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from qwen4_cache_replay import Cache, MIB, POLICIES, load, predict, replay, verify


def fixture(path, count):
    rng = random.Random(75)
    with path.open("wb") as f:
        f.write(b"Q4ROUTE1")
        for i in range(40):
            f.write(struct.pack("<I", 4096*(164+[82,110,136][i%3])))
        for pos in range(count):
            for _ in range(40):
                start = 16 if pos >= count*5//8 else 0
                f.write(bytes(rng.sample(range(start,start+16),5)+rng.sample(range(32,256),3)))


class ReplayTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"test.routes"
        fixture(self.path, 10)
        self.sizes, self.rows, _ = load(self.path, 10, None)

    def test_bad_trace(self):
        data = self.path.read_bytes()
        for bad in (data[:-1], data+b"x", data[:8]+bytes(4)+data[12:], data[:-8]+bytes(8)):
            self.path.write_bytes(bad)
            with self.assertRaises(ValueError):
                load(self.path, 10, None)

    def test_budget_and_split(self):
        for policy in POLICIES:
            result = replay(self.rows, self.sizes, policy, 128*MIB, 4)
            self.assertLessEqual(result["final_bytes"]+result["staging_bytes"], 128*MIB)
            self.assertEqual(result["evaluation"]["positions"], 6)
            for part in (result["full"],result["evaluation"]):
                self.assertEqual(part["hits"]+part["misses"], part["positions"]*320)
                self.assertEqual(part["upload_bytes"], sum(part["layer_upload_bytes"]))
                self.assertLessEqual(part["bypass"],part["misses"])
            self.assertEqual(result["full"], replay(self.rows,self.sizes,policy,128*MIB,2)["full"])

    def test_repeated_and_prediction(self):
        rows = [self.rows[0]]*4
        for policy in POLICIES:
            result = replay(rows, self.sizes, policy, 512*MIB, 1)
            self.assertEqual(result["full"]["misses"],320)
            self.assertEqual(result["evaluation"]["upload_bytes"],0)
        self.assertEqual(predict(rows,1)["selected"],3*39)

    def test_bypass(self):
        cache = Cache("admit", 90, {0:10})
        for i in range(4):
            cache.begin(i,[1])
            cache.access((0,0),i)
        self.assertFalse(cache.access((0,1),3))
        self.assertEqual((cache.bypass,cache.evict,cache.used),(1,0,10))
        self.assertIn((0,0),cache.live)

    def test_native_check(self):
        result = replay(self.rows,self.sizes,"global_lru",128*MIB,2)
        r = result["full"]
        line = (f"CUDA_EXPERT_TOTAL budget_mib=128 layers=400 hits={r['hits']} misses={r['misses']} "
                f"evictions={r['evictions']} hit_bytes={r['hit_bytes']} upload_bytes={r['upload_bytes']} "
                f"used_bytes={result['final_bytes']} peak_bytes={result['global_peak_bytes']} \n")
        log = self.path.with_suffix(".log")
        log.write_text(line*5)
        verify(log,result)
        for bad in (line*4,line*4+line.replace("budget_mib=128","budget_mib=127")):
            log.write_text(bad)
            with self.assertRaises(ValueError):
                verify(log,result)

    @unittest.skipUnless(shutil.which("g++"),"g++ required for C++ reference")
    def test_exact_native_allocations(self):
        exe = self.path.with_suffix(".exe")
        source = """
#include "strata/qwen4/expert_cache_index.hpp"
#include <iostream>
int main(){
    strata::qwen4::ExpertCacheIndex index(768u<<20);
    unsigned id,n;
    while(std::cin>>id>>n){
        auto slot=index.access(id,n);
        std::cout<<slot.hit<<" "<<slot.offset<<" "<<index.used<<" "<<index.evictions<<"\\n";
    }
}
"""
        subprocess.run(["g++","-std=c++17","-O2","-I",str(ROOT/"include"),"-x","c++","-","-o",str(exe)],
                       input=source,text=True,check=True)
        fixture(self.path,128)
        sizes, rows, _ = load(self.path,128,None)
        accesses = "".join(f"{layer*256+e} {sizes[layer]}\n" for row in rows for layer,e in row)
        actual = subprocess.check_output([str(exe)],input=accesses,text=True).splitlines()
        self.assertEqual(len(actual),40960)
        cache = Cache("global_lru",768*MIB,sizes)
        for pos,row in enumerate(rows):
            cache.begin(pos,[])
            for j,key in enumerate(row):
                hit = cache.access(key,pos)
                self.assertEqual(actual[pos*320+j],
                                 f"{int(hit)} {cache.live[key][0]} {cache.used} {cache.evict}")


if __name__ == "__main__":
    unittest.main()
